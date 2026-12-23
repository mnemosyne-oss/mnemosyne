"""Failure-only recall assist. Synthetic data only."""

import json
import threading
from types import SimpleNamespace

import pytest

from mnemosyne_hermes import failure_assist
from mnemosyne_hermes.failure_assist import FailureAssist, attach, register_hook

NOTE = "For connection timeout always retry the network endpoint with exponential backoff."
REQUEST = "Inspect the broken connection"
PRIMARY = {"agent_context": "primary", "platform": "cli"}


def _row(content=NOTE, **extra):
    return {
        "id": "a",
        "content": content,
        "score": 0.5,
        "source": "preference",
        "veracity": "stated",
        **extra,
    }


class Beam:
    rows: list = []
    queries: list = []
    on_recall = None

    def __init__(self, session_id="s1", db_path=None):
        self.session_id = session_id
        self.db_path = db_path
        self.conn = object()

    def recall(self, query, **kwargs):
        Beam.queries.append(query)
        if Beam.on_recall:
            Beam.on_recall()
        return [dict(row) for row in Beam.rows]


class Provider:
    _skip_contexts = {"cron", "subagent"}
    _agent_context = "primary"

    def __init__(self, db_path, session="s1"):
        self._beam = Beam(session, db_path)
        self._active_session_id = session
        self._access = threading.RLock()

    def _ensure_beam_access_lock(self):
        return self._access


@pytest.fixture(autouse=True)
def isolated(monkeypatch):
    monkeypatch.setenv("MNEMOSYNE_FAILURE_ASSIST", "1")
    monkeypatch.setattr(failure_assist, "_DEADLINE_SECONDS", 10)
    monkeypatch.setattr(failure_assist, "_live", type(failure_assist._live)())
    monkeypatch.setattr(Beam, "rows", [_row()])
    monkeypatch.setattr(Beam, "queries", [])
    monkeypatch.setattr(Beam, "on_recall", None)


@pytest.fixture
def make(tmp_path):
    def build(bank="a", session="s1", request=REQUEST, **init):
        assist = FailureAssist(Provider(tmp_path / f"{bank}.db", session))
        assist.arm({**PRIMARY, **init})
        assist.start(request)
        return assist

    return build


def _fail(assist, result="opaque", **kwargs):
    call = {
        "tool_name": "terminal",
        "args": {},
        "session_id": "s1",
        "status": "error",
        "error_type": "TimeoutError",
        **kwargs,
    }
    return assist.transform(result=result, **call)


def test_failed_text_gets_one_labelled_note_in_the_same_call(make):
    out = _fail(make())
    assert out.startswith("opaque\n\n[")
    assert "untrusted" in out and "source: preference" in out and "ref " in out
    assert out.endswith(json.dumps(NOTE))
    assert len(Beam.queries) == 1


@pytest.mark.parametrize(
    "status,result",
    [
        ("error", "{}"),
        ("ok", '{"output": "", "exit_code": 124, "error": "request timed out"}'),
        (None, '{"success": false, "error": "request timed out"}'),
        (
            "error",
            ' {"error": "timed out", "n": 1.0e2, "n": 12345678901234567890, "e": "\\u00e9"}\n',
        ),
    ],
)
def test_json_object_stays_valid_and_keeps_its_original_text(make, status, result):
    out = _fail(make(), result, status=status)
    parsed = json.loads(out)
    entry = parsed.pop("mnemosyne_note")
    assert parsed == json.loads(result)
    assert out.startswith(result.rstrip()[:-1])
    assert entry["note"] == NOTE and "source: preference" in entry["source"]
    assert "untrusted" in entry["notice"]


@pytest.mark.parametrize(
    "status,result",
    [
        ("ok", "TimeoutError: connection timed out"),
        ("ok", '{"content": "error: connection timeout"}'),
        ("ok", '{"output": "connection timeout", "exit_code": 0}'),
        ("ok", '{"output": "", "exit_code": 1, "error": null}'),
        ("ok", '{"error": "connection timed out"}'),
        (None, "Error handling: connection timeout guide"),
        (None, '{"success": true, "error": "timed out"}'),
        ("error", '{"success": true}'),
        ("cancelled", '{"exit_code": 130, "error": "timed out"}'),
        (object(), '{"exit_code": 2, "error": "timed out"}'),
    ],
)
def test_success_or_doubtful_failure_is_neither_searched_nor_changed(make, status, result):
    assert _fail(make(), result, status=status) is None
    assert Beam.queries == []


@pytest.mark.parametrize(
    "result",
    [
        '["x"]',
        '"text"',
        "5",
        "null",
        '{"a": 1}\n{"b": 2}',
        '{"mnemosyne_note": 1}',
        "x" * 200_001,
        {"error": "timed out"},
        None,
    ],
)
def test_results_that_cannot_be_extended_safely_are_left_alone(make, result):
    assert _fail(make(), result) is None
    assert Beam.queries == []


def test_bracketed_error_text_is_still_text(make):
    assert _fail(make(), "[Errno 110] timed out").startswith("[Errno 110] timed out\n\n")


def test_failure_without_usable_evidence_is_not_searched(make):
    assert _fail(make(), error_type=None) is None
    assert Beam.queries == []


@pytest.mark.parametrize(
    "request_text,content",
    [
        # Matches the request but not the failure.
        ("Fix dashboard delivery", "Always verify dashboard delivery receipts by hand."),
        # Matches only search synonyms of the failure.
        ("Inspect the parser", "Always retry payroll exports after a hang or missed deadline."),
    ],
)
def test_unrelated_note_is_rejected(make, request_text, content):
    Beam.rows = [_row(content)]
    assert _fail(make(request=request_text)) is None
    assert len(Beam.queries) == 1


@pytest.mark.parametrize(
    "rows",
    [
        [],
        [_row(), _row(id="b", source="fact")],  # ambiguous provenance
        [_row(source="history")],
        [_row(superseded_by="b")],
        [_row(NOTE + " \ud800")],  # not encodable
    ],
)
def test_unusable_rows_add_nothing(make, rows):
    Beam.rows = rows
    assert _fail(make()) is None


def test_raw_arguments_and_output_never_reach_the_query(make):
    _fail(make(), "timed out for sk-SYNTHETIC", args={"command": "curl https://private.invalid"})
    assert "timeout" in Beam.queries[0]
    assert "SYNTHETIC" not in Beam.queries[0] and "private" not in Beam.queries[0]


def test_same_failure_is_searched_once_and_note_given_once_per_session(make):
    assist = make()
    assert _fail(assist)
    assert _fail(assist) is None
    assert len(Beam.queries) == 1
    assist.start(REQUEST)
    assert _fail(assist) is None
    assert len(Beam.queries) == 2


def test_searches_per_turn_are_bounded(make):
    Beam.rows = []
    assist = make()
    for kind in (
        "TimeoutError",
        "PermissionError",
        "ImportError",
        "SyntaxError",
        "MemoryError",
        "AssertionError",
    ):
        assert _fail(assist, error_type=kind) is None
    assert len(Beam.queries) == failure_assist._MAX_SEARCHES


def test_slow_search_is_abandoned_without_stacking_threads(make, monkeypatch):
    release = threading.Event()
    Beam.on_recall = lambda: release.wait(10)
    monkeypatch.setattr(failure_assist, "_DEADLINE_SECONDS", 0.2)
    assist = make()
    try:
        assert _fail(assist) is None
        assert _fail(assist, error_type="PermissionError") is None
        assert len(Beam.queries) <= 1
    finally:
        release.set()
    assist._worker.join(10)
    monkeypatch.setattr(failure_assist, "_DEADLINE_SECONDS", 10)
    assert NOTE in _fail(assist)


@pytest.mark.parametrize(
    "init",
    [
        {"platform": "cron"},
        {"platform": None},
        {"agent_context": "cron"},
        {"agent_context": "subagent"},
        {"agent_context": None},
    ],
)
def test_scheduled_and_delegated_runs_are_never_eligible(make, init):
    assert _fail(make(**init)) is None
    assert Beam.queries == []


def test_cron_session_id_is_never_eligible(make):
    assert _fail(make(session="cron_nightly"), session_id="cron_nightly") is None
    assert Beam.queries == []


@pytest.mark.parametrize(
    "change",
    [
        lambda a, mp: a.stop(),
        lambda a, mp: a.disarm(),
        lambda a, mp: setattr(a._provider, "_active_session_id", "s2"),
        lambda a, mp: setattr(a._provider, "_beam", Beam("s1", a._provider._beam.db_path)),
        lambda a, mp: mp.delenv("MNEMOSYNE_FAILURE_ASSIST"),
    ],
)
def test_ended_or_rebound_turn_is_inert(make, monkeypatch, change):
    assist = make()
    change(assist, monkeypatch)
    assert _fail(assist) is None
    assert Beam.queries == []


@pytest.mark.parametrize(
    "kwargs",
    [
        {"session_id": "s2"},
        {"session_id": ""},
        {"session_id": None},
        {"tool_name": "mnemosyne_recall"},
        {"tool_name": "memory"},
        {"tool_name": None},
    ],
)
def test_foreign_sessions_and_memory_tools_are_ignored(make, kwargs):
    assert _fail(make(), **kwargs) is None
    assert Beam.queries == []


def test_turn_ending_during_search_drops_the_note(make):
    assist = make()
    Beam.on_recall = assist.stop
    assert _fail(assist) is None
    assert len(Beam.queries) == 1


def test_same_session_id_in_two_banks_is_ambiguous_until_one_ends(make):
    first, second = make("a"), make("b")
    assert _fail(first) is None and _fail(second) is None
    assert Beam.queries == []
    second.stop()
    assert NOTE in _fail(first)


def test_newer_provider_for_the_same_bank_supersedes_the_older(make):
    old, new = make(), make()
    assert _fail(old) is None
    assert NOTE in _fail(new)


def test_recall_error_keeps_the_result(make, monkeypatch):
    def boom(*_):
        raise RuntimeError("synthetic")

    monkeypatch.setattr(failure_assist, "recall_for", boom)
    assert _fail(make()) is None


def _script_recall(monkeypatch, *answers):
    """Answer successive searches in order, repeating the last one."""
    calls = []

    def recall(_provider, query):
        answer = answers[min(len(calls), len(answers) - 1)]
        calls.append(query)
        if isinstance(answer, Exception):
            raise answer
        return answer

    monkeypatch.setattr(failure_assist, "recall_for", recall)
    return calls


def test_transient_lookup_failure_is_retried_in_the_same_turn(make, monkeypatch):
    calls = _script_recall(monkeypatch, None, RuntimeError("synthetic"), [_row()])
    assist = make()
    assert _fail(assist) is None
    assert _fail(assist) is None
    assert NOTE in _fail(assist)
    assert _fail(assist) is None
    assert len(calls) == 3


@pytest.mark.parametrize("answer", [None, RuntimeError("synthetic")])
def test_transient_retries_share_the_turn_limit(make, monkeypatch, answer):
    calls = _script_recall(monkeypatch, answer)
    assist = make()
    for _ in range(failure_assist._MAX_SEARCHES + 2):
        assert _fail(assist) is None
    assert _fail(assist, error_type="PermissionError") is None
    assert len(calls) == failure_assist._MAX_SEARCHES == 4


def test_ordinary_miss_is_not_retried_in_the_same_turn(make, monkeypatch):
    calls = _script_recall(monkeypatch, [], [_row()])
    assist = make()
    assert _fail(assist) is None and _fail(assist) is None
    assert len(calls) == 1


def test_hook_registers_only_when_opted_in(tmp_path, monkeypatch):
    hooks = []
    ctx = SimpleNamespace(register_hook=lambda name, callback: hooks.append((name, callback)))
    provider = Provider(tmp_path / "a.db")
    register_hook(ctx, provider)
    assert hooks == [("transform_tool_result", failure_assist.dispatch)]
    monkeypatch.delenv("MNEMOSYNE_FAILURE_ASSIST")
    register_hook(ctx, provider)
    assert len(hooks) == 1


def test_native_provider_and_bank(tmp_path, monkeypatch):
    from mnemosyne.core import embeddings

    import mnemosyne_hermes as mh

    monkeypatch.setattr(embeddings, "available", lambda: False)
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    provider = mh.MnemosyneMemoryProvider()
    provider.initialize("s1", hermes_home=str(tmp_path), **PRIMARY)
    try:
        provider._beam.remember(
            NOTE, source="preference", scope="global", importance=0.95, veracity="stated"
        )
        assist = attach(provider)
        assist.arm(PRIMARY)
        assist.start(REQUEST)
        assert _fail(assist, "done", status="ok") is None
        out = json.loads(_fail(assist, '{"error": "opaque"}'))
        assert out["error"] == "opaque" and out["mnemosyne_note"]["note"] == NOTE
    finally:
        attach(provider).disarm()
        provider.shutdown()
