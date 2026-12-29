"""Renamed canonical facts must still pass the sleep supersession gate."""

import pytest

from mnemosyne.core import model_refresh
from mnemosyne.core.beam import BeamMemory
from mnemosyne.core.canonical import CanonicalStore


STRONG = {"confidence": 0.99, "evidence_count": 3}


@pytest.fixture
def card(tmp_path):
    beam = BeamMemory(session_id="aliases", db_path=tmp_path / "mnemo.db")
    store = CanonicalStore(db_path=beam.db_path, conn=beam.conn)

    def propose(
        name, body, *, confidence=0.94, evidence_count=2, status=None, reason=None
    ):
        ids = [f"wm-{i}" for i in range(evidence_count)]
        proposal = {
            "category": "model:user",
            "name": name,
            "body": body,
            "confidence": confidence,
            "evidence_ids": ids,
            "action": "update",
        }
        metadata = model_refresh.prepare_proposal_metadata(proposal, source_wm_ids=ids)
        pid = beam.remember(
            model_refresh.proposal_to_memory_content(proposal),
            source=model_refresh.PROPOSAL_SOURCE,
            metadata=metadata,
        )
        applied = model_refresh.maybe_auto_apply_model_refresh_proposal(beam, pid)
        if status:
            row = model_refresh._proposal_row(beam, pid)
            saved = model_refresh._load_metadata(row)
            assert saved["status"] == status
            if reason is not None:
                assert saved["rejection_reason"] == reason
            if status == "pending":
                assert saved["name"] == name
        return applied

    yield store, propose
    beam.conn.close()


def test_renamed_model_refresh_uses_the_existing_live_slot(card):
    store, propose = card
    assert propose("user_name", "necopinus")
    assert not propose("user_name", "different")
    assert not propose("handle", "necopinus", status="rejected", **STRONG)
    assert not propose("user_handle", "User handle/name: necopinus.", status="pending")
    assert not propose("User-Name", "different")
    assert propose("UserName", "revised", **STRONG)
    assert propose("handle", "User handle: revised.", **STRONG)
    live = store.list("default", "model:user")
    assert [(row["name"], row["body"]) for row in live] == [
        ("user_name", "User handle: revised.")
    ]


def test_short_words_and_unrelated_slots_do_not_block_new_facts(card):
    store, propose = card
    store.remember("default", "model:user", "notifications", "yes")
    store.remember("other", "model:user", "region", "northern hemisphere")
    store.remember("default", "model:workflow", "region", "northern hemisphere")
    store.remember("default", "model:user", "old", "northern hemisphere")
    store.forget("default", "model:user", "old")
    assert propose("replies", "yes")
    assert propose("region_code", "northern hemisphere")
    assert propose("programming_language", "Prefers Rust.")
    assert propose("editor", "Uses Rust extensions.")
    assert {r["name"]: r["body"] for r in store.list("default", "model:user")} == {
        "notifications": "yes",
        "replies": "yes",
        "region_code": "northern hemisphere",
        "programming_language": "Prefers Rust.",
        "editor": "Uses Rust extensions.",
    }


@pytest.mark.parametrize("answer", ["off", "true", "none", "false", "OFF.", "disabled"])
def test_generic_answers_belong_to_independent_settings(card, answer):
    store, propose = card
    assert propose("email_notifications", answer)
    assert not propose("Email Notifications", answer, status="rejected", **STRONG)
    assert propose("desktop_notifications", answer, status="applied", **STRONG)
    assert {r["name"]: r["body"] for r in store.list("default", "model:user")} == {
        "email_notifications": answer,
        "desktop_notifications": answer,
    }


def test_ambiguous_restatement_does_not_replace_an_arbitrary_fact(card):
    store, propose = card
    store.remember("default", "model:user", "home", "north west London")
    store.remember("default", "model:user", "office", "north west Manchester")
    before = store.list("default", "model:user")
    assert not propose("region", "north west", status="pending", **STRONG)
    assert store.list("default", "model:user") == before


def test_normalized_name_takes_precedence_over_body_similarity(card):
    store, propose = card
    store.remember("default", "model:user", "first", "Spanish")
    store.remember("default", "model:user", "ui_language", "English")
    assert propose("UI-Language", "Spanish", **STRONG)
    assert store.recall("default", "model:user", "ui_language")["body"] == "Spanish"


@pytest.mark.parametrize("value", ["Español", "日本語を勉強中", "日本語", "Rust"])
def test_renamed_language_duplicate_is_rejected(card, value):
    store, propose = card
    assert propose("language", value)
    assert not propose("lang", value, status="rejected", **STRONG)
    assert len(store.list("default", "model:user")) == 1


@pytest.mark.parametrize("confidence,evidence_count", [(0.99, 2), (0.94, 3)])
def test_renamed_slot_requires_both_thresholds(card, confidence, evidence_count):
    store, propose = card
    assert propose("home_city", "Tokyo")
    before = store.export_all()
    assert not propose(
        "Home City", "Osaka", confidence=confidence,
        evidence_count=evidence_count, status="rejected",
    )
    assert store.export_all() == before


@pytest.mark.parametrize("method", ["recall", "list"])
def test_lookup_failure_leaves_original_proposal_pending(card, monkeypatch, method):
    store, propose = card
    assert propose("home_city", "Tokyo")
    before = store.export_all()

    def unavailable(*args, **kwargs):
        raise RuntimeError("canonical lookup unavailable")

    monkeypatch.setattr(CanonicalStore, method, unavailable)
    assert not propose("Home City", "Osaka", status="pending", **STRONG)
    assert store.export_all() == before


def test_changed_body_under_new_name_supersedes_only_with_evidence(card):
    store, propose = card
    assert propose("home_city", "Tokyo")
    assert not propose("Home City", "Osaka", status="rejected")
    assert propose("Home City", "Osaka", status="applied", **STRONG)
    assert [r["name"] for r in store.list("default", "model:user")] == ["home_city"]
    history = store.history("default", "model:user", "home_city")
    assert [(r["version"], r["body"]) for r in history] == [(2, "Osaka"), (1, "Tokyo")]


@pytest.mark.parametrize(
    "original, name, body",
    [
        ("home_city", "birth_city", "Tokyo"),
        ("programming_language", "code_editor", "Python"),
        ("programming_language", "lang", "Prefers Rust."),
    ],
)
def test_equal_values_in_unrelated_slots_stay_pending(card, original, name, body):
    store, propose = card
    assert propose(original, body)
    before = store.export_all()
    assert not propose(name, body, status="pending", **STRONG)
    assert store.export_all() == before


@pytest.mark.parametrize(
    "original, name, body",
    [
        ("home_city", "Home City", "Tokyo"),
        ("username", "handle", "necopinus"),
        ("language", "lang", "Prefers Rust."),
        ("language", "lang", "Go"),
        ("language", "lang", "C++"),
        ("language", "lang", "C#"),
    ],
)
def test_renamed_duplicate_records_the_matched_slot(card, original, name, body):
    store, propose = card
    assert propose(original, body)
    before = store.export_all()
    assert not propose(
        name, body, status="rejected",
        reason=f"duplicate of canonical slot model:user::{original}",
        **STRONG,
    )
    assert store.export_all() == before


@pytest.mark.parametrize(
    "original, name, value, body",
    [
        ("username", "identity", "necopinus", "User handle/name: necopinus."),
        ("programming_language", "lang", "Prefers Rust.", "  prefers   RUST.  "),
    ],
)
def test_body_similarity_alone_cannot_retarget_a_write(card, original, name, value, body):
    store, propose = card
    assert propose(original, value)
    before = store.export_all()
    assert not propose(name, body, status="pending", **STRONG)
    assert store.export_all() == before


def test_resolved_slot_must_pass_write_policy(card):
    store, propose = card
    store.remember("default", "model:user", "temporary city", "Osaka")
    assert not propose("temporary_city", "Tokyo", status="rejected", **STRONG)
    assert store.recall("default", "model:user", "temporary city")["body"] == "Osaka"


@pytest.mark.parametrize("change", ["replace", "retire", "restore"])
def test_concurrent_change_to_matched_slot_leaves_proposal_pending(card, monkeypatch, change):
    store, propose = card
    assert propose("home_city", "Tokyo")
    remember = CanonicalStore.remember

    def change_first(self, *args, **kwargs):
        if change == "restore":
            row, = store.export_all()
            stats = store.import_all([{**row, "body": "Kyoto"}], force=True)
            assert stats["overwritten"] == 1
        elif change == "retire":
            store.forget("default", "model:user", "home_city")
        else:
            remember(store, "default", "model:user", "home_city", "Kyoto")
        return remember(self, *args, **kwargs)

    monkeypatch.setattr(CanonicalStore, "remember", change_first)
    assert not propose("Home City", "Osaka", status="pending", **STRONG)
    current = store.recall("default", "model:user", "home_city")
    if change == "retire":
        assert current is None
    else:
        assert current["body"] == "Kyoto"
    assert store.recall("default", "model:user", "Home City") is None


@pytest.mark.parametrize(
    "original, value, name, body",
    [
        ("home_city", "Berlin", "employer", "Works at a startup in Berlin"),
        ("editor", "Prefers Neovim", "terminal_setup", "Runs Neovim inside tmux on a remote server"),
        ("favourite_colour", "green", "diet", "Eats green salads daily"),
        ("programming_language", "Python", "code_editor", "Uses Python extensions in VS Code."),
    ],
)
def test_incidental_overlap_creates_an_independent_fact(card, original, value, name, body):
    store, propose = card
    assert propose(original, value)
    assert propose(name, body, status="applied")
    assert {r["name"]: r["body"] for r in store.list("default", "model:user")} == {
        original: value,
        name: body,
    }


def test_disabling_fuzzy_gate_keeps_exact_conflict_check(card, monkeypatch):
    store, propose = card
    monkeypatch.setenv("MNEMOSYNE_SLEEP_MODEL_REFRESH_FUZZY_GATE", "false")
    assert propose("home_city", "Tokyo")
    assert not propose("home_city", "Berlin", status="rejected")
    assert propose("Home City", "Berlin", status="applied")
    assert len(store.list("default", "model:user")) == 2


def test_retirement_before_duplicate_rejection_leaves_proposal_pending(card, monkeypatch):
    store, propose = card
    assert propose("username", "necopinus")
    match = model_refresh._renamed_slots

    def retire_after_lookup(*args):
        rows = match(*args)
        assert store.forget("default", "model:user", "username")
        return rows

    monkeypatch.setattr(model_refresh, "_renamed_slots", retire_after_lookup)
    assert not propose("handle", "necopinus", status="pending")
    assert store.list("default", "model:user") == []


def test_interrupted_metadata_save_rolls_back_renamed_write(card, monkeypatch):
    store, propose = card
    assert propose("home_city", "Tokyo")
    before = store.export_all()

    def interrupted(*args, **kwargs):
        raise RuntimeError("interrupted")

    monkeypatch.setattr(model_refresh, "_save_metadata", interrupted)
    with pytest.raises(RuntimeError, match="interrupted"):
        propose("Home City", "Berlin", **STRONG)
    assert not store.conn.in_transaction
    assert store.export_all() == before


@pytest.mark.parametrize("initial", [None, "Tokyo"])
def test_stale_proposal_cannot_overwrite_a_concurrent_write(card, tmp_path, monkeypatch, initial):
    store, propose = card
    if initial:
        assert propose("city", initial)
    remember = CanonicalStore.remember

    def write_first(self, *args, **kwargs):
        remember(store, "default", "model:user", "city", "Kyoto")
        return remember(self, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(CanonicalStore, "remember", write_first)
        assert not propose("city", "Osaka", status="pending", **STRONG)
    assert store.recall("default", "model:user", "city")["body"] == "Kyoto"

    store.remember("default", "model:user", "city", "Kobe")
    operator = BeamMemory(session_id="operator", db_path=tmp_path / "mnemo.db")
    try:
        pending, = model_refresh.list_model_refresh_proposals(operator)
        result = model_refresh.apply_model_refresh_proposal(operator, pending["id"])
        assert result["status"] == "pending"
        assert store.recall("default", "model:user", "city")["body"] == "Kobe"
    finally:
        operator.conn.close()


@pytest.mark.parametrize("initial", [None, "Tokyo", "Osaka"])
@pytest.mark.parametrize("change", ["delete", "reject"])
def test_proposal_changed_before_write_rolls_back(tmp_path, monkeypatch, initial, change):
    db_path = tmp_path / "mnemo.db"
    beam = BeamMemory(session_id="sleep", db_path=db_path)
    operator = BeamMemory(session_id="operator", db_path=db_path)
    store = CanonicalStore(db_path=db_path, conn=beam.conn)
    try:
        assert operator.conn is not beam.conn
        if initial:
            store.remember("default", "model:user", "city", initial)
        before = store.export_all()
        pid = beam.remember(
            "Update city to Osaka", source=model_refresh.PROPOSAL_SOURCE,
            metadata={"category": "model:user", "name": "city", "body": "Osaka", "status": "pending"},
        )
        remember = CanonicalStore.remember

        def change_before_lock(self, *args, **kwargs):
            if change == "delete":
                with operator.conn:
                    operator.conn.execute("DELETE FROM working_memory WHERE id = ?", (pid,))
            else:
                model_refresh.reject_model_refresh_proposal(operator, pid, reason="withdrawn")
            return remember(self, *args, **kwargs)

        monkeypatch.setattr(CanonicalStore, "remember", change_before_lock)
        result = model_refresh.apply_model_refresh_proposal(beam, pid)
        assert result["status"] != "applied"
        assert not beam.conn.in_transaction
        assert store.export_all() == before
        row = model_refresh._proposal_row(operator, pid)
        if change == "delete":
            assert row is None
        else:
            saved = model_refresh._load_metadata(row)
            assert saved["status"] == "rejected"
            assert saved["rejection_reason"] == "withdrawn"
    finally:
        operator.conn.close()
        beam.conn.close()


def test_reject_cannot_reverse_a_completed_apply(tmp_path):
    beam = BeamMemory(session_id="operator", db_path=tmp_path / "mnemo.db")
    try:
        pid = beam.remember(
            "Update city to Osaka", source=model_refresh.PROPOSAL_SOURCE,
            metadata={"category": "model:user", "name": "city", "body": "Osaka", "status": "pending"},
        )
        applied = model_refresh.apply_model_refresh_proposal(beam, pid)
        result = model_refresh.reject_model_refresh_proposal(beam, pid)
        assert result["status"] == "applied"
        assert model_refresh._load_metadata(model_refresh._proposal_row(beam, pid)) == applied["metadata"]
    finally:
        beam.conn.close()
