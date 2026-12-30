"""Acceptance cases for no-capture contexts on both Hermes providers (issue #1594)."""

import importlib
from pathlib import Path
from unittest.mock import Mock

import pytest

from mnemosyne.core.config import ENV_VAR_MAP, MnemosyneConfig, get_config

CHECKPOINT = "The violet otter observatory checkpoint is at step seven."
CRON_TURN = "Scheduled report: summarize the observatory and I feel like a fraud."
CRON_REPLY = "The scheduled report is ready for the observatory."
MIRROR = "Mirrored built-in entry about the observatory."
CRON_HEADER = (
    "[IMPORTANT: You are running as a scheduled cron job. "
    "Deliver the report.]\n\n"
)


@pytest.fixture(params=["hermes_memory_provider", "mnemosyne_hermes"])
def make_provider(request, tmp_path, monkeypatch):
    home = tmp_path / "hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("MNEMOSYNE_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("MNEMOSYNE_NO_EMBEDDINGS", "1")
    monkeypatch.setenv("MNEMOSYNE_HOST_LLM_ENABLED", "0")
    monkeypatch.setenv("MNEMOSYNE_LLM_ENABLED", "false")
    monkeypatch.delenv("MNEMOSYNE_NO_CAPTURE_CONTEXTS", raising=False)
    monkeypatch.delenv("MNEMOSYNE_READ_ONLY_CONTEXTS", raising=False)
    monkeypatch.delenv("MNEMOSYNE_SKIP_CONTEXTS", raising=False)
    MnemosyneConfig.reset_instance()
    cls = importlib.import_module(request.param).MnemosyneMemoryProvider
    providers = []

    def make(**kwargs):
        provider = cls()
        providers.append(provider)
        initialize(provider, home, **kwargs)
        return provider

    make.home = home
    yield make
    for provider in reversed(providers):
        provider.shutdown()
    MnemosyneConfig.reset_instance()


def initialize(provider, home, **kwargs):
    context = kwargs.setdefault("agent_context", "primary")
    kwargs.setdefault("sync_roles", ["user", "assistant"])
    provider.initialize(session_id=f"test-{context}", hermes_home=str(home), **kwargs)


def contents(provider):
    return [row[0] for row in provider._beam.conn.execute(
        "SELECT content FROM working_memory ORDER BY rowid"
    )]


def capture_everything(provider):
    provider.sync_turn(CRON_TURN, CRON_REPLY, session_id="test-cron")
    provider.on_memory_write("add", "user", MIRROR)


def remember(provider, content=CHECKPOINT):
    return provider.handle_tool_call(
        "mnemosyne_remember", {"content": content, "scope": "global"}
    )


def session_end_sleeps(provider, monkeypatch):
    module = importlib.import_module(type(provider).__module__)
    sleep_beam = Mock()
    monkeypatch.setattr(module, "_get_beam_class", lambda: Mock(return_value=sleep_beam))
    provider.on_session_end([])
    return sleep_beam.sleep.called


def test_default_skip_is_unchanged_when_unset(make_provider):
    cron = make_provider(agent_context="cron")
    assert cron._beam is None


def test_primary_captures_when_another_context_is_listed(make_provider, monkeypatch):
    primary = make_provider(no_capture_contexts=["cron"])
    capture_everything(primary)
    stored = contents(primary)
    assert any(row.startswith("[USER]") for row in stored)
    assert any(row.startswith("[ASSISTANT]") for row in stored)
    assert MIRROR in stored
    assert session_end_sleeps(primary, monkeypatch)


def test_listed_context_keeps_explicit_tools_and_captures_nothing(make_provider, monkeypatch):
    cron = make_provider(agent_context="cron", no_capture_contexts=["cron"])
    assert cron._beam is not None

    capture_everything(cron)
    assert contents(cron) == []

    remember(cron)
    assert contents(cron) == [CHECKPOINT]
    assert CHECKPOINT in cron.handle_tool_call(
        "mnemosyne_recall", {"query": "violet otter observatory"}
    )
    assert CHECKPOINT in cron.prefetch(
        "violet otter observatory", session_id="test-cron"
    )
    assert not session_end_sleeps(cron, monkeypatch)


def test_listed_cron_prefetch_drops_the_scheduler_header(make_provider, monkeypatch):
    cron = make_provider(agent_context="cron", no_capture_contexts=["cron"])
    seen = []
    real_recall = cron._beam.recall

    def recall(*args, **kwargs):
        seen.append(kwargs.get("query", args[0] if args else None))
        return real_recall(*args, **kwargs)

    monkeypatch.setattr(cron._beam, "recall", recall)
    cron.prefetch(CRON_HEADER + "violet otter observatory", session_id="test-cron")
    assert seen
    assert all("scheduled cron job" not in query for query in seen)


@pytest.mark.parametrize(
    "options",
    [
        {"agent_context": "primary", "no_capture_contexts": ["primary"]},
        {"agent_context": "cron", "no_capture_contexts": ["cron"], "skip_contexts": []},
    ],
    ids=["listed-primary", "cron-not-skipped"],
)
def test_no_capture_holds_without_the_default_cron_skip(make_provider, monkeypatch, options):
    """Only the no-capture policy may be what stops these writes."""
    provider = make_provider(reflect_disabled_for_cron=False, **options)

    capture_everything(provider)
    assert contents(provider) == []

    remember(provider)
    assert contents(provider) == [CHECKPOINT]
    assert not session_end_sleeps(provider, monkeypatch)


@pytest.mark.parametrize("read_only", [False, True])
def test_primary_cron_primary_in_one_gateway(make_provider, read_only):
    """Only the explicit checkpoint crosses into the next chat; read-only wins."""
    options = {"no_capture_contexts": ["cron"]}
    if read_only:
        options["read_only_contexts"] = ["cron"]
    provider = make_provider(**options)

    initialize(provider, make_provider.home, agent_context="cron", **options)
    capture_everything(provider)
    answer = remember(provider)
    assert ("read-only" in answer.lower()) is read_only

    initialize(provider, make_provider.home, **options)
    assert contents(provider) == ([] if read_only else [CHECKPOINT])

    provider.on_memory_write("add", "user", MIRROR)
    assert MIRROR in contents(provider)


@pytest.mark.parametrize("source", ["env", "config"])
@pytest.mark.parametrize("configured", ["flush, CRON", ["Cron"]])
def test_configured_outside_initialize_kwargs(make_provider, monkeypatch, source, configured):
    text = configured if isinstance(configured, str) else ",".join(configured)
    if source == "env":
        monkeypatch.setenv("MNEMOSYNE_NO_CAPTURE_CONTEXTS", text)
    else:
        value = f'"{configured}"' if isinstance(configured, str) else f"[{text}]"
        (Path(make_provider.home) / "config.yaml").write_text(
            f"memory:\n  mnemosyne:\n    no_capture_contexts: {value}\n",
            encoding="utf-8",
        )
    cron = make_provider(agent_context="cron")
    assert cron._beam is not None
    capture_everything(cron)
    assert contents(cron) == []


def test_core_registers_no_capture_contexts_key(monkeypatch):
    assert ENV_VAR_MAP["no_capture_contexts"] == "MNEMOSYNE_NO_CAPTURE_CONTEXTS"
    monkeypatch.setenv("MNEMOSYNE_NO_CAPTURE_CONTEXTS", "cron")
    MnemosyneConfig.reset_instance()
    try:
        assert get_config().get("no_capture_contexts") == "cron"
    finally:
        MnemosyneConfig.reset_instance()
