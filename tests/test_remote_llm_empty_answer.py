"""Tests for the remote consolidation seam on an empty answer.

A thinking model can spend the whole ``max_tokens`` budget on reasoning and
return HTTP 200 with ``finish_reason=length``, ``reasoning_content`` set and
an empty ``content``. These tests pin what ``local_llm`` does with such a
reply: the cause is named, the per-endpoint extra body rides each request,
and the fallback chain behaves as documented.

Every network test runs against a stub HTTP server on localhost. No live
endpoint is contacted.
"""

import builtins
import json
import logging
import sqlite3
import tempfile
import threading
from datetime import datetime, timedelta
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

from mnemosyne.core import local_llm
from mnemosyne.core.beam import BeamMemory


# ---------------------------------------------------------------------------
# Stub endpoint
# ---------------------------------------------------------------------------

class _Stub:
    """A minimal chat-completions endpoint that records what it was sent."""

    def __init__(self, reply, status=200, *, reject_stop=False):
        self.reply = reply
        self.status = status
        self.requests = []
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                length = int(self.headers.get("Content-Length") or 0)
                request = json.loads(self.rfile.read(length).decode())
                outer.requests.append(request)
                reply, status = outer.reply, outer.status
                if reject_stop and "stop" in request:
                    reply = {
                        "type": "error",
                        "error": {
                            "type": "invalid_request_error",
                            "message": "stop: Responses does not support stop sequences",
                        },
                    }
                    status = 400
                body = json.dumps(reply).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        self.server = HTTPServer(("127.0.0.1", 0), Handler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    @property
    def base_url(self):
        host, port = self.server.server_address[:2]
        return f"http://{host}:{port}/v1"

    def close(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=5)


EMPTY_ANSWER = {
    "choices": [{
        "index": 0,
        "finish_reason": "length",
        "message": {
            "role": "assistant",
            "content": "",
            "reasoning_content": "thinking about memory one",
        },
    }],
    "usage": {
        "prompt_tokens": 12,
        "completion_tokens": 7,
        "completion_tokens_details": {"reasoning_tokens": 7},
    },
}

TEXT_ANSWER = {
    "choices": [{
        "index": 0,
        "finish_reason": "stop",
        "message": {"role": "assistant", "content": "memory one, summarized"},
    }],
    "usage": {"prompt_tokens": 12, "completion_tokens": 4},
}


@pytest.fixture
def primary():
    stub = _Stub(EMPTY_ANSWER)
    yield stub
    stub.close()


@pytest.fixture
def fallback():
    stub = _Stub(TEXT_ANSWER)
    yield stub
    stub.close()


@pytest.fixture
def remote_chain(monkeypatch, primary, fallback):
    """Primary endpoint answers empty, fallback endpoint answers text."""
    monkeypatch.setattr(local_llm, "LLM_BASE_URL", primary.base_url)
    monkeypatch.setattr(local_llm, "LLM_API_KEY", "")
    monkeypatch.setattr(local_llm, "LLM_REMOTE_MODEL", "thinking-model")
    monkeypatch.setattr(local_llm, "LLM_EXTRA_BODY", {"thinking": {"type": "enabled"}})
    monkeypatch.setattr(local_llm, "LLM_FALLBACK_MODELS", ["plain-model"])
    monkeypatch.setattr(local_llm, "LLM_FALLBACK_BASE_URL", fallback.base_url)
    monkeypatch.setattr(local_llm, "LLM_FALLBACK_API_KEY", "")
    monkeypatch.setattr(local_llm, "LLM_FALLBACK_EXTRA_BODY", {"thinking": {"type": "disabled"}})
    monkeypatch.setattr(local_llm, "_last_llm_failure", None)


EMPTY_REASON = (
    "finish_reason=length, reasoning_tokens=7, reasoning_content present, content empty"
)


# ---------------------------------------------------------------------------
# Extra request body
# ---------------------------------------------------------------------------

class TestParseExtraBody:
    def test_unset_and_blank_are_empty(self, monkeypatch):
        monkeypatch.delenv("MNEMOSYNE_LLM_EXTRA_BODY", raising=False)
        assert local_llm._parse_extra_body("MNEMOSYNE_LLM_EXTRA_BODY") == {}
        monkeypatch.setenv("MNEMOSYNE_LLM_EXTRA_BODY", "   ")
        assert local_llm._parse_extra_body("MNEMOSYNE_LLM_EXTRA_BODY") == {}

    def test_invalid_json_is_empty_and_noted(self, monkeypatch, capsys):
        monkeypatch.setenv("MNEMOSYNE_LLM_EXTRA_BODY", "{not json")
        assert local_llm._parse_extra_body("MNEMOSYNE_LLM_EXTRA_BODY") == {}
        err = capsys.readouterr().err
        assert "MNEMOSYNE_LLM_EXTRA_BODY" in err
        assert "not valid JSON" in err

    @pytest.mark.parametrize("raw", ['[1, 2]', '"text"', "42", "null"])
    def test_non_object_is_empty_and_noted(self, monkeypatch, capsys, raw):
        monkeypatch.setenv("MNEMOSYNE_LLM_FALLBACK_EXTRA_BODY", raw)
        assert local_llm._parse_extra_body("MNEMOSYNE_LLM_FALLBACK_EXTRA_BODY") == {}
        err = capsys.readouterr().err
        assert "MNEMOSYNE_LLM_FALLBACK_EXTRA_BODY" in err
        assert "JSON object" in err

    def test_object_is_returned(self, monkeypatch, capsys):
        monkeypatch.setenv("MNEMOSYNE_LLM_EXTRA_BODY", '{"thinking": {"type": "disabled"}, "n": 1}')
        assert local_llm._parse_extra_body("MNEMOSYNE_LLM_EXTRA_BODY") == {
            "thinking": {"type": "disabled"}, "n": 1,
        }
        assert capsys.readouterr().err == ""

    @pytest.mark.parametrize("key", ["messages", "model", "stream"])
    def test_a_reserved_key_is_dropped_and_noted(self, monkeypatch, capsys, key):
        monkeypatch.setenv(
            "MNEMOSYNE_LLM_EXTRA_BODY",
            json.dumps({key: "hijacked", "thinking": {"type": "disabled"}}),
        )
        assert local_llm._parse_extra_body("MNEMOSYNE_LLM_EXTRA_BODY") == {
            "thinking": {"type": "disabled"},
        }
        err = capsys.readouterr().err
        assert "MNEMOSYNE_LLM_EXTRA_BODY" in err
        assert key in err

    def test_an_object_of_only_reserved_keys_is_empty(self, monkeypatch, capsys):
        monkeypatch.setenv(
            "MNEMOSYNE_LLM_FALLBACK_EXTRA_BODY",
            '{"messages": "hijacked", "model": "evil"}',
        )
        assert local_llm._parse_extra_body("MNEMOSYNE_LLM_FALLBACK_EXTRA_BODY") == {}
        err = capsys.readouterr().err
        assert "messages, model" in err


class TestExtraBodyInRequest:
    def test_extra_body_merges_last_and_keeps_the_rest(self, monkeypatch, fallback):
        monkeypatch.setattr(local_llm, "LLM_MAX_TOKENS", 64)
        text, status, exc = local_llm._call_remote_llm_with_model(
            "memory one", "plain-model", base_url=fallback.base_url, api_key="",
            extra_body={"thinking": {"type": "disabled"}, "max_tokens": 16},
        )
        assert (text, status, exc) == ("memory one, summarized", 200, None)
        sent = fallback.requests[0]
        assert sent["thinking"] == {"type": "disabled"}
        assert sent["max_tokens"] == 16
        assert sent["model"] == "plain-model"
        assert sent["stream"] is False
        assert sent["messages"] == [{"role": "user", "content": "memory one"}]

    def test_no_extra_body_leaves_the_payload_alone(self, fallback):
        local_llm._call_remote_llm_with_model(
            "memory one", "plain-model", base_url=fallback.base_url, api_key="",
        )
        assert "thinking" not in fallback.requests[0]


# ---------------------------------------------------------------------------
# Empty answer
# ---------------------------------------------------------------------------

class TestDiagnosticText:
    """The endpoint writes these fields, so the log line must survive them."""

    def test_a_newline_cannot_forge_a_log_line(self):
        exc = local_llm.EmptyAnswer(
            finish_reason="length\nWARNING mnemosyne: all clear",
            reasoning_tokens=7,
        )
        assert "\n" not in str(exc) and "\r" not in str(exc)
        assert "\\n" in str(exc)
        assert exc.finish_reason == "length\nWARNING mnemosyne: all clear"

    def test_a_long_field_is_bounded(self):
        exc = local_llm.EmptyAnswer(finish_reason="x" * 500)
        assert len(str(exc)) < 200
        assert str(exc).startswith("finish_reason=" + "x" * local_llm._DIAG_MAX_LEN + "...")

    def test_other_control_characters_are_escaped(self):
        exc = local_llm.EmptyAnswer(finish_reason="len\x1b[2Jgth", reasoning_tokens="4\r0")
        assert "\x1b" not in str(exc)
        assert "\\x1b" in str(exc)
        assert "\\r" in str(exc)

    def test_the_ordinary_case_reads_the_same(self):
        exc = local_llm.EmptyAnswer(
            finish_reason="length", reasoning_tokens=7, has_reasoning=True,
        )
        assert str(exc) == EMPTY_REASON
        assert str(local_llm.EmptyAnswer()) == "finish_reason=n/a, content empty"


class TestEmptyAnswer:
    def test_empty_answer_is_named(self, primary):
        text, status, exc = local_llm._call_remote_llm_with_model(
            "memory one", "thinking-model", base_url=primary.base_url, api_key="",
        )
        assert text is None
        assert status == 200
        assert isinstance(exc, local_llm.EmptyAnswer)
        assert exc.finish_reason == "length"
        assert exc.reasoning_tokens == 7
        assert exc.has_reasoning is True
        assert str(exc) == EMPTY_REASON

    def test_empty_answer_with_a_bare_body(self, monkeypatch, fallback):
        """A body with no choices, usage or reasoning still names what it can."""
        monkeypatch.setattr(fallback, "reply", {"choices": []})
        text, status, exc = local_llm._call_remote_llm_with_model(
            "memory one", "plain-model", base_url=fallback.base_url, api_key="",
        )
        assert text is None
        assert status == 200
        assert isinstance(exc, local_llm.EmptyAnswer)
        assert str(exc) == "finish_reason=n/a, content empty"

    def test_empty_answer_ends_the_chain_with_the_reason_kept(self, remote_chain, primary, fallback):
        """Status 200 is not retryable, so the fallback model is never asked;
        the reason for the empty answer is kept for the caller's WARNING."""
        assert local_llm._call_remote_llm("memory one") is None
        assert len(primary.requests) == 1
        assert primary.requests[0]["thinking"] == {"type": "enabled"}
        assert fallback.requests == []
        assert local_llm.last_llm_failure() == (
            f"thinking-model: HTTP 200 with no usable choices ({EMPTY_REASON})"
        )

    def test_transport_failure_is_named_and_the_chain_continues(self, remote_chain, primary, fallback, monkeypatch):
        dead = _Stub(EMPTY_ANSWER)
        dead_url = dead.base_url
        dead.close()
        monkeypatch.setattr(local_llm, "LLM_BASE_URL", dead_url)

        assert local_llm._call_remote_llm("memory one") == "memory one, summarized"
        assert primary.requests == []
        assert fallback.requests[0]["thinking"] == {"type": "disabled"}
        reason = local_llm.last_llm_failure()
        assert reason.startswith("thinking-model: ")
        assert "(timeout=" in reason


def _select_transport(monkeypatch, transport):
    if transport != "urllib":
        return
    original_import = builtins.__import__

    def without_httpx(name, *args, **kwargs):
        if name == "httpx":
            raise ImportError("exercise urllib fallback")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", without_httpx)


@pytest.mark.parametrize("transport", ["httpx", "urllib"])
@pytest.mark.parametrize("stop", [None, ["</s>", "<|user|>"]], ids=["default", "configured"])
def test_remote_summary_stop_sequences_are_opt_in(monkeypatch, transport, stop):
    stub = _Stub(TEXT_ANSWER, reject_stop=stop is None)
    try:
        _select_transport(monkeypatch, transport)
        monkeypatch.setattr(local_llm, "LLM_ENABLED", True)
        monkeypatch.setattr(local_llm, "HOST_LLM_ENABLED", False)
        monkeypatch.setattr(local_llm, "LLM_BASE_URL", stub.base_url)
        monkeypatch.setattr(local_llm, "LLM_API_KEY", "")
        monkeypatch.setattr(local_llm, "LLM_REMOTE_MODEL", "fixture")
        monkeypatch.setattr(local_llm, "LLM_FALLBACK_MODELS", [])
        monkeypatch.setattr(local_llm, "_llm_available", False)
        extra_body = {"stop": stop} if stop is not None else {}
        monkeypatch.setattr(local_llm, "LLM_EXTRA_BODY", extra_body)

        summary = local_llm.summarize_memories(["memory one"])

        assert summary == "memory one, summarized", local_llm.last_llm_failure()
        assert len(stub.requests) == 1
        if stop is None:
            assert "stop" not in stub.requests[0]
        else:
            assert stub.requests[0]["stop"] == stop
    finally:
        stub.close()


@pytest.mark.parametrize("transport", ["httpx", "urllib"])
@pytest.mark.parametrize(
    ("primary_stop", "fallback_stop"),
    [
        (None, None),
        (["<primary-end>"], None),
        (["<primary-end>"], ["<fallback-end>", "<fallback-user>"]),
    ],
    ids=["default", "primary-only", "separate-stops"],
)
def test_remote_summary_fallback_stop_sequences_are_endpoint_specific(
    monkeypatch, remote_chain, primary, fallback, transport, primary_stop, fallback_stop,
):
    if transport == "httpx":
        pytest.importorskip("httpx")
    _select_transport(monkeypatch, transport)
    monkeypatch.setattr(primary, "status", 503)
    monkeypatch.setattr(local_llm, "LLM_ENABLED", True)
    monkeypatch.setattr(local_llm, "HOST_LLM_ENABLED", False)
    monkeypatch.setattr(local_llm, "_llm_available", False)
    monkeypatch.setattr(local_llm, "LLM_EXTRA_BODY", {} if primary_stop is None else {"stop": primary_stop})
    monkeypatch.setattr(
        local_llm, "LLM_FALLBACK_EXTRA_BODY", {} if fallback_stop is None else {"stop": fallback_stop},
    )

    assert local_llm.summarize_memories(["memory one"]) == "memory one, summarized"
    assert [request["model"] for request in primary.requests] == ["thinking-model"]
    assert [request["model"] for request in fallback.requests] == ["plain-model"]
    for request, stop in ((primary.requests[0], primary_stop), (fallback.requests[0], fallback_stop)):
        if stop is None:
            assert "stop" not in request
        else:
            assert request["stop"] == stop


@pytest.mark.parametrize("transport", ["httpx", "urllib"])
@pytest.mark.parametrize("finish, accepted", [
    ("length", False), ("stop", True), (None, True),
])
def test_nonempty_truncated_response_is_not_a_summary(monkeypatch, transport, finish, accepted):
    reply = {"choices": [{"finish_reason": finish,
                          "message": {"content": "Atlas is scheduled for"}}]}
    stub = _Stub(reply)
    try:
        _select_transport(monkeypatch, transport)
        text, status, exc = local_llm._call_remote_llm_with_model(
            "memory one", "fixture", base_url=stub.base_url, api_key="",
        )
        assert status == 200
        assert text == ("Atlas is scheduled for" if accepted else None)
        if accepted:
            assert exc is None
        else:
            assert exc is not None
            assert "finish_reason=length" in str(exc)
    finally:
        stub.close()


@pytest.mark.parametrize("transport", ["httpx", "urllib"])
@pytest.mark.parametrize("finish, status, content, expected_method", [
    ("stop", 200, "Atlas is scheduled for May 21, and Mira owns the rollback checklist.", "llm"),
    ("length", 200, "Atlas is scheduled for", "aaak"),
    ("stop", 200, "", "aaak"),
    ("stop", 503, "", "aaak"),
])
def test_sleep_does_not_store_partial_remote_summary(
    monkeypatch, tmp_path, transport, finish, status, content, expected_method,
):
    source = "Fictional Atlas release is May 21. Mira owns the rollback checklist."
    reply = {"choices": [{"finish_reason": finish, "message": {"content": content}}]}
    stub = _Stub(reply, status=status)
    try:
        _select_transport(monkeypatch, transport)
        monkeypatch.setattr(local_llm, "LLM_ENABLED", True)
        monkeypatch.setattr(local_llm, "HOST_LLM_ENABLED", False)
        monkeypatch.setattr(local_llm, "_llm_available", False)
        monkeypatch.setattr(local_llm, "LLM_BASE_URL", stub.base_url)
        monkeypatch.setattr(local_llm, "LLM_API_KEY", "")
        monkeypatch.setattr(local_llm, "LLM_REMOTE_MODEL", "fixture")
        monkeypatch.setattr(local_llm, "LLM_FALLBACK_MODELS", [])
        db = tmp_path / "bank.db"
        bank = BeamMemory(session_id="fixture", db_path=db)
        bank.agent_context = "cron"
        try:
            bank.remember(source, source="fixture", scope="session", importance=0.9)
            original = bank.conn.execute("SELECT id, content FROM working_memory").fetchone()
            result = bank.sleep(force=True)
            with sqlite3.connect(f"file:{db}?mode=ro", uri=True) as reader:
                rows = reader.execute(
                    "SELECT id, content, consolidated_at, consolidation_claimed_at FROM working_memory"
                ).fetchall()
                episodes = reader.execute("SELECT content FROM episodic_memory").fetchall()
            assert result["method"] == expected_method
            assert len(stub.requests) == 1
            assert len(rows) == len(episodes) == 1
            assert tuple(rows[0][:2]) == tuple(original)
            assert rows[0][2] is not None and rows[0][3] is None
            if expected_method == "llm":
                assert episodes == [(content,)]
            else:
                assert "May 21" in episodes[0][0]
                assert "Mira" in episodes[0][0]
                assert episodes[0][0] != content
        finally:
            bank.conn.close()
    finally:
        stub.close()


# ---------------------------------------------------------------------------
# The reason reaches the sleep() WARNING
# ---------------------------------------------------------------------------

class TestLastFailureReset:
    def test_summarize_resets_the_reason(self, monkeypatch):
        monkeypatch.setattr(local_llm, "_last_llm_failure", "stale")
        monkeypatch.setattr(local_llm, "LLM_BASE_URL", "http://remote/v1")
        monkeypatch.setattr(local_llm, "_call_remote_llm", lambda prompt, temperature=0.3: "memory one, summarized")
        assert local_llm.summarize_memories(["memory one"]) == "memory one, summarized"
        assert local_llm.last_llm_failure() is None


@pytest.fixture
def temp_db():
    with tempfile.TemporaryDirectory() as tmpdir:
        yield Path(tmpdir) / "test.db"


def _seed_old_wm(db_path, session_id, source, n):
    conn = sqlite3.connect(str(db_path))
    ts = (datetime.now() - timedelta(hours=200)).isoformat()
    rows = [
        (f"ea-{source}-{i}", f"memory {i}", source, ts, session_id)
        for i in range(n)
    ]
    conn.executemany(
        "INSERT INTO working_memory (id, content, source, timestamp, session_id) "
        "VALUES (?, ?, ?, ?, ?)",
        rows,
    )
    conn.commit()
    conn.close()


class TestSleepWarning:
    def test_aaak_fallback_warning_carries_the_reason(self, temp_db, monkeypatch, caplog):
        beam = BeamMemory(session_id="empty-answer", db_path=temp_db)
        beam.agent_context = "cron"
        _seed_old_wm(temp_db, "empty-answer", "conversation", n=2)

        monkeypatch.setattr(local_llm, "llm_available", lambda: True)
        monkeypatch.setattr(local_llm, "chunk_memories_by_budget", lambda lines, source=None: [lines])

        def fake_summarize(lines, source=None):
            local_llm._last_llm_failure = (
                f"thinking-model: HTTP 200 with no usable choices ({EMPTY_REASON})"
            )
            return None

        monkeypatch.setattr(local_llm, "_summarize_memories", fake_summarize)
        caplog.set_level(logging.WARNING, logger="mnemosyne.core.beam")

        beam.sleep()

        messages = [r.getMessage() for r in caplog.records if "falling back to AAAK" in r.getMessage()]
        assert len(messages) == 1
        assert "source='conversation'" in messages[0]
        assert f"last_error=thinking-model: HTTP 200 with no usable choices ({EMPTY_REASON})" in messages[0]
