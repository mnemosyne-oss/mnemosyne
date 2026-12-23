"""#1157: ``llm_enabled: false`` in config.yaml sends nothing to any LLM.

Each case runs ``BeamMemory.sleep`` in a fresh process, because the switch is
resolved at import. The host backend is a counting stub and the remote endpoint
is a loopback server, so both kinds of request are observed for real.
"""

import json
import os
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]

CHILD = """
import json
from mnemosyne.core import llm_backends
from mnemosyne.core.beam import BeamMemory

host_calls = []

class CountingBackend:
    name = "counting"

    def complete(self, prompt, **kwargs):
        host_calls.append(prompt)
        return "The user keeps synthetic notes."

llm_backends.set_host_llm_backend(CountingBackend())
beam = BeamMemory(session_id="issue-1157")
for text in ("The otter note is blue.", "The otter note is round.", "The otter note is new."):
    beam.remember(text, source="conversation")
result = beam.sleep(force=True)
print(json.dumps({"host": len(host_calls), "status": result["status"]}))
"""


@pytest.fixture
def remote():
    """A loopback OpenAI-compatible endpoint that records every request."""
    requests = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            self.rfile.read(int(self.headers.get("Content-Length", 0)))
            requests.append(self.path)
            body = json.dumps(
                {"choices": [{"message": {"content": "The user keeps synthetic notes."}}]}
            ).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}/v1", requests
    finally:
        server.shutdown()
        server.server_close()


def _sleep_once(tmp_path, base_url, *, yaml_enabled, extra_env):
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    (data_dir / "config.yaml").write_text(f"llm_enabled: {yaml_enabled}\n", encoding="utf-8")
    env = {
        key: value
        for key, value in os.environ.items()
        if not key.startswith(("MNEMOSYNE_", "HERMES_"))
    }
    env.update(
        HOME=str(tmp_path),
        PYTHONPATH=str(REPO_ROOT),
        MNEMOSYNE_DATA_DIR=str(data_dir),
        MNEMOSYNE_NO_EMBEDDINGS="1",
        MNEMOSYNE_LLM_BASE_URL=base_url,
        NO_PROXY="127.0.0.1",
        **extra_env,
    )
    done = subprocess.run(
        [sys.executable, "-c", CHILD],
        env=env, cwd=tmp_path, capture_output=True, text=True, timeout=120,
    )
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout.strip().splitlines()[-1])


@pytest.mark.parametrize(
    "extra_env",
    [
        {"MNEMOSYNE_HOST_LLM_ENABLED": "true"},
        {"MNEMOSYNE_HOST_LLM_ENABLED": "false"},
        {"MNEMOSYNE_HOST_LLM_ENABLED": "true", "MNEMOSYNE_LLM_ENABLED": "false"},
    ],
    ids=["host-routing", "no-host-routing", "host-routing-env-off"],
)
def test_llm_disabled_sends_nothing_during_sleep(tmp_path, remote, extra_env):
    base_url, requests = remote

    result = _sleep_once(tmp_path, base_url, yaml_enabled="false", extra_env=extra_env)

    assert result["status"] == "consolidated"
    assert (result["host"], len(requests)) == (0, 0)


@pytest.mark.parametrize("host_routing", ["true", "false"])
def test_llm_enabled_still_reaches_the_configured_llm(tmp_path, remote, host_routing):
    # Without this control the zero counts above could come from a dead harness.
    base_url, requests = remote

    result = _sleep_once(
        tmp_path, base_url, yaml_enabled="true",
        extra_env={"MNEMOSYNE_HOST_LLM_ENABLED": host_routing},
    )

    reached, unused = (result["host"], len(requests))[:: 1 if host_routing == "true" else -1]
    assert reached > 0
    assert unused == 0


def test_llm_disabled_blocks_conflict_validation(monkeypatch, remote):
    from mnemosyne.core import llm_conflict_detector, local_llm

    base_url, requests = remote
    monkeypatch.setattr(llm_conflict_detector, "CONFLICT_LLM_BASE_URL", base_url)
    monkeypatch.setattr(llm_conflict_detector, "conflict_endpoint_is_safe", lambda: True)
    monkeypatch.setattr(local_llm, "LLM_ENABLED", False)

    assert llm_conflict_detector._call_conflict_llm_with_retry("synthetic pair") is None
    assert requests == []


def _clean_env(tmp_path, data_dir, **extra):
    env = {
        key: value
        for key, value in os.environ.items()
        if not key.startswith(("MNEMOSYNE_", "HERMES_"))
    }
    env.update(
        HOME=str(tmp_path),
        PYTHONPATH=str(REPO_ROOT),
        MNEMOSYNE_DATA_DIR=str(data_dir),
        MNEMOSYNE_NO_EMBEDDINGS="1",
        **extra,
    )
    return env


@pytest.mark.parametrize(
    "command",
    [["set", "sleep_batch_size", "100"], ["migrate"]],
    ids=["set", "migrate"],
)
def test_config_writers_do_not_switch_the_llm_off_unasked(tmp_path, command):
    data_dir = tmp_path / "data"
    data_dir.mkdir()

    done = subprocess.run(
        [sys.executable, "-m", "mnemosyne.cli", "config", *command],
        env=_clean_env(tmp_path, data_dir), cwd=tmp_path,
        capture_output=True, text=True, timeout=120,
    )

    assert done.returncode == 0, done.stderr
    written = (data_dir / "config.yaml").read_text(encoding="utf-8")
    assert "llm_enabled: false" not in written.splitlines()  # whole line only


WARNING_CHILD = """
import logging, os
logging.basicConfig(level=logging.WARNING, format="%(message)s")
from mnemosyne.core import llm_backends
from mnemosyne.core.beam import BeamMemory

class Backend:
    name = "stub"

    def complete(self, prompt, **kwargs):
        return None

if os.environ.get("REGISTER_HOST"):
    llm_backends.set_host_llm_backend(Backend())
beam = BeamMemory(session_id="issue-1157")
beam.remember("The otter note is blue.", source="conversation")
beam.sleep(force=True)
beam.sleep(force=True)
"""

REMOTE_URL = "http://llm.example.invalid:8080/v1"


@pytest.mark.parametrize(
    ("yaml_text", "extra_env", "expected"),
    [
        ("llm_enabled: false\n", {"MNEMOSYNE_LLM_BASE_URL": REMOTE_URL}, 1),
        ("llm_enabled: false\n", {"REGISTER_HOST": "1"}, 1),
        ("llm_enabled: false\nhost_llm_enabled: false\n", {"MNEMOSYNE_HOST_LLM_ENABLED": "true"}, 1),
        ("llm_enabled: false\n", {}, 0),
        ("llm_enabled: true\n", {"MNEMOSYNE_LLM_BASE_URL": REMOTE_URL}, 0),
        ("", {"MNEMOSYNE_LLM_BASE_URL": REMOTE_URL, "MNEMOSYNE_LLM_ENABLED": "false"}, 0),
        ("llm_enabled: false\n", {"MNEMOSYNE_LLM_BASE_URL": REMOTE_URL, "MNEMOSYNE_LLM_ENABLED": "false"}, 0),
    ],
    ids=["remote", "registered-host", "host-opt-in-env", "nothing-configured",
         "enabled", "env-off", "both-off"],
)
def test_sleep_warns_once_when_config_yaml_switches_a_configured_llm_off(
    tmp_path, yaml_text, extra_env, expected
):
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    (data_dir / "config.yaml").write_text(yaml_text, encoding="utf-8")

    done = subprocess.run(
        [sys.executable, "-c", WARNING_CHILD],
        env=_clean_env(tmp_path, data_dir, **extra_env), cwd=tmp_path,
        capture_output=True, text=True, timeout=120,
    )

    assert done.returncode == 0, done.stderr
    warnings = [line for line in done.stderr.splitlines() if "llm_enabled: false" in line]
    assert len(warnings) == expected, done.stderr
    assert "example.invalid" not in done.stderr
