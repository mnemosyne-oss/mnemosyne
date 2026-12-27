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
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]

CHILD = """
import json
from mnemosyne.core import llm_backends, local_llm
from mnemosyne.core.beam import BeamMemory

host_calls = []
local_loads = []

def no_download():
    local_loads.append(1)
    raise RuntimeError("no model in tests")

# Count attempts to fetch the local model, past _load_llm()'s own switch check.
local_llm._model_path = lambda: None
local_llm._download_model = no_download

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
print(json.dumps(
    {"host": len(host_calls), "local": len(local_loads), "status": result["status"]}
))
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
    setting = "" if yaml_enabled is None else f"llm_enabled: {yaml_enabled}\n"
    (data_dir / "config.yaml").write_text(setting, encoding="utf-8")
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
    ("yaml_enabled", "extra_env"),
    [
        ("false", {"MNEMOSYNE_HOST_LLM_ENABLED": "true"}),
        ("false", {"MNEMOSYNE_HOST_LLM_ENABLED": "false"}),
        ("false", {"MNEMOSYNE_HOST_LLM_ENABLED": "true", "MNEMOSYNE_LLM_ENABLED": "false"}),
        ("true", {"MNEMOSYNE_HOST_LLM_ENABLED": "true", "MNEMOSYNE_LLM_ENABLED": "false"}),
        ("true", {"MNEMOSYNE_HOST_LLM_ENABLED": "false", "MNEMOSYNE_LLM_ENABLED": "false"}),
    ],
    ids=["host-routing", "no-host-routing", "both-off", "env-veto-host", "env-veto-remote"],
)
def test_llm_disabled_sends_nothing_during_sleep(tmp_path, remote, yaml_enabled, extra_env):
    base_url, requests = remote

    result = _sleep_once(tmp_path, base_url, yaml_enabled=yaml_enabled, extra_env=extra_env)

    assert result["status"] == "consolidated"
    assert (result["host"], len(requests), result["local"]) == (0, 0, 0)


def test_llm_stays_on_when_the_setting_is_unset(tmp_path, remote):
    base_url, requests = remote

    _sleep_once(
        tmp_path, base_url, yaml_enabled=None,
        extra_env={"MNEMOSYNE_HOST_LLM_ENABLED": "false"},
    )

    assert requests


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
from mnemosyne.core import llm_backends, local_llm
from mnemosyne.core.beam import BeamMemory

# Only the warning is under test: no request and no model download.
local_llm._call_remote_llm = lambda *args, **kwargs: None
local_llm._load_llm = lambda: None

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


@pytest.mark.parametrize(
    ("yaml_text", "extra_env", "expected"),
    [
        ("host_llm_enabled: false\n", {"REGISTER_HOST": "1", "MNEMOSYNE_HOST_LLM_ENABLED": "true"}, 1),
        ("host_llm_enabled: false\n", {"MNEMOSYNE_HOST_LLM_ENABLED": "true"}, 0),
        ("host_llm_enabled: false\n", {"REGISTER_HOST": "1"}, 0),
        ("host_llm_enabled: false\n", {"REGISTER_HOST": "1", "MNEMOSYNE_HOST_LLM_ENABLED": "false"}, 0),
        ("host_llm_enabled: true\n", {"REGISTER_HOST": "1", "MNEMOSYNE_HOST_LLM_ENABLED": "true"}, 0),
        ("", {"REGISTER_HOST": "1", "MNEMOSYNE_HOST_LLM_ENABLED": "true"}, 0),
    ],
    ids=["overridden", "no-host", "no-env", "env-off", "yaml-on", "yaml-unset"],
)
def test_sleep_warns_once_when_config_yaml_overrides_the_host_opt_in(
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
    warnings = [line for line in done.stderr.splitlines() if "host_llm_enabled: false" in line]
    assert len(warnings) == expected, done.stderr


def test_direct_host_call_honours_the_off_switch(monkeypatch):
    from mnemosyne.core import llm_backends, local_llm

    prompts = []

    class Backend:
        name = "stub"

        def complete(self, prompt, **kwargs):
            prompts.append(prompt)
            return "answer"

    monkeypatch.setattr(llm_backends, "_backend", Backend())
    monkeypatch.setattr(local_llm, "LLM_ENABLED", True)
    assert llm_backends.call_host_llm("synthetic", max_tokens=8) == "answer"

    monkeypatch.setattr(local_llm, "LLM_ENABLED", False)
    assert llm_backends.call_host_llm("synthetic", max_tokens=8) is None
    assert prompts == ["synthetic"]


def test_disabled_warning_is_logged_once_by_overlapping_sleeps(monkeypatch, caplog):
    from mnemosyne.core import local_llm

    both_past_first_check = threading.Barrier(2)

    def slow_yaml_read():
        both_past_first_check.wait(timeout=10)
        return {"llm_enabled": False}

    monkeypatch.setattr(local_llm, "LLM_ENABLED", False)
    monkeypatch.setattr(local_llm, "LLM_BASE_URL", "http://llm.example.invalid/v1")
    monkeypatch.setattr(local_llm, "_disabled_warning_logged", False)
    monkeypatch.setattr(local_llm, "peek_yaml_values", slow_yaml_read)
    monkeypatch.delenv("MNEMOSYNE_LLM_ENABLED", raising=False)

    threads = [threading.Thread(target=local_llm.warn_if_disabled_by_config) for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=30)

    assert sum("llm_enabled: false" in r.getMessage() for r in caplog.records) == 1


@pytest.mark.parametrize("writer", ["set", "set_many"])
def test_config_rewrite_never_exposes_a_partial_file(tmp_path, monkeypatch, writer):
    # A process starting mid-write must still see the off switch.
    import yaml

    from mnemosyne.core import config

    path = tmp_path / "config.yaml"
    path.write_text("llm_enabled: false\n", encoding="utf-8")
    monkeypatch.setenv("MNEMOSYNE_DATA_DIR", str(tmp_path))
    seen = []
    real_dump = yaml.dump

    def dump_while_a_reader_looks(data, stream, **kwargs):
        stream.flush()
        seen.append(config.peek_yaml_values().get("llm_enabled"))
        return real_dump(data, stream, **kwargs)

    monkeypatch.setattr(yaml, "dump", dump_while_a_reader_looks)
    instance = config.MnemosyneConfig(path)
    if writer == "set":
        instance.set("sleep_batch_size", 100)
    else:
        instance.set_many({"sleep_batch_size": 100})

    assert seen == [False]
    assert config.peek_yaml_values()["llm_enabled"] is False


def _write_broken_config(path, kind):
    if kind == "bad-yaml":
        path.write_text("llm_enabled: [\nsync_key: secret-value\n", encoding="utf-8")
    elif kind == "not-a-mapping":
        path.write_text("- llm_enabled: true\n", encoding="utf-8")
    elif kind == "not-utf8":
        path.write_bytes(b"llm_enabled: true\n# \xff\xfe\n")
    elif kind == "directory":
        path.mkdir()
    elif kind == "dangling-symlink":
        path.symlink_to(path.with_name("gone.yaml"))


BROKEN = ["bad-yaml", "not-a-mapping", "not-utf8", "directory", "dangling-symlink"]


@pytest.mark.parametrize("kind", BROKEN)
def test_unreadable_config_switches_the_llm_off(tmp_path, monkeypatch, caplog, kind):
    from mnemosyne.core import config

    path = tmp_path / "config.yaml"
    _write_broken_config(path, kind)
    monkeypatch.setenv("MNEMOSYNE_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("MNEMOSYNE_LLM_ENABLED", "true")

    with caplog.at_level("ERROR"):
        assert config.resolve_llm_enabled() is False
        assert config.resolve_llm_enabled() is False

    errors = [r.getMessage() for r in caplog.records if r.levelname == "ERROR"]
    assert len(errors) == 1
    assert str(path) in errors[0]
    assert "secret-value" not in caplog.text


@pytest.mark.skipif(
    not hasattr(os, "geteuid") or os.geteuid() == 0, reason="needs POSIX permissions"
)
@pytest.mark.parametrize("locked", ["file", "directory"])
def test_config_without_read_permission_switches_the_llm_off(tmp_path, monkeypatch, locked):
    from mnemosyne.core import config

    data_dir = tmp_path / "data"
    data_dir.mkdir()
    path = data_dir / "config.yaml"
    path.write_text("llm_enabled: true\n", encoding="utf-8")
    monkeypatch.setenv("MNEMOSYNE_DATA_DIR", str(data_dir))
    monkeypatch.delenv("MNEMOSYNE_LLM_ENABLED", raising=False)
    target = path if locked == "file" else data_dir
    mode = target.stat().st_mode
    target.chmod(0)
    try:
        assert config.resolve_llm_enabled() is False
    finally:
        target.chmod(mode)


@pytest.mark.parametrize("content", [None, "", "# only a comment\n"], ids=["missing", "empty", "comment"])
def test_missing_or_empty_config_keeps_the_llm_on(tmp_path, monkeypatch, caplog, content):
    from mnemosyne.core import config

    if content is not None:
        (tmp_path / "config.yaml").write_text(content, encoding="utf-8")
    monkeypatch.setenv("MNEMOSYNE_DATA_DIR", str(tmp_path))
    monkeypatch.delenv("MNEMOSYNE_LLM_ENABLED", raising=False)

    with caplog.at_level("ERROR"):
        assert config.resolve_llm_enabled() is True
    assert caplog.records == []


def test_unreadable_config_leaves_other_settings_alone(tmp_path, monkeypatch):
    from mnemosyne.core import config

    (tmp_path / "config.yaml").write_text("llm_enabled: [\n", encoding="utf-8")
    monkeypatch.setenv("MNEMOSYNE_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("MNEMOSYNE_HOST_LLM_ENABLED", "true")

    assert config.peek_bool("host_llm_enabled", False) is True


def test_unreadable_config_sends_nothing_during_sleep(tmp_path, remote):
    base_url, requests = remote

    result = _sleep_once(
        tmp_path, base_url, yaml_enabled="[",
        extra_env={"MNEMOSYNE_HOST_LLM_ENABLED": "true"},
    )

    assert result["status"] == "consolidated"
    assert (result["host"], len(requests), result["local"]) == (0, 0, 0)


@pytest.mark.parametrize("content", ["null\n", "~\n", "--- null\n"], ids=["null", "tilde", "marked-null"])
def test_explicit_null_config_switches_the_llm_off(tmp_path, monkeypatch, content):
    from mnemosyne.core import config

    (tmp_path / "config.yaml").write_text(content, encoding="utf-8")
    monkeypatch.setenv("MNEMOSYNE_DATA_DIR", str(tmp_path))
    monkeypatch.delenv("MNEMOSYNE_LLM_ENABLED", raising=False)

    assert config.resolve_llm_enabled() is False


def test_bare_document_marker_is_an_empty_config(tmp_path, monkeypatch):
    from mnemosyne.core import config

    (tmp_path / "config.yaml").write_text("---\n", encoding="utf-8")
    monkeypatch.setenv("MNEMOSYNE_DATA_DIR", str(tmp_path))
    monkeypatch.delenv("MNEMOSYNE_LLM_ENABLED", raising=False)

    assert config.resolve_llm_enabled() is True


def test_dangling_parent_symlink_switches_the_llm_off(tmp_path, monkeypatch):
    from mnemosyne.core import config

    data_dir = tmp_path / "data"
    data_dir.symlink_to(tmp_path / "gone")
    monkeypatch.setenv("MNEMOSYNE_DATA_DIR", str(data_dir))
    monkeypatch.delenv("MNEMOSYNE_LLM_ENABLED", raising=False)

    assert config.resolve_llm_enabled() is False


def test_missing_file_under_a_live_symlinked_folder_keeps_the_llm_on(tmp_path, monkeypatch):
    from mnemosyne.core import config

    (tmp_path / "real").mkdir()
    data_dir = tmp_path / "data"
    data_dir.symlink_to(tmp_path / "real")
    monkeypatch.setenv("MNEMOSYNE_DATA_DIR", str(data_dir))
    monkeypatch.delenv("MNEMOSYNE_LLM_ENABLED", raising=False)

    assert config.resolve_llm_enabled() is True


def test_failing_symlink_check_switches_the_llm_off(tmp_path, monkeypatch):
    from mnemosyne.core import config

    def denied(self):
        raise PermissionError("denied")

    monkeypatch.setenv("MNEMOSYNE_DATA_DIR", str(tmp_path))
    monkeypatch.delenv("MNEMOSYNE_LLM_ENABLED", raising=False)
    monkeypatch.setattr(Path, "is_symlink", denied)

    assert config.resolve_llm_enabled() is False


def test_switch_is_decided_from_a_single_read(tmp_path, monkeypatch):
    from mnemosyne.core import config

    reads = iter(["llm_enabled: false\n"])
    monkeypatch.setenv("MNEMOSYNE_DATA_DIR", str(tmp_path))
    monkeypatch.delenv("MNEMOSYNE_LLM_ENABLED", raising=False)
    # A writer breaks the file right after the first read.
    monkeypatch.setattr(Path, "read_text", lambda self, **kwargs: next(reads, "[\n"))

    assert config.resolve_llm_enabled() is False


def test_overlapping_calls_log_an_unreadable_config_once(tmp_path, monkeypatch, caplog):
    from mnemosyne.core import config

    class SlowSet(set):
        def __contains__(self, item):
            found = super().__contains__(item)
            time.sleep(0.2)
            return found

    (tmp_path / "config.yaml").write_text("[\n", encoding="utf-8")
    monkeypatch.setenv("MNEMOSYNE_DATA_DIR", str(tmp_path))
    monkeypatch.setattr(config, "_unreadable_configs_logged", SlowSet())

    with caplog.at_level("ERROR"):
        threads = [threading.Thread(target=config.resolve_llm_enabled) for _ in range(2)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()

    assert len([r for r in caplog.records if r.levelname == "ERROR"]) == 1
