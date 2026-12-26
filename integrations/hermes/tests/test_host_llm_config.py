"""Verify host opt-in through Hermes and real SQLite consolidation (#586)."""

import json
import os
from pathlib import Path
import subprocess
import sys
import types

import pytest


@pytest.mark.parametrize(
    ("case", "env_flag", "expected"),
    [
        ("cold-core", None, [1]),
        ("late-core", None, [1]),
        ("profile", None, [1]),
        ("env", "true", [1]),
        ("profile-off", "true", [0]),
        ("core-off", "true", [0]),
        ("default-off", None, [0]),
        ("next-run", None, [2, 0]),
    ],
)
def test_hermes_sleep_resolves_host_opt_in(tmp_path, case, env_flag, expected):
    env = {key: value for key, value in os.environ.items() if not key.startswith("MNEMOSYNE_")}
    env.update(
        HOME=str(tmp_path),
        HERMES_HOME=str(tmp_path / "other-profile"),
        MNEMOSYNE_NO_EMBEDDINGS="1",
        MNEMOSYNE_LLM_ENABLED="true",
        MNEMOSYNE_MODEL_CACHE_DIR=str(tmp_path / "no-local-models"),
    )
    if env_flag is not None:
        env["MNEMOSYNE_HOST_LLM_ENABLED"] = env_flag
    result = subprocess.run(
        [sys.executable, __file__, case, str(tmp_path / "active-profile")],
        env=env, capture_output=True, text=True, timeout=60, check=False,
    )
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout.splitlines()[-1]) == expected


def run_scenario(case, hermes_home):
    core_yaml = hermes_home / "mnemosyne" / "config.yaml"
    profile_yaml = hermes_home / "config.yaml"
    core_yaml.parent.mkdir(parents=True)
    ambient_home = Path(os.environ["HERMES_HOME"])
    ambient_home.mkdir()
    # The provider is explicitly bound to another profile. A process-global
    # or last-initialized profile must not supply its configuration.
    if case != "env":
        (ambient_home / "config.yaml").write_text(
            "memory:\n  mnemosyne:\n    host_llm_enabled: false\n", encoding="utf-8",
        )

    def write_profile(value):
        profile_yaml.write_text(
            f"memory:\n  mnemosyne:\n    host_llm_enabled: {value}\n", encoding="utf-8",
        )

    if case in ("cold-core", "profile-off", "next-run", "core-off"):
        core_yaml.write_text(
            f"host_llm_enabled: {'false' if case == 'core-off' else 'true'}\n", encoding="utf-8",
        )
    if case == "profile":
        write_profile("true")
    elif case == "profile-off":
        write_profile("false")

    from mnemosyne.core import local_llm
    from mnemosyne.core.beam import BeamMemory
    from mnemosyne_hermes import MnemosyneMemoryProvider

    assert not local_llm.LLM_BASE_URL
    local_llm._llm_available = False
    local_llm._load_llm = lambda: None
    if case == "late-core":
        core_yaml.write_text("host_llm_enabled: true\n", encoding="utf-8")

    calls = []

    def call_llm(*, task, **options):
        calls.append(task)
        if case == "next-run" and len(calls) == 1:
            write_profile("false")
        return {"choices": [{"message": {"content": "Team Atlas agreed to run the backup verification on Friday."},
                              "finish_reason": "stop"}]}

    agent = types.ModuleType("agent")
    auxiliary = types.ModuleType("agent.auxiliary_client")
    auxiliary.call_llm = call_llm
    agent.auxiliary_client = auxiliary
    sys.modules["agent"] = agent
    sys.modules["agent.auxiliary_client"] = auxiliary

    def remember(beam, text):
        assert beam.remember(text, source="conversation", veracity="stated", dedupe=False, extract_entities=False)

    def consolidate(beam, item_count):
        calls.clear()
        receipt = beam.sleep_all_sessions(force=True)
        assert receipt["errors"] == 0, receipt
        assert receipt["items_consolidated"] == item_count, receipt
        assert all(task == "compression" for task in calls), calls
        assert len(calls) >= receipt["llm_used"]
        assert bool(calls) is bool(receipt["llm_used"])
        return receipt["llm_used"]

    provider = MnemosyneMemoryProvider()
    provider.initialize("host-llm-check", hermes_home=str(hermes_home), agent_context="primary")
    try:
        beam = provider._beam
        assert beam is not None, provider._init_error
        remember(beam, "Team Atlas will run the backup verification on Friday.")
        if case == "next-run":
            peer = BeamMemory(session_id="earlier-session", db_path=beam.db_path)
            remember(peer, "Team Beacon will run the restore verification on Monday.")
            count = consolidate(beam, 2)
            remember(beam, "Team Atlas will run another restore check on Tuesday.")
            return [count, consolidate(beam, 1)]
        return [consolidate(beam, 1)]
    finally:
        provider.shutdown()


if __name__ == "__main__":
    print(json.dumps(run_scenario(sys.argv[1], Path(sys.argv[2]))))
