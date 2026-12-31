"""Real-provider subprocess checks for the #944 agent approval boundary."""

import json
import os
from pathlib import Path
import subprocess
import sys

import pytest


ROOT = Path(__file__).resolve().parents[1]
WORKER = Path(__file__).with_name("approval_containment_worker.py")


def run_worker(tmp_path, package, mode, **values):
    env = dict(os.environ)
    env.update(
        PYTHONPATH=os.pathsep.join([str(ROOT), str(ROOT / "integrations/hermes/src")]),
        HERMES_HOME=str(tmp_path / "a"),
        MNEMOSYNE_DATA_DIR=str(tmp_path / "a/data"),
        MNEMOSYNE_NO_EMBEDDINGS="1",
        MNEMOSYNE_HOST_LLM_ENABLED="0",
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
    )
    result = subprocess.run(
        [sys.executable, str(WORKER), str(tmp_path), package, mode, json.dumps(values)],
        env=env, capture_output=True, text=True, timeout=45,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    return json.loads(next(line[7:] for line in result.stdout.splitlines() if line.startswith("RESULT ")))


@pytest.mark.parametrize("package", ["hermes_memory_provider", "mnemosyne_hermes"])
@pytest.mark.parametrize("direct", [False, True])
@pytest.mark.parametrize("comma_ids", [False, True])
def test_agent_apply_preserves_both_homes_and_restart(tmp_path, package, direct, comma_ids):
    """Removing the handler/dispatch guard would commit and consume proposals."""
    result = run_worker(tmp_path, package, "deny", direct=direct, comma_ids=comma_ids)
    assert result["response"]["status"] == "approval_required", result
    assert result["response"]["error"] == "agent_pending_replay_disabled", result
    assert result["pending_unchanged"] is True
    assert result["a_contents"] == ["original seed remains unchanged"]
    assert result["b_contents"] == []
    restarted = run_worker(tmp_path, package, "restart")
    assert restarted == {"a_found": False, "b_found": False, "pending_unchanged": True}


@pytest.mark.parametrize("package", ["hermes_memory_provider", "mnemosyne_hermes"])
@pytest.mark.parametrize("enabled", [True, "on", "true", "yes", "1", "approve", "enabled"])
def test_discovery_respects_dynamic_approval_and_explicit_whitelist(tmp_path, package, enabled):
    """An explicit tools whitelist must not restore an approval-blocked tool."""
    result = run_worker(tmp_path, package, "discovery", enabled=enabled)
    assert result == {"before": True, "after": False, "other_tool": True}


@pytest.mark.parametrize("package", ["hermes_memory_provider", "mnemosyne_hermes"])
def test_approval_off_replay_still_commits_existing_record(tmp_path, package):
    """The containment must not remove explicitly approval-OFF replay."""
    result = run_worker(tmp_path, package, "off")
    assert result == {"applied": 1, "pending_removed": True, "found": True}


@pytest.mark.parametrize("package", ["hermes_memory_provider", "mnemosyne_hermes"])
def test_direct_denial_precedes_pending_argument_and_home_resolution(tmp_path, package):
    """Malformed arguments must not bypass denial or enter file processing."""
    result = run_worker(tmp_path, package, "early")
    assert result["status"] == "approval_required", result
    assert result["error"] == "agent_pending_replay_disabled", result


@pytest.mark.parametrize("package", ["hermes_memory_provider", "mnemosyne_hermes"])
def test_public_denial_precedes_home_arguments_and_file_access(tmp_path, package):
    """Removing the public guard must expose premature processing, even if a later gate rejects."""
    result = run_worker(tmp_path, package, "public_early")
    assert result["response"]["status"] == "approval_required", result
    assert result["response"]["error"] == "agent_pending_replay_disabled", result
    assert result["accesses"] == {"home": 0, "arguments": 0, "files": 0}, result


@pytest.mark.parametrize("package", ["hermes_memory_provider", "mnemosyne_hermes"])
def test_staging_does_not_instruct_the_agent_to_self_apply(tmp_path, package):
    """Remember and batch responses must not advertise the forbidden replay."""
    result = run_worker(tmp_path, package, "messages")
    assert result["staged"] == ["staged", "staged"]
    assert all("mnemosyne_apply_pending" not in message for message in result["messages"])


@pytest.mark.parametrize("package", ["hermes_memory_provider", "mnemosyne_hermes"])
def test_staged_result_tells_the_agent_the_write_is_not_saved(tmp_path, package):
    """The agent must be able to tell the user the write is pending, not saved."""
    result = run_worker(tmp_path, package, "staged_message")
    for message in result.values():
        assert "cannot be applied from inside the agent" in message, result
        assert "Tell the user" in message and "not saved" in message, result


@pytest.mark.parametrize("package", ["hermes_memory_provider", "mnemosyne_hermes"])
@pytest.mark.parametrize("how", ["raises", "malformed", "not_mapping", "cfg_get_missing", "cfg_get_raises",
                                  "recovers", "submodule_missing", "file_recovers",
                                  "bad_section"])
def test_unreadable_approval_setting_denies_replay(tmp_path, package, how):
    """An unknown setting must not let the agent apply what was staged for approval."""
    result = run_worker(tmp_path, package, "unreadable", how=how)
    assert result == {
        "status": "approval_required", "direct": "approval_required",
        "exposed": False, "pending_unchanged": True, "contents": [],
    }


@pytest.mark.parametrize("package", ["hermes_memory_provider", "mnemosyne_hermes"])
@pytest.mark.parametrize("how", ["raises", "malformed", "invalid_utf8", "not_mapping", "bad_section",
                                  "scalar_section", "cfg_get_missing", "cfg_get_raises",
                                  "submodule_missing"])
def test_unreadable_approval_setting_stages_writes(tmp_path, package, how):
    """A setting that cannot be read may have been on, so nothing is committed."""
    result = run_worker(tmp_path, package, "write", how=how)
    assert result["statuses"] == ["staged", "staged"], result
    assert result["reasons"] == ["write_approval_unreadable"] * 2, result
    assert result["pending"] == 2 and result["contents"] == [], result
    for message in result["messages"]:
        assert "cannot be read" in message and "config.yaml" in message, result
        assert "Tell the user" in message and "not saved" in message, result
        assert "human approval" not in message, result


@pytest.mark.parametrize("package", ["hermes_memory_provider", "mnemosyne_hermes"])
@pytest.mark.parametrize("how", ["recovers", "file_recovers"])
def test_setting_read_as_on_by_either_source_stages_for_approval(tmp_path, package, how):
    """Staging follows the replay check, so one source saying "on" is enough."""
    result = run_worker(tmp_path, package, "write", how=how)
    assert result["statuses"] == ["staged", "staged"], result
    assert result["reasons"] == [None, None], result
    assert all("human approval" in message for message in result["messages"]), result
    assert result["pending"] == 2 and result["contents"] == [], result


@pytest.mark.parametrize("package", ["hermes_memory_provider", "mnemosyne_hermes"])
@pytest.mark.parametrize("how", ["no_host", "no_file", "empty_file", "comments_only", "no_section",
                                  "empty_section", "off", "off_with_bom", "unrecognised_value"])
def test_readable_off_setting_still_commits(tmp_path, package, how):
    """Staging on "unknown" must not catch hosts that never enabled approval."""
    result = run_worker(tmp_path, package, "write", how=how)
    assert result["statuses"] == ["stored", "ok"], result
    assert result["pending"] == 0, result
    assert result["contents"] == ["nebula bronze write", "quasar cobalt write"], result


@pytest.mark.parametrize("package", ["hermes_memory_provider", "mnemosyne_hermes"])
def test_writes_staged_while_unreadable_apply_after_repair(tmp_path, package):
    """Staging on "unknown" delays a write; it must not lose it."""
    result = run_worker(tmp_path, package, "write", how="malformed", repair=True)
    assert result["statuses"] == ["staged", "staged"], result
    assert result["pending"] == 0, result
    assert result["contents"] == ["nebula bronze write", "quasar cobalt write"], result
