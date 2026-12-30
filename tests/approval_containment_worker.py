"""Subprocess harness; no model, host UI or production memory is accessed."""

import builtins
from contextlib import ExitStack
import importlib
import json
import os
from pathlib import Path
import sys
import types
from unittest.mock import patch


root, package, mode = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
options = json.loads(sys.argv[4])
approval = {"value": True}
host = types.ModuleType("hermes_constants")
host.get_hermes_home = lambda: Path(os.environ["HERMES_HOME"])
host.hermes_home_key = lambda home=None: str(Path(home or host.get_hermes_home()).resolve())
cli = types.ModuleType("hermes_cli")
cli.__path__ = []
config = types.ModuleType("hermes_cli.config")
config.load_config = lambda: {"memory": {"write_approval": approval["value"]}}


def cfg_get(value, *keys, default=None):
    for key in keys:
        if not isinstance(value, dict) or key not in value:
            return default
        value = value[key]
    return value


config.cfg_get = cfg_get
sys.modules.update({"hermes_constants": host, "hermes_cli": cli, "hermes_cli.config": config})
module = importlib.import_module(package)


def provider(name):
    home = root / name
    home.mkdir(parents=True, exist_ok=True)
    os.environ["HERMES_HOME"] = str(home)
    os.environ["MNEMOSYNE_DATA_DIR"] = str(home / "data")
    p = module.MnemosyneMemoryProvider()
    p.initialize("approval-probe", hermes_home=str(home), profile_isolation=False)
    assert p._beam is not None, str(p._init_error)
    return p


def stage(p, content):
    result = json.loads(p.handle_tool_call("mnemosyne_remember", {"content": content, "scope": "global"}))
    assert result["status"] == "staged", result
    return result["pending_id"]


def pending_snapshot():
    return {str(p.relative_to(root)): p.read_bytes().hex() for p in root.glob("*/pending/memory/*") if p.is_file()}


def contents(p, name):
    """Read through the matching home binding, never an ambient fallback."""
    home = root / name
    os.environ["HERMES_HOME"] = str(home)
    os.environ["MNEMOSYNE_DATA_DIR"] = str(home / "data")
    beam = p._beam
    assert beam is not None
    assert Path(beam.db_path).resolve().is_relative_to(home.resolve())
    return [r[0] for r in beam.conn.execute("SELECT content FROM working_memory ORDER BY content")]


def found(p, term):
    result = json.loads(p.handle_tool_call("mnemosyne_recall", {"query": term, "limit": 5}))
    assert "error" not in result and "results" in result, result
    return any(term in row.get("content", "") for row in result["results"])


def set_up_setting(how):
    """Put the host and its config.yaml into the state named by ``how``."""
    path = root / "a/config.yaml"
    path.parent.mkdir(parents=True, exist_ok=True)
    if how == "raises":
        def broken():
            raise OSError("config cannot be read")
        config.load_config = broken
    elif how == "recovers":
        calls = []

        def flaky():
            calls.append(None)
            if len(calls) % 2:
                raise OSError("config cannot be read")
            return {"memory": {"write_approval": True}}
        config.load_config = flaky
    elif how == "submodule_missing":
        del sys.modules["hermes_cli.config"]
    elif how == "no_host":
        # Fail the import as a machine without Hermes does, even if it is installed.
        class Absent:
            def find_spec(self, name, path=None, target=None):
                if name == "hermes_cli":
                    raise ModuleNotFoundError("No module named 'hermes_cli'", name=name)

        sys.meta_path.insert(0, Absent())
        del sys.modules["hermes_cli.config"], sys.modules["hermes_cli"]
    elif how == "file_recovers":
        # Defaults from the host, then a file that reads fine and says "on".
        approval["value"] = False
        path.write_text("memory:\n  write_approval: true\n")
    elif how == "cfg_get_missing":
        del config.cfg_get
    elif how == "cfg_get_raises":
        def broken_get(*args, **kwargs):
            raise TypeError("unexpected configuration shape")
        config.cfg_get = broken_get
    else:
        # The host may answer with defaults when its file is damaged.
        approval["value"] = "maybe" if how == "unrecognised_value" else False
        text = {
            "malformed": b"memory: [unclosed\n",
            "invalid_utf8": b"memory:\n  write_approval: true\n# \xff\xfe\n",
            "not_mapping": b"- just\n- a list\n",
            "bad_section": b"memory:\n  - write_approval\n",
            "scalar_section": b"memory: oops\n",
            "no_file": None,
            "empty_file": b"",
            "comments_only": b"# nothing set\n",
            "no_section": b"model: {}\n",
            "empty_section": b"memory:\n",
            "off": b"memory:\n  write_approval: false\n",
            "off_with_bom": b"\xef\xbb\xbfmemory:\n  write_approval: false\n",
            "unrecognised_value": b"memory:\n  write_approval: maybe\n",
        }[how]
        if text is not None:
            path.write_bytes(text)


if mode == "staged_message":
    a = provider("a")
    single = json.loads(a.handle_tool_call("mnemosyne_remember", {"content": "quasar cobalt proposal only"}))
    batch = json.loads(a.handle_tool_call("mnemosyne_batch", {"operations": [
        {"action": "remember", "content": "nebula bronze proposal only"},
    ]}))
    output = {"single": single["message"], "batch": batch["message"]}
elif mode == "deny":
    a = provider("a")
    seed = a._beam.remember("original seed remains unchanged", source="fact", scope="global")
    aid = stage(a, "quasar cobalt proposal only")
    batch = json.loads(a.handle_tool_call("mnemosyne_batch", {"operations": [
        {"action": "remember", "content": "nebula bronze proposal only", "scope": "global"},
        {"action": "update", "memory_id": seed, "content": "seed changed without permission"},
    ]}))
    assert batch["status"] == "staged", batch
    b = provider("b")
    bid = stage(b, "saffron atlas proposal only")
    snapshot = pending_snapshot()
    (root / "pending-snapshot.json").write_text(json.dumps(snapshot))
    os.environ["HERMES_HOME"] = str(root / "a")
    os.environ["MNEMOSYNE_DATA_DIR"] = str(root / "a/data")
    ids = [aid, *batch["pending_ids"], bid, "../invalid"]
    args = {"pending_ids": ",".join(ids) if options["comma_ids"] else ids}
    raw = a._handle_apply_pending(args) if options["direct"] else a.handle_tool_call("mnemosyne_apply_pending", args)
    output = {"response": json.loads(raw), "pending_unchanged": pending_snapshot() == snapshot,
              "a_contents": contents(a, "a"), "b_contents": contents(b, "b")}
elif mode == "restart":
    a = provider("a")
    a_found = found(a, "quasar cobalt")
    b = provider("b")
    output = {"a_found": a_found, "b_found": found(b, "saffron atlas"),
              "pending_unchanged": pending_snapshot() == json.loads((root / "pending-snapshot.json").read_text())}
elif mode == "unreadable":
    a = provider("a")
    pid = stage(a, "quasar cobalt proposal only")
    snapshot = pending_snapshot()
    set_up_setting(options["how"])
    response = json.loads(a.handle_tool_call("mnemosyne_apply_pending", {"pending_ids": [pid]}))
    direct = json.loads(a._handle_apply_pending({"pending_ids": [pid]}))
    output = {"status": response.get("status"), "direct": direct.get("status"),
              "exposed": a.has_tool("mnemosyne_apply_pending"),
              "pending_unchanged": pending_snapshot() == snapshot, "contents": contents(a, "a")}
elif mode == "discovery":
    home = root / "a"
    home.mkdir(parents=True)
    (home / "config.yaml").write_text("memory:\n  mnemosyne:\n    tools: [mnemosyne_apply_pending, mnemosyne_remember]\n")
    approval["value"] = False
    p = provider("a")
    before = p.has_tool("mnemosyne_apply_pending")
    approval["value"] = options["enabled"]
    output = {"before": before, "after": p.has_tool("mnemosyne_apply_pending"), "other_tool": p.has_tool("mnemosyne_remember")}
elif mode == "off":
    p = provider("a")
    pid = stage(p, "quasar cobalt legitimate replay")
    approval["value"] = False
    result = json.loads(p.handle_tool_call("mnemosyne_apply_pending", {"pending_ids": [pid]}))
    output = {"applied": len(result.get("applied", [])), "pending_removed": not (root / "a/pending/memory" / f"{pid}.json").exists(), "found": found(p, "quasar cobalt")}
elif mode == "early":
    p = module.MnemosyneMemoryProvider()
    def unavailable_home():
        raise AssertionError("blocked replay attempted to resolve a pending home")
    host.get_hermes_home = unavailable_home
    output = json.loads(p._handle_apply_pending(None))
elif mode == "public_early":
    p = module.MnemosyneMemoryProvider()
    accesses = {"home": 0, "arguments": 0, "files": 0}
    original_home = host.get_hermes_home

    def counted_home():
        """Observe any home resolution after entering the public boundary."""
        accesses["home"] += 1
        return original_home()

    class CountedArgs(dict):
        """Observe argument inspection without changing ordinary dict results."""

        def get(self, *args):
            accesses["arguments"] += 1
            return dict.get(self, *args)

        def __contains__(self, key):
            accesses["arguments"] += 1
            return dict.__contains__(self, key)

        def __getitem__(self, key):
            accesses["arguments"] += 1
            return dict.__getitem__(self, key)

        def __iter__(self):
            accesses["arguments"] += 1
            return dict.__iter__(self)

        def __len__(self):
            accesses["arguments"] += 1
            return dict.__len__(self)

        def __bool__(self):
            accesses["arguments"] += 1
            return dict.__len__(self) != 0

    def counted_file(operation):
        """Record forbidden filesystem access while preserving its result."""
        def call(*args, **kwargs):
            accesses["files"] += 1
            return operation(*args, **kwargs)
        return call

    host.get_hermes_home = counted_home
    args = CountedArgs({"pending_ids": ["not-a-pending-record"]})
    with ExitStack() as stack:
        for owner, name in (
            (builtins, "open"), (os, "open"), (Path, "open"),
            (Path, "read_text"), (Path, "stat"),
        ):
            stack.enter_context(patch.object(owner, name, counted_file(getattr(owner, name))))
        raw = p.handle_tool_call("mnemosyne_apply_pending", args)
    output = {"response": json.loads(raw), "accesses": accesses}
elif mode == "messages":
    p = provider("a")
    remember = json.loads(p.handle_tool_call("mnemosyne_remember", {"content": "quasar cobalt staging"}))
    batch = json.loads(p.handle_tool_call("mnemosyne_batch", {"operations": [{"action": "remember", "content": "nebula bronze staging"}]}))
    output = {"staged": [remember["status"], batch["status"]], "messages": [remember["message"], batch["message"]]}
elif mode == "write":
    a = provider("a")
    set_up_setting(options["how"])
    results = [
        json.loads(a.handle_tool_call("mnemosyne_remember", {"content": "quasar cobalt write"})),
        json.loads(a.handle_tool_call("mnemosyne_batch", {"operations": [
            {"action": "remember", "content": "nebula bronze write"},
        ]})),
    ]
    if options.get("repair"):
        (root / "a/config.yaml").write_text("memory:\n  write_approval: false\n")
        ids = [results[0]["pending_id"], *results[1]["pending_ids"]]
        applied = json.loads(a.handle_tool_call("mnemosyne_apply_pending", {"pending_ids": ids}))
        assert applied["failed"] == [], applied
    output = {"statuses": [r["status"] for r in results],
              "reasons": [r.get("reason") for r in results],
              "messages": [r.get("message") for r in results],
              "pending": len(pending_snapshot()), "contents": contents(a, "a")}
else:
    raise AssertionError(mode)
print("RESULT " + json.dumps(output))
