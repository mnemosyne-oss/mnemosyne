"""Regression: the generated wrapper's ``activate()`` must survive concurrent imports.

Hermes loads the wrapper inside a multi-threaded gateway/dashboard process on the first
turn of every fresh process. ``activate()`` iterated ``sys.modules`` live; another thread
importing during that iteration raises ``RuntimeError: dictionary changed size during
iteration`` and the memory provider fails to load for that turn
(``plugins.memory: Failed to load memory provider 'mnemosyne'``)."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

from mnemosyne_hermes import install


def _run_activate_under_import_churn(wrapper: Path) -> subprocess.CompletedProcess:
    code = f"""
import importlib.util, sys, threading, types
from pathlib import Path

sys.setswitchinterval(1e-6)   # let the churning thread in between the comprehension's iterations

bootstrap = Path({str(wrapper)!r}) / '_mnemosyne_bootstrap.py'
spec = importlib.util.spec_from_file_location('wrapper_bootstrap_under_test', bootstrap)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)            # defines activate(); does not run it

stop = threading.Event()
def churn():
    # Pure sys.modules mutation, as fast as any thread's import: new names in, old names out.
    i = 0
    while not stop.is_set():
        name = f'_churn_{{i % 64}}'
        sys.modules[name] = types.ModuleType(name)
        if i % 2:
            sys.modules.pop(f'_churn_{{(i - 1) % 64}}', None)
        i += 1
thread = threading.Thread(target=churn, daemon=True)
thread.start()
try:
    for _ in range(500):
        module.activate()
finally:
    stop.set()
    thread.join(timeout=5)
"""
    environment = os.environ.copy()
    environment.pop("PYTHONPATH", None)
    return subprocess.run(
        [sys.executable, "-I", "-c", code],
        cwd=str(wrapper.parent.parent),
        env=environment,
        capture_output=True,
        text=True,
        timeout=120,
    )


def test_generated_wrapper_activate_survives_concurrent_imports(tmp_path):
    site_packages = tmp_path / "side-venv" / "site-packages"
    package = site_packages / "mnemosyne_hermes"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text(
        "def register_memory_provider(*args): pass\n", encoding="utf-8"
    )
    wrapper = tmp_path / "hermes-home" / "plugins" / "mnemosyne"
    install._write_wrapper_plugin(
        wrapper,
        python=Path(sys.executable),
        site_packages=site_packages,
    )

    result = _run_activate_under_import_churn(wrapper)

    assert result.returncode == 0, result.stderr
