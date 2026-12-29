"""The generated wrapper must tolerate imports made while it scans ``sys.modules``.

Hermes activates the wrapper in a multi-threaded process, so another thread can
import during the scan (issue #1495). The tests force that moment instead of
racing for it: an entry adds a module the first time the scan looks at it.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

from mnemosyne_hermes import install


@pytest.mark.parametrize("cached_package", ["foreign", "selected"])
def test_activate_survives_import_during_module_scan(tmp_path, cached_package):
    site_packages = tmp_path / "side-venv" / "site-packages"
    package = site_packages / "mnemosyne_hermes"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("", encoding="utf-8")
    wrapper = tmp_path / "hermes-home" / "plugins" / "mnemosyne"
    install._write_wrapper_plugin(
        wrapper,
        python=Path(sys.executable),
        site_packages=site_packages,
    )

    code = f"""
import importlib.util
import sys
import types

class ImportsWhileScanned(str):
    fired = False

    def startswith(self, *args):
        if not ImportsWhileScanned.fired:
            ImportsWhileScanned.fired = True
            sys.modules['imported_by_another_thread'] = types.ModuleType('late')
        return super().startswith(*args)

spec = importlib.util.spec_from_file_location(
    'bootstrap_under_test', {str(wrapper / "_mnemosyne_bootstrap.py")!r}
)
bootstrap = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bootstrap)

if {cached_package!r} == 'selected':
    sys.path.insert(0, {str(site_packages)!r})
    import mnemosyne_hermes
else:
    sys.modules['mnemosyne_hermes'] = types.ModuleType('mnemosyne_hermes')
name = ImportsWhileScanned('mnemosyne_hermes.stale')
sys.modules[name] = types.ModuleType('mnemosyne_hermes.stale')

bootstrap.activate()

assert ImportsWhileScanned.fired
assert 'mnemosyne_hermes.stale' not in sys.modules
assert sys.modules['mnemosyne_hermes'].__file__.startswith({str(package.resolve())!r})
"""
    environment = os.environ.copy()
    environment.pop("PYTHONPATH", None)
    result = subprocess.run(
        [sys.executable, "-I", "-c", code],
        cwd=tmp_path,
        env=environment,
        capture_output=True,
        text=True,
        timeout=60,
    )

    assert result.returncode == 0, result.stderr
