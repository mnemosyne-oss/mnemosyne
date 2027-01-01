"""Check the effective embedding requirements for both packaging paths."""

import ast
from pathlib import Path

import pytest
from packaging.requirements import Requirement

try:
    import tomllib
except ModuleNotFoundError:
    import tomli as tomllib


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(params=["pyproject.toml", "setup.py"])
def extras(request):
    source = (ROOT / request.param).read_text(encoding="utf-8")
    if request.param == "pyproject.toml":
        return tomllib.loads(source)["project"]["optional-dependencies"]
    setup_call = next(
        node.value
        for node in ast.parse(source).body
        if isinstance(node, ast.Expr)
        and isinstance(node.value, ast.Call)
        and isinstance(node.value.func, ast.Name)
        and node.value.func.id == "setup"
    )
    return ast.literal_eval(
        next(kw.value for kw in setup_call.keywords if kw.arg == "extras_require")
    )


@pytest.mark.parametrize("extra", ["embeddings", "all"])
@pytest.mark.parametrize(
    ("platform", "machine", "python_version", "expected_ort"),
    [
        ("darwin", "x86_64", "3.10", ">=1.21.0,<1.24"),
        ("darwin", "x86_64", "3.13", ">=1.21.0,<1.24"),
        ("darwin", "x86_64", "3.14", None),
        ("darwin", "arm64", "3.14", ">=1.21.0"),
        ("linux", "x86_64", "3.11", ">=1.21.0"),
        ("linux", "aarch64", "3.14", ">=1.21.0"),
        ("win32", "AMD64", "3.14", ">=1.21.0"),
    ],
)
def test_effective_embedding_requirements(
    extras, extra, platform, machine, python_version, expected_ort
):
    """Keep the floor and the Intel wheel exception in both extras."""
    environment = {
        "sys_platform": platform,
        "platform_system": {
            "darwin": "Darwin",
            "linux": "Linux",
            "win32": "Windows",
        }[platform],
        "platform_machine": machine,
        "python_version": python_version,
        "python_full_version": f"{python_version}.0",
        "extra": extra,
    }
    requirements = [Requirement(declaration) for declaration in extras[extra]]
    active = [
        req for req in requirements
        if req.marker is None or req.marker.evaluate(environment)
    ]
    ort = [req for req in active if req.name == "onnxruntime"]
    fastembed = [req for req in active if req.name == "fastembed"]
    assert any(req.name == "sqlite-vec" for req in active)
    if expected_ort is None:
        assert not ort
        assert not fastembed
    else:
        assert len(fastembed) == 1
        assert len(ort) == 1
        assert ort[0].specifier == Requirement(f"onnxruntime{expected_ort}").specifier


PYPROJECT_PLATFORMS = {
    "linux_x86_64_py311": {
        "sys_platform": "linux",
        "platform_system": "Linux",
        "platform_machine": "x86_64",
        "python_version": "3.11",
    },
    "linux_aarch64_py314": {
        "sys_platform": "linux",
        "platform_system": "Linux",
        "platform_machine": "aarch64",
        "python_version": "3.14",
    },
    "macos_intel_py310": {
        "sys_platform": "darwin",
        "platform_system": "Darwin",
        "platform_machine": "x86_64",
        "python_version": "3.10",
    },
    "macos_intel_py313": {
        "sys_platform": "darwin",
        "platform_system": "Darwin",
        "platform_machine": "x86_64",
        "python_version": "3.13",
    },
    "macos_intel_py314": {
        "sys_platform": "darwin",
        "platform_system": "Darwin",
        "platform_machine": "x86_64",
        "python_version": "3.14",
    },
    "macos_arm_py314": {
        "sys_platform": "darwin",
        "platform_system": "Darwin",
        "platform_machine": "arm64",
        "python_version": "3.14",
    },
    "windows_amd64_py314": {
        "sys_platform": "win32",
        "platform_system": "Windows",
        "platform_machine": "AMD64",
        "python_version": "3.14",
    },
    "android_arm64_py313": {
        "sys_platform": "android",
        "platform_system": "Android",
        "platform_machine": "aarch64",
        "python_version": "3.13",
    },
    "freebsd_amd64_py312": {
        "sys_platform": "freebsd14",
        "platform_system": "FreeBSD",
        "platform_machine": "amd64",
        "python_version": "3.12",
    },
    "openbsd_amd64_py312": {
        "sys_platform": "openbsd8",
        "platform_system": "OpenBSD",
        "platform_machine": "amd64",
        "python_version": "3.12",
    },
}

WHEEL_PLATFORMS = (
    "linux_x86_64_py311",
    "linux_aarch64_py314",
    "macos_intel_py310",
    "macos_intel_py313",
    "macos_intel_py314",
    "macos_arm_py314",
    "windows_amd64_py314",
)


@pytest.fixture(scope="module")
def pyproject_extras():
    source = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    return tomllib.loads(source)["project"]["optional-dependencies"]


def _pyproject_environment(platform, extra):
    environment = dict(PYPROJECT_PLATFORMS[platform])
    environment["python_full_version"] = environment["python_version"] + ".0"
    environment["extra"] = extra
    return environment


def _selected_packages(extras, extra, platform):
    environment = _pyproject_environment(platform, extra)
    return {
        requirement.name
        for declaration in extras[extra]
        for requirement in (Requirement(declaration),)
        if requirement.marker is None or requirement.marker.evaluate(environment)
    }


@pytest.mark.parametrize("platform", WHEEL_PLATFORMS)
@pytest.mark.parametrize(
    ("extra", "expected"),
    [
        ("llm", {"ctransformers", "llama-cpp-python", "huggingface-hub"}),
        ("mcp", {"mcp", "anyio"}),
        ("sync", {"cryptography"}),
    ],
)
def test_individual_extras_select_expected_packages(
    pyproject_extras, platform, extra, expected
):
    """Pin the package set for extras whose dependencies do not vary by OS."""
    assert _selected_packages(pyproject_extras, extra, platform) == expected


@pytest.mark.parametrize("platform", WHEEL_PLATFORMS)
def test_all_extra_matches_union_of_covered_extras(pyproject_extras, platform):
    """`all` must select the union of the per-extra package sets.

    The package sets matter, not marker string counts: `all` can keep selecting
    a package after its dedicated extra stops selecting it.
    """
    covered = ("llm", "embeddings", "mcp", "sync")
    expected = set()
    for extra in covered:
        expected.update(_selected_packages(pyproject_extras, extra, platform))
    assert _selected_packages(pyproject_extras, "all", platform) == expected


def test_lockfile_selected_packages_match_pyproject(pyproject_extras):
    """The lock carries the same selected package sets as pyproject.toml."""
    from packaging.markers import Marker

    lock = tomllib.loads((ROOT / "uv.lock").read_text(encoding="utf-8"))
    package = next(
        entry for entry in lock["package"] if entry["name"] == "mnemosyne-memory"
    )
    locked_extras = package["optional-dependencies"]
    for extra in ("llm", "embeddings", "mcp", "sync", "all"):
        for platform in PYPROJECT_PLATFORMS:
            environment = _pyproject_environment(platform, extra)
            locked = {
                entry["name"]
                for entry in locked_extras.get(extra, [])
                if entry.get("marker") is None
                or Marker(entry["marker"]).evaluate(environment)
            }
            assert locked == _selected_packages(pyproject_extras, extra, platform), (
                extra,
                platform,
            )


@pytest.mark.parametrize(
    "platform",
    ["android_arm64_py313", "freebsd_amd64_py312", "openbsd_amd64_py312"],
)
@pytest.mark.parametrize("extra", ["llm", "embeddings", "sync", "all"])
def test_wheel_dependent_extras_are_empty_on_other_systems(
    pyproject_extras, platform, extra
):
    """The platform_system allowlist excludes native-wheel extras there."""
    assert _selected_packages(pyproject_extras, extra, platform) == set()


@pytest.mark.parametrize(
    "platform",
    ["android_arm64_py313", "freebsd_amd64_py312", "openbsd_amd64_py312"],
)
def test_mcp_extra_stays_available_without_native_wheels(pyproject_extras, platform):
    """Only extras that require wheels are gated, not pure-Python ones."""
    assert _selected_packages(pyproject_extras, "mcp", platform) == {"mcp", "anyio"}
