"""Check the effective optional-dependency graph in both packaging paths.

Two things are pinned here. The onnxruntime split is unchanged: macOS x86_64
stops below 1.24 below Python 3.14, because Microsoft publishes no wheel for it
after 1.23.2, and 3.14 has no FastEmbed wheel for that machine either. What is
new is an operating-system allowlist on every package that needs a native
wheel, plus the OpenBSD exclusions where no PyPI build exists.

The allowlist is a policy, not a promise: saying "Linux, Darwin, Windows" does
not mean every interpreter, ABI and architecture on those systems has a wheel.
"""

import ast
from pathlib import Path

import pytest
from packaging.markers import Marker
from packaging.requirements import Requirement

try:
    import tomllib
except ModuleNotFoundError:
    import tomli as tomllib


ROOT = Path(__file__).resolve().parents[1]
WHEEL_SYSTEMS = ("Linux", "Darwin", "Windows")

PLATFORMS = {
    "linux": {
        "sys_platform": "linux",
        "platform_machine": "x86_64",
        "platform_system": "Linux",
        "python_version": "3.12",
    },
    "macos_intel": {
        "sys_platform": "darwin",
        "platform_machine": "x86_64",
        "platform_system": "Darwin",
        "python_version": "3.14",
    },
    "macos_arm": {
        "sys_platform": "darwin",
        "platform_machine": "arm64",
        "platform_system": "Darwin",
        "python_version": "3.14",
    },
    "windows": {
        "sys_platform": "win32",
        "platform_machine": "AMD64",
        "platform_system": "Windows",
        "python_version": "3.12",
    },
    "linux_aarch64": {
        "sys_platform": "linux",
        "platform_machine": "aarch64",
        "platform_system": "Linux",
        "python_version": "3.14",
    },
    "freebsd": {
        "sys_platform": "freebsd14",
        "platform_machine": "amd64",
        "platform_system": "FreeBSD",
        "python_version": "3.12",
    },
    "linux310": {
        "sys_platform": "linux",
        "platform_machine": "x86_64",
        "platform_system": "Linux",
        "python_version": "3.10",
    },
    "linux313": {
        "sys_platform": "linux",
        "platform_machine": "x86_64",
        "platform_system": "Linux",
        "python_version": "3.13",
    },
    "macos_intel313": {
        "sys_platform": "darwin",
        "platform_machine": "x86_64",
        "platform_system": "Darwin",
        "python_version": "3.13",
    },
    "openbsd": {
        "sys_platform": "openbsd8",
        "platform_machine": "amd64",
        "platform_system": "OpenBSD",
        "python_version": "3.12",
    },
}

LLM = frozenset({"ctransformers", "llama-cpp-python", "huggingface-hub"})
EMBEDDINGS = frozenset({"fastembed", "onnxruntime", "sqlite-vec"})
ALL_PACKAGES = LLM | EMBEDDINGS | {"mcp", "anyio", "cryptography"}

# What each extra selects on each platform. Written out rather than derived, so
# the intent is visible when a marker changes.
MCP = frozenset({"mcp", "anyio"})
NONE = frozenset()

EXPECTED = {
    "llm": {
        "linux": LLM,
        "macos_intel": LLM,
        "macos_arm": LLM,
        "windows": LLM,
        "linux_aarch64": LLM,
        "linux310": LLM,
        "linux313": LLM,
        "macos_intel313": LLM,
        "freebsd": NONE,
        "openbsd": NONE,
    },
    "embeddings": {
        "linux": EMBEDDINGS,
        "macos_intel": frozenset({"sqlite-vec"}),
        "macos_arm": EMBEDDINGS,
        "windows": EMBEDDINGS,
        "linux_aarch64": EMBEDDINGS,
        "linux310": EMBEDDINGS,
        "linux313": EMBEDDINGS,
        "macos_intel313": EMBEDDINGS,
        "freebsd": NONE,
        "openbsd": NONE,
    },
    "mcp": dict.fromkeys(PLATFORMS, MCP),
    "sync": {
        "linux": frozenset({"cryptography"}),
        "macos_intel": frozenset({"cryptography"}),
        "macos_arm": frozenset({"cryptography"}),
        "windows": frozenset({"cryptography"}),
        "linux_aarch64": frozenset({"cryptography"}),
        "linux310": frozenset({"cryptography"}),
        "linux313": frozenset({"cryptography"}),
        "macos_intel313": frozenset({"cryptography"}),
        "freebsd": NONE,
        "openbsd": NONE,
    },
    "all": {
        "linux": ALL_PACKAGES,
        "macos_intel": ALL_PACKAGES - {"fastembed", "onnxruntime"},
        "macos_arm": ALL_PACKAGES,
        "windows": ALL_PACKAGES,
        "linux_aarch64": ALL_PACKAGES,
        "linux310": ALL_PACKAGES,
        "linux313": ALL_PACKAGES,
        "macos_intel313": ALL_PACKAGES,
        "freebsd": NONE,
        "openbsd": NONE,
    },
}

COVERED_EXTRAS = ("llm", "embeddings", "mcp", "sync", "all")


def _extras_from(path: Path) -> dict[str, list[str]]:
    source = path.read_text(encoding="utf-8")
    if path.name == "pyproject.toml":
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


@pytest.fixture(params=["pyproject.toml", "setup.py"])
def extras(request):
    return _extras_from(ROOT / request.param)


def _environment(platform: str, extra: str) -> dict[str, str]:
    environment = dict(PLATFORMS[platform])
    environment["python_full_version"] = PLATFORMS[platform]["python_version"] + ".0"
    environment["extra"] = extra
    return environment


def _manifest_specifiers(requirements, platform: str, extra: str, name: str) -> list:
    environment = _environment(platform, extra)
    found = []
    for declaration in map(Requirement, requirements):
        if declaration.name != name:
            continue
        if declaration.marker is None or declaration.marker.evaluate(environment):
            found.append(declaration.specifier)
    return found


def _selected(requirements, platform: str, extra: str) -> set[str]:
    environment = _environment(platform, extra)
    return {
        requirement.name
        for requirement in map(Requirement, requirements)
        if requirement.marker is None or requirement.marker.evaluate(environment)
    }


@pytest.mark.parametrize(
    ("platform", "python_version", "expected_ort"),
    [
        ("macos_intel", "3.10", ">=1.21.0,<1.24"),
        ("macos_intel", "3.13", ">=1.21.0,<1.24"),
        ("macos_intel", "3.14", None),
        ("macos_arm", "3.14", ">=1.21.0"),
        ("linux", "3.11", ">=1.21.0"),
        ("linux_aarch64", "3.14", ">=1.21.0"),
        ("windows", "3.14", ">=1.21.0"),
        ("freebsd", "3.12", None),
        ("openbsd", "3.12", None),
    ],
)
@pytest.mark.parametrize("extra", ["embeddings", "all"])
def test_effective_embedding_requirements(
    extras, extra, platform, python_version, expected_ort
):
    """Keep the floor, the Intel wheel exception and the OS allowlist together."""
    environment = dict(PLATFORMS[platform])
    environment["python_version"] = python_version
    environment["python_full_version"] = f"{python_version}.0"
    environment["extra"] = extra
    active = []
    for declaration in extras[extra]:
        requirement = Requirement(declaration)
        if requirement.marker is None or requirement.marker.evaluate(environment):
            active.append(requirement)
    ort = [req for req in active if req.name == "onnxruntime"]
    fastembed = [req for req in active if req.name == "fastembed"]
    if expected_ort is None:
        assert not ort
        assert not fastembed
    else:
        assert len(fastembed) == 1
        assert len(ort) == 1
        assert ort[0].specifier == Requirement(f"onnxruntime{expected_ort}").specifier


def test_every_extra_selects_the_expected_packages_on_every_platform(extras):
    """Pin membership per extra per platform, in both manifests.

    A file-wide count of marker strings passes when one extra keeps a package
    another extra drops, which is how `all` kept selecting FastEmbed after it
    left `embeddings`. The assertion is therefore on the selected set.
    """
    for extra in COVERED_EXTRAS:
        for platform in PLATFORMS:
            assert _selected(extras[extra], platform, extra) == set(
                EXPECTED[extra][platform]
            ), (extra, platform)


def test_both_manifests_declare_the_same_graph():
    """pyproject.toml is authoritative; setup.py must not drift behind it."""
    pyproject = _extras_from(ROOT / "pyproject.toml")
    setup_py = _extras_from(ROOT / "setup.py")
    assert sorted(setup_py) == sorted(pyproject)
    for extra in pyproject:
        assert sorted(setup_py[extra]) == sorted(pyproject[extra]), extra


def test_openbsd_all_is_the_lexical_core(extras):
    """`[all]` on OpenBSD must be a core install, with no transitive surprise.

    mcp requires pyjwt[crypto], which requires cryptography, which PyPI has no
    wheel for on OpenBSD. Leaving mcp in `all` would therefore pull a source
    build even though every direct native marker is correct.
    """
    assert _selected(extras["all"], "openbsd", "all") == set()
    assert _selected(extras["llm"], "openbsd", "llm") == set()
    assert _selected(extras["embeddings"], "openbsd", "embeddings") == set()


def test_mcp_stays_available_as_an_explicit_openbsd_request(extras):
    """`[mcp]` names mcp on OpenBSD; it resolves once cryptography comes from ports."""
    assert _selected(extras["mcp"], "openbsd", "mcp") == {"mcp", "anyio"}


def test_cryptography_is_not_selected_on_openbsd(extras):
    """The sync extra and `all` must not ask PyPI for a build OpenBSD cannot make."""
    for extra in ("sync", "all"):
        assert "cryptography" not in _selected(extras[extra], "openbsd", extra)
        assert "cryptography" in _selected(extras[extra], "linux", extra)


def test_lockfile_selects_what_the_manifests_select(extras):
    """A frozen install reads uv.lock, so the lock has to carry the same graph.

    uv keeps a resolved entry with its environment markers instead of deleting
    it. Each platform is evaluated, and a locked version has to satisfy the
    specifier the same manifest activates for it.
    """
    from packaging.version import Version

    lock = tomllib.loads((ROOT / "uv.lock").read_text(encoding="utf-8"))
    package = next(
        entry for entry in lock["package"] if entry["name"] == "mnemosyne-memory"
    )
    optional = package["optional-dependencies"]
    resolved = {}
    for entry in lock["package"]:
        if "version" in entry:
            resolved.setdefault(entry["name"], set()).add(entry["version"])
    for extra in COVERED_EXTRAS:
        for platform in PLATFORMS:
            environment = _environment(platform, extra)
            active = [
                entry
                for entry in optional.get(extra, [])
                if entry.get("marker") is None
                or Marker(entry["marker"]).evaluate(environment)
            ]
            assert {entry["name"] for entry in active} == set(
                EXPECTED[extra][platform]
            ), (extra, platform)
            if "onnxruntime" in EXPECTED[extra][platform]:
                assert [entry["name"] for entry in active].count("onnxruntime") == 1
            for entry in active:
                if "version" in entry:
                    version = entry["version"]
                else:
                    candidates = resolved.get(entry["name"], set())
                    assert len(candidates) == 1, (entry["name"], candidates)
                    version = next(iter(candidates))
                specifiers = _manifest_specifiers(
                    extras[extra], platform, extra, entry["name"]
                )
                assert len(specifiers) == 1, (extra, platform, entry["name"])
                assert specifiers[0].contains(Version(version)), (
                    extra,
                    platform,
                    entry["name"],
                    version,
                )

