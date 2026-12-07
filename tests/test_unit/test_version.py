"""``raycrafter.__version__`` comes from git in a checkout and from metadata otherwise."""

import datetime
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from raycrafter import _version

REPO = Path(__file__).resolve().parents[2]
needs_checkout = pytest.mark.skipif(
    _version.checkout_root() is None, reason="not running from a git checkout"
)


@needs_checkout
def test_checkout_version_equals_setuptools_scm_command():
    scm = subprocess.run(
        [sys.executable, "-m", "setuptools_scm"], cwd=REPO, capture_output=True, text=True
    )
    if scm.returncode != 0:
        pytest.skip("setuptools-scm not installed")
    assert _version.get_version() == scm.stdout.strip()


@needs_checkout
@pytest.mark.skipif(shutil.which("git") is None, reason="needs git")
def test_git_describe_equals_setuptools_scm():
    scm = pytest.importorskip("setuptools_scm")
    root = _version.checkout_root()
    try:
        described = _version._git(root, *_version.DESCRIBE_ARGUMENTS)
    except subprocess.CalledProcessError:
        # CI's checkout is shallow and fetches no tags, so there is nothing to describe.
        pytest.skip("no v* tag in this checkout (a shallow clone without tags)")
    assert _version.version_from_describe(described) == scm.get_version(root=str(root))


@pytest.mark.skipif(shutil.which("git") is None, reason="needs git")
def test_every_kind_of_checkout_agrees_with_setuptools_scm(tmp_path):
    """On a tag, after it, and each clean or dirty: as at release time, when the tree sits on
    the new tag (a dirty tree there is not the release)."""
    scm = pytest.importorskip("setuptools_scm")

    def git(*args: str) -> None:
        subprocess.run(["git", "-C", str(tmp_path), *args], check=True, capture_output=True)

    def both() -> tuple[str | None, str]:
        described = _version._git(tmp_path, *_version.DESCRIBE_ARGUMENTS)
        return _version.version_from_describe(described), scm.get_version(root=str(tmp_path))

    (tmp_path / "pyproject.toml").write_text('[project]\nname = "RayCrafter"\n')
    git("init", "-q")
    git("add", "pyproject.toml")
    git("-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "-m", "one")
    git("tag", "v1.2.3")
    ours, theirs = both()
    assert ours == theirs == "1.2.3"
    (tmp_path / "pyproject.toml").write_text('[project]\nname = "RayCrafter"\n# dirty\n')
    ours, theirs = both()
    assert ours == theirs and theirs.startswith("1.2.4.dev0+g")
    git("-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "-am", "two")
    ours, theirs = both()
    assert ours == theirs and theirs.startswith("1.2.4.dev1+g")


def test_describe_parsing():
    day = datetime.date(2026, 12, 6)
    assert _version.version_from_describe("v0.0.10-26-ge472f74d9", day) == "0.0.11.dev26+ge472f74d9"
    assert (
        _version.version_from_describe("v0.0.10-3-gabc123456-dirty", day)
        == "0.0.11.dev3+gabc123456.d20261206"
    )
    assert _version.version_from_describe("v0.0.10-0-gabc123456", day) == "0.0.10"
    # setuptools-scm's "exact" needs a clean tree: a dirty one on the tag is the next .dev0.
    assert (
        _version.version_from_describe("v0.0.10-0-gabc123456-dirty", day)
        == "0.0.11.dev0+gabc123456.d20261206"
    )
    assert _version.version_from_describe("nonsense") is None


def test_no_git_directory_falls_back_to_metadata_without_running_git(tmp_path, monkeypatch):
    package = tmp_path / "raycrafter"
    package.mkdir()
    (tmp_path / "pyproject.toml").write_text('[project]\nname = "RayCrafter"\n')  # but no .git
    monkeypatch.setattr(_version.subprocess, "run", pytest.fail)
    monkeypatch.setattr(_version, "version", lambda name: "9.9.9")
    assert _version.get_version(package) == "9.9.9"


@pytest.mark.skipif(shutil.which("git") is None, reason="needs git")
def test_a_checkout_without_tags_falls_back_to_metadata(tmp_path, monkeypatch):
    """A clone with no tags (CI's shallow checkout) has nothing for ``git describe``."""
    package = tmp_path / "raycrafter"
    package.mkdir()
    (tmp_path / "pyproject.toml").write_text('[project]\nname = "RayCrafter"\n')
    for args in (["init", "-q"], ["add", "pyproject.toml"]):
        subprocess.run(["git", "-C", str(tmp_path), *args], check=True, capture_output=True)
    commit = ["-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "-m", "one"]
    subprocess.run(["git", "-C", str(tmp_path), *commit], check=True, capture_output=True)
    monkeypatch.setattr(_version, "version", lambda name: "9.9.9")
    assert _version._version_from_git(tmp_path) is None
    assert _version.get_version(package) == "9.9.9"


def test_other_project_checkout_is_ignored(tmp_path):
    package = tmp_path / "raycrafter"
    package.mkdir()
    (tmp_path / ".git").mkdir()
    (tmp_path / "pyproject.toml").write_text('[project]\nname = "something-else"\n')
    assert _version.checkout_root(package) is None


def test_failing_git_falls_back_to_metadata(tmp_path, monkeypatch):
    package = tmp_path / "raycrafter"
    package.mkdir()
    (tmp_path / ".git").mkdir()
    (tmp_path / "pyproject.toml").write_text('[project]\nname = "RayCrafter"\n')

    def boom(*args, **kwargs):
        raise subprocess.TimeoutExpired("git", 2)

    monkeypatch.setattr(_version.subprocess, "run", boom)
    monkeypatch.setattr(_version, "version", lambda name: "9.9.9")
    assert _version.get_version(package) == "9.9.9"


def test_everything_failing_gives_none(tmp_path, monkeypatch):
    def not_installed(name):
        raise _version.PackageNotFoundError(name)

    monkeypatch.setattr(_version, "version", not_installed)
    assert _version.get_version(tmp_path / "raycrafter") is None


def test_import_does_not_load_setuptools_scm():
    """setuptools-scm is a dev dependency (and slow to ask): the version never needs it."""
    loaded = subprocess.run(
        [sys.executable, "-c", "import sys, raycrafter; print('setuptools_scm' in sys.modules)"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert loaded.stdout.strip() == "False"


@needs_checkout
@pytest.mark.skipif(shutil.which("git") is None, reason="needs git")
def test_no_module_of_the_package_is_ignored_by_git():
    """A module git ignores is missing from every clone (``_version.py`` once was, by an old
    ``.gitignore`` line for setuptools-scm's version file)."""
    modules = [str(path.relative_to(REPO)) for path in (REPO / "raycrafter").rglob("*.py")]
    ignored = subprocess.run(
        ["git", "-C", str(REPO), "check-ignore", "--no-index", *modules],
        capture_output=True,
        text=True,
    )
    assert ignored.stdout.split() == []
