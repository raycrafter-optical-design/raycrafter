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
def test_git_describe_fallback_equals_setuptools_scm():
    scm = pytest.importorskip("setuptools_scm")
    root = _version.checkout_root()
    described = _version._git(
        root, "describe", "--tags", "--long", "--dirty", "--abbrev=9", "--match", "v[0-9]*"
    )
    assert _version.version_from_describe(described) == scm.get_version(root=str(root))


def test_describe_parsing():
    day = datetime.date(2026, 12, 6)
    assert _version.version_from_describe("v0.0.10-26-ge472f74d9", day) == "0.0.11.dev26+ge472f74d9"
    assert (
        _version.version_from_describe("v0.0.10-3-gabc123456-dirty", day)
        == "0.0.11.dev3+gabc123456.d20261206"
    )
    assert _version.version_from_describe("v0.0.10-0-gabc123456", day) == "0.0.10"
    assert _version.version_from_describe("v0.0.10-0-gabc123456-dirty", day) == "0.0.10+d20261206"
    assert _version.version_from_describe("nonsense") is None


def test_no_git_directory_falls_back_to_metadata_without_running_git(tmp_path, monkeypatch):
    package = tmp_path / "raycrafter"
    package.mkdir()
    (tmp_path / "pyproject.toml").write_text('[project]\nname = "RayCrafter"\n')  # but no .git
    monkeypatch.setattr(_version.subprocess, "run", pytest.fail)
    monkeypatch.setattr(_version, "version", lambda name: "9.9.9")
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
    monkeypatch.setitem(sys.modules, "setuptools_scm", None)  # make the import fail too
    monkeypatch.setattr(_version, "version", lambda name: "9.9.9")
    assert _version.get_version(package) == "9.9.9"


def test_everything_failing_gives_none(tmp_path, monkeypatch):
    def not_installed(name):
        raise _version.PackageNotFoundError(name)

    monkeypatch.setattr(_version, "version", not_installed)
    assert _version.get_version(tmp_path / "raycrafter") is None
