"""The version string: from git when RayCrafter runs from a git checkout, else from metadata.

An editable install keeps the version setuptools-scm stamped when it was installed, and
``uv run`` does not re-stamp it, so the About box would show a stale number. In a checkout we
therefore ask git at runtime (``git describe``, turned into the string setuptools-scm would
give; ``tests/test_unit/test_version.py`` checks they agree). setuptools-scm itself is not
called: it is a dev dependency, costs more at import, and gives git 40 s per command. An
installed wheel has no ``.git`` beside the package and runs no subprocess. Nothing here raises,
and git gets ``GIT_TIMEOUT_S`` seconds at most.
"""

from __future__ import annotations

import datetime
import re
import subprocess
import tomllib
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

GIT_TIMEOUT_S = 2.0
DESCRIBE_ARGUMENTS = ("describe", "--tags", "--long", "--dirty", "--abbrev=9", "--match", "v[0-9]*")
# What `[tool.setuptools_scm]` gives by default: guess-next-dev + node-and-date.
_DESCRIBE = re.compile(
    r"^v?(?P<tag>\d+(?:\.\d+)*)-(?P<distance>\d+)-g(?P<node>[0-9a-f]+)(?P<dirty>-dirty)?$"
)


def checkout_root(package_dir: Path | None = None) -> Path | None:
    """The git work tree root holding this project's ``pyproject.toml``, or None.

    ``.git`` is a folder in a clone and a file in a ``git worktree``: either counts.
    """
    package_dir = package_dir or Path(__file__).resolve().parent
    root = package_dir.parent
    pyproject = root / "pyproject.toml"
    if not (root / ".git").exists() or not pyproject.is_file():
        return None
    try:
        name = tomllib.loads(pyproject.read_text(encoding="utf-8")).get("project", {}).get("name")
    except (OSError, ValueError):
        return None
    if str(name).lower() != "raycrafter":
        return None
    return root


def _git(root: Path, *args: str) -> str:
    done = subprocess.run(
        ["git", "-C", str(root), *args],
        capture_output=True,
        text=True,
        timeout=GIT_TIMEOUT_S,
        check=True,
        # No console window flashing up when the window is started on Windows.
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    return done.stdout.strip()


def version_from_describe(described: str, today: datetime.date | None = None) -> str | None:
    """Turn ``git describe --tags --long --dirty`` output into the setuptools-scm string.

    A dirty tree is stamped with today's date in UTC, as setuptools-scm does. Only a clean tree
    on a tag gives the tag itself: setuptools-scm counts a dirty tree on a tag as the next
    version's ``.dev0``, with the commit and the date.
    """
    match = _DESCRIBE.match(described)
    if match is None:
        return None
    tag, distance, dirty = match["tag"], int(match["distance"]), bool(match["dirty"])
    today = today or datetime.datetime.now(datetime.timezone.utc).date()
    date = today.strftime("d%Y%m%d")
    if distance == 0 and not dirty:
        return tag
    parts = tag.split(".")
    parts[-1] = str(int(parts[-1]) + 1)
    local = f"+g{match['node']}" + (f".{date}" if dirty else "")
    return f"{'.'.join(parts)}.dev{distance}{local}"


def _version_from_git(root: Path) -> str | None:
    try:
        return version_from_describe(_git(root, *DESCRIBE_ARGUMENTS))
    except Exception:  # no git, no tags, a timeout...
        return None


def _version_from_metadata() -> str | None:
    try:
        return version("raycrafter")
    except PackageNotFoundError:
        return None


def get_version(package_dir: Path | None = None) -> str | None:
    """The version for this run: git in a checkout, else installed metadata, else None."""
    try:
        root = checkout_root(package_dir)
        found = _version_from_git(root) if root is not None else None
    except Exception:
        found = None
    return found or _version_from_metadata()
