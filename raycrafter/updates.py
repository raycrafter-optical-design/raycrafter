"""Is there a newer RayCrafter, and how is it installed? Qt-free (#329).

``latest_release`` asks PyPI which version is newest. ``detect_install`` works out how this copy
was installed (``uv tool install``, ``uvx`` or pip), which decides the command that updates it.
``start_update_and_restart`` runs that command after the window has closed, then reopens
RayCrafter. A running program cannot replace its own files on Windows, so the update is done by a
small script that outlives the window: it waits for the process to end, upgrades, then restarts.
"""

from __future__ import annotations

import enum
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import urllib.request
from collections.abc import Mapping
from pathlib import Path

import raycrafter
from raycrafter._version import checkout_root

PACKAGE_NAME = "raycrafter"
PYPI_URL = f"https://pypi.org/pypi/{PACKAGE_NAME}/json"
RELEASES_URL = "https://github.com/raycrafter-optical-design/raycrafter/releases/tag/v{version}"
FETCH_TIMEOUT_S = 5.0
WINDOWS_NEW_CONSOLE = 0x10  # subprocess.CREATE_NEW_CONSOLE, which exists only on Windows
_RELEASE_VERSION = re.compile(r"^\d+(\.\d+)*$")


class InstallKind(enum.Enum):
    """How this copy of RayCrafter was installed."""

    UV_TOOL = "uv tool install"
    UVX = "uvx"
    PIP = "pip"


def is_release_build(version: str | None = None) -> bool:
    """True for an installed release such as ``0.0.12``.

    A git checkout, an editable install and a development build (``0.0.12.dev3+g1a2b3c``) are
    not: they are never told to update.
    """
    version = raycrafter.__version__ if version is None else version
    return bool(_RELEASE_VERSION.match(version)) and checkout_root() is None


def short_version(version: str) -> str:
    """``version`` without the git hash and date a development build carries after the ``+``:
    ``0.0.11.dev148+g507bfcf11.d20261209`` is shown as ``0.0.11.dev148``. A release is unchanged."""
    return version.split("+")[0]


def release_tuple(version: str) -> tuple[int, ...] | None:
    """``"0.0.12"`` as ``(0, 0, 12)``; None for anything that is not a plain release number."""
    if not _RELEASE_VERSION.match(version):
        return None
    return tuple(int(part) for part in version.split("."))


def is_newer(latest: str, installed: str) -> bool:
    """True when ``latest`` is a later release than ``installed`` (False if either is odd)."""
    latest_numbers, installed_numbers = release_tuple(latest), release_tuple(installed)
    if latest_numbers is None or installed_numbers is None:
        return False
    return latest_numbers > installed_numbers


def release_notes_url(version: str) -> str:
    """The GitHub release page of ``version``, which holds its release notes."""
    return RELEASES_URL.format(version=version)


def latest_release(timeout_s: float = FETCH_TIMEOUT_S) -> str | None:
    """The newest release on PyPI, or None when PyPI cannot be reached or answers oddly.

    PyPI's "latest" skips pre-releases and yanked releases. Never raises: no network is normal.
    """
    try:
        with urllib.request.urlopen(PYPI_URL, timeout=timeout_s) as response:  # noqa: S310
            version = json.load(response)["info"]["version"]
    except (OSError, ValueError, KeyError, TypeError):
        return None
    return version if isinstance(version, str) else None


def detect_install(
    prefix: str | None = None, environment: Mapping[str, str] | None = None
) -> InstallKind:
    """How this copy was installed, from where its Python environment lives.

    ``uv tool install`` keeps one environment per tool in ``.../uv/tools/raycrafter`` (or in
    ``$UV_TOOL_DIR``), ``uvx`` runs from uv's cache; anything else is taken to be pip's.
    """
    path = Path(sys.prefix if prefix is None else prefix)
    environment = os.environ if environment is None else environment
    tool_dir = environment.get("UV_TOOL_DIR")
    if path.name.lower() == PACKAGE_NAME:
        if tool_dir and path.parent == Path(tool_dir):
            return InstallKind.UV_TOOL
        if path.parent.name.lower() == "tools" and path.parent.parent.name.lower() == "uv":
            return InstallKind.UV_TOOL
    if any(part.startswith(("archive-v", "environments-v")) for part in path.parts):
        return InstallKind.UVX
    return InstallKind.PIP


def upgrade_command(kind: InstallKind) -> list[str] | None:
    """The command that updates RayCrafter, or None when it cannot be run from here.

    ``uvx`` has no installed copy to update, and a uv tool install needs ``uv`` on the PATH.
    """
    if kind is InstallKind.UV_TOOL:
        uv = shutil.which("uv")
        return [uv, "tool", "upgrade", PACKAGE_NAME] if uv else None
    if kind is InstallKind.PIP:
        return [sys.executable, "-m", "pip", "install", "--upgrade", PACKAGE_NAME]
    return None


def manual_update_text(kind: InstallKind) -> str:
    """The command to type to update, for the user to run when the button cannot."""
    if kind is InstallKind.UV_TOOL:
        return "uv tool upgrade raycrafter"
    if kind is InstallKind.UVX:
        return "uvx --refresh raycrafter"
    return "pip install --upgrade raycrafter"


def update_script(
    upgrade: list[str], relaunch: list[str], process_id: int, windows: bool
) -> tuple[str, str]:
    """The script (its file suffix and text) that waits for ``process_id`` to end, runs
    ``upgrade`` and then ``relaunch``. A failed upgrade is left on screen until a key is pressed.
    """
    if windows:
        upgrade_text = subprocess.list2cmdline(upgrade)
        relaunch_text = subprocess.list2cmdline(relaunch)
        lines = [
            "@echo off",
            "echo Updating RayCrafter. Please wait...",
            ":wait",
            f'tasklist /FI "PID eq {process_id}" 2>NUL | find "{process_id}" >NUL',
            "if not errorlevel 1 (",
            "  timeout /t 1 /nobreak >NUL",
            "  goto wait",
            ")",
            upgrade_text,
            "if errorlevel 1 (",
            "  echo.",
            "  echo The update failed. Close RayCrafter and try again from a terminal.",
            "  pause",
            "  exit /b 1",
            ")",
            f'start "RayCrafter" {relaunch_text}',
        ]
        return ".bat", "\r\n".join(lines) + "\r\n"
    lines = [
        "#!/bin/sh",
        'echo "Updating RayCrafter. Please wait..."',
        f"while kill -0 {process_id} 2>/dev/null; do sleep 1; done",
        shlex.join(upgrade),
        "if [ $? -ne 0 ]; then",
        '  echo "The update failed. Press Enter to close."',
        "  read _",
        "  exit 1",
        "fi",
        f"exec {shlex.join(relaunch)}",
    ]
    return ".sh", "\n".join(lines) + "\n"


def start_update_and_restart(kind: InstallKind) -> bool:
    """Start the script that updates RayCrafter once this process has ended, then reopens it.

    Returns False, and starts nothing, when this installation has no command to run. The
    caller closes the window straight afterwards. On Windows the script gets a console window,
    so the user can see the update going.
    """
    upgrade = upgrade_command(kind)
    if upgrade is None:
        return False
    windows = sys.platform == "win32"
    relaunch = [sys.executable, "-m", PACKAGE_NAME]
    suffix, text = update_script(upgrade, relaunch, os.getpid(), windows)
    handle, name = tempfile.mkstemp(prefix="raycrafter_update_", suffix=suffix)
    with os.fdopen(handle, "w", newline="") as script_file:
        script_file.write(text)
    if windows:
        subprocess.Popen(["cmd.exe", "/c", name], creationflags=WINDOWS_NEW_CONSOLE)  # noqa: S603
    else:
        subprocess.Popen(["/bin/sh", name], start_new_session=True)  # noqa: S603
    return True
