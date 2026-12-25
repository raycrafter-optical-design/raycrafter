"""Is there a newer RayCrafter, and how is it installed? Qt-free (#329).

``latest_release`` asks PyPI which version is newest. ``detect_install`` works out how this copy
was installed (``uv tool install``, ``uvx`` or pip), which decides the command that updates it.
``run_and_restart`` runs such a command (the update, or the install of the optional CAD library)
after the window has closed, then reopens RayCrafter. A running program cannot replace its own
files on Windows, so this is done by a small script that outlives the window: it waits for the
process to end, runs the command, then restarts.
"""

from __future__ import annotations

import enum
import http.client
import importlib.util
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import urllib.error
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
UPDATE_LOG = Path(tempfile.gettempdir()) / "raycrafter_update.log"  # the POSIX script's output
FAILED_ENVIRONMENT = "RAYCRAFTER_UPDATE_FAILED"  # set, to the log, when RayCrafter is reopened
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
    except urllib.error.HTTPError as error:
        error.close()  # the error is also the server's reply
        return None
    except (OSError, http.client.HTTPException, ValueError, KeyError, TypeError):
        return None
    return version if isinstance(version, str) else None


def detect_install(
    prefix: str | None = None, environment: Mapping[str, str] | None = None
) -> InstallKind:
    """How this copy was installed, from where its Python environment lives.

    ``uv tool install`` keeps one environment per tool, with a ``uv-receipt.toml`` in it, in
    ``.../uv/tools/raycrafter`` (``%APPDATA%\\uv\\data\\tools\\raycrafter`` on Windows) or in
    ``$UV_TOOL_DIR``; ``uvx`` runs from uv's cache; anything else is taken to be pip's.
    """
    path = Path(sys.prefix if prefix is None else prefix)
    environment = os.environ if environment is None else environment
    tool_dir = environment.get("UV_TOOL_DIR")
    if (path / "uv-receipt.toml").is_file():
        return InstallKind.UV_TOOL
    if path.name.lower() == PACKAGE_NAME:
        if tool_dir and path.parent == Path(tool_dir):
            return InstallKind.UV_TOOL
        above = [each.name.lower() for each in path.parents[1:3]]
        if path.parent.name.lower() == "tools" and (above[:1] == ["uv"] or above == ["data", "uv"]):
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
        # Not ``uv tool upgrade``: it keeps the receipt's requirement, and the CAD install used
        # to pin ``raycrafter[cad]==<version>``, so that "upgrade" reinstalled the same version.
        return (
            [uv, "tool", "install", "--force", "--upgrade", _receipt_requirement()] if uv else None
        )
    if kind is InstallKind.PIP:
        return _pip_install(["--upgrade", PACKAGE_NAME])
    return None


def _receipt_requirement() -> str:
    """``raycrafter`` with the extras this uv tool install has (from its ``uv-receipt.toml``),
    and no version pin."""
    try:
        import tomllib

        receipt = tomllib.loads((Path(sys.prefix) / "uv-receipt.toml").read_text("utf-8"))
        for each in receipt["tool"]["requirements"]:
            if each.get("name") == PACKAGE_NAME and each.get("extras"):
                return f"{PACKAGE_NAME}[{','.join(each['extras'])}]"
    except (OSError, ValueError, KeyError, TypeError):
        pass
    return PACKAGE_NAME


def _pip_install(arguments: list[str]) -> list[str] | None:
    """``pip install`` into this Python, or ``uv pip install`` when it has no pip (a venv made
    by uv); None when neither can be run."""
    if importlib.util.find_spec("pip") is not None:
        return [sys.executable, "-m", "pip", "install", *arguments]
    uv = shutil.which("uv")
    return [uv, "pip", "install", "--python", sys.executable, *arguments] if uv else None


def manual_update_text(kind: InstallKind) -> str:
    """The command to type to update, for the user to run when the button cannot."""
    if kind is InstallKind.UV_TOOL:
        return "uv tool upgrade raycrafter"
    if kind is InstallKind.UVX:
        return "uvx --refresh raycrafter"
    return "pip install --upgrade raycrafter"


CAD_REQUIREMENT = f"{PACKAGE_NAME}[cad]"


def _cad_requirement() -> str:
    """The CAD extra at this copy's version, so adding it does not also update RayCrafter."""
    return f"{CAD_REQUIREMENT}=={raycrafter.__version__}"


def _cad_tool_requirement() -> str:
    """For ``uv tool install``, which records it in the receipt: unpinned, so updates still work."""
    return f"{CAD_REQUIREMENT}>={raycrafter.__version__}"


def cad_install_command(kind: InstallKind) -> list[str] | None:
    """The command that installs the optional CAD library, or None when it cannot be run from
    here: ``uvx`` has no installed copy, ``uv`` may be off the PATH, and a development build
    (a checkout) is not installed from PyPI at all.

    A uv tool install is redone with the extra, which also keeps it for later updates.
    """
    if not is_release_build():
        return None
    if kind is InstallKind.UV_TOOL:
        uv = shutil.which("uv")
        return [uv, "tool", "install", "--force", _cad_tool_requirement()] if uv else None
    if kind is InstallKind.PIP:
        return _pip_install([_cad_requirement()])
    return None


def cad_install_text(kind: InstallKind) -> str:
    """The command to type to install the CAD library, for when the window cannot run it."""
    if kind is InstallKind.UV_TOOL:
        return f'uv tool install --force "{CAD_REQUIREMENT}"'
    if kind is InstallKind.UVX:
        return f'uvx --from "{CAD_REQUIREMENT}" raycrafter'
    return f'pip install "{CAD_REQUIREMENT}"'


def update_script(
    command: list[str], relaunch: list[str], process_id: int, windows: bool, task: str
) -> tuple[str, str]:
    """The script (its file suffix and text) that waits for ``process_id`` to end, runs
    ``command`` and then ``relaunch``. ``task`` names the job for the user ("Updating
    RayCrafter"). On Windows a failure is left in the script's console until a key is pressed.
    Elsewhere the script has no window of its own, so its output goes to ``UPDATE_LOG`` and on a
    failure RayCrafter is reopened all the same, with ``FAILED_ENVIRONMENT`` naming the log
    (the window then says so). The POSIX script deletes itself.
    """
    if windows:
        upgrade_text = subprocess.list2cmdline(command)
        relaunch_text = subprocess.list2cmdline(relaunch)
        lines = [
            "@echo off",
            f"echo {task}. Please wait...",
            ":wait",
            f'tasklist /FI "PID eq {process_id}" 2>NUL | find "{process_id}" >NUL',
            "if not errorlevel 1 (",
            "  timeout /t 1 /nobreak >NUL",
            "  goto wait",
            ")",
            upgrade_text,
            "if errorlevel 1 (",
            "  echo.",
            "  echo That failed. Close RayCrafter and try again from a terminal.",
            "  pause",
            "  exit /b 1",
            ")",
            f'start "RayCrafter" {relaunch_text}',
        ]
        return ".bat", "\r\n".join(lines) + "\r\n"
    log = shlex.quote(str(UPDATE_LOG))
    lines = [
        "#!/bin/sh",
        'rm -f "$0"',
        f'echo "{task}. Please wait..."',
        f"while kill -0 {process_id} 2>/dev/null; do sleep 1; done",
        f"{shlex.join(command)} > {log} 2>&1",
        "if [ $? -ne 0 ]; then",
        f"  {FAILED_ENVIRONMENT}={log} exec {shlex.join(relaunch)}",
        "fi",
        f"exec {shlex.join(relaunch)}",
    ]
    return ".sh", "\n".join(lines) + "\n"


def run_and_restart(command: list[str] | None, task: str) -> bool:
    """Start the script that runs ``command`` once this process has ended, then reopens RayCrafter.

    Returns False, and starts nothing, when ``command`` is None (this installation has none to
    run). The caller closes the window straight afterwards. On Windows the script gets a console
    window, so the user can see it going.
    """
    if command is None:
        return False
    windows = sys.platform == "win32"
    relaunch = [sys.executable, "-m", PACKAGE_NAME]
    suffix, text = update_script(command, relaunch, os.getpid(), windows, task)
    handle, name = tempfile.mkstemp(prefix="raycrafter_update_", suffix=suffix)
    with os.fdopen(handle, "w", newline="") as script_file:
        script_file.write(text)
    if windows:
        subprocess.Popen(["cmd.exe", "/c", name], creationflags=WINDOWS_NEW_CONSOLE)  # noqa: S603
    else:
        subprocess.Popen(["/bin/sh", name], start_new_session=True)  # noqa: S603
    return True
