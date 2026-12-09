"""Desktop and Start-menu shortcuts for RayCrafter on Windows (#329). Qt-free.

``create_shortcuts`` makes two ``.lnk`` files with PowerShell's ``WScript.Shell`` (nothing to
install). They start ``pythonw -m raycrafter`` from the Python environment RayCrafter is running
in, so they work for a uv tool install and for pip, and no console window stays open (the
output goes to a log file: ``raycrafter.gui.app.log_without_console``). The folders are asked of
Windows, since the desktop is often redirected (OneDrive).
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

SHORTCUT_NAME = "RayCrafter"
ICON_FOLDER = Path.home() / ".raycrafter"
ICON_FILE = ICON_FOLDER / "raycrafter.ico"
NO_WINDOW = 0x08000000  # subprocess.CREATE_NO_WINDOW, which exists only on Windows
TIMEOUT_S = 30

# The values arrive in environment variables, so no quoting of paths is needed.
POWERSHELL_SCRIPT = """
$ErrorActionPreference = 'Stop'
$shell = New-Object -ComObject WScript.Shell
foreach ($folder in 'Desktop', 'Programs') {
    $path = Join-Path ([Environment]::GetFolderPath($folder)) ($env:RAYCRAFTER_NAME + '.lnk')
    $link = $shell.CreateShortcut($path)
    $link.TargetPath = $env:RAYCRAFTER_TARGET
    $link.Arguments = $env:RAYCRAFTER_ARGUMENTS
    $link.IconLocation = $env:RAYCRAFTER_ICON
    $link.WorkingDirectory = $env:USERPROFILE
    $link.Description = 'RayCrafter: lens-level optical design'
    $link.Save()
    Write-Output $path
}
"""


class ShortcutError(RuntimeError):
    """The shortcuts could not be made; the message says why."""


def shortcut_target() -> tuple[str, str]:
    """The program and arguments a shortcut runs: this environment's ``pythonw -m raycrafter``
    (``python`` if there is no ``pythonw``)."""
    windowless = Path(sys.executable).with_name("pythonw.exe")
    program = windowless if windowless.exists() else Path(sys.executable)
    return str(program), "-m raycrafter"


def create_shortcuts(icon_file: Path = ICON_FILE) -> list[str]:
    """Make the desktop and Start-menu shortcuts (replacing earlier ones); return their paths.

    Raises
    ------
    ShortcutError
        Not on Windows, or PowerShell failed.
    """
    if sys.platform != "win32":
        raise ShortcutError("Shortcuts can only be made on Windows.")
    program, arguments = shortcut_target()
    environment = {
        **os.environ,
        "RAYCRAFTER_NAME": SHORTCUT_NAME,
        "RAYCRAFTER_TARGET": program,
        "RAYCRAFTER_ARGUMENTS": arguments,
        "RAYCRAFTER_ICON": str(icon_file),
    }
    try:
        result = subprocess.run(  # noqa: S603
            ["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", POWERSHELL_SCRIPT],
            env=environment,
            capture_output=True,
            text=True,
            timeout=TIMEOUT_S,
            creationflags=NO_WINDOW,
        )
    except (OSError, subprocess.TimeoutExpired) as error:
        raise ShortcutError(f"PowerShell could not be run: {error}") from error
    if result.returncode != 0:
        raise ShortcutError(result.stderr.strip() or "PowerShell failed")
    return result.stdout.split()
