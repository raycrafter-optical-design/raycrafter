"""Windows shortcuts and the log used when there is no console (#329)."""

import subprocess
import sys
from pathlib import Path

import pytest

from raycrafter import shortcuts
from raycrafter.gui import app


def test_shortcut_runs_this_environments_python_module():
    program, arguments = shortcuts.shortcut_target()
    assert Path(program).name.lower() in {Path(sys.executable).name.lower(), "pythonw.exe"}
    assert arguments == "-m raycrafter"


def test_shortcuts_are_refused_off_windows(monkeypatch):
    monkeypatch.setattr(shortcuts.sys, "platform", "darwin")
    with pytest.raises(shortcuts.ShortcutError, match="only be made on Windows"):
        shortcuts.create_shortcuts()


def test_powershell_gets_the_values_in_the_environment(monkeypatch, tmp_path):
    seen = {}

    def run(command, **kwargs):
        seen.update(command=command, **kwargs)
        return subprocess.CompletedProcess(
            command, 0, "C:\\Desktop\\RayCrafter.lnk\nC:\\Start\\RayCrafter.lnk\n", ""
        )

    monkeypatch.setattr(shortcuts.sys, "platform", "win32")
    monkeypatch.setattr(shortcuts.subprocess, "run", run)
    made = shortcuts.create_shortcuts(tmp_path / "raycrafter.ico")
    assert made == ["C:\\Desktop\\RayCrafter.lnk", "C:\\Start\\RayCrafter.lnk"]
    assert seen["command"][0] == "powershell.exe"
    assert seen["env"]["RAYCRAFTER_ARGUMENTS"] == "-m raycrafter"
    assert seen["env"]["RAYCRAFTER_ICON"].endswith("raycrafter.ico")
    assert "'Desktop', 'Programs'" in shortcuts.POWERSHELL_SCRIPT


def test_powershell_failure_is_reported(monkeypatch):
    monkeypatch.setattr(shortcuts.sys, "platform", "win32")
    monkeypatch.setattr(
        shortcuts.subprocess,
        "run",
        lambda command, **kwargs: subprocess.CompletedProcess(command, 1, "", "access denied"),
    )
    with pytest.raises(shortcuts.ShortcutError, match="access denied"):
        shortcuts.create_shortcuts()


def test_output_goes_to_a_log_only_when_there_is_no_console(monkeypatch, tmp_path):
    log = tmp_path / "logs" / "raycrafter.log"
    app.log_without_console(log)  # a console exists here: nothing is changed
    assert not log.exists()
    monkeypatch.setattr(sys, "stdout", None)
    monkeypatch.setattr(sys, "stderr", None)
    app.log_without_console(log)
    print("hello")
    sys.stdout.close()  # the app keeps it open for its whole run
    assert "hello" in log.read_text()
