"""GUI tests: Help > Create desktop and Start menu shortcuts (#329)."""

from PIL import Image
from PyQt6.QtWidgets import QMessageBox

from raycrafter import shortcuts
from raycrafter.gui import windows_shortcuts
from raycrafter.gui.main_window import MainWindow


def test_icon_file_is_an_ico_with_the_sizes_windows_picks_from(application, tmp_path):
    icon_file = tmp_path / "folder" / "raycrafter.ico"
    windows_shortcuts.write_icon_file(icon_file)
    with Image.open(icon_file) as icon:
        assert icon.format == "ICO"
        assert {(256, 256), (32, 32), (16, 16)} <= set(icon.info["sizes"])


def test_success_tells_the_user_where_the_shortcuts_are(application, monkeypatch, tmp_path):
    shown = []
    monkeypatch.setattr(shortcuts, "create_shortcuts", lambda icon: ["C:\\Desktop\\RayCrafter.lnk"])
    monkeypatch.setattr(QMessageBox, "information", lambda _p, _t, text: shown.append(text))
    window = MainWindow()
    assert windows_shortcuts.create_shortcuts(window, tmp_path / "raycrafter.ico")
    assert "C:\\Desktop\\RayCrafter.lnk" in shown[0]


def test_failure_is_shown_not_raised(application, monkeypatch, tmp_path):
    shown = []

    def refuse(icon):
        raise shortcuts.ShortcutError("access denied")

    monkeypatch.setattr(shortcuts, "create_shortcuts", refuse)
    monkeypatch.setattr(QMessageBox, "critical", lambda _p, _t, text: shown.append(text))
    window = MainWindow()
    assert not windows_shortcuts.create_shortcuts(window, tmp_path / "raycrafter.ico")
    assert "access denied" in shown[0]


def test_help_menu_has_the_entry_on_windows_only(application, monkeypatch):
    def titles(window):
        return [action.text() for action in window.help_menu.actions()]

    monkeypatch.setattr("raycrafter.gui.window_layout.sys.platform", "linux")
    assert "Create desktop and Start menu shortcuts" not in titles(MainWindow())
    monkeypatch.setattr("raycrafter.gui.window_layout.sys.platform", "win32")
    assert "Create desktop and Start menu shortcuts" in titles(MainWindow())
