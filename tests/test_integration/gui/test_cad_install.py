"""GUI tests: File > Export > Export STEP without the CAD library offers to install it (#329)."""

import pytest
from PyQt6.QtWidgets import QMessageBox

from raycrafter import updates
from raycrafter.gui import cad_install
from raycrafter.gui.main_window import MainWindow
from raycrafter.updates import InstallKind

INSTALL = ["/bin/uv", "tool", "install", "--force", "raycrafter[cad]"]


@pytest.fixture
def window(application):
    window = MainWindow()
    window.show()
    yield window
    window.close()


def test_yes_closes_the_window_and_runs_the_install(window, monkeypatch):
    started = []
    monkeypatch.setattr(cad_install.updates, "detect_install", lambda: InstallKind.UV_TOOL)
    monkeypatch.setattr(cad_install.updates, "cad_install_command", lambda kind: INSTALL)
    monkeypatch.setattr(updates, "run_and_restart", lambda c, t: started.append((c, t)) or True)
    monkeypatch.setattr(
        cad_install.QMessageBox, "question", lambda *_args: QMessageBox.StandardButton.Yes
    )
    monkeypatch.setattr("raycrafter.gui.update_notice.QApplication.quit", lambda: None)
    assert cad_install.offer_cad_install(window)
    assert started == [(INSTALL, "Installing the CAD library")]
    assert not window.isVisible()


def test_no_leaves_everything_as_it_was(window, monkeypatch):
    monkeypatch.setattr(cad_install.updates, "cad_install_command", lambda kind: INSTALL)
    monkeypatch.setattr(updates, "run_and_restart", lambda c, t: pytest.fail("started"))
    monkeypatch.setattr(
        cad_install.QMessageBox, "question", lambda *_args: QMessageBox.StandardButton.No
    )
    assert not cad_install.offer_cad_install(window)
    assert window.isVisible()


def test_where_it_cannot_install_it_gives_the_command(window, monkeypatch):
    shown = []
    monkeypatch.setattr(cad_install.updates, "detect_install", lambda: InstallKind.UVX)
    monkeypatch.setattr(QMessageBox, "information", lambda _parent, title, text: shown.append(text))
    assert not cad_install.offer_cad_install(window)
    assert 'uvx --from "raycrafter[cad]" raycrafter' in shown[0]
