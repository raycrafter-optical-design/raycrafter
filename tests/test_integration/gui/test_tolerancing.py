"""GUI tests: View > Tolerance analysis (#252)."""

import time

from PyQt6.QtWidgets import QApplication, QDialog, QMessageBox

from raycrafter.gui import tolerance_actions
from raycrafter.gui.main_window import MainWindow
from raycrafter.gui.tolerance_actions import AUTO_PICK, REFOCUS_ONLY, ToleranceDialog


def view_menu_texts(window: MainWindow) -> list[str]:
    view_menu = window.menuBar().actions()[3].menu()
    return [action.text() for action in view_menu.actions()]


def test_the_dialog_shows_and_sets_the_designs_tolerance_set(application):
    window = MainWindow()
    assert "Tolerance analysis..." in view_menu_texts(window)
    window.model.add_lens("AC254-050-A")
    window.model.set_tolerances(tilt_deg=0.1, compensator_gaps=[0])
    dialog = ToleranceDialog(window, window.model)
    assert dialog.tilt.value() == 6.0  # arcminutes
    assert dialog.shim.currentData() == 0
    dialog.decentre.setValue(20.0)
    dialog.shim.setCurrentIndex(dialog.shim.findData(REFOCUS_ONLY))
    settings = dialog.settings()
    assert settings["decentre_mm"] == 0.02 and settings["compensator_gaps"] == []
    assert settings["auto_pick_gap"] is False
    dialog.shim.setCurrentIndex(dialog.shim.findData(AUTO_PICK))
    assert dialog.settings()["auto_pick_gap"] is True


def test_a_run_changes_the_set_and_opens_the_report(application, monkeypatch):
    window = MainWindow()
    window.model.add_field()
    window.model.state.fields[1].angle_deg = 1.0
    window.model.autofocus()
    window.model.set_tolerances(included_tolerances=["decentre_mm"])

    def accept_with_few_builds(dialog: ToleranceDialog) -> QDialog.DialogCode:
        dialog.builds.setValue(3)
        return QDialog.DialogCode.Accepted

    opened = []
    monkeypatch.setattr(ToleranceDialog, "exec", accept_with_few_builds)
    monkeypatch.setattr(tolerance_actions.webbrowser, "open", opened.append)
    window.tolerancing.open_dialog()
    assert window.model.state.tolerances.monte_carlo_builds == 3
    deadline = time.monotonic() + 120.0
    while window.tolerancing.is_running and time.monotonic() < deadline:
        QApplication.processEvents()
        time.sleep(0.05)
    window.tolerancing.stop()
    assert len(opened) == 1 and opened[0].endswith("tolerance_report.html")


def test_a_design_that_cannot_be_toleranced_is_explained(application, monkeypatch):
    window = MainWindow()
    window.model.delete_element(0)
    told = []
    monkeypatch.setattr(QMessageBox, "information", lambda *args: told.append(args[2]))
    window.tolerancing.open_dialog()
    assert told and "lens" in told[0]
