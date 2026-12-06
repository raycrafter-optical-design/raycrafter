"""GUI tests: Analyse > Tolerance analysis and its saved reports (#252)."""

import re
import time
from datetime import datetime
from pathlib import Path

import pytest
from PyQt6.QtWidgets import QApplication, QDialog, QMessageBox

from raycrafter.gui import tolerance_actions
from raycrafter.gui.main_window import MainWindow
from raycrafter.gui.tolerance_actions import (
    AUTO_PICK,
    REFOCUS_ONLY,
    ToleranceDialog,
    report_path,
)
from tests.act508 import act508_model


def view_menu_texts(window: MainWindow) -> list[str]:
    (analyse,) = [a.menu() for a in window.menuBar().actions() if a.text() == "Analyse"]
    return [action.text() for action in analyse.actions()]


def test_the_dialog_shows_and_sets_the_designs_tolerance_set(application):
    window = MainWindow(act508_model())
    assert view_menu_texts(window) == [
        "Web report",
        "Tolerance analysis...",
        "Saved tolerance reports",
        "",  # a separator
        "iPython console",
    ]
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
    # The source's placing (#254): its distance means nothing with the source on the lens.
    dialog.source_tilt.setValue(10.0)
    assert dialog.settings()["source_tilt_deg"] == pytest.approx(10.0 / 60.0)
    assert dialog.source_decentre.isEnabled() and not dialog.source_gap.isEnabled()


def test_a_run_changes_the_set_and_opens_the_report(application, monkeypatch):
    window = MainWindow(act508_model())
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
    # Opened once, at its first page; a design never saved has it in a temporary folder.
    assert len(opened) == 1
    assert re.search(r"/design_tolerance_\d{6}_\d{4}\.html$", opened[0])
    assert window.tolerancing.report is not None and window.tolerancing.report.exists()


def test_the_saved_reports_menu_lists_only_this_designs_newest_first(application, tmp_path):
    window = MainWindow(act508_model())
    window.model.project_path = tmp_path / "scan_lens.raycrafter"
    window.tolerancing.fill_saved_reports_menu(window.saved_tolerance_menu)
    assert not window.saved_tolerance_menu.menuAction().isEnabled()  # none made yet
    for name in (
        "scan_lens_tolerance_261203_0910.html",
        "scan_lens_tolerance_261204_1530.html",
        "other_design_tolerance_261204_1600.html",  # another design's
        "scan_lens_tolerance_261204_1530.html.part",  # being written
        "scan_lens_notes.html",
    ):
        (tmp_path / name).write_text("<html></html>")
    window.tolerancing.fill_saved_reports_menu(window.saved_tolerance_menu)
    assert window.saved_tolerance_menu.menuAction().isEnabled()
    texts = [action.text() for action in window.saved_tolerance_menu.actions()]
    assert texts == ["4 Dec 2026, 15:30", "3 Dec 2026, 09:10"]


def test_a_report_is_saved_beside_the_design_with_the_time_in_its_name(tmp_path):
    when = datetime(2026, 12, 4, 15, 30)
    design = tmp_path / "scan_lens.raycrafter"
    assert report_path(design, Path("/elsewhere"), when) == (
        tmp_path / "scan_lens_tolerance_261204_1530.html"
    )
    assert report_path(None, tmp_path, when) == tmp_path / "design_tolerance_261204_1530.html"


def test_a_design_that_cannot_be_toleranced_is_explained(application, monkeypatch):
    window = MainWindow(act508_model())
    window.model.delete_element(0)
    told = []
    monkeypatch.setattr(QMessageBox, "information", lambda *args: told.append(args[2]))
    window.tolerancing.open_dialog()
    assert told and "lens" in told[0]
