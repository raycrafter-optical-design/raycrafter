"""GUI tests: the "Stars", "Star test" and "Eyepiece" tabs are there only while a telescope is
on the bench."""

import pytest
from PyQt6.QtWidgets import QApplication, QDialog

from raycrafter.core import newtonian
from raycrafter.core.model import OpticalModel
from raycrafter.gui.analysis_modes import Mode
from raycrafter.gui.instrument_actions import InstrumentDialog
from raycrafter.gui.main_window import MainWindow
from tests.act508 import act508_model


@pytest.fixture(autouse=True)
def accept_dialogs(monkeypatch):
    """The inputs dialog is accepted as it opens, with its boxes at their defaults."""
    monkeypatch.setattr(InstrumentDialog, "exec", lambda _dialog: QDialog.DialogCode.Accepted)


def settle(window: MainWindow) -> None:
    """Redraw, then bring the slower plots up to date, as happens once changes settle."""
    window.recompute_and_redraw()
    window.slow_timer.stop()
    window.update_slow_plots()


def star_tabs_shown(window: MainWindow) -> bool:
    """True if the telescope's tabs are in a pane (they are shown or hidden together)."""
    held = [window.tabs_holding(panel) is not None for panel in star_panels(window)]
    assert len(set(held)) == 1
    return held[0]


def star_panels(window: MainWindow) -> list:
    return [window.star_field_panel, window.star_test_panel, window.eyepiece_view_panel]


def other_geometry(window: MainWindow) -> list:
    """Where the three panes and their other plots are, in the window."""
    panels = [pane.currentWidget() for pane in window.panes.panes]
    return [widget.geometry() for widget in (*window.panes.panes, *panels)]


def test_the_tabs_follow_the_telescope_through_add_detach_undo_redo(application):
    window = MainWindow(OpticalModel(empty=True))
    window.show()
    window.set_analysis_mode(Mode.WAVEFRONT)
    settle(window)
    assert not star_tabs_shown(window)
    before = other_geometry(window)

    window.instruments.add(newtonian.KIND)
    settle(window)
    assert star_tabs_shown(window)
    QApplication.processEvents()
    assert other_geometry(window) == before  # nothing else moved or resized

    window.instruments.detach(0)  # a detached Newtonian is only its elements
    settle(window)
    assert not star_tabs_shown(window)
    window.undo()
    settle(window)
    assert star_tabs_shown(window)
    window.redo()
    settle(window)
    assert not star_tabs_shown(window)
    window.close()


def test_a_hidden_front_tab_gives_way_to_its_neighbour_and_nothing_is_worked_out(application):
    model = OpticalModel(empty=True)
    model.add_instrument("newtonian", {})
    window = MainWindow(model)
    window.show()
    window.set_analysis_mode(Mode.WAVEFRONT)
    settle(window)
    window.show_tab(window.star_test_panel)
    assert window.is_in_front(window.star_test_panel)
    window.instruments.detach(0)
    settle(window)
    assert not star_tabs_shown(window)
    assert window.is_in_front(window.psf_panel)
    assert not any(window.is_in_front(panel) for panel in star_panels(window))
    window.close()


def test_opening_a_file_shows_or_hides_the_tabs(application, tmp_path):
    with_telescope = OpticalModel(empty=True)
    with_telescope.add_instrument("newtonian", {})
    with_telescope.save_project(tmp_path / "telescope.raycrafter")
    without = act508_model()
    without.save_project(tmp_path / "lens.raycrafter")

    window = MainWindow(act508_model())
    window.show()
    settle(window)
    assert not star_tabs_shown(window)
    window.files.open_recent(tmp_path / "telescope.raycrafter")
    settle(window)
    assert star_tabs_shown(window)
    window.files.open_recent(tmp_path / "lens.raycrafter")
    settle(window)
    assert not star_tabs_shown(window)
    window.close()
