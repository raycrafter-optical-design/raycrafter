"""GUI tests: playing a lesson in the window (#92)."""

import pytest

from raycrafter.core.overlays import RAYS
from raycrafter.gui.main_window import MainWindow
from raycrafter.lessons import progress


@pytest.fixture
def window(application, tmp_path, monkeypatch):
    monkeypatch.setenv(progress.PROGRESS_FILE_VARIABLE, str(tmp_path / "lessons.json"))
    window = MainWindow()
    window.show()
    window.recompute_and_redraw()
    yield window
    window.close()


def test_a_step_puts_its_design_plots_and_overlays_on_show(window):
    window.lessons.step_requested.emit("camera_lenses", 1)
    model = window.model
    assert model.state.elements[0].paraxial_focal_length_mm == 50.0
    assert window.mtf_tabs.currentWidget() is window.footprint_panel
    assert window.spot_tabs.currentWidget() is window.spot_panel
    assert window.side_view.teaching.groups_shown == {RAYS}
    assert "step 1: A 50 mm lens" in window.statusBar().currentMessage()
    assert not model.has_unsaved_changes()


def test_ending_the_lesson_puts_everything_back(window):
    model = window.model
    own = model.state
    window.mtf_tabs.setCurrentWidget(window.mtf_panel)
    window.lessons.step_requested.emit("camera_lenses", 2)
    window.lessons.end_requested.emit()
    assert model.state is own and model.state.elements[0].part_number == "ACT508-200-A"
    assert window.mtf_tabs.currentWidget() is window.mtf_panel
    assert window.side_view.teaching.groups_shown == set()
    assert "own design is back" in window.statusBar().currentMessage()


def test_quitting_during_a_lesson_asks_about_the_users_design(window, discard_unsaved_changes):
    window.model.state.fields[0].angle_deg = 1.0  # the user's own, unsaved change
    window.recompute_and_redraw()
    window.lessons.step_requested.emit("camera_lenses", 1)
    window.close()
    assert window.model.state.fields[0].angle_deg == 1.0
    assert len(discard_unsaved_changes) == 1  # asked about it, not about the lesson
