"""GUI tests: playing a lesson in the window (#92)."""

import pytest
from PyQt6.QtWidgets import QMessageBox

from raycrafter.core.overlays import RAYS
from raycrafter.gui import file_actions, window_switching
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
    window.show_tab(window.through_focus_panel)
    window.lessons.step_requested.emit("camera_lenses", 2)
    model = window.model
    assert model.state.elements[0].paraxial_focal_length_mm == 50.0
    assert window.tabs_holding(window.footprint_panel).currentWidget() is window.footprint_panel
    assert window.tabs_holding(window.spot_panel).currentWidget() is window.spot_panel
    assert window.side_view.teaching.groups_shown == {RAYS}
    assert "step 2: A 50 mm lens" in window.statusBar().currentMessage()
    assert not model.has_unsaved_changes()


def test_the_hand_drawing_step_leaves_the_bench_empty(window):
    window.lessons.step_requested.emit("camera_lenses", 1)
    window.recompute_and_redraw()
    window.update_slow_plots()
    assert window.model.state.elements == [] and not window.model.has_unsaved_changes()
    window.lessons.step_requested.emit("camera_lenses", 2)
    assert len(window.model.state.elements) == 1


def test_ending_the_lesson_puts_everything_back(window):
    model = window.model
    own = model.state
    window.show_tab(window.mtf_panel)
    window.lessons.step_requested.emit("camera_lenses", 3)
    window.lessons.end_requested.emit()
    assert model.state is own and model.state.elements[0].part_number == "ACT508-200-A"
    assert window.tabs_holding(window.mtf_panel).currentWidget() is window.mtf_panel
    assert window.side_view.teaching.groups_shown == set()
    assert "own design is back" in window.statusBar().currentMessage()


def test_a_step_switches_to_a_mode_showing_all_its_plots_and_the_end_switches_back(window):
    """Summary puts the spot and the ray fan in one pane, so a step naming both moved to
    Rays, where they are side by side; ending the lesson brings the student's mode back."""
    from raycrafter.gui.analysis_modes import Mode
    from raycrafter.gui.lesson_actions import show_plots

    window.set_analysis_mode(Mode.SUMMARY)
    window.lessons.step_requested.emit("camera_lenses", 2)
    show_plots(window, ("spot_diagram", "ray_fan"))
    assert window.panes.mode == Mode.RAYS
    assert window.left_tabs.currentWidget() is window.spot_panel
    assert window.middle_tabs.currentWidget() is window.ray_fan_panel
    show_plots(window, ("back_aperture",))  # Rays has no field plot
    assert window.panes.mode == Mode.SUMMARY
    assert window.middle_tabs.currentWidget() is window.back_aperture_panel
    window.set_analysis_mode(Mode.WAVEFRONT)
    show_plots(window, ("mtf",))
    assert window.panes.mode == Mode.WAVEFRONT  # it shows the step's plots: kept
    window.lessons.end_requested.emit()
    assert window.panes.mode == Mode.SUMMARY


def test_quitting_during_a_lesson_asks_about_the_users_design(window, discard_unsaved_changes):
    window.model.state.fields[0].angle_deg = 1.0  # the user's own, unsaved change
    window.recompute_and_redraw()
    window.lessons.step_requested.emit("camera_lenses", 2)
    window.close()
    assert window.model.state.fields[0].angle_deg == 1.0
    assert len(discard_unsaved_changes) == 1  # asked about it, not about the lesson


@pytest.fixture
def switching(monkeypatch):
    """Record what the lesson buttons ask of the desktop, without touching it."""
    calls = []
    monkeypatch.setattr(window_switching, "frontmost_other_program", lambda: "a.browser")
    monkeypatch.setattr(
        window_switching, "switch_to_program", lambda program: calls.append(program) or True
    )
    monkeypatch.setattr(window_switching, "bring_to_front", lambda _window: calls.append("front"))
    monkeypatch.setattr("webbrowser.open", lambda url: calls.append(url))
    return calls


def test_switching_to_raycrafter_keeps_the_students_edits(window, switching):
    window.lessons.step_requested.emit("camera_lenses", 2)
    window.model.state.elements[0].z += 5.0
    window.lessons.switch_requested.emit("camera_lenses", 2)
    window.lessons.open_requested.emit("camera_lenses", 2)  # the page reloaded
    assert window.model.state.elements[0].z == 105.0 and switching == ["front"]

    window.lessons.step_requested.emit("camera_lenses", 2)  # "Reset step"
    assert window.model.state.elements[0].z == 100.0


def test_the_lesson_bar_switches_back_to_the_browser(window, switching, monkeypatch):
    window.lessons.open_lessons()
    assert not window.lessons.bar.isVisible()
    window.lessons.step_requested.emit("camera_lenses", 3)
    assert window.lessons.bar.isVisible()
    assert "Step 3 of 4: A 250 mm lens" in window.lessons.bar.label.text()
    switching.clear()

    monkeypatch.setattr(window.lessons.server, "page_is_open", lambda _name: True)
    window.lessons.bar.switch_button.click()
    assert switching == ["a.browser"]

    monkeypatch.setattr(window.lessons.server, "page_is_open", lambda _name: False)
    window.lessons.bar.switch_button.click()  # the tab was closed: open the lesson again
    assert switching[-1] == window.lessons.server.lesson_url("camera_lenses")

    window.lessons.end_requested.emit()
    assert not window.lessons.bar.isVisible()


def test_file_new_during_a_lesson_acts_on_the_users_own_design(window, discard_unsaved_changes):
    window.model.state.fields[0].angle_deg = 1.0  # the user's own, unsaved change
    window.recompute_and_redraw()
    window.lessons.step_requested.emit("camera_lenses", 2)

    window.files.new_design()

    assert not window.lessons.session.active
    assert len(discard_unsaved_changes) == 1  # about their own design
    assert not window.model.state.elements


def test_a_saved_copy_of_a_step_is_asked_about_before_leaving_it(window, monkeypatch, tmp_path):
    window.lessons.step_requested.emit("camera_lenses", 2)
    window.model.save_project(tmp_path / "mine")
    window.model.state.elements[0].z += 5.0
    asked = []

    def cancel(*args):
        asked.append(args)
        return QMessageBox.StandardButton.Cancel

    monkeypatch.setattr(file_actions, "_ask_to_save", cancel)
    window.lessons.step_requested.emit("camera_lenses", 3)
    window.close()

    assert len(asked) == 2 and window.isVisible()
    assert window.model.state.elements[0].z == 105.0
    monkeypatch.setattr(file_actions, "_ask_to_save", lambda *_: QMessageBox.StandardButton.Discard)


def test_lock_focus_is_off_during_a_lesson_and_back_afterwards(window):
    window.model.autofocus()
    window.lock_focus_button.setChecked(True)
    window.recompute_and_redraw()

    window.lessons.step_requested.emit("telescopes", 3)
    window.recompute_and_redraw()

    assert not window.lock_focus_button.isChecked()
    window.lessons.end_requested.emit()
    assert window.lock_focus_button.isChecked()


def test_switching_after_the_lesson_has_ended_only_raises_the_window(window, switching):
    window.lessons.step_requested.emit("camera_lenses", 2)
    window.lessons.end_requested.emit()

    window.lessons.switch_requested.emit("camera_lenses", 2)

    assert not window.lessons.session.active and switching == ["front"]


def test_switching_back_restores_a_step_the_student_flipped_away_from(window, switching):
    window.lessons.step_requested.emit("camera_lenses", 2)
    window.design_bar.choose_neighbour(1)

    window.lessons.switch_requested.emit("camera_lenses", 2)

    assert window.model.current_design().startswith("Step 2")
