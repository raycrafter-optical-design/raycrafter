"""GUI tests: the "Stars" and "Star test" tabs (#379), worked out on a thread once changes
settle, only while in front, and drawn with their notes on one line that keeps its room."""

import time

import numpy as np
import pytest
from PyQt6.QtWidgets import QApplication

from raycrafter.core.model import OpticalModel
from raycrafter.core.star_field import StarFieldResult
from raycrafter.core.star_test import StarTestResult
from raycrafter.core.state import ObjectPoint
from raycrafter.gui.analysis_modes import Mode
from raycrafter.gui.main_window import MainWindow
from raycrafter.gui.star_panels import StarFieldPanel, StarTestPanel


def newtonian_window() -> MainWindow:
    model = OpticalModel(empty=True)
    model.add_instrument("newtonian", {})
    window = MainWindow(model)
    window.show()
    window.set_analysis_mode(Mode.WAVEFRONT)
    return window


def settle(window: MainWindow) -> None:
    """Redraw, then bring the slower plots up to date, as happens once changes settle."""
    window.recompute_and_redraw()
    window.slow_timer.stop()
    window.update_slow_plots()


def wait_for(panel, timeout_s: float = 30.0) -> None:
    """Let the panel's thread finish and its result be drawn."""
    end = time.monotonic() + timeout_s
    while panel.job.busy and time.monotonic() < end:
        QApplication.processEvents()
        time.sleep(0.01)
    QApplication.processEvents()
    assert not panel.job.busy


def title(panel) -> str:
    return panel.plot_widget.getPlotItem().titleLabel.text


@pytest.fixture
def window(application):
    window = newtonian_window()
    yield window
    window.close()


def test_the_star_test_is_worked_out_on_a_thread_when_its_tab_comes_to_the_front(window):
    panel = window.star_test_panel
    assert not panel.job.busy and panel.result is None  # not in front: nothing worked out
    window.show_tab(panel)
    QApplication.processEvents()
    assert panel.job.busy and title(panel).endswith("working it out…")
    wait_for(panel)
    result = panel.result
    assert isinstance(result, StarTestResult) and not result.unavailable_reason
    assert len(panel.images) == len(result.rows[0]) == 5
    assert title(panel).startswith("Star test, 555 nm")
    # Settling again on the same design shows what is there: nothing is worked out again.
    settle(window)
    assert not panel.job.busy


def test_the_star_field_draws_the_stars_with_their_enlargement(window):
    panel = window.star_field_panel
    window.show_tab(panel)
    QApplication.processEvents()
    wait_for(panel)
    result = panel.result
    assert isinstance(result, StarFieldResult) and not result.unavailable_reason
    assert panel.image.image.shape == (*result.image.shape[:2], 3)
    assert title(panel) == f"Stars over {result.width_deg:.3g}°"
    assert f"image enlarged ×{result.magnification:g} about its centre" in panel.notes.full_text
    assert "arcsinh" in panel.notes.full_text
    assert "no diffraction" in panel.notes.full_text
    # A setting of its own works it out again.
    panel.magnification_box.setCurrentIndex(panel.magnification_box.findData(1.0))
    panel.magnification_box.activated.emit(panel.magnification_box.currentIndex())
    wait_for(panel)
    assert panel.result.magnification == 1.0


def test_nothing_is_worked_out_on_the_fast_path(window, monkeypatch):
    """Each drag event redraws the side view and the spot (``recompute_and_redraw``); the star
    pictures wait until changes settle (``update_slow_plots``)."""
    calls = []
    for panel in (window.star_field_panel, window.star_test_panel):
        monkeypatch.setitem(window.plot_updates, panel, lambda panel=panel: calls.append(panel))
        window.show_tab(panel)
    calls.clear()
    window.recompute_and_redraw()
    assert calls == []
    window.slow_timer.stop()
    window.update_slow_plots()
    assert set(calls) == {window.star_field_panel, window.star_test_panel}


def test_dragging_the_evaluation_plane_leaves_them_until_it_is_released(window, monkeypatch):
    """The plots in view follow a dragged evaluation plane live (#245); the star pictures do
    not, as each request copies the design: they are worked out on release."""
    window.model.set_evaluation_plane(window.model.state.image_z - 1.0)
    window.show_tab(window.star_test_panel)
    calls = []
    monkeypatch.setattr(window.star_test_panel, "refresh", lambda model: calls.append(model))
    monkeypatch.setattr(window.side_view.evaluation_plane, "is_dragging", lambda: True)
    monkeypatch.setattr(window, "is_dragging", lambda: True)
    window.plot_update_ms.clear()  # quick enough to follow the drag live
    for _ in range(3):
        window.recompute_and_redraw()
    assert calls == []
    monkeypatch.setattr(window.side_view.evaluation_plane, "is_dragging", lambda: False)
    monkeypatch.setattr(window, "is_dragging", lambda: False)
    settle(window)
    assert calls == [window.model]


@pytest.mark.parametrize("panel_class", [StarFieldPanel, StarTestPanel])
def test_the_note_line_comes_and_goes_without_moving_anything(application, panel_class):
    model = OpticalModel(empty=True)
    model.add_instrument("newtonian", {})
    panel = panel_class()
    panel.resize(500, 400)
    panel.show()
    if panel_class is StarFieldPanel:
        with_notes = model.compute_star_field()
        without_notes = StarFieldResult(unavailable_reason="Nothing to show")
    else:
        with_notes = model.compute_star_test()
        with_notes.notes = ["A note"]
        without_notes = StarTestResult(unavailable_reason="Nothing to show")
    panel.show_result(with_notes)
    QApplication.processEvents()
    assert panel.notes.text()
    shown = [widget.geometry() for widget in (panel.controls, panel.plot_widget, panel.notes)]
    panel.show_result(without_notes)
    QApplication.processEvents()
    assert panel.notes.text() == ""
    assert "hover for why" in title(panel)
    assert panel.plot_widget.toolTip() == "Nothing to show"
    assert [widget.geometry() for widget in (panel.controls, panel.plot_widget, panel.notes)] == (
        shown
    )
    panel.close()


def test_a_near_object_greys_both_tabs_with_the_reason(application):
    model = OpticalModel(empty=True)
    model.add_instrument("newtonian", {})  # the star tabs are there only with a telescope
    model.state.selected_field_index = 0
    model.state.fields = [
        ObjectPoint(height_y_mm=0.0, numerical_aperture=0.05, wavelength_nm=550.0)
    ]
    model.state.source_z = model.state.elements[0].z - 100.0
    window = MainWindow(model)
    window.show()
    window.set_analysis_mode(Mode.WAVEFRONT)
    window.update_slow_plots()
    for panel in (window.star_field_panel, window.star_test_panel):
        tabs = window.tabs_holding(panel)
        index = tabs.indexOf(panel)
        assert not tabs.isTabEnabled(index)
        assert "at infinity" in tabs.tabToolTip(index)
    window.close()


def test_the_star_test_frames_are_shown_as_the_report_draws_them(window):
    panel = window.star_test_panel
    result = window.model.compute_star_test()
    panel.show_result(result)
    for image, frame in zip(panel.images, result.rows[0]):
        np.testing.assert_allclose(image.image, frame.shown)
