"""GUI tests: the "Eyepiece" tab (#417), a double star through the telescope's eyepiece.

It is worked out on a thread once changes settle and only while in front, greyed with a reason
while the telescope has no eyepiece, and keeps the design's pupil between pictures.
"""

import time

import numpy as np
import pytest
from PyQt6.QtWidgets import QApplication

from raycrafter.core import eyepiece_sky, newtonian
from raycrafter.core.eyepiece_view import NO_EYEPIECE_REASON
from raycrafter.core.model import OpticalModel
from raycrafter.gui.analysis_modes import Mode
from raycrafter.gui.current_first_combo import CurrentFirstComboBox
from raycrafter.gui.main_window import MainWindow


def telescope_window(**inputs) -> MainWindow:
    model = OpticalModel(empty=True)
    model.add_instrument(newtonian.KIND.name, inputs)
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
    window = telescope_window(eyepiece="plossl", eyepiece_focal_length_mm=10.0)
    yield window
    window.close()


def test_the_tab_is_in_the_wavefront_stages_right_pane(window):
    panel = window.eyepiece_view_panel
    assert window.tabs_holding(panel) is window.right_tabs


def test_the_view_is_worked_out_on_a_thread_when_its_tab_comes_to_the_front(window):
    panel = window.eyepiece_view_panel
    assert not panel.job.busy and panel.result is None  # not in front: nothing worked out
    window.show_tab(panel)
    QApplication.processEvents()
    assert panel.job.busy and title(panel).endswith("working it out…")
    wait_for(panel)
    result = panel.result
    assert not result.unavailable_reason
    assert title(panel).startswith("Albireo (β Cyg), Pickering 6 (good)")
    corner = panel.corner.toPlainText()
    assert "true field 32′" in corner and "apparent field 50°" in corner and "100×" in corner
    shown = np.ascontiguousarray(result.picture.shown[::-1])
    assert panel.image.image.shape == shown.shape
    # Settling again on the same design shows what is there: nothing is worked out again.
    settle(window)
    assert not panel.job.busy


def test_a_new_target_or_seeing_keeps_the_designs_pupil(window, monkeypatch):
    panel = window.eyepiece_view_panel
    window.show_tab(panel)
    wait_for(panel)
    traced = []
    original = eyepiece_sky.telescope_pupil
    monkeypatch.setattr(
        eyepiece_sky, "telescope_pupil", lambda state: traced.append(1) or original(state)
    )
    panel.target_box.setCurrentIndex(panel.target_box.findData("double_double"))
    panel.target_box.activated.emit(panel.target_box.currentIndex())
    wait_for(panel)
    assert panel.result.target == "The Double Double (ε Lyr)"
    panel.seeing_box.setCurrentIndex(panel.seeing_box.findData(0))  # none
    panel.seeing_box.activated.emit(panel.seeing_box.currentIndex())
    wait_for(panel)
    assert panel.result.seeing == "no seeing"
    assert not traced  # the same design: its pupil was kept


def test_whole_field_zoom_shows_the_true_field(window):
    panel = window.eyepiece_view_panel
    window.show_tab(panel)
    wait_for(panel)
    panel.zoom_box.setCurrentIndex(panel.zoom_box.findData(1.0))
    panel.zoom_box.activated.emit(panel.zoom_box.currentIndex())
    wait_for(panel)
    picture = panel.result.picture
    shorter = min(picture.width_arcsec, picture.height_arcsec)
    assert shorter == pytest.approx(
        eyepiece_sky.FIELD_MARGIN * panel.result.setup.true_field_deg * 3600.0, rel=0.01
    )
    assert "enlarged" not in panel.corner.toPlainText()


def test_its_drop_downs_keep_their_order(window):
    panel = window.eyepiece_view_panel
    for box in (panel.target_box, panel.seeing_box, panel.zoom_box):
        assert isinstance(box, CurrentFirstComboBox)


def test_without_an_eyepiece_the_tab_is_greyed_with_the_reason(application):
    window = telescope_window()
    try:
        settle(window)
        panel = window.eyepiece_view_panel
        pane = window.tabs_holding(panel)
        index = pane.indexOf(panel)
        assert not pane.isTabEnabled(index)
        assert pane.tabToolTip(index) == NO_EYEPIECE_REASON
    finally:
        window.close()
