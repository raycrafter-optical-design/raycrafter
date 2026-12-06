"""GUI tests: the footprint, RMS against field and back aperture tabs, the back aperture's
menu entry and tag, and the status bar's readouts of a collimated output (#39, #44, #45, #46)."""

import pyqtgraph as pg
import pytest

from raycrafter.core.back_aperture import back_aperture_index
from raycrafter.core.plot_geometry import F_NUMBER_HELP
from raycrafter.core.state import BeamField
from raycrafter.gui.main_window import MainWindow
from raycrafter.gui.sweep_panels import NO_BACK_APERTURE_TITLE
from tests.act508 import act508_model
from tests.test_integration.gui.helpers import element_menu_action


@pytest.fixture
def window(application):
    window = MainWindow(act508_model())
    window.show()
    window.model.state.fields.append(BeamField(angle_deg=2.0))
    settle(window)
    yield window
    window.close()


def settle(window: MainWindow) -> None:
    """Redraw, then bring the slower plots up to date, as happens once changes settle."""
    window.recompute_and_redraw()
    window.slow_timer.stop()
    window.update_slow_plots()


def title(plot_widget: pg.PlotWidget) -> str:
    return plot_widget.getPlotItem().titleLabel.text


def curve_count(plot_widget: pg.PlotWidget) -> int:
    return len(plot_widget.getPlotItem().listDataItems())


def count_calls(monkeypatch, window: MainWindow, method: str) -> list:
    """Record each call of one of the model's analyses, which still runs."""
    calls: list = []
    original = getattr(window.model, method)

    def counted(*arguments):
        calls.append(arguments)
        return original(*arguments)

    monkeypatch.setattr(window.model, method, counted)
    return calls


@pytest.mark.parametrize(
    "method, tabs, panel",
    [
        ("compute_footprint", "mtf_tabs", "footprint_panel"),
        ("compute_rms_vs_field", "mtf_tabs", "rms_vs_field_panel"),
        ("compute_back_aperture", "field_tabs", "back_aperture_panel"),
    ],
)
def test_a_tabs_analysis_runs_only_while_it_shows(window, monkeypatch, method, tabs, panel):
    calls = count_calls(monkeypatch, window, method)
    settle(window)
    assert calls == []
    getattr(window, tabs).setCurrentWidget(getattr(window, panel))
    assert len(calls) == 1  # as soon as it is selected
    window.recompute_and_redraw()  # the fast path never runs it
    assert len(calls) == 1
    window.update_slow_plots()
    assert len(calls) == 2


def test_the_footprint_tab_gives_the_field_of_view(window):
    window.mtf_tabs.setCurrentWidget(window.footprint_panel)
    assert title(window.footprint_panel).startswith("Field of view x ")
    assert "±2 deg" in title(window.footprint_panel)


def test_the_rms_tab_draws_a_curve_for_each_wavelength(window):
    window.mtf_tabs.setCurrentWidget(window.rms_vs_field_panel)
    assert curve_count(window.rms_vs_field_panel) == 1
    window.model.state.fields[1].wavelength_nm = 486.0
    settle(window)
    assert curve_count(window.rms_vs_field_panel) == 2


def test_the_menu_marks_the_back_aperture_and_shows_its_tab(window):
    panel = window.back_aperture_panel
    window.field_tabs.setCurrentWidget(panel)
    assert title(panel.footprint_plot) == NO_BACK_APERTURE_TITLE
    window.field_tabs.setCurrentIndex(0)
    side_view = window.side_view
    assert not side_view.role_markers.back_aperture_tag.isVisible()

    element_menu_action(window, 0, "Back aperture").trigger()
    settle(window)
    assert back_aperture_index(window.model.state) == 0
    assert window.field_tabs.currentWidget() is panel
    assert "inside" in title(panel.footprint_plot)
    assert "beam centre" in title(panel.walk_plot)
    assert side_view.role_markers.back_aperture_tag.isVisible()
    panel.walk_button.click()
    assert panel.stack.currentWidget() is panel.walk_plot

    action = element_menu_action(window, 0, "Back aperture")
    assert action.isChecked()
    action.trigger()
    settle(window)
    assert back_aperture_index(window.model.state) is None
    assert not side_view.role_markers.back_aperture_tag.isVisible()


def test_the_two_tags_of_one_element_do_not_overlap(window):
    window.set_stop(0)
    window.set_back_aperture(0)
    settle(window)
    markers = window.side_view.role_markers
    assert markers.back_aperture_tag.pos().y() < markers.stop_tag.pos().y()


def test_marking_the_back_aperture_can_be_undone(window):
    window.set_back_aperture(0)
    settle(window)
    window.undo()
    assert back_aperture_index(window.model.state) is None


def test_a_collimated_output_takes_the_place_of_the_image_readouts(window):
    status = window.status_label
    assert "RMS=" in status.text() and "Collimated" not in status.text()
    assert status.toolTip() == F_NUMBER_HELP  # the f-number's, until the output is collimated

    window.model.delete_element(0)
    # Behind the source plane (z = 100), which beams at two angles leave where it is (#286).
    window.model.insert_element(window.model.make_paraxial_lens(100.0, 150.0, 25.4))
    window.model.insert_element(window.model.make_paraxial_lens(50.0, 300.0, 25.4))
    window.side_view.rebuild_element_graphics()
    settle(window)
    assert "Collimated: 0 µrad" in status.text()
    assert "Ø5.0 mm (0.50x)" in status.text() and "angle -2.00x" in status.text()
    for meaningless in ("RMS=", "EFL=", "BFL=", "f/", "Airy"):
        assert meaningless not in status.text()
    assert "image z=" in status.text()
    assert "image-plane plots say little" in status.toolTip()


def test_the_output_is_not_measured_during_a_drag(window, monkeypatch):
    calls = count_calls(monkeypatch, window, "compute_collimation")
    monkeypatch.setattr(window, "is_dragging", lambda: True)
    window.recompute_and_redraw()
    assert calls == []


def test_every_new_tab_copes_with_an_empty_bench(window):
    window.model.delete_element(0)
    window.side_view.rebuild_element_graphics()
    for tabs, panel in (
        (window.mtf_tabs, window.footprint_panel),
        (window.mtf_tabs, window.rms_vs_field_panel),
        (window.field_tabs, window.back_aperture_panel),
    ):
        tabs.setCurrentWidget(panel)
        settle(window)
    assert "Collimated" not in window.status_label.text()
