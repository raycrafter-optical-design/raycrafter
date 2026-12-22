"""GUI tests: the "Footprints" tab (#238) and the renamed "Field of view" tab."""

import numpy as np
import pyqtgraph as pg
import pytest

from raycrafter.core.footprint_diagram import IMAGE_PLANE, footprint_magnification
from raycrafter.core.state import BeamField
from raycrafter.gui.main_window import MainWindow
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


def title(panel) -> str:
    return panel.plot_widget.getPlotItem().titleLabel.text


def legend_entries(panel) -> list[str]:
    return [label.text for _sample, label in panel.legend.items]


def scatter_count(panel) -> int:
    items = panel.plot_widget.getPlotItem().items
    return sum(isinstance(item, pg.ScatterPlotItem) for item in items)


def test_the_drop_down_lists_every_surface_and_the_diagram_follows_the_choice(window):
    panel = window.footprint_diagram_panel
    window.show_tab(panel)
    labels = [panel.surface_box.itemText(row) for row in range(panel.surface_box.count())]
    assert labels == [
        "ACT508-200-A (front)",
        "ACT508-200-A (surface 2)",
        "ACT508-200-A (back)",
        "Image plane",
    ]
    assert panel.surface_box.currentText() == "ACT508-200-A (front)"
    assert legend_entries(panel) == ["Field 0: +0.0 deg", "Field 1: +2.0 deg"]
    assert "max radius" in panel.plot_widget.toolTip()  # the numbers: no text under the plot
    assert "50.8 mm aperture" in panel.plot_widget.toolTip()

    row = panel.surface_box.findText("Image plane")
    panel.surface_box.setCurrentIndex(row)
    panel._on_surface_chosen(row)  # as a click on the entry does
    assert title(panel).startswith("Image plane · footprints ×")  # two dots, magnified
    assert "no clear aperture" in panel.plot_widget.toolTip()


def test_the_choice_is_kept_as_the_design_changes_and_dropped_with_its_element(window):
    panel = window.footprint_diagram_panel
    window.show_tab(panel)
    row = panel.surface_box.findText("ACT508-200-A (back)")
    panel.surface_box.setCurrentIndex(row)
    panel._on_surface_chosen(row)
    window.model.state.fields[1].angle_deg = 3.0
    settle(window)
    assert panel.surface_box.currentText() == "ACT508-200-A (back)"
    assert not panel.plot_widget.getPlotItem().titleLabel.isVisible()

    window.model.delete_element(0)
    window.side_view.rebuild_element_graphics()
    settle(window)
    assert panel.surface_box.currentText() == "Image plane"  # no lens left: the default


def test_until_one_is_chosen_the_diagram_follows_the_back_aperture(window):
    panel = window.footprint_diagram_panel
    window.show_tab(panel)
    window.model.insert_element(window.model.make_aperture(320.0, 7.0))
    window.side_view.rebuild_element_graphics()
    settle(window)
    assert panel.surface_box.currentText() == "ACT508-200-A (front)"  # the first lens
    element_menu_action(window, 1, "Back aperture").trigger()  # the right-click route still works
    window.show_tab(panel)  # marking it brought the back aperture's tab to the front
    settle(window)
    assert panel.surface_box.currentText() == "Aperture Ø7 mm [back aperture]"
    assert "7 mm aperture" in panel.plot_widget.toolTip()


def test_the_diagram_is_computed_only_while_the_tab_shows(window, monkeypatch):
    calls = []
    original = window.model.compute_footprint_diagram

    def counted(*arguments):
        calls.append(arguments)
        return original(*arguments)

    monkeypatch.setattr(window.model, "compute_footprint_diagram", counted)
    settle(window)
    assert calls == []
    window.show_tab(window.footprint_diagram_panel)
    assert len(calls) == 1
    window.recompute_and_redraw()  # the fast path never runs it
    assert len(calls) == 1
    window.update_slow_plots()
    assert len(calls) == 2


def test_a_cut_off_beam_is_drawn_with_hollow_markers_and_says_how_much_is_inside(window):
    panel = window.footprint_diagram_panel
    window.show_tab(panel)
    window.model.state.fields[0].diameter_mm = 80.0  # wider than the 50.8 mm lens
    settle(window)
    tip = panel.plot_widget.toolTip()
    assert "inside" in tip and "100% inside" not in tip
    # Per field: filled, hollow (the cut-off rays) and the chief ray's cross.
    assert scatter_count(panel) > 4


def test_the_diagram_copes_with_an_empty_bench(window):
    window.model.delete_element(0)
    window.side_view.rebuild_element_graphics()
    window.show_tab(window.footprint_diagram_panel)
    settle(window)
    assert window.footprint_diagram_panel.surface_box.count() == 1


def drawn_ray_count(panel) -> int:
    items = panel.plot_widget.getPlotItem().items
    return sum(len(item.data) for item in items if isinstance(item, pg.ScatterPlotItem))


def test_fill_beams_is_off_by_default_and_adds_the_area_rays_when_ticked(window):
    panel = window.footprint_diagram_panel
    window.show_tab(panel)
    settle(window)
    assert not panel.fill_beams_box.isChecked()
    assert panel.fill_beams_box.text() == "Fill beams"
    rim_only = drawn_ray_count(panel)
    panel.fill_beams_box.setChecked(True)  # recomputes as a surface choice does
    settle(window)
    assert drawn_ray_count(panel) > rim_only


def test_the_legend_lies_over_the_plot_and_fits_in_it(window):
    for index in range(13):
        window.model.state.fields.append(BeamField(angle_deg=0.4 * (index + 1)))
    settle(window)
    panel = window.footprint_diagram_panel
    window.show_tab(panel)
    panel.resize(500, 380)
    settle(window)
    assert len(legend_entries(panel)) == 15
    assert panel.legend.parentItem() is panel.plot_widget.getViewBox()
    assert panel.plot_widget.width() == pytest.approx(panel.width(), abs=2)  # no column beside
    assert panel.legend.height() <= panel.plot_widget.getViewBox().height()


def test_tiny_footprints_far_apart_are_magnified_where_they_are(application):
    """Several angles at the image of a lens: dots, unless each is drawn enlarged."""
    model = act508_model()
    model.autofocus()
    for angle in (2.0, 4.0):
        model.state.fields.append(BeamField(angle_deg=angle, diameter_mm=10.0))
    result = model.compute_footprint_diagram(IMAGE_PLANE)
    magnified = footprint_magnification(result)
    assert magnified is not None and magnified.factor >= 10
    for footprint, centre in zip(result.footprints, magnified.centres_mm):
        assert np.hypot(footprint.x.mean() - centre[0], footprint.y.mean() - centre[1]) < 0.05

    at_the_lens = model.compute_footprint_diagram(0)  # footprints as large as the beams
    assert footprint_magnification(at_the_lens) is None
    model.remove_fields([1, 2])  # one angle: nothing to keep apart
    assert footprint_magnification(model.compute_footprint_diagram(IMAGE_PLANE)) is None


def test_choosing_a_plot_tab_never_shrinks_the_side_view(application):
    """#288: the footprint diagram's wrapped summary made its panel ask for ~480 px of height,
    and the window gave the side view's rows up for it. At a laptop's window size, every
    tab of the middle group keeps the side view as tall as it was."""
    window = MainWindow(act508_model())
    window.resize(1436, 754)
    window.show()
    for index in range(2):
        window.model.state.fields.append(BeamField(angle_deg=7.5 * (index + 1)))
    settle(window)
    side_row = window.ipython.row
    height_before = side_row.height()
    assert side_row.isVisible() and height_before > 150
    tabs = window.tabs_holding(window.footprint_diagram_panel)
    for index in [*range(tabs.count()), 0]:
        tabs.setCurrentIndex(index)
        settle(window)
        application.processEvents()
        assert side_row.isVisible()
        assert side_row.height() == height_before, tabs.tabText(index)
    window.close()


def test_with_scanners_the_footprints_have_no_legend(window):
    # Rob (261221): a field per scan point makes a legend that hides the plot
    panel = window.footprint_diagram_panel
    window.show_tab(panel)
    assert legend_entries(panel)
    window.model.insert_scanner("QS7X-AG", 20.0)
    window.side_view.rebuild_element_graphics()  # as after a placement in the window
    settle(window)
    assert scatter_count(panel) > 0
    assert legend_entries(panel) == []
