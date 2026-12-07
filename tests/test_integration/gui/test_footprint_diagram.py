"""GUI tests: the "Footprint diagram" tab (#238) and the renamed "Field of view" tab."""

import pyqtgraph as pg
import pytest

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


def tab_names(window: MainWindow) -> list[str]:
    tabs = window.mtf_tabs
    return [tabs.tabText(index) for index in range(tabs.count())]


def title(panel) -> str:
    return panel.plot_widget.getPlotItem().titleLabel.text


def legend_entries(panel) -> list[str]:
    return [label.text for _sample, label in panel.legend.items]


def scatter_count(panel) -> int:
    items = panel.plot_widget.getPlotItem().items
    return sum(isinstance(item, pg.ScatterPlotItem) for item in items)


def test_the_footprint_diagram_is_a_visible_tab_and_the_old_footprint_says_what_it_is(window):
    names = tab_names(window)
    assert "Footprint diagram" in names
    assert "Field of view" in names and "Footprint" not in names
    window.mtf_tabs.setCurrentWidget(window.footprint_panel)
    assert window.mtf_tabs.tabText(window.mtf_tabs.currentIndex()) == "Field of view"
    assert window.footprint_panel.getPlotItem().titleLabel.text.startswith("Field of view")


def test_the_drop_down_lists_every_surface_and_the_diagram_follows_the_choice(window):
    panel = window.footprint_diagram_panel
    window.mtf_tabs.setCurrentWidget(panel)
    labels = [panel.surface_box.itemText(row) for row in range(panel.surface_box.count())]
    assert labels == [
        "ACT508-200-A (front)",
        "ACT508-200-A (surface 2)",
        "ACT508-200-A (back)",
        "Image plane",
    ]
    assert title(panel) == "ACT508-200-A (front)"
    assert legend_entries(panel) == ["Field 0: +0.0 deg", "Field 1: +2.0 deg"]
    assert "aperture Ø50.8000" in panel.summary.text()
    assert "Max radius" in panel.summary.text()

    row = panel.surface_box.findText("Image plane")
    panel.surface_box.setCurrentIndex(row)
    panel._on_surface_chosen(row)  # as a click on the entry does
    assert title(panel) == "Image plane"
    assert "no clear aperture" in panel.summary.text()


def test_the_choice_is_kept_as_the_design_changes_and_dropped_with_its_element(window):
    panel = window.footprint_diagram_panel
    window.mtf_tabs.setCurrentWidget(panel)
    row = panel.surface_box.findText("ACT508-200-A (back)")
    panel.surface_box.setCurrentIndex(row)
    panel._on_surface_chosen(row)
    window.model.state.fields[1].angle_deg = 3.0
    settle(window)
    assert panel.surface_box.currentText() == "ACT508-200-A (back)"
    assert title(panel) == "ACT508-200-A (back)"

    window.model.delete_element(0)
    window.side_view.rebuild_element_graphics()
    settle(window)
    assert panel.surface_box.currentText() == "Image plane"  # no lens left: the default


def test_until_one_is_chosen_the_diagram_follows_the_back_aperture(window):
    panel = window.footprint_diagram_panel
    window.mtf_tabs.setCurrentWidget(panel)
    window.model.insert_element(window.model.make_aperture(320.0, 7.0))
    window.side_view.rebuild_element_graphics()
    settle(window)
    assert title(panel) == "ACT508-200-A (front)"  # the first lens
    element_menu_action(window, 1, "Back aperture").trigger()  # the right-click route still works
    settle(window)
    assert title(panel) == "Aperture Ø7 mm [back aperture]"
    assert "aperture Ø7.0000" in panel.summary.text()


def test_the_diagram_is_computed_only_while_the_tab_shows(window, monkeypatch):
    calls = []
    original = window.model.compute_footprint_diagram

    def counted(*arguments):
        calls.append(arguments)
        return original(*arguments)

    monkeypatch.setattr(window.model, "compute_footprint_diagram", counted)
    settle(window)
    assert calls == []
    window.mtf_tabs.setCurrentWidget(window.footprint_diagram_panel)
    assert len(calls) == 1
    window.recompute_and_redraw()  # the fast path never runs it
    assert len(calls) == 1
    window.update_slow_plots()
    assert len(calls) == 2


def test_a_cut_off_beam_is_drawn_with_hollow_markers_and_says_how_much_is_inside(window):
    panel = window.footprint_diagram_panel
    window.mtf_tabs.setCurrentWidget(panel)
    window.model.state.fields[0].diameter_mm = 80.0  # wider than the 50.8 mm lens
    settle(window)
    assert "inside" in panel.summary.text() and "100% inside" not in panel.summary.text()
    # Per field: filled, hollow (the cut-off rays) and the chief ray's cross.
    assert scatter_count(panel) > 4


def test_the_diagram_copes_with_an_empty_bench(window):
    window.model.delete_element(0)
    window.side_view.rebuild_element_graphics()
    window.mtf_tabs.setCurrentWidget(window.footprint_diagram_panel)
    settle(window)
    assert window.footprint_diagram_panel.surface_box.count() == 1


def drawn_ray_count(panel) -> int:
    items = panel.plot_widget.getPlotItem().items
    return sum(len(item.data) for item in items if isinstance(item, pg.ScatterPlotItem))


def test_fill_beams_is_off_by_default_and_adds_the_area_rays_when_ticked(window):
    panel = window.footprint_diagram_panel
    window.mtf_tabs.setCurrentWidget(panel)
    settle(window)
    assert not panel.fill_beams_box.isChecked()
    assert panel.fill_beams_box.text() == "Fill beams"
    rim_only = drawn_ray_count(panel)
    panel.fill_beams_box.setChecked(True)  # recomputes as a surface choice does
    settle(window)
    assert drawn_ray_count(panel) > rim_only


def test_with_many_fields_the_legend_sits_beside_the_plot_not_over_it(window):
    for index in range(13):
        window.model.state.fields.append(BeamField(angle_deg=0.4 * (index + 1)))
    settle(window)
    panel = window.footprint_diagram_panel
    window.mtf_tabs.setCurrentWidget(panel)
    settle(window)
    assert len(legend_entries(panel)) == 15
    plot_box = panel.plot_widget.geometry()
    legend_box = panel.legend_view.geometry()
    assert not plot_box.intersects(legend_box)
    assert not panel.summary.geometry().intersects(legend_box)


@pytest.mark.parametrize("fields, wavelengths_nm", [(15, (450.0, 550.0, 650.0)), (24, (555.0,))])
def test_the_legend_column_fits_its_text_and_its_height(application, fields, wavelengths_nm):
    """Review round 14: a fixed 150 px column cut off labels with wavelengths, and a long
    legend ran off the bottom of its view."""
    from raycrafter.gui.footprint_diagram_panel import FootprintDiagramPanel

    model = act508_model()
    for index in range(fields - 1):
        model.state.fields.append(BeamField(angle_deg=0.4 * (index + 1)))
    for index, light in enumerate(model.state.fields):
        light.wavelength_nm = wavelengths_nm[index % len(wavelengths_nm)]
    panel = FootprintDiagramPanel()
    panel.resize(700, 420)
    panel.show()
    application.processEvents()
    panel.refresh(model)
    application.processEvents()
    needed = panel.legend_text_size()
    assert panel.legend_view.width() >= needed.width()
    assert panel.legend_view.height() >= needed.height()
    assert panel.plot_widget.width() > panel.legend_view.width()
    panel.close()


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
    tabs = window.mtf_tabs
    for index in [*range(tabs.count()), 0]:
        tabs.setCurrentIndex(index)
        settle(window)
        application.processEvents()
        assert side_row.isVisible()
        assert side_row.height() == height_before, tabs.tabText(index)
    window.close()
