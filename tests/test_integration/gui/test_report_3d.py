"""GUI tests: the 3D view, the live report and the distortion tab."""

import numpy as np
import pytest
from PyQt6.QtCore import Qt
from PyQt6.QtTest import QTest

from raycrafter import palette
from raycrafter.core.examples import basic_microscope
from raycrafter.core.state import BeamField
from raycrafter.gui import report_actions
from raycrafter.gui.docked_views import DockedView
from raycrafter.gui.main_window import MainWindow
from raycrafter.report.html_report import REPORT_TITLE_KEY


def test_the_3d_view_follows_the_bench_once_changes_settle(application):
    """Issue #52, #499: the 3D button shows the bench in 3D, not updated during a drag."""
    window = MainWindow()
    window.show()
    application.processEvents()
    assert window.docked.view_3d is None  # OpenGL is loaded only when asked for

    window.docked.buttons.buttons[DockedView.VIEW_3D].click()
    view = window.docked.view_3d
    assert view.isVisible()
    assert [item.name for item in view.scene.objects if item.kind == "lens"] == ["ACT508-200-A"]
    item_count = len(view.gl_view.items)

    window.model.add_lens("LA1509-A")
    window.show_new_design()
    window.recompute_and_redraw()
    window.update_slow_plots()
    assert len([item for item in view.scene.objects if item.kind == "lens"]) == 2
    assert len(view.gl_view.items) > item_count

    # While something is dragged, the view is left as it was.
    scene_before = view.scene
    window.is_dragging = lambda: True
    window.update_slow_plots()
    assert view.scene is scene_before
    del window.is_dragging

    camera_distance = view.gl_view.opts["distance"]
    view.view_buttons["Side"].click()
    assert view.gl_view.opts["azimuth"] == -90 and view.gl_view.opts["elevation"] == 0
    assert view.gl_view.opts["distance"] != camera_distance

    window.docked.buttons.buttons[DockedView.VIEW_3D].click()  # clicked again: the plots come back
    window.model.delete_element(1)
    window.update_slow_plots()
    assert view.scene is scene_before  # a closed view costs nothing
    window.docked.buttons.buttons[
        DockedView.VIEW_3D
    ].click()  # opening it again brings it up to date
    assert len([item for item in view.scene.objects if item.kind == "lens"]) == 1
    window.close()


def test_the_3d_view_frames_a_folded_design_and_draws_its_mirror(application):
    """#155: the camera fits the folded design, whose light goes up out of the straight path."""
    from raycrafter.core import fold_mirrors
    from raycrafter.core.scene import build_scene
    from raycrafter.gui.view_3d import View3D, to_view

    window = MainWindow()
    window.model.state.elements.append(fold_mirrors.make_mirror(300.0))
    window.model.state.image_z = 400.0
    scene = build_scene(window.model.state)
    view = View3D()
    view.show_scene(scene)
    assert [item.kind for item in scene.objects].count("mirror") == 1
    low, high = scene.bounds()
    assert high[1] > 90.0  # up to the image plane after the fold at 45 degrees, turning +y
    # The camera looks at the middle of the folded design's bounding box.
    centre = 0.5 * (to_view(low, view.lying) + to_view(high, view.lying))
    looked_at = view.gl_view.opts["center"]
    assert [looked_at.x(), looked_at.y(), looked_at.z()] == pytest.approx(centre, abs=1e-3)
    view.close()
    window.close()


class QuickReport:
    """Stands in for the report process: no second Python is started."""

    def __call__(self, design: dict) -> str:
        names = ", ".join(lens["part_number"] for lens in design["elements"])
        return f"<html><body>lenses: {names}</body></html>"

    def panel(self, design: dict) -> str:
        raise AssertionError("no design here has a part that comes later")

    def close(self) -> None:
        pass


def test_generate_report_opens_one_page_that_follows_the_design(application, monkeypatch):
    """Issue #68: the report page updates itself, and the button opens no second tab."""
    opened = []
    monkeypatch.setattr(report_actions, "ReportProcess", QuickReport)
    monkeypatch.setattr(report_actions.webbrowser, "open", opened.append)
    window = MainWindow()
    window.web_report_action.trigger()
    reports = window.reports
    assert opened == [reports.server.url]

    def shown() -> str:
        return reports.live_report.latest()[1]

    def wait_until(condition) -> None:
        for _ in range(500):
            if condition():
                return
            QTest.qWait(10)
        raise AssertionError("timed out")

    wait_until(lambda: "lenses: ACT508-200-A" in shown())

    with reports.live_report.watching():  # the page is open in the browser
        window.web_report_action.trigger()
        assert len(opened) == 1
        assert "updates itself" in window.statusBar().currentMessage()

        # Nothing is handed over during a drag; the change arrives once it ends.
        window.model.add_lens("LA1509-A")
        window.is_dragging = lambda: True
        window.show_new_design()
        window.recompute_and_redraw()
        window.update_slow_plots()
        assert reports.live_report._design_revision == 1
        del window.is_dragging
        window.update_slow_plots()
        assert reports.live_report._design_revision == 2

    window.web_report_action.trigger()  # the tab was closed, and the report is wanted again
    assert len(opened) == 2

    server = reports.server
    window.close()
    assert window.reports.server is None
    with pytest.raises(RuntimeError, match="not running"):
        server.url


def test_the_live_report_is_titled_with_the_project_from_the_first_page(
    application, monkeypatch, tmp_path
):
    """The first request already carries the design's name, not only those after a change."""
    requests = []

    class TitledReport(QuickReport):
        def __call__(self, design: dict) -> str:
            requests.append(design)
            return super().__call__(design)

    monkeypatch.setattr(report_actions, "ReportProcess", TitledReport)
    monkeypatch.setattr(report_actions.webbrowser, "open", lambda url: None)
    window = MainWindow()
    window.model.project_path = tmp_path / "scan lens.raycrafter"
    window.web_report_action.trigger()
    for _ in range(500):
        if requests:
            break
        QTest.qWait(10)
    assert requests and requests[0][REPORT_TITLE_KEY] == "scan lens"
    window.close()


def test_the_distortion_is_computed_when_shown_and_follows_the_design(application):
    window = MainWindow()
    window.model.state = basic_microscope()
    window.show_replaced_design()
    window.update_slow_plots()
    field_of_view = window.footprint_panel
    combined = window.distortion_panel
    plot_widget = field_of_view.plot_widget

    # The field of view: the largest distortion in the title, and the chief rays' grid alone,
    # no undistorted grid over it (Rob 261213).
    window.show_tab(field_of_view)
    assert "Distortion " in plot_widget.getPlotItem().titleLabel.text
    grid = plot_widget.getPlotItem().listDataItems()[0]
    assert grid.opts["pen"].color().name() == palette.FOOTPRINT_GRID
    lines = plot_widget.getPlotItem().listDataItems()
    assert not [item for item in lines if item.opts["pen"].style() == Qt.PenStyle.DashLine]

    # "Spot centroid" lives in the Distortion tab and applies to both (Rob 261213).
    combined.centroid_checkbox.setChecked(True)
    assert combined.reference == "centroid"
    assert "Distortion" in plot_widget.getPlotItem().titleLabel.text

    # Against object height.
    window.show_tab(combined)
    assert combined.distortion.curve.getData()[1][-1] == pytest.approx(0.5)

    # With beams that pivot where the microscope images, there is nothing to show, and the
    # title says why.
    window.model.set_finite_object(False)
    window.update_slow_plots()
    data = combined.distortion.curve.getData()[0]
    assert data is None or data.size == 0
    window.show_tab(field_of_view)
    assert plot_widget.getPlotItem().titleLabel.text.count("on one point") == 1  # said once


def test_the_distortion_of_beams_follows_either_rule(application):
    window = MainWindow()
    window.model.state.fields.append(BeamField(angle_deg=5.0))
    window.show_replaced_design()
    window.recompute_and_redraw()
    field_of_view = window.footprint_panel
    window.show_tab(field_of_view)
    window.update_shown_plots()
    # One title line, the largest distortion by both rules (no drop-down, Rob 261213).
    title = field_of_view.plot_widget.getPlotItem().titleLabel.text
    assert "<br>" not in title
    assert "f-tan θ, " in title and title.endswith(" f-θ")

    # Against field angle, both rules drawn.
    combined = window.distortion_panel
    window.show_tab(combined)
    assert combined.distortion.theta_curve.getData()[1][-1] == pytest.approx(5.0)


def test_the_narrow_plots_keep_their_legends_off_the_curves(application):
    """When the two shared a tab the legends sat on the curves and the curvature's axis label was
    clipped (#345 review): short names, a short label, the legend in an empty corner; both
    plots reach the design's most oblique field (12 degrees, the curvature stopped at 10)."""
    from raycrafter.gui.analysis_panels import corner_away_from_data

    window = MainWindow()
    window.model.state.fields.append(BeamField(angle_deg=12.0))
    window.show_replaced_design()
    window.recompute_and_redraw()
    window.show_tab(window.curvature_panel)
    window.update_shown_plots()
    curvature = window.curvature_panel.field_curvature
    assert curvature.tangential_curve.getData()[1][-1] == pytest.approx(12.0)
    window.show_tab(window.distortion_panel)
    window.update_shown_plots()
    distortion = window.distortion_panel.distortion
    assert distortion.curve.getData()[1][-1] == pytest.approx(12.0)
    names = [label.text for _sample, label in curvature.legend.items]
    assert names == ["T", "S"]
    assert curvature.getPlotItem().getAxis("bottom").labelText.startswith("focus shift (")
    # The legend's corner has no curve point under it.
    for plot in (curvature, distortion):
        (x_low, x_high), (y_low, y_high) = plot.getPlotItem().getViewBox().viewRange()
        curves = [item.getData() for item in plot.getPlotItem().listDataItems()]
        offset = plot.legend.opts["offset"]
        assert offset == corner_away_from_data(curves, (x_low, x_high), (y_low, y_high))
    window.close()


def test_a_legend_goes_to_the_corner_with_fewest_points():
    from raycrafter.gui.analysis_panels import corner_away_from_data

    rising_right = (
        np.linspace(0.0, 1.0, 11),
        np.linspace(0.0, 1.0, 11),
    )  # bottom left to top right
    assert corner_away_from_data([rising_right], (-1.0, 1.0), (0.0, 1.0)) == (5, 5)  # top left
    rising_left = (-rising_right[0], rising_right[1])
    assert corner_away_from_data([rising_left], (-1.0, 1.0), (0.0, 1.0)) == (-5, 5)  # top right


def test_the_spot_and_field_of_view_name_their_axes_inside_the_plot(application):
    """Rob 261213: the axes' names sit at the far ends of the axes, inside the plot, so the
    plot gains the room the labels beside the axes took."""
    import pyqtgraph as pg

    window = MainWindow()
    for widget in (window.spot_panel, window.footprint_panel.plot_widget):
        plot = widget.getPlotItem()
        assert not plot.getAxis("bottom").label.isVisible()
        assert not plot.getAxis("left").label.isVisible()
        names = [
            item.textItem.toPlainText()
            for item in plot.getViewBox().childItems()
            if isinstance(item, pg.TextItem)
        ]
        assert any(name.startswith("x (") for name in names)
        assert any(name.startswith("y (") for name in names)


def test_a_design_folded_upwards_opens_lying_across_a_wide_window(application):
    """A periscope is taller than wide: the opening view lays it on its side, so its length
    runs across a wide window; the named views still show it upright."""
    from raycrafter.core import fold_mirrors
    from raycrafter.core.scene import build_scene
    from raycrafter.gui.view_3d import View3D, is_tall

    window = MainWindow()
    window.model.state.elements.append(fold_mirrors.make_mirror(50.0))
    window.model.state.image_z = 400.0  # 350 mm up after the fold, 50 mm along the axis
    scene = build_scene(window.model.state)
    assert is_tall(scene)
    view = View3D()
    view.resize(1200, 500)
    view.show_scene(scene)
    assert view.lying
    view.set_view("Side")
    assert not view.lying
    view.set_view("3D")
    assert view.lying
    view.close()
    window.close()
