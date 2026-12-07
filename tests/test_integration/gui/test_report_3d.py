"""GUI tests: the 3D view, the live report and the distortion tab."""

import numpy as np
import pytest
from PyQt6.QtTest import QTest

from raycrafter.core.examples import basic_microscope
from raycrafter.core.state import BeamField
from raycrafter.gui import report_actions
from raycrafter.gui.main_window import MainWindow
from raycrafter.report.html_report import REPORT_TITLE_KEY


def test_the_3d_view_follows_the_bench_once_changes_settle(application):
    """Issue #52: View > Show 3D View opens a window that is not updated during a drag."""
    window = MainWindow()
    window.show()
    application.processEvents()
    assert window.view_3d is None  # OpenGL is loaded only when asked for

    window.view_3d_action.trigger()
    view = window.view_3d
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

    view.close()
    window.model.delete_element(1)
    window.update_slow_plots()
    assert view.scene is scene_before  # a closed view costs nothing
    window.view_3d_action.trigger()  # opening it again brings it up to date
    assert len([item for item in view.scene.objects if item.kind == "lens"]) == 1
    window.close()


def test_the_3d_view_frames_a_folded_design_and_draws_its_mirror(application):
    """#155: the camera fits the folded design, whose light goes up out of the straight path."""
    from raycrafter.core import fold_mirrors
    from raycrafter.core.scene import build_scene
    from raycrafter.gui.view_3d import View3DWindow, to_view

    window = MainWindow()
    window.model.state.elements.append(fold_mirrors.make_mirror(300.0))
    window.model.state.image_z = 400.0
    scene = build_scene(window.model.state)
    view = View3DWindow()
    view.show_scene(scene)
    assert [item.kind for item in scene.objects].count("mirror") == 1
    low, high = scene.bounds()
    assert high[1] > 90.0  # up to the image plane after the fold at 45 degrees, turning +y
    # The camera looks at the middle of the folded design's bounding box.
    centre = 0.5 * (to_view(low) + to_view(high))
    looked_at = view.gl_view.opts["center"]
    assert [looked_at.x(), looked_at.y(), looked_at.z()] == pytest.approx(centre, abs=1e-3)
    view.close()
    window.close()


class QuickReport:
    """Stands in for the report process: no second Python is started."""

    def __call__(self, design: dict) -> str:
        names = ", ".join(lens["part_number"] for lens in design["elements"])
        return f"<html><body>lenses: {names}</body></html>"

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


def test_the_distortion_tab_is_computed_when_shown_and_follows_the_design(application):
    window = MainWindow()
    window.model.state = basic_microscope()
    window.show_replaced_design()
    window.update_slow_plots()
    panel = window.distortion_panel
    assert panel.image_curve.getData()[0] is None  # not computed while another tab shows

    window.field_tabs.setCurrentWidget(panel)
    assert "Max distortion" in panel.grid_plot.getPlotItem().titleLabel.text
    image_x, image_y = panel.image_curve.getData()
    assert np.nanmax(np.abs(image_y)) == pytest.approx(20.0 * 0.5 / np.sqrt(2.0))

    panel.centroid_checkbox.setChecked(True)
    assert panel.reference == "centroid"
    panel.height_button.setChecked(True)
    assert panel.stack.currentWidget() is panel.height_plot
    assert panel.height_curve.getData()[1][-1] == pytest.approx(0.5)

    # With beams that pivot where the microscope images, there is nothing to show, and the
    # title says why.
    window.model.set_finite_object(False)
    window.update_slow_plots()
    assert "land on one point" in panel.grid_plot.getPlotItem().titleLabel.text
    assert panel.height_curve.getData()[0] is None or panel.height_curve.getData()[0].size == 0


def test_the_distortion_tab_shows_beams_against_either_rule(application):
    window = MainWindow()
    window.model.state.fields.append(BeamField(angle_deg=5.0))
    window.show_replaced_design()
    window.recompute_and_redraw()
    panel = window.distortion_panel
    assert panel.mapping_box.isHidden()
    window.field_tabs.setCurrentWidget(panel)
    assert not panel.mapping_box.isHidden()
    assert panel.height_button.text() == "Against angle"
    assert panel.grid_plot.getPlotItem().titleLabel.text.endswith("(f-tan θ)")
    assert panel.theta_curve.getData()[1][-1] == pytest.approx(5.0)

    panel.mapping_box.setCurrentIndex(panel.mapping_box.findData("f-theta"))
    assert panel.grid_plot.getPlotItem().titleLabel.text.endswith("(f-θ)")
