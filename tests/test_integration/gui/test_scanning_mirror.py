"""GUI tests: a scanning mirror part way along the path (#375): the mirror bar's "Scan" popup,
the fields it makes and the pattern of two scanners."""

from PyQt6.QtCore import Qt

from raycrafter.core.state import ScanPattern
from raycrafter.gui.tool_palette import Tool

from .helpers import FakeClick, scene_point_on_axis
from .test_fold_mirrors import mirror_of, window_with_a_placed_mirror


def test_the_scan_popup_makes_the_mirror_scan_and_the_fields_follow(application):
    window = window_with_a_placed_mirror(application)
    settings = window.context_bar.mirror_settings
    beams = len(window.model.state.fields)
    application.processEvents()
    button_geometry = settings.scan_button.geometry()
    settings.scan_button.click()
    assert settings.scan_settings.isVisible()
    settings.scan_settings.scanning_box.setChecked(True)
    window.recompute_and_redraw()
    application.processEvents()
    assert mirror_of(window).scan is not None
    assert len(window.model.state.fields) == 3 * beams
    names = [window.field_editor.field_list.item(i).text() for i in range(3 * beams)]
    scanner_name = mirror_of(window).name
    assert names[0].endswith(f"scan {scanner_name} -5°")
    assert names[-1].endswith(f"scan {scanner_name} 5°")
    assert settings.quick_scan.isVisible()  # the boxes show that it scans
    assert settings.scan_button.geometry() == button_geometry  # nothing moves
    assert not window.field_editor.add_button.isEnabled()

    settings.scan_settings.count_box.setValue(5)
    window.recompute_and_redraw()
    assert len(window.model.state.fields) == 5 * beams

    settings.scan_settings.scanning_box.setChecked(False)
    window.recompute_and_redraw()
    assert mirror_of(window).scan is None
    assert len(window.model.state.fields) == beams
    window.close()


def test_two_scanners_offer_the_pattern(application):
    window = window_with_a_placed_mirror(application, 200.0)
    model = window.model
    model.set_mirror_scan(1)
    window.tool_palette.tool_actions[Tool.ADD_MIRROR].trigger()
    side_view = window.side_view
    side_view.on_scene_clicked(FakeClick(scene_point_on_axis(side_view, 230.0)))
    window.recompute_and_redraw()
    settings = window.context_bar.mirror_settings
    popup = settings.scan_settings
    assert not popup.pattern_box.isEnabled()  # only one mirror scans
    popup.scanning_box.setChecked(True)
    window.recompute_and_redraw()
    application.processEvents()
    assert popup.pattern_box.isEnabled()
    popup.pattern_box.setCurrentIndex(popup.pattern_box.findData(ScanPattern.GRID))
    popup.pattern_box.activated.emit(popup.pattern_box.currentIndex())
    window.recompute_and_redraw()
    assert model.state.scan_pattern == ScanPattern.GRID
    window.close()


def axis_quantity(panel, side: str) -> str:
    """The axis label without the " · Field N" the sweep plots add to name the field swung."""
    return panel.getPlotItem().getAxis(side).labelText.split(" · ")[0]


def test_sweep_plots_name_their_axis_scan_angle(application):
    """#388: the window's plots against the swept angle say "scan angle" when the sweep turns
    the first scanner, and "field angle" again once it no longer scans."""
    window = window_with_a_placed_mirror(application)
    model = window.model
    # The window's own panels.
    quality = window.quality_panel
    panels = {
        "bottom": [quality.rms_panel, quality.wavefront_panel, window.vignetting_panel],
        "left": [
            window.curvature_panel.field_curvature,
            window.distortion_panel.distortion,
        ],
    }

    # Quality plots can append the swept field after a middle dot. The axis
    # quantity and units must still switch on every plot, including those without it.
    def labels() -> set[str]:
        for panel in panels["bottom"]:
            panel.refresh(model)
        panels["left"][0].show_result(model.compute_field_curvature(), 0.0)
        panels["left"][1].show_result(model.compute_distortion(), 0.0)
        return {
            axis_quantity(panel, side)
            for side, side_panels in panels.items()
            for panel in side_panels
        }

    model.set_mirror_scan(1)
    model.state.selected_field_index = len(model.state.fields) - 1
    assert labels() == {"scan angle (deg)"}
    model.set_mirror_scan(1, scanning=False)
    labels()
    # The distortion of a beam on the axis is not shown, so its axis is left out here.
    assert {
        axis_quantity(panel, side)
        for side, panel in [
            *[("bottom", each) for each in panels["bottom"]],
            ("left", panels["left"][0]),
        ]
    } == {"field angle (deg)"}
    window.close()


def test_the_side_view_shows_the_scanners_swing(application):
    """#388: the side view draws a scanning mirror's face faint at the two ends of its scan
    (``MirrorGraphics``), and stops when it no longer scans."""
    window = window_with_a_placed_mirror(application)
    shapes = window.side_view.mirror.shapes

    def shown() -> int:
        return sum(shape.isVisible() for shape in shapes)

    assert shown() == 0
    window.model.set_mirror_scan(1)
    window.recompute_and_redraw()
    assert shown() == 2
    assert all(shape.brush().style() == Qt.BrushStyle.NoBrush for shape in shapes[:2])
    window.model.set_mirror_scan(1, scanning=False)
    window.recompute_and_redraw()
    assert shown() == 0
    window.close()
