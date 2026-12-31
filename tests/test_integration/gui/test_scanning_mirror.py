"""GUI tests: a scanning mirror part way along the path (#375): the mirror bar's "Scans" box,
the fields it makes and the pattern of two scanners."""

from PyQt6.QtCore import Qt

from raycrafter.core.scanners import beam_fill
from raycrafter.core.state import MirrorShape

from .helpers import NARROW_SCREEN_PX, WIDEST_MINIMUM_PX
from .test_fold_mirrors import mirror_of, window_with_a_placed_mirror


def test_the_scans_box_makes_the_mirror_scan_and_the_fields_follow(application):
    window = window_with_a_placed_mirror(application)
    settings = window.context_bar.mirror_settings
    beams = len(window.model.state.fields)
    application.processEvents()
    scans_box = settings.quick_scan.scans_box
    box_geometry = scans_box.geometry()
    assert not settings.quick_scan.count_box.isEnabled()  # the boxes wait for it to scan
    scans_box.setChecked(True)
    window.recompute_and_redraw()
    application.processEvents()
    assert mirror_of(window).scan is not None
    assert len(window.model.state.fields) == 3 * beams
    names = [window.field_editor.field_list.item(i).text() for i in range(3 * beams)]
    scanner_name = mirror_of(window).name
    assert names[0].endswith(f"scan {scanner_name} -5°")
    assert names[-1].endswith(f"scan {scanner_name} 5°")
    assert settings.quick_scan.count_box.isEnabled()  # the boxes show that it scans
    assert scans_box.geometry() == box_geometry  # nothing moves
    assert not window.field_editor.add_button.isEnabled()

    settings.quick_scan.count_box.setValue(5)
    window.recompute_and_redraw()
    assert len(window.model.state.fields) == 5 * beams

    scans_box.setChecked(False)
    window.recompute_and_redraw()
    assert mirror_of(window).scan is None
    assert len(window.model.state.fields) == beams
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


def test_a_plain_scanning_mirror_shows_how_the_beam_fills_it(application):
    """#633: the group that a catalogue scanner has, on the mirror page while the mirror scans."""
    window = window_with_a_placed_mirror(application, z_mm=30.0)  # in front of the lens
    settings = window.context_bar.mirror_settings
    controls = settings.beam_fill
    assert not controls.isVisible()

    def places() -> list:
        window.recompute_and_redraw()
        application.processEvents()
        others = (settings.shape_slot, settings.face_settings, settings.quick_scan)
        return [each.geometry() for each in others]

    before = places()
    settings.quick_scan.scans_box.setChecked(True)
    assert places() == before  # nothing moves
    fill = beam_fill(window.model.state)
    assert controls.isVisible() and controls.picture.fill == fill
    assert controls.fill_box.value() == round(100.0 * fill.fraction)
    assert "power" in controls.pictures.toolTip()

    controls.fill_box.setValue(50.0)
    window.recompute_and_redraw()
    assert abs(beam_fill(window.model.state).fraction - 0.5) < 0.01

    # Beside the two sizes of a rectangle there is room for the picture alone
    for shape in (MirrorShape.ELLIPSE, MirrorShape.RECTANGLE):
        window.model.set_mirror(0, shape=shape)
        window.recompute_and_redraw()
        window.tools.show_selected_mirror()
        application.processEvents()
        assert controls.isVisible() and controls.picture.isVisible()
        assert controls.fill_box.isVisible() == (shape != MirrorShape.RECTANGLE)
        assert window.minimumSizeHint().width() <= WIDEST_MINIMUM_PX

    settings.quick_scan.scans_box.setChecked(False)
    window.recompute_and_redraw()
    assert not controls.isVisible()
    window.close()


def test_the_beam_fill_gives_way_to_the_designs_in_a_narrow_window(application):
    """#635: the mirror's settings already fill the bar of the narrowest screen."""
    window = window_with_a_placed_mirror(application, z_mm=30.0)
    window.model.add_named_design("A design with a fairly long name", "")
    window.design_bar.refresh()
    settings = window.context_bar.mirror_settings
    settings.quick_scan.scans_box.setChecked(True)
    window.recompute_and_redraw()
    for width_px in (NARROW_SCREEN_PX, 1600, NARROW_SCREEN_PX, 1600):
        window.resize(width_px, 800)
        for _ in range(3):
            application.processEvents()
        assert window.context_bar.pages.isVisible() and window.design_bar.isVisible()
        assert settings.beam_fill.isVisible() == (width_px > NARROW_SCREEN_PX)
    window.model.is_modified = False
    window.close()
