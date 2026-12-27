"""GUI tests: the side view: drawing, fitting, and what is done during a drag."""

from types import SimpleNamespace

import numpy as np
import pytest
from PyQt6.QtCore import QPoint, QPointF, Qt
from PyQt6.QtGui import QWheelEvent
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication, QWidget

from raycrafter import palette
from raycrafter.gui import analysis_tab_control
from raycrafter.gui.analysis_panels import MtfPanel
from raycrafter.gui.gap_dimensions import GapEditor
from raycrafter.gui.main_window import MainWindow
from raycrafter.gui.ray_curves import (
    HIGHLIGHTED_RAY_WIDTH_PX,
    MAX_ALWAYS_SMOOTH_RAYS,
    MAX_SMOOTH_THICK_RAYS,
    RAY_WIDTH_PX,
    THIN_RAY_WIDTH_PX,
)
from raycrafter.gui.style import style_sheet
from raycrafter.gui.tool_palette import Tool
from tests.act508 import act508_model


def test_side_view_has_no_axis_titles(application):
    window = MainWindow(act508_model())
    window.show()
    application.processEvents()

    side = window.side_view.getPlotItem()
    assert not side.getAxis("bottom").label.isVisible()
    assert not side.getAxis("left").label.isVisible()
    window.close()


def test_window_redraws_when_the_beam_is_wider_than_the_lens(application):
    """A 10 mm beam on a Ø2 mm lens crashed the field curvature plot with NaN (issue #3)."""
    window = MainWindow(act508_model())
    window.delete_element(0)
    window.model.add_lens("AC020-004-A")
    window.side_view.rebuild_element_graphics()
    window.recompute_and_redraw()
    window.update_slow_plots()
    window.show_tab(window.ray_fan_panel)  # with its blocked (NaN) rays
    window.update_shown_plots()
    assert "RMS=no light" not in window.status_label.text()
    window.close()


def test_a_selected_lens_looks_different_from_a_hovered_one(application):
    """Both were drawn in the same darker blue (issue #72)."""
    window = MainWindow(act508_model())
    window.model.add_lens("AC254-050-A")
    side_view = window.side_view
    side_view.rebuild_element_graphics()
    window.recompute_and_redraw()
    first, second = side_view.element_graphics

    side_view.set_selected_element(0)
    side_view.set_hovered_element(1)
    assert side_view.element_colour(0) == palette.LENS  # selecting does not darken
    assert side_view.element_colour(1) == palette.LENS_HOVER
    assert first.glow.isVisible() and not second.glow.isVisible()
    assert first.glow.getData()[0] == pytest.approx(first.shape.outline.getData()[0], nan_ok=True)

    side_view.set_selected_element(None)
    assert not first.glow.isVisible()
    window.close()


def test_the_f_number_and_output_wait_until_changes_settle(application, monkeypatch):
    """Holding a spin box's arrow redraws many times; neither is recomputed each time (#13)."""
    window = MainWindow(act508_model())
    window.recompute_and_redraw()
    window.update_slow_plots()
    calls = []
    for name in ("compute_f_number", "compute_collimation"):
        original = getattr(window.model, name)
        monkeypatch.setattr(
            window.model,
            name,
            lambda name=name, original=original: calls.append(name) or original(),
        )

    for diameter_mm in (12.0, 16.0, 20.0):
        window.model.state.selected_field.diameter_mm = diameter_mm
        window.recompute_and_redraw()
    assert calls == []
    assert "f/20.0" in window.status_label.text()

    window.update_slow_plots()
    assert sorted(calls) == ["compute_collimation", "compute_f_number"]
    assert "f/10.0" in window.status_label.text()
    window.close()


def test_drags_defer_the_slow_work_until_release(application):
    """During a drag the f-number keeps its last value and the slower plots fade; on release
    both are recomputed and the plots return to normal."""
    window = MainWindow(act508_model())
    window.recompute_and_redraw()
    window.update_slow_plots()
    assert "f/20.0" in window.status_label.text()
    fade = window.mtf_panel.graphicsEffect()
    assert not fade.isEnabled()

    window.model.state.selected_field.diameter_mm = 20.0  # as if edited during a drag
    window.side_view.element_drag_active = True  # (any drag will do)
    window.recompute_and_redraw()
    assert "f/20.0" in window.status_label.text()  # stale value kept, not recomputed
    assert fade.isEnabled() and not window.slow_timer.isActive()

    window.side_view.on_element_drag_finished()  # mouse released
    window.update_timer.stop()  # redrawn here instead
    window.recompute_and_redraw()
    window.update_slow_plots()  # what the slow timer runs
    assert "f/10.0" in window.status_label.text()
    assert not fade.isEnabled()
    window.close()


def test_side_view_fits_a_long_design_but_not_during_a_drag(application):
    window = MainWindow(act508_model())
    window.show()
    application.processEvents()
    default_z_range = window.side_view.getPlotItem().vb.viewRange()[0]

    window.model.insert_element(window.model.make_paraxial_lens(50.0, z=700.0))
    window.model.state.image_z = 760.0
    window.side_view.rebuild_element_graphics()

    # While a lens is held the axes stay still; they are refitted on release.
    window.side_view.element_drag_active = True
    window.recompute_and_redraw()
    assert window.side_view.getPlotItem().vb.viewRange()[0] == pytest.approx(default_z_range)

    window.side_view.element_drag_active = False
    window.recompute_and_redraw()
    z_min, z_max = window.side_view.getPlotItem().vb.viewRange()[0]
    assert z_min <= 0.0 and z_max > 760.0
    assert window.side_view.image_max_z() > 760.0  # the image plane can be dragged on

    window.files.new_design()
    window.recompute_and_redraw()
    assert window.side_view.getPlotItem().vb.viewRange()[0] == pytest.approx(default_z_range)
    window.close()


def test_trackpad_scrolling_does_not_move_the_plots(application):
    """A two-finger swipe over a plot must leave it still.

    Plots do not zoom or pan, but a QGraphicsView still scrolls on the wheel. Its scroll range
    is only a few pixels, so the picture used to drift about 10 px. This is the bug.
    """
    panel = MtfPanel()
    panel.resize(500, 350)
    panel.show()
    application.processEvents()

    centre = QPointF(panel.viewport().rect().center())
    global_centre = panel.viewport().mapToGlobal(centre.toPoint()).toPointF()
    for delta_x, delta_y in [(0, -10), (0, 10), (-10, 0), (10, 0), (0, -30)]:
        swipe = QWheelEvent(
            centre,
            global_centre,
            QPoint(0, 0),
            QPoint(delta_x, delta_y),
            Qt.MouseButton.NoButton,
            Qt.KeyboardModifier.NoModifier,
            Qt.ScrollPhase.ScrollUpdate,
            False,
        )
        QApplication.sendEvent(panel.viewport(), swipe)
        application.processEvents()

    assert panel.horizontalScrollBar().value() == 0
    assert panel.verticalScrollBar().value() == 0
    assert panel.mapToScene(0, 0) == QPointF(0, 0)
    panel.close()


# ------------------------------------------------------------- how smoothly rays are drawn


def ray_styles(window) -> list[tuple[bool, float]]:
    """(antialiased, width in pixels) of each field's ray curve."""
    return [
        (curve.opts["antialias"], curve.opts["pen"].widthF())
        for curve in window.side_view.ray_curves
    ]


def window_with_many_rays() -> MainWindow:
    """A window whose one field has too many rays to be antialiased during a change."""
    window = MainWindow(act508_model())
    window.model.set_rays_per_field(MAX_ALWAYS_SMOOTH_RAYS + 2)
    return window


def test_a_few_rays_are_always_drawn_smoothly(application):
    window = MainWindow(act508_model())
    window.model.set_rays_per_field(MAX_ALWAYS_SMOOTH_RAYS)
    window.recompute_and_redraw()  # a change, not yet settled
    assert ray_styles(window) == [(True, RAY_WIDTH_PX)]
    window.start_element_placement([window.model.make_paraxial_lens(50.0)])
    assert ray_styles(window) == [(True, RAY_WIDTH_PX)]
    window.close()


def test_rays_are_drawn_quickly_during_a_change_and_smoothly_afterwards(application):
    window = window_with_many_rays()
    window.recompute_and_redraw()
    assert ray_styles(window) == [(False, RAY_WIDTH_PX)]
    window.update_slow_plots()  # changes have settled
    assert ray_styles(window) == [(True, RAY_WIDTH_PX)]

    slider = window.field_editor.value_sliders["angle_deg"].slider
    slider.setSliderDown(True)
    window.recompute_and_redraw()
    window.update_slow_plots()  # does nothing while something is held
    assert ray_styles(window) == [(False, RAY_WIDTH_PX)]
    slider.setSliderDown(False)
    window.recompute_and_redraw()
    window.update_slow_plots()
    assert ray_styles(window) == [(True, RAY_WIDTH_PX)]
    window.close()


def test_rays_are_drawn_quickly_while_a_lens_is_being_placed(application):
    window = window_with_many_rays()
    window.recompute_and_redraw()
    window.update_slow_plots()
    window.start_element_placement([window.model.make_paraxial_lens(50.0)])
    assert ray_styles(window) == [(False, RAY_WIDTH_PX)]
    window.side_view.cancel_placement()
    assert ray_styles(window) == [(True, RAY_WIDTH_PX)]
    window.close()


def test_very_many_rays_settle_thin_so_that_the_window_does_not_stall(application):
    window = MainWindow(act508_model())
    window.model.add_field()
    window.model.set_rays_per_field(27)
    assert 2 * 27 > MAX_SMOOTH_THICK_RAYS
    window.side_view.show_selected_field_in_bold(True)
    window.recompute_and_redraw()
    window.update_slow_plots()
    assert ray_styles(window) == [(True, THIN_RAY_WIDTH_PX), (False, HIGHLIGHTED_RAY_WIDTH_PX)]
    window.close()


def test_a_single_field_is_not_drawn_in_bold_when_selected(application):
    window = MainWindow(act508_model())
    window.side_view.show_selected_field_in_bold(True)
    assert ray_styles(window) == [(True, RAY_WIDTH_PX)]
    window.model.add_field()
    window.recompute_and_redraw()
    assert (True, HIGHLIGHTED_RAY_WIDTH_PX) in ray_styles(window)
    window.close()


# ------------------------------------------------------------- plane captions (#80)


def label_edges_mm(label) -> tuple[float, float]:
    """The z of a plane label's left and right edges (mm)."""
    box = label.mapRectToParent(label.boundingRect())
    return box.left(), box.right()


def test_plane_labels_stop_at_the_plot_edges(application):
    window = MainWindow(act508_model())
    window.show()
    application.processEvents()
    side_view = window.side_view
    z_min, z_max = side_view.getPlotItem().vb.viewRange()[0]

    for label in (side_view.source_label, side_view.image_label):
        # With room on both sides it is centred on its plane.
        label.set_plane_z(0.5 * (z_min + z_max))
        left, right = label_edges_mm(label)
        assert 0.5 * (left + right) == pytest.approx(0.5 * (z_min + z_max))

        # At an edge it stays inside the plot, and the plane is under the label's edge.
        label.set_plane_z(z_min)
        assert label_edges_mm(label)[0] == pytest.approx(z_min)
        label.set_plane_z(z_max)
        assert label_edges_mm(label)[1] == pytest.approx(z_max)
    window.close()


def test_plane_labels_rest_under_the_rays_and_come_forward_on_hover(application):
    # #537: the "image" caption hid the rays that crossed it.
    window = MainWindow(act508_model())
    window.show()
    application.processEvents()
    side_view = window.side_view
    label = side_view.image_label
    ray_z = min(curve.zValue() for curve in side_view.ray_curves)
    assert label.zValue() < ray_z
    assert label.zValue() > side_view.image_line.zValue()  # the line cannot cross its text
    assert label.box_colour.alphaF() < 1.0
    assert label.opacity() == 1.0  # only the box is see-through: the text stays easy to read

    view_box = side_view.getPlotItem().vb
    on_line = view_box.mapViewToScene(QPointF(side_view.image_line.value(), 0.0))
    side_view.on_hover(on_line)
    assert label.zValue() > ray_z
    assert label.box_colour.alphaF() == 1.0
    assert side_view.source_label.box_colour.alphaF() < 1.0  # only the hovered plane's caption

    far_away = view_box.mapViewToScene(QPointF(0.5 * side_view.image_line.value(), 0.0))
    side_view.on_hover(far_away)
    assert label.zValue() < ray_z
    assert label.box_colour.alphaF() < 1.0

    side_view.on_hover(label.sceneBoundingRect().center())  # over the caption itself
    assert label.box_colour.alphaF() == 1.0
    window.close()


def test_the_object_label_is_readable_with_the_object_plane_at_zero(application):
    window = MainWindow(act508_model())
    window.resize(1450, 900)  # wider than the test screen, so that it can be narrowed below
    window.show()
    application.processEvents()
    window.field_editor.light_kind_box.setCurrentIndex(1)  # "Object points"
    window.model.set_source_z(0.0)
    window.recompute_and_redraw()
    side_view = window.side_view
    assert side_view.source_label.toPlainText() == "object"
    assert label_edges_mm(side_view.source_label)[0] == pytest.approx(0.0)

    # A narrower window makes the label wider in mm, so it must be placed again.
    width_mm_before = label_edges_mm(side_view.source_label)[1]
    window.resize(window.width() - 300, window.height())
    application.processEvents()
    left, right = label_edges_mm(side_view.source_label)
    assert left == pytest.approx(0.0)
    assert right > width_mm_before
    window.close()


def test_the_timings_are_hidden_until_asked_for_and_the_choice_is_kept(application):
    window = MainWindow(act508_model())
    item = window.side_view.timings.item
    assert not item.isVisible()
    assert window.timings_action.text() == "Show timings"

    window.timings_action.trigger()
    assert item.isVisible()
    assert window.timings_action.text() == "Hide timings"
    window.close()

    reopened = MainWindow(act508_model())
    assert reopened.timings_action.text() == "Hide timings"
    reopened.timings_action.trigger()
    assert not reopened.side_view.timings.item.isVisible()
    reopened.close()


def test_the_timings_sit_bottom_right_clear_of_the_image_label(application):
    window = MainWindow(act508_model())
    window.show()
    application.processEvents()
    side_view = window.side_view
    window.timings_action.trigger()
    window.model.state.image_z = side_view.image_max_z()  # its label is in the top-right
    window.recompute_and_redraw()
    application.processEvents()

    plot_area = side_view.getPlotItem().vb.sceneBoundingRect()
    timings = side_view.timings.item.sceneBoundingRect()
    assert plot_area.contains(timings)
    assert plot_area.right() - timings.right() < 15
    assert plot_area.bottom() - timings.bottom() < 30
    assert not timings.intersects(side_view.image_label.sceneBoundingRect())
    window.close()


def test_option_key_changes_the_hovered_lens_label_at_once(application, monkeypatch):
    """Holding Option (Alt) shows supplier, diameter and focal length over the lens, and
    releasing it puts the part number back, even though the pointer has not moved."""
    window = MainWindow(act508_model())
    window.model.add_lens("ACT508-200-A")
    window.side_view.rebuild_element_graphics()
    window.recompute_and_redraw()
    side_view = window.side_view
    side_view.set_hovered_element(0)
    side_view.place_name_tag()
    assert side_view.name_tag.toPlainText() == "ACT508-200-A"

    # The window reads the keyboard state; here it is faked, as a test cannot hold a key.
    monkeypatch.setattr("raycrafter.gui.side_view_hover.option_key_held", lambda: True)
    QTest.keyPress(window, Qt.Key.Key_Alt)
    assert side_view.name_tag.toPlainText() == "TL, Ø50.8, f=200"

    monkeypatch.setattr("raycrafter.gui.side_view_hover.option_key_held", lambda: False)
    QTest.keyRelease(window, Qt.Key.Key_Alt)
    assert side_view.name_tag.toPlainText() == "ACT508-200-A"
    window.close()


def test_clicking_a_paraxial_lens_after_placing_one_opens_its_editor(application):
    """After a placement the lens's edge lines were movable, so they showed a red hover line
    on either side of it and took the clicks; the lens itself did not open its editor (#287)."""
    window = MainWindow(act508_model())
    window.show()
    application.processEvents()
    side_view = window.side_view
    window.tools.choose_tool(Tool.ADD_PARAXIAL_LENS)
    window.tools.choose_tool(Tool.MOVE)  # ends the ghost, as a placement does

    window.model.insert_element(window.model.make_paraxial_lens(50.0, z=200.0))
    side_view.rebuild_element_graphics()
    window.recompute_and_redraw()
    window.tools.choose_tool(Tool.ADD_PARAXIAL_LENS)
    window.tools.choose_tool(Tool.MOVE)
    # Let the layout settle before the click points are worked out: on Linux the plot's axis
    # width changes after the redraw and moves the lens by a few pixels.
    application.processEvents()
    for graphics in side_view.element_graphics:
        for edge_line in graphics.region.lines:
            assert not edge_line.movable
            assert edge_line.hoverPen.style() == Qt.PenStyle.NoPen

    index = next(i for i, e in enumerate(window.model.state.elements) if e.z == 200.0)
    view_box = side_view.getPlotItem().vb
    for offset_px in (0, 2, -2, 4, -4):  # across the grab band round the line
        z_mm = 200.0 + offset_px * view_box.viewPixelSize()[0]
        point = side_view.mapFromScene(view_box.mapViewToScene(QPointF(z_mm, 8.0)))
        side_view.set_selected_element(None)
        window.tools.bar.show_page(Tool.MOVE)
        QTest.mouseMove(side_view.viewport(), point)
        QTest.mouseClick(side_view.viewport(), Qt.MouseButton.LeftButton, pos=point)
        application.processEvents()
        assert side_view.selected_index == index
        assert (
            window.tools.bar.pages.currentWidget()
            is window.tools.bar.page_of_tool[Tool.ADD_PARAXIAL_LENS]
        )
    window.close()


def test_glass_hatching_uses_each_pieces_dispersion(application):
    from raycrafter.gui.lens_shapes import glass_hatch, hatch_pitch

    window = MainWindow()
    window.show()
    window.recompute_and_redraw()
    window.update_slow_plots()
    fill = window.side_view.element_graphics[0].shape.fill
    assert len(fill.bodies) == 2
    assert fill.pitches == [9, 6]
    assert glass_hatch(9, False).transform().m11() == -glass_hatch(6, True).transform().m11()
    window.model.state.selected_field_index = 0
    window.side_view.set_glass_hatching(window.model.compute_dispersion().pieces)
    assert fill.pitches == [6, 5]
    window.side_view.set_glass_hatching([])
    assert not fill.pitches
    assert hatch_pitch(float("nan")) is None
    assert hatch_pitch(-650) == hatch_pitch(650) == 9
    assert hatch_pitch(0) == 13 and hatch_pitch(10000) == 5
    window.close()


def test_the_typed_gap_can_be_seen(application):
    """#454: the styled gap box had a text field 1 px wide, so typing showed nothing."""
    before = application.styleSheet()
    application.setStyleSheet(style_sheet())
    host = QWidget()
    host.resize(400, 200)
    host.show()
    editor = GapEditor(SimpleNamespace(element_index=0, width_mm=190.6), QPointF(200, 100), host)
    application.processEvents()
    assert editor.lineEdit().width() > 70
    host.close()
    application.setStyleSheet(before)


def test_focus_guides_are_drawn_on_the_slow_path_cleared_in_drags_and_switched_off(
    application, monkeypatch
):
    """The faint rays from an off-axis parabola's focus (#495), and none for a lens: never
    worked out on the fast path, gone while something is dragged, back on release; View >
    Focus guides hides them, remembered."""
    model = act508_model()
    lens_z = model.state.elements[0].z
    model.insert_element(model.make_mirror(lens_z + 400.0, "MPD249-P01"))  # RFL 101.6 mm
    window = MainWindow(model)
    lines = window.side_view.focus_guides
    window.recompute_and_redraw()
    window.update_slow_plots()
    assert lines.is_drawn
    drawn_z = lines.curve.xData[~np.isnan(lines.curve.xData)]
    # Parallel in for a third of the RFL to its face (drawn at 45 degrees, so its near rim is
    # half its 50.8 mm across in front of it), and on to its focus one RFL behind.
    assert min(drawn_z) == pytest.approx(lens_z + 400.0 - 25.4 - 101.6 / 3.0, abs=1)
    assert max(drawn_z) == pytest.approx(lens_z + 400.0 + 101.6, abs=1)

    calls = []
    original = analysis_tab_control.focus_guides
    monkeypatch.setattr(
        analysis_tab_control, "focus_guides", lambda state: calls.append(state) or original(state)
    )
    window.side_view.element_drag_active = True  # as during a drag
    window.recompute_and_redraw()
    assert not lines.is_drawn and calls == []
    window.side_view.element_drag_active = False
    window.recompute_and_redraw()
    assert calls == []  # only the slow path works them out
    window.update_slow_plots()
    assert lines.is_drawn and len(calls) == 1

    window.focus_guides_action.setChecked(False)
    assert not lines.is_drawn
    window.update_slow_plots()
    assert not lines.is_drawn
    assert not MainWindow(act508_model()).focus_guides_action.isChecked()  # remembered
    window.focus_guides_action.setChecked(True)
    assert lines.is_drawn
    window.close()
