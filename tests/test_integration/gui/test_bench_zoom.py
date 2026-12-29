"""GUI tests: zooming into the side view and panning (#303)."""

import pytest
from PyQt6.QtCore import QPoint, QPointF, Qt
from PyQt6.QtGui import QNativeGestureEvent, QPointingDevice, QWheelEvent
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication

from raycrafter.core import key_planes
from raycrafter.core.model import OpticalModel
from raycrafter.core.plot_geometry import axis_ranges
from raycrafter.gui import ghost_shadow, side_view
from raycrafter.gui.bench_zoom import (
    EDGE_ROOM_FRACTION,
    LEAST_SHOWN_Z_MM,
    SETTLE_MS,
    ZOOM_PER_NOTCH,
    limited_shift,
    zoomed_range,
)
from raycrafter.gui.main_window import MainWindow
from tests.act508 import act508_model
from tests.test_integration.gui.helpers import click_gap_label, scene_point_on_axis

CONTROL = Qt.KeyboardModifier.ControlModifier  # Cmd on a Mac
NO_KEY = Qt.KeyboardModifier.NoModifier


@pytest.fixture
def window(application):
    """A window with two lenses, 40 mm apart, drawn and settled."""
    window = MainWindow(act508_model())
    window.resize(1200, 800)
    window.show()
    window.model.add_lens("AC254-050-A")
    window.side_view.rebuild_element_graphics()
    window.recompute_and_redraw()
    # The first drawing sets how much room the y axis's numbers get, and that changes the plot's
    # width at the next events (by 10 px on Linux): let it settle, or it changes mid-drag.
    for _ in range(5):
        application.processEvents()
    yield window
    window.close()


def shown_ranges(window) -> list[list[float]]:
    """The (min, max) of the z and y axes on screen."""
    return window.side_view.getPlotItem().vb.viewRange()


def approx_ranges(ranges):
    return [pytest.approx(tuple(axis_range)) for axis_range in ranges]


def scroll(
    window,
    z_mm: float,
    angle: QPoint,
    modifiers=NO_KEY,
    pixels: QPoint | None = None,
    phase=Qt.ScrollPhase.NoScrollPhase,
) -> None:
    """Scroll with the pointer on the axis at ``z_mm``, through Qt, as a wheel does."""
    view = window.side_view
    position = QPointF(view.mapFromScene(scene_point_on_axis(view, z_mm)))
    event = QWheelEvent(
        position,
        QPointF(view.viewport().mapToGlobal(position.toPoint())),
        pixels or QPoint(),
        angle,
        Qt.MouseButton.NoButton,
        modifiers,
        phase,
        False,
    )
    QApplication.sendEvent(view.viewport(), event)


def zoom_in(window, z_mm: float, notches: int = 10) -> None:
    scroll(window, z_mm, QPoint(0, 120 * notches), CONTROL)


def pixel_x(window, z_mm: float) -> float:
    return scene_point_on_axis(window.side_view, z_mm).x()


# ------------------------------------------------------------------------ the arithmetic


def test_zooming_out_ends_exactly_on_the_whole_view():
    fitted = (0.0, 450.0)
    shown = zoomed_range(fitted, fitted, 50.0, 3.0)
    assert shown[1] - shown[0] == pytest.approx(9.0)
    for _step in range(100):
        shown = zoomed_range(shown, fitted, 0.9, 200.0)
        length = shown[1] - shown[0]
        room = EDGE_ROOM_FRACTION * length * (1.0 - length / 450.0)
        assert length <= 450.0
        assert shown[0] >= -room - 1e-9 and shown[1] <= 450.0 + room + 1e-9
    assert shown == fitted


def test_a_pan_stops_just_beyond_the_whole_view_but_never_pulls_the_view_back():
    fitted = (0.0, 400.0)
    assert limited_shift((10.0, 20.0), fitted, -500.0)[0] == pytest.approx(-0.975)
    assert limited_shift((10.0, 20.0), fitted, 500.0)[1] == pytest.approx(400.975)
    # An edit made the design shorter: where the view was left is out of the limits by now.
    assert limited_shift((500.0, 510.0), fitted, 5.0) == (500.0, 510.0)
    assert limited_shift((500.0, 510.0), fitted, -5.0) == (495.0, 505.0)


# ------------------------------------------------------------------------ the gestures


def test_the_view_is_the_fitted_one_until_zoomed(window):
    """A stray swipe, or a drag on empty space, must not move the whole view."""
    view = window.side_view
    fitted = axis_ranges(window.model.state)
    assert (view.fitted_z_range, view.fitted_y_range) == fitted
    assert shown_ranges(window) == approx_ranges(fitted)

    scroll(window, 200.0, QPoint(300, 300), pixels=QPoint(150, 150))
    view.getPlotItem().vb.dragged.emit(QPointF(50.0, 20.0))
    zoom_in(window, 200.0, notches=-5)  # and there is nothing further out
    assert shown_ranges(window) == approx_ranges(fitted)
    assert not view.zoom.is_zoomed
    assert window.view_buttons.fit_button.text() == "1:1"
    assert not window.zoom_to_fit_action.isEnabled()


def test_scrolling_with_control_zooms_about_the_pointer_by_the_same_factor_both_ways(window):
    view = window.side_view
    fitted_z, fitted_y = view.fitted_z_range, view.fitted_y_range
    pixel_before = pixel_x(window, 200.0)
    zoom_in(window, 200.0, notches=4)

    (z_min, z_max), (y_min, y_max) = shown_ranges(window)
    factor = ZOOM_PER_NOTCH**4
    assert z_max - z_min == pytest.approx((fitted_z[1] - fitted_z[0]) / factor)
    assert y_max - y_min == pytest.approx((fitted_y[1] - fitted_y[0]) / factor)
    assert pixel_x(window, 200.0) == pytest.approx(pixel_before, abs=1.0)
    assert (view.fitted_z_range, view.fitted_y_range) == (fitted_z, fitted_y)
    assert view.image_max_z() == fitted_z[1] - 5.0  # where things can go is unchanged


def test_a_pinch_zooms(window):
    view = window.side_view
    point = QPointF(view.mapFromScene(scene_point_on_axis(view, 200.0)))
    event = QNativeGestureEvent(
        Qt.NativeGestureType.ZoomNativeGesture,
        QPointingDevice.primaryPointingDevice(),
        2,
        point,
        point,
        point,
        1.0,  # twice as large
        QPointF(),
    )
    QApplication.sendEvent(view.viewport(), event)
    z_min, z_max = shown_ranges(window)[0]
    whole = view.fitted_z_range[1] - view.fitted_z_range[0]
    assert z_max - z_min == pytest.approx(whole / 2.0)


def test_there_is_a_limit_to_zooming_in(window):
    zoom_in(window, 200.0, notches=200)
    z_min, z_max = shown_ranges(window)[0]
    assert z_max - z_min == pytest.approx(LEAST_SHOWN_Z_MM)


def test_scrolling_pans_while_zoomed(window):
    """The picture follows the fingers; a wheel goes along the axis with Shift."""
    zoom_in(window, 200.0)
    before = pixel_x(window, 200.0)
    scroll(window, 200.0, QPoint(-60, 0), pixels=QPoint(-30, 0))
    assert pixel_x(window, 200.0) == pytest.approx(before - 30.0, abs=0.01)
    scroll(window, 200.0, QPoint(0, 120), Qt.KeyboardModifier.ShiftModifier)
    assert pixel_x(window, 200.0) == pytest.approx(before + 30.0, abs=0.01)


def test_a_coasting_scroll_neither_goes_on_zooming_nor_turns_into_a_pan(window):
    zoom_in(window, 200.0)
    zoomed = shown_ranges(window)
    for modifiers in (NO_KEY, CONTROL):
        scroll(window, 200.0, QPoint(40, 40), modifiers, phase=Qt.ScrollPhase.ScrollMomentum)
    assert shown_ranges(window) == zoomed


def drag(view, start: QPoint, end: QPoint, button=Qt.MouseButton.LeftButton) -> None:
    """Press, move in steps and release, with real mouse events."""
    viewport = view.viewport()
    QTest.mousePress(viewport, button, pos=start)
    for step in range(1, 6):
        QTest.mouseMove(viewport, start + (end - start) * step / 5)
        QApplication.processEvents()
    QTest.mouseRelease(viewport, button, pos=end)
    QApplication.processEvents()


def test_dragging_empty_space_pans_while_zoomed(window):
    view = window.side_view
    zoom_in(window, 300.0, notches=5)
    positions = [element.z for element in window.model.state.elements]
    empty_z = shown_ranges(window)[0][1] - 5.0
    assert view.element_index_at(QPointF(empty_z, 0.0)) is None
    start = view.mapFromScene(scene_point_on_axis(view, empty_z)) + QPoint(0, 15)
    before = pixel_x(window, empty_z)
    drag(view, start, start + QPoint(-80, 0))
    # pyqtgraph starts a drag once the pointer has moved a few pixels.
    assert pixel_x(window, empty_z) == pytest.approx(before - 80.0, abs=20.0)
    assert [element.z for element in window.model.state.elements] == positions


def test_zooming_and_panning_work_out_no_optics(window, monkeypatch):
    """They only redraw, with a lens hovered, selected and its gap being typed (#303)."""
    view = window.side_view
    window.update_slow_plots()
    view.set_selected_element(0)
    view.set_hovered_element(0)
    click_gap_label(window, 0)
    assert view.gap_editor is not None

    def refuse(*_args, **_kwargs):
        raise AssertionError("optics worked out while zooming")

    monkeypatch.setattr(OpticalModel, "trace_fast", refuse)
    monkeypatch.setattr(OpticalModel, "air_gaps", refuse)
    monkeypatch.setattr(side_view, "gap_notes", refuse)
    monkeypatch.setattr(side_view, "ray_polylines", refuse)
    monkeypatch.setattr(key_planes, "own_focal_planes", refuse)
    monkeypatch.setattr(window, "recompute_and_redraw", refuse)
    monkeypatch.setattr(window, "request_update", refuse)
    zoom_in(window, 150.0)
    scroll(window, 150.0, QPoint(60, 60))
    view.zoom.fit()
    assert not window.update_timer.isActive()
    assert view.gap_editor is not None


def test_many_rays_are_drawn_quickly_during_a_gesture_and_smoothly_after(window):
    view = window.side_view
    window.model.state.rays_per_field = 31
    window.recompute_and_redraw()
    window.update_slow_plots()
    assert view.ray_curves[0].opts["antialias"]
    zoom_in(window, 200.0)
    assert not view.ray_curves[0].opts["antialias"]
    QTest.qWait(3 * SETTLE_MS)
    assert view.ray_curves[0].opts["antialias"]


# ------------------------------------------------------------------------ the way back


@pytest.mark.parametrize("way_back", ["button", "menu", "zooming out"])
def test_the_ways_back_give_the_view_there_was(window, way_back):
    view, buttons = window.side_view, window.view_buttons
    labels = view.gap_dimensions.labels
    before = shown_ranges(window)
    label_places = [label.pos() for label in labels]
    others = [buttons.section_button.geometry(), view.geometry()]

    zoom_in(window, 20.0)
    assert buttons.fit_button.text() == "Fit" and window.zoom_to_fit_action.isEnabled()
    assert [buttons.section_button.geometry(), view.geometry()] == others  # nothing moved
    if way_back == "button":
        buttons.fit_button.click()
    elif way_back == "menu":
        window.zoom_to_fit_action.trigger()
    else:
        zoom_in(window, 60.0, notches=-11)
    QApplication.processEvents()

    assert shown_ranges(window) == approx_ranges(before)
    assert buttons.fit_button.text() == "1:1" and not window.zoom_to_fit_action.isEnabled()
    for label, place in zip(labels, label_places):
        assert label.pos().x() == pytest.approx(place.x(), abs=0.5)
    assert all(label.held_at_edge for label in view.plane_labels())


def mm_per_pixel_along_over_across(window) -> float:
    along, across = window.side_view.getPlotItem().vb.viewPixelSize()
    return along / across


def settle() -> None:
    for _ in range(5):
        QApplication.processEvents()


def length_of(axis_range) -> float:
    return axis_range[1] - axis_range[0]


def test_true_scale_shows_the_whole_height_and_scrolls_along_the_bench(window):
    view, button = window.side_view, window.view_buttons.fit_button
    before, others = shown_ranges(window), [button.geometry(), view.geometry()]
    assert mm_per_pixel_along_over_across(window) > 1.2  # squeezed along the axis
    button.click()
    settle()
    assert mm_per_pixel_along_over_across(window) == pytest.approx(1.0, abs=1e-3)
    z_range, y_range = shown_ranges(window)
    assert tuple(y_range) == pytest.approx(view.fitted_y_range)
    assert z_range[0] == pytest.approx(view.fitted_z_range[0])  # from the start of the bench
    assert button.text() == "Fit" and window.true_scale_action.isChecked()
    assert [button.geometry(), view.geometry()] == others

    scroll(window, 30.0, QPoint(0, -120))  # a plain mouse wheel has only the axis to go along
    assert shown_ranges(window)[0][0] > z_range[0]
    assert tuple(shown_ranges(window)[1]) == pytest.approx(view.fitted_y_range)
    for _ in range(100):
        scroll(window, sum(shown_ranges(window)[0]) / 2, QPoint(0, -120))
    room = EDGE_ROOM_FRACTION * length_of(z_range)
    end = shown_ranges(window)[0][1]
    assert view.fitted_z_range[1] - 1e-6 <= end <= view.fitted_z_range[1] + room

    button.click()
    settle()
    assert shown_ranges(window) == approx_ranges(before)
    assert not window.true_scale_action.isChecked()


def test_true_scale_stays_through_zooming_resizing_and_edits(window):
    view = window.side_view
    window.true_scale_action.setChecked(True)
    settle()
    whole_length = length_of(shown_ranges(window)[0])
    zoom_in(window, 40.0, notches=4)
    assert mm_per_pixel_along_over_across(window) == pytest.approx(1.0, abs=1e-3)
    assert length_of(shown_ranges(window)[0]) < 0.5 * whole_length
    zoom_in(window, 40.0, notches=-20)  # no further out than the whole height
    assert length_of(shown_ranges(window)[0]) == pytest.approx(whole_length)
    window.resize(1000, 700)
    settle()
    assert mm_per_pixel_along_over_across(window) == pytest.approx(1.0, abs=1e-3)
    window.model.add_lens("LA1050")  # taller than what there is
    view.rebuild_element_graphics()
    window.recompute_and_redraw()
    settle()
    assert mm_per_pixel_along_over_across(window) == pytest.approx(1.0, abs=1e-3)
    assert tuple(shown_ranges(window)[1]) == pytest.approx(view.fitted_y_range)
    window.zoom_to_fit_action.trigger()
    assert not window.true_scale_action.isChecked()


def test_true_scale_starts_at_the_selected_lens(window):
    view = window.side_view
    window.resize(700, 900)
    settle()
    view.set_selected_element(1)
    window.view_buttons.fit_button.click()
    settle()
    lens = window.model.state.elements[1]
    low, high = shown_ranges(window)[0]
    assert low < lens.z and lens.back_z < high


def test_a_bench_shorter_than_the_view_stands_in_its_middle_at_true_scale(window):
    view = window.side_view
    view.fitted_z_range = (0.0, 20.0)
    view.zoom.show_true_scale()
    settle()
    assert mm_per_pixel_along_over_across(window) == pytest.approx(1.0, abs=1e-3)
    low, high = shown_ranges(window)[0]
    assert high - low > 20.0 and 0.5 * (low + high) == pytest.approx(10.0)


def test_another_design_is_shown_whole_but_an_undo_keeps_the_view(window):
    view = window.side_view
    window.model.set_gap(0, 12.0)
    window.recompute_and_redraw()
    zoom_in(window, 100.0)
    zoomed = shown_ranges(window)
    window.undo()
    window.finish_pending_redraw()
    assert shown_ranges(window) == approx_ranges(zoomed)
    window.files.show_replaced_design()
    window.finish_pending_redraw()
    assert not view.zoom.is_zoomed


def test_a_zoomed_view_follows_to_a_design_that_ends_before_it(window):
    """A design kept with the project was switched to while the end of a longer one was zoomed in
    on: the bench was empty, with no hint of where the design had gone."""
    view = window.side_view
    for name, image_z in (("short", 200.0), ("long", 900.0)):
        window.model.state.image_z = image_z
        window.recompute_and_redraw()
        window.model.add_named_design(name, "")
    zoom_in(window, 850.0)
    low, high = view.shown_z_range
    assert low > 500.0
    window.design_bar.choose("short")
    window.finish_pending_redraw()
    assert view.zoom.is_zoomed
    assert view.shown_z_range == pytest.approx(
        (view.fitted_z_range[1] - (high - low), view.fitted_z_range[1])
    )


# ------------------------------------------------------------------------ editing while zoomed


def test_an_edit_does_not_move_the_zoomed_view(window):
    """Even one that changes what the whole view is; that is there on zooming out."""
    view = window.side_view
    zoom_in(window, 100.0)
    zoomed = shown_ranges(window)
    window.model.state.image_z = 900.0
    window.recompute_and_redraw()
    assert view.fitted_z_range[1] > 900.0
    assert shown_ranges(window) == approx_ranges(zoomed)
    view.zoom.fit()
    assert shown_ranges(window)[0] == pytest.approx(view.fitted_z_range)


def test_a_lens_is_dragged_by_what_the_pointer_moves_while_zoomed(window, monkeypatch):
    # Snapping to focal points is not what is tested here.
    monkeypatch.setattr(side_view.PlaneGuide, "snapped", lambda _guide, wanted_z: wanted_z)
    view = window.side_view
    lens = window.model.state.elements[1]
    zoom_in(window, lens.z, notches=8)
    zoomed = shown_ranges(window)
    mm_per_px = view.getPlotItem().vb.viewPixelSize()[0]
    start_z = lens.z
    start = view.mapFromScene(scene_point_on_axis(view, 0.5 * (lens.z + lens.back_z)))
    drag(view, start, start + QPoint(60, 0))
    window.finish_pending_redraw()
    moved_px = (window.model.state.elements[1].z - start_z) / mm_per_px
    assert moved_px == pytest.approx(60.0, abs=1.0)
    assert shown_ranges(window) == approx_ranges(zoomed)


def test_nothing_zooms_or_pans_under_a_held_lens(window):
    view = window.side_view
    zoom_in(window, 200.0)
    zoomed = shown_ranges(window)
    view.element_drag_active = True
    zoom_in(window, 200.0, notches=2)
    scroll(window, 200.0, QPoint(60, 60))
    view.element_drag_active = False
    assert shown_ranges(window) == zoomed


def test_typing_a_gap_and_tabbing_on_while_zoomed(window):
    """The view stays for a value typed; Tab to a gap out of view brings that gap in."""
    view, model = window.side_view, window.model
    model.set_gap(0, 1.0)
    window.recompute_and_redraw()
    first_gap = model.air_gaps()[0]
    zoom_in(window, first_gap.start_z, notches=15)
    zoomed = shown_ranges(window)
    assert not view.gap_dimensions.labels[1].isVisible() or (
        model.air_gaps()[1].start_z < zoomed[0][1]
    )

    click_gap_label(window, 0)
    assert view.gap_editor is not None
    view.gap_editor.setValue(0.17)
    QTest.keyClick(view.gap_editor, Qt.Key.Key_Return)
    window.finish_pending_redraw()
    assert model.air_gaps()[0].width_mm == pytest.approx(0.17)
    assert shown_ranges(window) == approx_ranges(zoomed)

    click_gap_label(window, 0)
    view.gap_editor.setValue(30.0)
    QTest.keyClick(view.gap_editor, Qt.Key.Key_Tab)
    QApplication.processEvents()
    next_gap = model.air_gaps()[1]
    assert model.air_gaps()[0].width_mm == pytest.approx(30.0)
    assert view.gap_editor is not None and view.gap_editor.element_index == 1
    (z_min, z_max), _heights = shown_ranges(window)
    assert z_min < next_gap.start_z < z_max
    assert z_max - z_min == pytest.approx(zoomed[0][1] - zoomed[0][0])
    assert view.gap_dimensions.labels[1].isVisible()
    assert view.viewport().rect().contains(view.gap_editor.geometry())


def test_a_thin_element_is_taken_hold_of_by_pixels_at_any_zoom(window):
    """Its margin was in mm at the scale it was drawn at, which zoomed in was the whole view."""
    view = window.side_view
    window.model.add_aperture()
    view.rebuild_element_graphics()
    window.recompute_and_redraw()
    index = next(i for i, each in enumerate(window.model.state.elements) if each.thickness == 0.0)
    z_mm = window.model.state.elements[index].z
    for notches in (0, 10):
        zoom_in(window, z_mm, notches)
        low, high = view.element_graphics[index].region.getRegion()
        assert pixel_x(window, high) - pixel_x(window, low) == pytest.approx(10.0, abs=0.1)
        assert view.element_graphics[index].requested_front_z() == pytest.approx(z_mm)


def test_what_is_out_of_the_zoomed_view_leaves_no_label_at_its_edge(window):
    view, state = window.side_view, window.model.state
    view.set_hovered_element(1)
    assert view.name_tag.isVisible()
    zoom_in(window, state.elements[0].z, notches=15)
    z_min, z_max = shown_ranges(window)[0]
    assert state.image_z > z_max and state.elements[1].z > z_max
    assert not view.name_tag.isVisible()
    plot_area = view.getPlotItem().vb.sceneBoundingRect()
    assert view.image_label.sceneBoundingRect().left() > plot_area.right()
    for gap, label in zip(view.gap_dimensions.gaps, view.gap_dimensions.labels):
        assert label.isVisible() == (gap.end_z >= z_min and gap.start_z <= z_max)


def test_the_evaluation_plane_carries_a_zoomed_view_along(window):
    view = window.side_view
    window.model.separate_evaluation_plane()
    window.recompute_and_redraw()
    zoom_in(window, 300.0)
    (z_min, z_max), _heights = shown_ranges(window)
    fitted = view.fitted_z_range
    right_edge = view.getPlotItem().vb.sceneBoundingRect().right()
    view.evaluation_plane.line.moving = True
    view.evaluation_plane.grow_towards(QPointF(right_edge, 100.0))
    view.evaluation_plane.line.moving = False
    (new_min, new_max), _heights = shown_ranges(window)
    assert new_max > z_max
    assert new_max - new_min == pytest.approx(z_max - z_min)
    assert view.fitted_z_range == fitted  # still inside the whole view


def test_a_lens_is_placed_under_the_pointer_while_zoomed(window):
    view, model = window.side_view, window.model
    behind_last = model.state.elements[-1].back_z
    zoom_in(window, behind_last + 20.0)
    zoomed = shown_ranges(window)
    view.start_placement([model.make_lens("AC254-050-A")])
    pointer_z = behind_last + 20.0
    view.on_hover(scene_point_on_axis(view, pointer_z))
    ghost = view.placement.elements[0]
    assert 0.5 * (ghost.z + ghost.back_z) == pytest.approx(pointer_z, abs=2.0)
    view.cancel_placement()
    assert shown_ranges(window) == approx_ranges(zoomed)


def test_the_shadow_of_a_ghost_is_drawn_only_where_it_shows(window, monkeypatch):
    """Zoomed in, the ghost can be 100 000 px high; a picture of all of it took gigabytes."""
    view, model = window.side_view, window.model
    behind_last = model.state.elements[-1].back_z + 20.0
    zoom_in(window, behind_last, notches=40)  # as far in as it goes
    view.start_placement([model.make_lens("AC254-050-A")])
    # The middle of the plot: at this zoom the axis can be hundreds of pixels above or below it.
    view.on_hover(view.getPlotItem().vb.sceneBoundingRect().center())

    sizes = []

    class RecordedImage(ghost_shadow.QImage):
        def __init__(self, size, image_format) -> None:
            sizes.append(size)
            super().__init__(size, image_format)

    monkeypatch.setattr(ghost_shadow, "QImage", RecordedImage)
    view.viewport().repaint()
    assert sizes
    room_px = 2 * ghost_shadow.MARGIN_PX + 2
    for size in sizes:
        assert size.width() <= view.viewport().width() + room_px
        assert size.height() <= view.viewport().height() + room_px
    view.cancel_placement()


def test_zooming_with_the_pointer_over_an_open_gap_box_leaves_its_value(window):
    """The pointer is over the box after the click that opened it. The box ignores the scroll,
    so Qt passes a real one on to the view (but not one sent by a test)."""
    click_gap_label(window, 0)
    editor = window.side_view.gap_editor
    value_before = editor.value()
    position = QPointF(editor.rect().center())
    event = QWheelEvent(
        position,
        QPointF(editor.mapToGlobal(position.toPoint())),
        QPoint(),
        QPoint(0, 120),
        Qt.MouseButton.NoButton,
        CONTROL,
        Qt.ScrollPhase.NoScrollPhase,
        False,
    )
    QApplication.sendEvent(editor, event)
    assert editor.value() == value_before
    assert not event.isAccepted()
