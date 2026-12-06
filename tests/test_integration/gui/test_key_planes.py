"""GUI tests: focal point marks, snapping to key planes and the "Move to" menu (#77, #107)."""

from typing import get_args

import pytest
from PyQt6.QtCore import QPointF

from raycrafter.core import key_planes
from raycrafter.core.fields import source_plane_is_placeless
from raycrafter.core.model import OpticalModel
from raycrafter.core.state import AnyField, BeamProfile, PlacedAperture
from raycrafter.gui.main_window import MainWindow
from raycrafter.gui.tool_palette import Tool
from tests.act508 import act508_model
from tests.source_kinds import SOURCE_KINDS

from .helpers import FakeClick, element_menu_action, scene_point_on_axis


@pytest.fixture
def window(application):
    """Paraxial lenses of f = 50 (z = 100) and f = 100 mm (z = 250), the image at 400."""
    window = MainWindow(act508_model())
    window.show()
    application.processEvents()
    window.delete_element(0)
    window.model.insert_element(window.model.make_paraxial_lens(50.0, 100.0, 20.0))
    window.model.insert_element(window.model.make_paraxial_lens(100.0, 250.0, 30.0))
    window.model.state.image_z = 400.0
    window.side_view.rebuild_element_graphics()
    window.recompute_and_redraw()
    yield window
    window.close()


def pixels_mm(window: MainWindow, pixels: float) -> float:
    return pixels * window.side_view.getPlotItem().vb.viewPixelSize()[0]


def drag(window: MainWindow, element_index: int, front_z: float) -> None:
    """One movement of a drag of an element, so that its front is wanted at ``front_z``; the
    mouse is not released."""
    graphics = window.side_view.element_graphics[element_index]
    shift = front_z - graphics.requested_front_z()
    start, end = graphics.region.getRegion()
    graphics.region.blockSignals(True)  # setRegion would also report that the drag ended
    graphics.region.setRegion((start + shift, end + shift))
    graphics.region.blockSignals(False)
    window.side_view.on_element_dragged(graphics)


def tag_texts(window: MainWindow) -> list[str]:
    return [tag.toPlainText() for tag in window.side_view.guide.tags if tag.isVisible()]


def test_hovering_a_lens_marks_its_focal_points_with_their_distances(window):
    side_view = window.side_view
    assert tag_texts(window) == []
    side_view.set_hovered_element(1)
    assert tag_texts(window) == ["F 100.00 mm", "F′ 100.00 mm"]
    assert [plane.z_mm for plane in side_view.guide.shown] == [150.0, 350.0]
    side_view.set_hovered_element(None)
    assert tag_texts(window) == []
    side_view.set_selected_element(0)  # a selected lens keeps its marks
    assert [plane.z_mm for plane in side_view.guide.shown] == [50.0, 150.0]


def test_a_focal_point_out_of_view_is_named_at_the_edge(window):
    window.model.set_paraxial_lens(1, 900.0, 30.0)
    window.recompute_and_redraw()
    window.side_view.set_hovered_element(1)
    assert tag_texts(window) == ["← F 900.00 mm", "F′ 900.00 mm →"]


def test_placing_an_aperture_snaps_it_to_a_focus_and_says_so(window):
    side_view = window.side_view
    window.tool_palette.tool_actions[Tool.ADD_APERTURE].trigger()
    near_focus = 150.0 + pixels_mm(window, 5)
    side_view.move_ghost(side_view.placement, scene_point_on_axis(side_view, near_focus))
    assert side_view.placement.elements[0].z == pytest.approx(150.0)
    assert side_view.guide.snap_tag.isVisible()
    assert side_view.guide.snap_tag.toPlainText().startswith("itself on ")
    assert len(tag_texts(window)) >= 5  # every plane it could go to

    far = 150.0 + pixels_mm(window, 30)
    side_view.move_ghost(side_view.placement, scene_point_on_axis(side_view, far))
    assert side_view.placement.elements[0].z == pytest.approx(far)
    assert not side_view.guide.snap_tag.isVisible()

    side_view.move_ghost(side_view.placement, scene_point_on_axis(side_view, near_focus))
    side_view.on_scene_clicked(FakeClick(scene_point_on_axis(side_view, near_focus)))
    window.recompute_and_redraw()
    iris = next(e for e in window.model.state.elements if isinstance(e, PlacedAperture))
    assert iris.z == pytest.approx(150.0)
    assert side_view.guide.moving is None
    assert not side_view.guide.snap_tag.isVisible()


def test_a_dragged_lens_snaps_its_focal_plane_onto_another(window):
    # An objective behind the tube lens: its F goes on the tube lens's F′ (z = 350).
    window.model.insert_element(window.model.make_paraxial_lens(10.0, 380.0, 10.0))
    window.model.state.image_z = 440.0
    window.side_view.rebuild_element_graphics()
    window.recompute_and_redraw()
    side_view = window.side_view
    drag(window, 2, 360.0 + pixels_mm(window, 4))
    objective = window.model.state.elements[2]
    assert objective.z == pytest.approx(360.0)
    assert "its F on F′ of Paraxial f=+100 mm" in side_view.guide.snap_tag.toPlainText()
    window.recompute_and_redraw()  # marks stay while the drag goes on
    assert side_view.guide.snap_tag.isVisible()
    side_view.on_element_drag_finished()
    assert side_view.guide.moving is None


def test_holding_alt_drags_freely(window, monkeypatch):
    from PyQt6.QtCore import Qt
    from PyQt6.QtWidgets import QApplication

    window.model.insert_element(window.model.make_aperture(60.0, 4.0))
    window.side_view.rebuild_element_graphics()
    window.recompute_and_redraw()
    with monkeypatch.context() as patch:
        patch.setattr(QApplication, "keyboardModifiers", lambda: Qt.KeyboardModifier.AltModifier)
        near = 150.0 + pixels_mm(window, 4)
        drag(window, 0, near)
    iris = next(e for e in window.model.state.elements if isinstance(e, PlacedAperture))
    assert iris.z == pytest.approx(near)


def test_the_dragged_image_plane_snaps_to_a_focal_point(window):
    line = window.side_view.image_line
    line.setValue(350.0 - pixels_mm(window, 5))
    assert window.model.state.image_z == pytest.approx(350.0)
    window.side_view.stop_guide()
    assert window.side_view.guide.moving is None


def test_move_to_puts_an_aperture_and_a_lens_exactly_on_a_plane(window):
    window.model.set_gap_locked(0, True)
    window.model.insert_element(window.model.make_aperture(60.0, 4.0))
    window.side_view.rebuild_element_graphics()
    window.recompute_and_redraw()
    move_to = element_menu_action(window, 0, "Move to").menu()
    (focus,) = [a for a in move_to.actions() if a.text().startswith("focus of Field 0")]
    focus.trigger()
    window.recompute_and_redraw()
    z_mm = [element.z for element in window.model.state.elements]
    assert z_mm == pytest.approx([100.0, 150.0, 250.0], abs=1e-9)

    # A lens: the submenu of the point to put, then the plane.
    window.model.set_gap_locked(0, False)
    window.model.set_gap_locked(1, False)
    lens_menu = element_menu_action(window, 2, "Move to").menu()
    by_anchor = {action.text(): action.menu() for action in lens_menu.actions()}
    assert list(by_anchor) == ["Put itself on", "Put its F on", "Put its F′ on"]
    (target,) = [
        a
        for a in by_anchor["Put its F on"].actions()
        if a.text().startswith("F′ of Paraxial f=+50 mm")
    ]
    target.trigger()
    assert window.model.state.elements[2].z == pytest.approx(250.0)  # already there
    front = key_planes.focal_planes(window.model.state, (2,))[0]
    assert front.z_mm == pytest.approx(150.0)


def test_move_to_says_when_there_is_no_room(window):
    window.move_element_to(0, 600.0)  # behind the image plane
    assert "no room" in window.statusBar().currentMessage()
    assert window.model.state.elements[0].z == 100.0


def test_tags_of_planes_that_coincide_are_stacked_not_hidden(window):
    window.model.set_paraxial_lens(1, 100.0, 30.0)  # its F at 150, as the first lens's F′
    window.recompute_and_redraw()
    window.tool_palette.tool_actions[Tool.ADD_APERTURE].trigger()
    shown = [tag for tag in window.side_view.guide.tags if tag.isVisible()]
    boxes = [tag.mapRectToParent(tag.boundingRect()) for tag in shown]
    assert len(boxes) >= 5
    for number, box in enumerate(boxes):
        for other in boxes[number + 1 :]:
            assert not box.adjusted(1, 3, -1, -3).intersects(other.adjusted(1, 3, -1, -3))


def test_a_new_lens_snaps_its_front_focal_point_to_the_scanner(application):
    """#260, #265: on a clean bench with a scan mirror."""
    window = MainWindow(act508_model())
    window.show()
    window.delete_element(0)
    window.model.set_scan_mirror(enabled=True)
    window.side_view.rebuild_element_graphics()
    window.recompute_and_redraw()
    application.processEvents()
    side_view = window.side_view
    lens = window.model.make_paraxial_lens(100.0, 100.0, 20.0)
    side_view.start_placement([lens])
    scanner_z = window.model.state.source_z

    near = scene_point_on_axis(side_view, scanner_z + 100.0 + pixels_mm(window, 3))
    side_view.move_ghost(side_view.placement, near)

    assert lens.z == pytest.approx(scanner_z + 100.0)
    assert side_view.guide.moving.snapped == "its F on the scanner"
    side_view.on_scene_clicked(FakeClick(near))
    assert window.model.state.source_z == scanner_z
    assert window.model.state.elements[0].z == pytest.approx(scanner_z + 100.0)
    window.close()


def own_marks(window: MainWindow) -> list[tuple[str, float]]:
    """The marks that carry a distance: those of what is moving, as (tag, z)."""
    guide = window.side_view.guide
    planes = sorted(guide.shown, key=lambda plane: plane.z_mm)
    return [(text, plane.z_mm) for text, plane in zip(tag_texts(window), planes) if "mm" in text]


def test_a_dragged_lens_shows_its_own_focal_points_which_move_with_it(window, application):
    drag(window, 1, 280.0)
    application.processEvents()  # the redraw that follows a movement keeps them
    assert own_marks(window) == [
        ("F 100.00 mm", pytest.approx(180.0)),
        ("F′ 100.00 mm", pytest.approx(380.0)),
    ]
    drag(window, 1, 300.0)
    assert [z for _text, z in own_marks(window)] == [pytest.approx(200.0), pytest.approx(400.0)]
    window.side_view.on_element_drag_finished()
    window.side_view.set_hovered_element(None)


def test_a_lens_being_placed_shows_its_focal_points_while_its_ghost_is_shown(window):
    side_view = window.side_view
    lens = window.model.make_paraxial_lens(30.0, 100.0, 20.0)
    side_view.start_placement([lens])
    side_view.guide.hide_own_planes()  # wherever the pointer was when it started
    assert own_marks(window) == []
    side_view.move_ghost(side_view.placement, scene_point_on_axis(side_view, 200.0))
    assert [z for _text, z in own_marks(window)] == [
        pytest.approx(lens.z - 30.0),
        pytest.approx(lens.z + 30.0),
    ]
    side_view.move_ghost(side_view.placement, QPointF(-50.0, -50.0))  # off the plot
    assert own_marks(window) == []
    side_view.cancel_placement()


def test_a_new_lens_snaps_its_front_focal_point_to_the_source_plane_of_angled_beams(application):
    """#286: three angles on a clean bench; the lens does not carry the plane, and snaps by F."""
    window = MainWindow(act508_model())
    window.show()
    window.delete_element(0)
    window.model.add_field()
    window.model.add_field()
    for index, angle in enumerate([0.0, 2.0, 4.0]):
        window.model.set_field_value(index, "angle_deg", angle)
    window.side_view.rebuild_element_graphics()
    window.recompute_and_redraw()
    application.processEvents()
    side_view = window.side_view
    lens = window.model.make_paraxial_lens(100.0, 100.0, 20.0)
    side_view.start_placement([lens])
    source_z = window.model.state.source_z

    near = scene_point_on_axis(side_view, source_z + 100.0 + pixels_mm(window, 3))
    side_view.move_ghost(side_view.placement, near)

    assert lens.z == pytest.approx(source_z + 100.0)
    assert side_view.guide.moving.snapped == "its F on the source plane"
    side_view.on_scene_clicked(FakeClick(near))
    assert window.model.state.source_z == source_z
    assert window.model.state.elements[0].z == pytest.approx(source_z + 100.0)
    # Unsnapped by dragging: the lens leaves, the plane stays.
    window.model.move_element(0, source_z + 140.0)
    assert (window.model.state.source_z, window.model.state.elements[0].z) == (
        source_z,
        pytest.approx(source_z + 140.0),
    )
    window.close()


def empty_window_with(source_kind: str, application) -> MainWindow:
    """A window on an empty bench with the kind of source in ``SOURCE_KINDS``."""
    window = MainWindow(OpticalModel(empty=True))
    window.show()
    SOURCE_KINDS[source_kind](window.model)
    window.side_view.rebuild_element_graphics()
    window.recompute_and_redraw()
    application.processEvents()
    return window


def test_the_source_kinds_cover_every_field_kind_profile_and_scanner(application):
    models = []
    for make in SOURCE_KINDS.values():
        model = OpticalModel(empty=True)
        make(model)
        models.append(model)
    field_kinds = {type(light) for model in models for light in model.state.fields}
    assert field_kinds == set(get_args(AnyField))
    assert {model.state.beam_profile for model in models} == set(BeamProfile)
    assert any(model.state.scan_mirror.enabled for model in models)


@pytest.mark.parametrize("source_kind", SOURCE_KINDS)
def test_a_first_lens_stays_where_it_is_dropped_whatever_the_source(source_kind, application):
    """#300 (after #265, #286): a lens put on an empty bench is not carried to the source, and
    can be dragged away from it."""
    window = empty_window_with(source_kind, application)
    side_view, model = window.side_view, window.model
    source_z = model.state.source_z
    lens = model.make_paraxial_lens(100.0, 100.0, 20.0)
    side_view.start_placement([lens])
    dropped_z = source_z + 150.0  # far from any F or F′ snap
    point = scene_point_on_axis(side_view, dropped_z)
    side_view.move_ghost(side_view.placement, point)
    assert side_view.guide.moving.snapped == ""
    side_view.on_scene_clicked(FakeClick(point))
    assert model.state.elements[0].z == pytest.approx(dropped_z)

    drag(window, 0, dropped_z + 40.0)
    side_view.on_element_drag_finished()
    assert model.state.elements[0].z == pytest.approx(dropped_z + 40.0)
    if source_plane_is_placeless(model.state):  # the lock carries a plane that means nothing
        assert model.state.source_gap_locked
    else:
        assert model.state.source_z == source_z
        assert not model.state.source_gap_locked
    window.close()


def test_a_new_lens_snaps_its_front_focal_point_to_a_point_source(application):
    """#300, Rob: snapping to the point source should be possible; as a target, not a lock."""
    window = empty_window_with("diverging beam (point source)", application)
    side_view, model = window.side_view, window.model
    model.set_field_value(0, "vergence_dioptres", -5.0)  # the point is 200 mm in front of SP
    source_z = model.state.source_z
    point_z = source_z - 200.0
    lens = model.make_paraxial_lens(300.0, 100.0, 20.0)  # F in front of it: it must be behind SP
    side_view.start_placement([lens])
    near = scene_point_on_axis(side_view, point_z + 300.0 + pixels_mm(window, 3))
    side_view.move_ghost(side_view.placement, near)
    assert lens.z == pytest.approx(source_z + 100.0)
    assert side_view.guide.moving.snapped == "its F on the point source"
    side_view.on_scene_clicked(FakeClick(near))
    assert model.state.elements[0].z == pytest.approx(source_z + 100.0)
    assert model.state.source_z == source_z
    # Dragged away, it stays where it is put: the point is a target, not a lock.
    drag(window, 0, source_z + 140.0)
    side_view.on_element_drag_finished()
    assert model.state.elements[0].z == pytest.approx(source_z + 140.0)
    window.close()
