"""GUI tests: a curved mirror (#373) made and edited from the mirror tool's context bar, drawn
with its curved face, and turned back by 180 degrees in the folded view."""

import numpy as np
import pytest
from PyQt6.QtWidgets import QApplication

from raycrafter.core.element_drawing import mirror_outline_mm
from raycrafter.core.state import MirrorShape, PlacedMirror
from raycrafter.gui.main_window import MainWindow
from raycrafter.gui.mirror_settings import (
    OTHER_CONIC,
    PARABOLA,
    SPHERE,
)
from raycrafter.gui.tool_palette import Tool
from tests.act508 import act508_model

from .helpers import FakeClick, scene_point_on_axis


def window_with_a_placed_mirror(application, z_mm: float = 200.0) -> MainWindow:
    """A window whose bench (the default lens, then) has a mirror placed with the tool, which
    selects it."""
    window = MainWindow(act508_model())
    window.resize(1280, 800)  # in a narrow one the bar puts its settings away
    window.show()
    application.processEvents()
    window.tool_palette.tool_actions[Tool.ADD_MIRROR].trigger()
    side_view = window.side_view
    side_view.on_scene_clicked(FakeClick(scene_point_on_axis(side_view, z_mm)))
    window.recompute_and_redraw()
    return window


def choose(window: MainWindow, box, data) -> None:
    box.setCurrentIndex(box.findData(data))
    box.activated.emit(box.currentIndex())
    window.recompute_and_redraw()
    QApplication.processEvents()  # lay the bar out again


def test_the_shape_drop_down_makes_a_mirror_curved_and_its_boxes_edit_it(application):
    window = window_with_a_placed_mirror(application)
    settings = window.context_bar.mirror_settings
    mirror = window.model.state.elements[1]
    assert isinstance(mirror, PlacedMirror)
    others = [settings.shape_box, *settings.size_groups.values()]
    choose(window, settings.shape_box, MirrorShape.ROUND)  # flat, so only the face changes next
    before = [widget.geometry() for widget in others]
    slot_before = settings.face_settings.geometry()
    choose(window, settings.shape_box, SPHERE)
    assert (mirror.radius_mm, mirror.conic, mirror.incidence_deg) == (200.0, 0.0, 0.0)
    assert mirror.shape == MirrorShape.ROUND
    assert settings.face_settings.currentIndex() == 1  # radius and conic in place of the angles
    # Changing the face moves and resizes nothing else.
    assert [widget.geometry() for widget in others] == before
    assert settings.face_settings.geometry() == slot_before

    settings.radius_box.setValue(500.0)
    assert mirror.radius_mm == 500.0
    choose(window, settings.shape_box, PARABOLA)
    assert (mirror.radius_mm, mirror.conic) == (500.0, -1.0)
    settings.conic_box.setValue(-2.0)
    window.recompute_and_redraw()
    assert mirror.conic == -2.0
    assert settings.shape_box.currentData() == OTHER_CONIC

    choose(window, settings.shape_box, MirrorShape.RECTANGLE)
    assert (mirror.radius_mm, mirror.conic, mirror.incidence_deg) == (None, 0.0, 45.0)
    assert mirror.shape == MirrorShape.RECTANGLE
    assert settings.face_settings.currentIndex() == 0
    window.close()


def test_a_curved_mirror_is_drawn_curved_and_folded_back(application):
    window = window_with_a_placed_mirror(application)
    model = window.model
    model.set_mirror(1, radius_mm=400.0)
    window.recompute_and_redraw()
    mirror = model.state.elements[1]
    outline_z, outline_y = window.side_view.element_graphics[1].shape.outline.getData()
    expected_z, expected_y = mirror_outline_mm(mirror)
    np.testing.assert_allclose(outline_z, expected_z)
    assert outline_z.max() > mirror.z  # a concave face curves towards the light going on

    window.folded.action.setChecked(True)
    window.recompute_and_redraw()
    view = window.folded.view
    axis_horizontal, axis_vertical = view.axis_curve.getData()
    drawn = np.isfinite(axis_horizontal)
    # The light comes back along the axis: the image is in front of the mirror.
    assert axis_horizontal[drawn][-1] == pytest.approx(2 * mirror.z - model.state.image_z, abs=1e-6)
    assert np.allclose(axis_vertical[drawn], 0.0)
    window.close()


def window_with_a_placed_oap(application) -> MainWindow:
    """A window whose bench (the default lens, then) has a catalogue off-axis parabola behind
    it, selected."""
    window = MainWindow(act508_model())
    window.resize(1280, 800)  # in a narrow one the bar puts its settings away
    window.show()
    application.processEvents()
    window.model.insert_element(window.model.make_mirror(200.0, "MPD129-P01"))
    window.side_view.rebuild_element_graphics()
    window.recompute_and_redraw()
    window.side_view.set_selected_element(1)
    window.recompute_and_redraw()
    application.processEvents()
    return window


def test_the_shape_drop_down_no_longer_offers_an_off_axis_parabola(application):
    """Off-axis parabolas are catalogue parts only (#481)."""
    window = window_with_a_placed_mirror(application)
    settings = window.context_bar.mirror_settings
    offered = [settings.shape_box.itemText(row) for row in range(settings.shape_box.count())]
    assert not any("off-axis" in text.lower() or "OAP" in text for text in offered)
    window.close()


def test_a_catalogue_off_axis_parabola_is_shown_read_only_but_turns_and_flips(application):
    """Its part, RFL and angle are labels (the diameter box is disabled, not hidden, so nothing
    moves); the direction and which way round it is stay editable; it is drawn by its true rim."""
    window = window_with_a_placed_oap(application)
    settings = window.context_bar.mirror_settings
    mirror = window.model.state.elements[1]
    assert mirror.oap_part is not None and mirror.is_off_axis
    assert settings.shape_slot.currentWidget() is settings.outline_label
    assert settings.outline_label.text() == "MPD129-P01"
    assert settings.face_settings.currentIndex() == 2
    assert settings.reflected_label.text() == "50.8 mm" and settings.off_axis_label.text() == "90°"
    assert not settings.size_boxes["diameter_mm"].isEnabled()
    assert settings.size_groups["diameter_mm"].isVisible()

    settings.off_axis_direction_box.setCurrentIndex(settings.off_axis_direction_box.findData(0.0))
    settings.off_axis_direction_box.activated.emit(settings.off_axis_direction_box.currentIndex())
    assert mirror.turn_deg == 0.0
    was_collimating = mirror.collimates
    settings.flip_button.click()
    assert mirror.collimates != was_collimating and mirror.oap_part is not None
    settings.flip_button.click()  # the button reads the mirror as it now is
    assert mirror.collimates == was_collimating
    settings.flip_button.click()
    window.recompute_and_redraw()
    outline_z, _ = window.side_view.element_graphics[1].shape.outline.getData()
    expected_z, _ = mirror_outline_mm(mirror)
    np.testing.assert_allclose(outline_z, expected_z)
    window.folded.action.setChecked(True)
    window.recompute_and_redraw()
    window.close()


def test_selecting_an_oap_then_a_sphere_moves_nothing_else(application):
    window = window_with_a_placed_oap(application)
    settings = window.context_bar.mirror_settings
    others = [settings.shape_slot, *settings.size_groups.values()]
    before = [widget.geometry() for widget in others]
    window.model.delete_element(1)
    window.model.insert_element(window.model.make_mirror(200.0, radius_mm=200.0, diameter_mm=25.4))
    window.side_view.rebuild_element_graphics()
    window.side_view.set_selected_element(1)
    window.recompute_and_redraw()
    QApplication.processEvents()
    assert [widget.geometry() for widget in others] == before
    window.close()


def test_the_menu_of_a_curved_mirror_offers_the_stop_but_never_the_back_aperture(application):
    """A curved mirror, centred or off axis, may be the stop; no mirror is ever the back
    aperture (Rob, #373, #385)."""
    window = window_with_a_placed_mirror(application)
    settings = window.context_bar.mirror_settings
    choose(window, settings.shape_box, SPHERE)
    texts = [action.text() for action in window.build_element_menu(1).actions()]
    assert "Aperture stop" in texts and "Back aperture" not in texts
    window.close()
    window = window_with_a_placed_oap(application)
    texts = [action.text() for action in window.build_element_menu(1).actions()]
    assert "Aperture stop" in texts and "Back aperture" not in texts
    window.close()


def test_each_flip_of_an_off_axis_parabola_is_its_own_undo_step(application):
    # Two flips merged into one step undid to the state already shown (review, 261222).
    window = window_with_a_placed_oap(application)
    settings = window.context_bar.mirror_settings
    window.model.clear_undo_history()
    window.recompute_and_redraw()
    first = window.model.state.elements[1].collimates
    for _ in range(2):
        settings.flip_button.click()
        window.recompute_and_redraw()
    assert window.model.state.elements[1].collimates == first

    window.undo()
    window.recompute_and_redraw()

    assert window.model.state.elements[1].collimates != first
    window.close()
