"""GUI tests: a curved mirror (#373) made and edited from the mirror tool's context bar, drawn
with its curved face, and turned back by 180 degrees in the folded view."""

import numpy as np
import pytest
from PyQt6.QtWidgets import QApplication

from raycrafter.core.plot_geometry import mirror_outline_mm
from raycrafter.core.state import MirrorShape, PlacedMirror
from raycrafter.gui.main_window import MainWindow
from raycrafter.gui.mirror_settings import (
    OFF_AXIS,
    OFF_AXIS_COLLIMATING,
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


def test_the_shape_drop_down_makes_an_off_axis_parabola(application):
    """#376: "Off-axis parabola" shows RFL, the off-axis angle and the turn in place of the
    curved mirror's boxes, moving nothing else; "Collimating OAP" turns it round; it is drawn by
    its true rim."""
    window = window_with_a_placed_mirror(application)
    settings = window.context_bar.mirror_settings
    mirror = window.model.state.elements[1]
    assert isinstance(mirror, PlacedMirror)
    others = [settings.shape_box, *settings.size_groups.values()]
    choose(window, settings.shape_box, MirrorShape.ROUND)
    before = [widget.geometry() for widget in others]
    slot_before = settings.face_settings.geometry()

    choose(window, settings.shape_box, OFF_AXIS)
    assert mirror.is_off_axis
    assert (mirror.off_axis_deg, mirror.incidence_deg, mirror.conic) == (90.0, 45.0, -1.0)
    assert settings.face_settings.currentIndex() == 2
    assert [widget.geometry() for widget in others] == before
    assert settings.face_settings.geometry() == slot_before

    settings.reflected_box.setValue(150.0)
    assert mirror.focal_length_mm == pytest.approx(150.0)
    settings.off_axis_box.setValue(60.0)
    assert (mirror.off_axis_deg, mirror.incidence_deg) == (60.0, 30.0)
    assert mirror.focal_length_mm == pytest.approx(150.0)  # the RFL shown is kept
    choose(window, settings.shape_box, OFF_AXIS_COLLIMATING)
    assert mirror.collimates
    assert (mirror.off_axis_deg, mirror.focal_length_mm) == (60.0, pytest.approx(150.0))
    window.recompute_and_redraw()
    outline_z, _ = window.side_view.element_graphics[1].shape.outline.getData()
    expected_z, _ = mirror_outline_mm(mirror)
    np.testing.assert_allclose(outline_z, expected_z)
    window.folded.action.setChecked(True)
    window.recompute_and_redraw()

    parent_radius_mm = mirror.radius_mm
    choose(window, settings.shape_box, PARABOLA)  # back on the axis, the same parent
    assert (mirror.is_off_axis, mirror.collimates, mirror.incidence_deg) == (False, False, 0.0)
    assert mirror.radius_mm == pytest.approx(parent_radius_mm)
    window.close()


def test_the_menu_of_a_centred_curved_mirror_offers_the_back_aperture(application):
    """#385: a centred curved mirror may be the stop and the back aperture; an off-axis
    parabola, its face tilted to the path, only the stop."""
    window = window_with_a_placed_mirror(application)
    settings = window.context_bar.mirror_settings
    choose(window, settings.shape_box, SPHERE)
    texts = [action.text() for action in window.build_element_menu(1).actions()]
    assert {"Aperture stop", "Back aperture"} <= set(texts)
    next(
        action
        for action in window.build_element_menu(1).actions()
        if action.text() == "Back aperture"
    ).trigger()
    assert window.model.state.elements[1].is_back_aperture
    choose(window, settings.shape_box, OFF_AXIS)
    assert not window.model.state.elements[1].is_back_aperture  # the shape change dropped it
    texts = [action.text() for action in window.build_element_menu(1).actions()]
    assert "Aperture stop" in texts and "Back aperture" not in texts
    window.close()
