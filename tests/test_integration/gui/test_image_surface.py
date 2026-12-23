"""GUI tests: a curved image surface in the window (#191)."""

import math

import pytest
from PyQt6.QtCore import QPointF

from raycrafter.core.image_surface import ImageShape, image_sag_mm
from raycrafter.gui.main_window import MainWindow
from raycrafter.gui.tool_palette import Tool

from .helpers import FakeClick


@pytest.fixture
def window(application):
    window = MainWindow()
    window.show()
    application.processEvents()
    yield window
    window.close()


def click(window, application, z_mm: float, height_mm: float = 0.0) -> None:
    """A left click on the side view at ``z_mm``, ``height_mm`` off the axis."""
    point = window.side_view.getPlotItem().vb.mapViewToScene(QPointF(z_mm, height_mm))
    window.side_view.on_scene_clicked(FakeClick(point))
    application.processEvents()


def test_the_radius_box_is_there_only_while_the_image_is_selected(window, application):
    box = window.context_bar.image_radius.tangential_box
    image_z = window.model.state.image_z
    assert not box.isVisible()

    click(window, application, image_z, 5.0)
    assert window.side_view.image_surface.selected
    assert box.isVisible() and box.text() == "flat"

    click(window, application, image_z - 40.0, 5.0)  # empty axis
    assert not window.side_view.image_surface.selected and not box.isVisible()

    click(window, application, image_z, 5.0)
    window.tool_palette.tool_actions[Tool.ADD_PARAXIAL_LENS].trigger()
    application.processEvents()
    assert not window.side_view.image_surface.selected and not box.isVisible()


def test_selecting_something_else_deselects_the_image(window, application):
    image = window.side_view.image_surface
    image_z = window.model.state.image_z
    click(window, application, image_z, 5.0)

    window.tools.select_element(window.model.state.elements[0])
    application.processEvents()
    assert not image.selected and not window.context_bar.image_radius.tangential_box.isVisible()

    click(window, application, image_z, 5.0)
    assert image.selected and window.side_view.selected_index is None


def test_a_curved_image_is_selected_on_its_curve_and_stays_selected(window, application):
    window.model.set_image_radius(-60.0)
    window.show_new_design()
    application.processEvents()
    height_mm = 12.0
    curve_z = window.model.state.image_z + float(
        image_sag_mm(ImageShape(-60.0, -60.0), 0.0, height_mm)
    )

    click(window, application, curve_z, height_mm)
    box = window.context_bar.image_radius.tangential_box
    assert window.side_view.image_surface.selected and box.text() == "-60 mm"

    box.stepBy(1)
    window.recompute_and_redraw()
    assert window.side_view.image_surface.selected and box.isVisible()


def test_a_locked_image_can_still_be_selected(window, application):
    window.lock_focus_button.setChecked(True)
    application.processEvents()
    click(window, application, window.model.state.image_z, 5.0)
    assert window.side_view.image_surface.selected


def test_the_box_curves_the_image_and_the_side_view_draws_it(window):
    box = window.context_bar.image_radius.tangential_box
    curve = window.side_view.image_surface.curve

    box.lineEdit().setText("-90")
    box.interpretText()
    window.recompute_and_redraw()

    z, _y = curve.getData()
    image_z = window.model.state.image_z
    assert window.model.state.image_tangential_radius_mm == -90.0 and box.text() == "-90 mm"
    assert curve.isVisible() and z.max() == pytest.approx(image_z) and z.min() < image_z - 0.5
    assert window.side_view.image_line.pen.width() == 1

    box.lineEdit().setText("flat")
    box.interpretText()
    window.recompute_and_redraw()

    assert math.isinf(window.model.state.image_tangential_radius_mm)
    assert not curve.isVisible()
    assert window.side_view.image_line.pen.width() == 3


def test_the_arrows_step_the_curvature_through_flat(window):
    box = window.context_bar.image_radius.tangential_box
    radii = []
    for steps in (1, 1, -1, -1, -1):
        box.stepBy(steps)
        radii.append(window.model.state.image_tangential_radius_mm)

    assert radii == pytest.approx([2000.0, 1000.0, 2000.0, math.inf, -2000.0])
    box.setValue(3000.0)
    box.stepBy(-1)  # past flat: it stops there on the way
    assert math.isinf(window.model.state.image_tangential_radius_mm)


def test_a_radius_set_elsewhere_is_shown_and_a_tiny_one_refused(window):
    box = window.context_bar.image_radius.tangential_box
    window.model.set_image_radius(-113.236)
    window.recompute_and_redraw()
    assert box.text() == "-113.236 mm"

    box.setValue(0.5)

    assert window.model.state.image_tangential_radius_mm == -113.236
    assert box.value() == -113.236
    assert "radius" in window.statusBar().currentMessage()


def test_bowl_keeps_the_two_radii_equal_until_unticked(window):
    control = window.context_bar.image_radius
    state = window.model.state
    assert control.bowl.isChecked()

    control.sagittal_box.setValue(-90.0)
    assert state.image_tangential_radius_mm == state.image_sagittal_radius_mm == -90.0
    assert control.tangential_box.value() == -90.0

    control.bowl.setChecked(False)
    control.sagittal_box.setValue(-40.0)
    window.recompute_and_redraw()
    assert (state.image_tangential_radius_mm, state.image_sagittal_radius_mm) == (-90.0, -40.0)
    assert not control.bowl.isChecked()

    control.bowl.setChecked(True)  # the sagittal radius takes the tangential one
    assert state.image_sagittal_radius_mm == -90.0 and control.sagittal_box.value() == -90.0


def test_selecting_the_image_ticks_bowl_only_for_equal_radii(window, application):
    control = window.context_bar.image_radius
    window.model.set_image_radius(-90.0, 0.0)
    window.show_new_design()
    click(window, application, window.model.state.image_z, 0.0)
    assert not control.bowl.isChecked() and control.sagittal_box.text() == "flat"

    click(window, application, window.model.state.image_z - 40.0, 5.0)
    window.model.set_image_radius(-90.0)
    window.show_new_design()
    click(window, application, window.model.state.image_z, 0.0)
    assert control.bowl.isChecked()


# ------------------------------------------------------------------ a conic or aspheric image (#195)


def test_the_conic_box_shapes_a_bowl_and_is_greyed_for_any_other_image(window):
    control = window.context_bar.image_radius
    state = window.model.state
    window.recompute_and_redraw()
    assert not control.conic_box.isEnabled()

    control.tangential_box.setValue(-90.0)
    window.recompute_and_redraw()
    assert control.conic_box.isEnabled()
    control.conic_box.setValue(-1.0)
    window.recompute_and_redraw()
    assert state.image_conic == -1.0

    control.tangential_box.setValue(-70.0)  # still a bowl: the constant stays
    window.recompute_and_redraw()
    assert state.image_tangential_radius_mm == state.image_sagittal_radius_mm == -70.0
    assert state.image_conic == -1.0 and control.conic_box.value() == -1.0

    control.bowl.setChecked(False)
    control.sagittal_box.setValue(-40.0)  # a toroid has none
    window.recompute_and_redraw()
    assert state.image_sagittal_radius_mm == -40.0
    assert state.image_conic == 0.0 == control.conic_box.value()
    assert not control.conic_box.isEnabled()


def test_aspheric_terms_are_named_kept_by_a_bowl_and_dropped_by_a_flat_image(window, application):
    control = window.context_bar.image_radius
    curve = window.side_view.image_surface.curve
    click(window, application, window.model.state.image_z, 0.0)
    others = [control.tangential_box, control.bowl, control.conic_box, control.aperture_box]
    before = [each.mapTo(window, each.rect().topLeft()) for each in others]
    assert not control.aspheric_label.isVisible() and not curve.isVisible()

    window.model.set_image_radius(0.0, aspheric_coefficients=[0.0, -1e-5])  # flat but for them
    window.recompute_and_redraw()
    application.processEvents()
    assert control.aspheric_label.isVisible() and curve.isVisible()
    assert window.side_view.image_line.pen.width() == 1
    assert [each.mapTo(window, each.rect().topLeft()) for each in others] == before

    control.tangential_box.setValue(-90.0)
    window.recompute_and_redraw()
    assert window.model.state.image_aspheric_coefficients == (0.0, -1e-5)
    control.tangential_box.setValue(0.0)
    window.recompute_and_redraw()
    assert window.model.state.image_aspheric_coefficients == ()
    assert not control.aspheric_label.isVisible() and not curve.isVisible()


# ------------------------------------------------------------------ the image's clear radius (#225)


def test_the_clear_radius_box_sets_the_opening_and_the_side_view_draws_its_bars(window):
    control = window.context_bar.image_radius
    opening = window.side_view.image_surface.opening
    assert control.aperture_box.text() == "none" and not opening.isVisible()

    control.aperture_box.lineEdit().setText("2.5")
    control.aperture_box.interpretText()
    window.recompute_and_redraw()

    assert window.model.state.image_semi_aperture_mm == 2.5
    z, y = opening.getData()
    assert opening.isVisible() and z.max() == pytest.approx(window.model.state.image_z)
    assert y.max() > 2.5 and y.min() < -2.5

    control.aperture_box.setValue(0.0)
    window.recompute_and_redraw()
    assert window.model.state.image_semi_aperture_mm is None and not opening.isVisible()


def test_a_clear_radius_set_elsewhere_is_shown_in_the_box(window):
    window.model.set_image_semi_aperture(4.0)
    window.recompute_and_redraw()
    assert window.context_bar.image_radius.aperture_box.value() == 4.0
