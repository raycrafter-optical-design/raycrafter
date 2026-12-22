"""Tests for ``raycrafter.core.folded_drawing``: the side view drawn folded (#156).

The design: a paraxial lens of f = 100 mm at z = 50 focuses the on-axis beam at z = 150. A 45
degree mirror at z = 100 turns the light up (or down), so in the drawing the focus is 50 mm
above (or below) the mirror's axis point at (100, 0). An aperture at z = 120 is 20 mm past the
mirror, so it lies across the vertical leg. Expected values are worked out by hand.
"""

import numpy as np
import pytest

from raycrafter.core.analysis import trace_fast
from raycrafter.core.element_drawing import mirror_outline_mm
from raycrafter.core.folded_drawing import folded_drawing
from raycrafter.core.placement import make_paraxial_lens
from raycrafter.core.state import OpticalState, PlacedAperture, PlacedMirror

UP, DOWN, AWAY = 90.0, 270.0, 0.0


def folded_design(turn_deg: float | None = UP) -> OpticalState:
    """The design above; with ``turn_deg`` None, the same without its mirror."""
    state = OpticalState()
    state.elements = [make_paraxial_lens(100.0, z=50.0)]
    if turn_deg is not None:
        state.elements.append(PlacedMirror(z=100.0, turn_deg=turn_deg))
    state.elements.append(PlacedAperture(z=120.0, diameter_mm=10.0))
    state.image_z = 150.0
    return state


def drawing_of(state: OpticalState):
    trace = trace_fast(state)
    return folded_drawing(state, trace.paths, trace.aperture_open_diameters_mm)


@pytest.mark.parametrize(("turn_deg", "sign"), [(UP, 1.0), (DOWN, -1.0)])
def test_the_axis_turns_at_the_mirror(turn_deg: float, sign: float) -> None:
    drawing = drawing_of(folded_design(turn_deg))
    assert drawing.in_side_plane
    horizontal, vertical = drawing.axis
    np.testing.assert_allclose(horizontal, [0.0, 100.0, 100.0], atol=1e-9)
    np.testing.assert_allclose(vertical, [0.0, 0.0, sign * 50.0], atol=1e-9)


@pytest.mark.parametrize(("turn_deg", "sign"), [(UP, 1.0), (DOWN, -1.0)])
def test_elements_after_the_mirror_lie_across_the_new_leg(turn_deg: float, sign: float) -> None:
    drawing = drawing_of(folded_design(turn_deg))
    lens, mirror, aperture = drawing.elements
    assert [lens.kind, mirror.kind, aperture.kind] == ["paraxial", "mirror", "aperture"]

    # The lens is in front of the mirror: drawn as in the straight view.
    np.testing.assert_allclose(lens.lines[0][0], [50.0, 50.0])

    # The mirror's face is drawn on the leg in front of it: as in the straight view.
    straight_z, straight_y = mirror_outline_mm(folded_design(turn_deg).elements[1])
    np.testing.assert_allclose(mirror.lines[0][0], straight_z, atol=1e-9)
    np.testing.assert_allclose(mirror.lines[0][1], straight_y, atol=1e-9)

    # Each blade of the aperture (5 mm opening radius) is horizontal, 20 mm along the new leg.
    for horizontal, vertical in aperture.lines:
        np.testing.assert_allclose(vertical, sign * 20.0, atol=1e-9)
        assert np.all(np.abs(horizontal - 100.0) >= 5.0 - 1e-9)


def test_the_image_plane_and_the_rays_end_at_the_turned_focus() -> None:
    drawing = drawing_of(folded_design(UP))
    image_horizontal, image_vertical = drawing.image
    np.testing.assert_allclose(image_vertical, 50.0, atol=1e-9)  # across the vertical leg
    assert image_horizontal.min() < 100.0 < image_horizontal.max()

    (field_rays,) = drawing.rays
    assert field_rays
    for horizontal, vertical in field_rays:
        # A paraxial lens focuses every ray of the beam at its focal point.
        assert horizontal[-1] == pytest.approx(100.0, abs=1e-6)
        assert vertical[-1] == pytest.approx(50.0, abs=1e-6)


def test_without_mirrors_the_drawing_is_the_straight_one() -> None:
    drawing = drawing_of(folded_design(None))
    horizontal, vertical = drawing.axis
    np.testing.assert_allclose(horizontal, [0.0, 150.0])
    np.testing.assert_allclose(vertical, [0.0, 0.0])
    for horizontal, vertical in drawing.elements[1].lines:
        np.testing.assert_allclose(horizontal, 120.0)


def test_a_fold_out_of_the_plane_is_not_drawn() -> None:
    drawing = drawing_of(folded_design(AWAY))
    assert not drawing.in_side_plane
    assert drawing.elements == [] and drawing.rays == [] and drawing.image is None
