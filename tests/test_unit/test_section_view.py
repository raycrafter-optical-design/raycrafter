"""The design as the side view draws it from above (#449, ``core.section_view``)."""

import math

import numpy as np

from raycrafter.core.analysis import trace_fast
from raycrafter.core.element_drawing import mirror_outline_mm
from raycrafter.core.fold_mirrors import make_mirror, rim_points
from raycrafter.core.model import OpticalModel
from raycrafter.core.prescription import LensSurface
from raycrafter.core.replacement import lenses_alone
from raycrafter.core.section_view import (
    X_SECTION,
    Y_SECTION,
    drawn_element,
    drawn_state,
    folded_refusal,
)
from raycrafter.core.state import BeamField, Detector, DetectorShape, PlacedLens

WAVELENGTH_NM = 587.6


def cylinder_model() -> OpticalModel:
    """A plano-convex cylinder 30 mm wide (x) and 20 mm high (y), power in y."""
    surfaces = [
        LensSurface(25.84, 5.0, "N-BK7", is_cylinder=True),
        LensSurface(math.inf, 0.0, "air"),
    ]
    lens = PlacedLens("CYL", surfaces, 10.0, 10.0, rectangle_mm=(30.0, 20.0))
    state = lenses_alone([lens], WAVELENGTH_NM)
    state.image_z = lens.back_z + 46.7
    state.fields = [BeamField(diameter_mm=4.0, wavelength_nm=WAVELENGTH_NM)]
    model = OpticalModel(empty=True)
    model.state = state
    return model


def test_the_x_section_turns_shaped_lenses_and_swaps_the_image_and_detector():
    state = cylinder_model().state
    state.image_tangential_radius_mm, state.image_sagittal_radius_mm = -80.0, math.inf
    state.detector = Detector(shape=DetectorShape.RECTANGLE, width_mm=12.0, height_mm=6.0)

    seen = drawn_state(state, X_SECTION)

    assert drawn_state(state, Y_SECTION) is state
    assert seen.elements[0].rotation_deg == 90.0 and state.elements[0].rotation_deg == 0.0
    assert seen.image_tangential_radius_mm == math.inf and seen.image_sagittal_radius_mm == -80.0
    assert (seen.detector.width_mm, seen.detector.height_mm) == (6.0, 12.0)
    assert state.detector.height_mm == 6.0  # the design itself is untouched


def test_a_fan_along_x_sees_no_power_in_a_y_cylinder():
    state = cylinder_model().state
    along_y = trace_fast(state, fan_along="y").paths[0]
    along_x = trace_fast(state, fan_along="x").paths[0]
    # Along y the fan converges on the line focus; along x it runs straight on.
    assert np.nanmax(np.abs(along_y.y[-1])) < 0.2 * np.nanmax(np.abs(along_y.y[0]))
    assert np.allclose(along_x.x[-1], along_x.x[0], atol=1e-9)
    assert np.nanmax(np.abs(along_x.x[0])) > 1.0 and np.allclose(along_x.y, 0.0, atol=1e-12)


def test_a_mirror_is_drawn_at_its_true_place_from_above():
    """The y of what is drawn is the x of the real face; the design keeps its direction."""
    for turn_deg in (0.0, 90.0, 30.0, 180.0, 270.0):
        for settings in ({}, {"radius_mm": 100.0, "off_axis_deg": 60.0}):
            mirror = make_mirror(50.0, turn_deg=turn_deg, **settings)
            seen_z, seen_x = mirror_outline_mm(drawn_element(mirror, X_SECTION))
            rim = rim_points(mirror)
            # The same points; an off-axis parabola's rim may begin at another of them.
            apart_z, apart_x = seen_z[:, None] - rim[:, 2], seen_x[:, None] - rim[:, 0]
            assert np.hypot(apart_z, apart_x).min(axis=1).max() < 1e-9
            assert mirror.turn_deg == turn_deg


def test_the_folded_view_refuses_only_a_fold_that_leaves_the_section():
    model = cylinder_model()
    assert folded_refusal(model.state, X_SECTION) == folded_refusal(model.state, Y_SECTION) == ""
    mirror = model.add_mirror()
    for turn_deg, in_y, in_x in ((90.0, True, False), (180.0, False, True), (30.0, False, False)):
        mirror.turn_deg = turn_deg
        assert (folded_refusal(model.state, Y_SECTION) == "") == in_y
        assert (folded_refusal(model.state, X_SECTION) == "") == in_x
