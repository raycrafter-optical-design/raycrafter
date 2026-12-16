"""Cylindrical lenses turned by any angle about the axis (#365): the physics checks.

The reference is a plano-convex N-BK7 cylinder of radius 25.84 mm and 5 mm thick, with the
plano-convex spherical lens of the same surfaces: in its power section the cylinder must bend
rays exactly as the sphere does (back focal length 46.70 mm at 587.6 nm), and in the other not
at all. Single rays are traced through RayCrafter's own Optiland system (``build_optic``).
"""

import copy
import math
import time

import numpy as np
import pytest
from optiland.rays import RealRays

from raycrafter.core import availability, focusing, optic_builder
from raycrafter.core.analysis import system_summary, trace_fast, trace_spot
from raycrafter.core.collimation import compute_collimation
from raycrafter.core.cylinder_focus import section_summaries, x_section_state
from raycrafter.core.cylinders import (
    CYLINDER_REASON,
    NOT_FOR_CYLINDERS,
    TURNED_CYLINDERS_REASON,
    cylinder_reason,
    lens_section,
    power_angle_deg,
    section_surface,
    set_lens_rotation,
    side_section,
    turned_cylinder_reason,
)
from raycrafter.core.prescription import LensSurface, surface_sag
from raycrafter.core.replacement import lenses_alone
from raycrafter.core.singlet_design import PLANO, SingletSpec, design_singlet
from raycrafter.core.state import BeamField, PlacedLens

WAVELENGTH_NM = 587.6
RADIUS_MM = 25.84
THICKNESS_MM = 5.0
BACK_FOCAL_LENGTH_MM = 46.70  # of the plano-convex lens of these surfaces, paraxial
SMALL_HEIGHT_MM = 0.01  # a ray this far from the axis is paraxial to well under 1 um


def plano_convex(cylinder: bool, rotation_deg: float = 0.0, z: float = 10.0) -> PlacedLens:
    """The reference lens: a cylinder with its power in its own y, or the sphere."""
    surfaces = [
        LensSurface(RADIUS_MM, THICKNESS_MM, "N-BK7", is_cylinder=cylinder),
        LensSurface(math.inf, 0.0, "air"),
    ]
    return PlacedLens("PCX", surfaces, 12.7, z, rotation_deg=rotation_deg)


def bench(*lenses: PlacedLens):
    """The lenses alone, at the reference wavelength, the image plane 60 mm behind the last."""
    state = lenses_alone(list(lenses), WAVELENGTH_NM)
    state.image_z = lenses[-1].back_z + 60.0
    state.fields = [BeamField(diameter_mm=4.0, wavelength_nm=WAVELENGTH_NM)]
    return state


def trace_rays(state, x_mm, y_mm):
    """Rays parallel to the axis from these points; their positions and direction cosines on
    the image plane."""
    x_mm, y_mm = np.atleast_1d(x_mm).astype(float), np.atleast_1d(y_mm).astype(float)
    count = x_mm.size
    rays = RealRays(
        x_mm,
        y_mm,
        np.zeros(count),
        np.zeros(count),
        np.zeros(count),
        np.ones(count),
        np.ones(count),
        np.full(count, WAVELENGTH_NM / 1000.0),
    )
    optic = optic_builder.build_optic(state)
    optic.surfaces.trace(rays)
    return rays


def axis_crossing_behind_lens_mm(state, x_mm, y_mm) -> float:
    """How far behind the last lens's back vertex a ray from (x, y) crosses the axis plane it
    leaves in (y = 0 for a ray from x = 0, x = 0 for one from y = 0)."""
    rays = trace_rays(state, x_mm, y_mm)
    height = float(rays.y[0] if x_mm == 0.0 else rays.x[0])
    slope = float(rays.M[0] if x_mm == 0.0 else rays.L[0]) / float(rays.N[0])
    return state.image_z - height / slope - state.lenses[-1].back_z


# ------------------------------------------------------------ one cylinder


def test_the_cylinder_focuses_in_its_power_section_as_the_sphere_does():
    cylinder = bench(plano_convex(cylinder=True))
    sphere = bench(plano_convex(cylinder=False))
    focus_mm = axis_crossing_behind_lens_mm(cylinder, 0.0, SMALL_HEIGHT_MM)
    assert focus_mm == pytest.approx(BACK_FOCAL_LENGTH_MM, abs=0.01)
    assert focus_mm == pytest.approx(
        axis_crossing_behind_lens_mm(sphere, 0.0, SMALL_HEIGHT_MM), abs=1e-9
    )
    # A real ray far from the axis too: the cylinder's section is the sphere's.
    np.testing.assert_allclose(
        trace_rays(cylinder, 0.0, 6.0).M, trace_rays(sphere, 0.0, 6.0).M, atol=1e-12
    )


def test_the_cylinder_bends_nothing_in_the_other_section():
    rays = trace_rays(bench(plano_convex(cylinder=True)), [3.0, 6.0], [0.0, 0.0])
    np.testing.assert_allclose(rays.L, 0.0, atol=1e-15)
    np.testing.assert_allclose(rays.x, [3.0, 6.0], atol=1e-12)


def test_the_paraxial_numbers_are_the_power_section_and_the_other_has_none():
    state = bench(plano_convex(cylinder=True))
    summary = system_summary(state, optic_builder.build_optic(state))
    assert summary.back_focal_length == pytest.approx(BACK_FOCAL_LENGTH_MM, abs=0.01)
    both = section_summaries(state)
    assert both.y == summary
    assert math.isinf(both.x.effective_focal_length) and both.differ


def test_the_designer_makes_the_reference_cylinder_from_its_focal_length():
    spec = SingletSpec(
        50.0, 25.0, shape=PLANO, cylinder=True, width_mm=30.0, centre_thickness_mm=5.0
    )
    lens = design_singlet(spec).lens(z=10.0)
    assert lens.is_cylindrical and lens.rectangle_mm == (30.0, 25.0)
    assert lens.surfaces[0].radius == pytest.approx(RADIUS_MM, abs=0.01)
    assert design_singlet(spec).name == "N-BK7 f=50 30x25 plano cylinder"


def test_a_rectangular_lens_clips_to_its_rectangle_turned_with_it():
    lens = plano_convex(cylinder=True)
    lens.rectangle_mm = (30.0, 20.0)  # 15 mm out along its own x, 10 mm along its own y
    lens.semi_aperture = 10.0
    state = bench(lens)
    through = trace_rays(state, [14.0, 0.0, 0.0], [0.0, 9.0, 11.0]).i
    np.testing.assert_array_equal(through > 0.0, [True, True, False])
    state.lenses[0].rotation_deg = 90.0  # now 15 mm out along y
    through = trace_rays(state, [0.0, 0.0, 11.0], [14.0, 9.0, 0.0]).i
    np.testing.assert_array_equal(through > 0.0, [True, True, False])


# ------------------------------------------------------------ turned


def test_turned_by_90_degrees_x_and_y_swap():
    upright = bench(plano_convex(cylinder=True))
    turned = bench(plano_convex(cylinder=True, rotation_deg=90.0))
    heights = np.array([0.5, 2.0, 5.0])
    zeros = np.zeros_like(heights)
    along_y = trace_rays(upright, zeros, heights)
    along_x = trace_rays(turned, -heights, zeros)  # own y is -x after a quarter turn
    np.testing.assert_allclose(along_x.x, -along_y.y, atol=1e-12)
    np.testing.assert_allclose(along_x.L, -along_y.M, atol=1e-12)
    np.testing.assert_allclose(trace_rays(turned, zeros, heights).M, 0.0, atol=1e-15)

    spots = trace_spot(upright), trace_spot(turned)
    assert spots[1].rms_radius == pytest.approx(spots[0].rms_radius, rel=1e-9)
    spread = [(np.std(spot.position_x), np.std(spot.position_y)) for spot in spots]
    assert spread[1][0] == pytest.approx(spread[0][1], rel=1e-9)
    assert spread[1][1] == pytest.approx(spread[0][0], rel=1e-9)

    first, second = section_summaries(upright), section_summaries(turned)
    assert second.x.back_focal_length == pytest.approx(first.y.back_focal_length, abs=1e-9)
    assert math.isinf(second.y.effective_focal_length)


def test_turned_by_45_degrees_the_power_is_along_the_135_degree_line():
    """Turned from +x towards +y by 45 degrees, the power (in the lens's own y) is along 135
    degrees: a ray on the line at 45 degrees is not bent, and one on the line at 135 is bent
    back towards the axis along it."""
    lens = plano_convex(cylinder=True, rotation_deg=45.0)
    assert power_angle_deg(lens) == 135.0
    state = bench(lens)
    rays = trace_rays(state, [2.0, 2.0], [2.0, -2.0])
    assert rays.L[0] == pytest.approx(0.0, abs=1e-15) and rays.M[0] == pytest.approx(0.0, abs=1e-15)
    # The ray at (2, -2) is bent towards (-1, 1): towards the axis along the 135 degree line.
    assert rays.L[1] < 0.0 and rays.M[1] == pytest.approx(-rays.L[1], rel=1e-12)
    # Its focus is the reference's, along that line.
    distance = 2.0 * math.sqrt(2.0)
    upright = trace_rays(bench(plano_convex(cylinder=True)), 0.0, distance)
    assert math.hypot(rays.L[1], rays.M[1]) == pytest.approx(-upright.M[0], rel=1e-12)


def test_a_turned_cylinder_has_no_paraxial_focal_length_to_show():
    """A cylinder at 45 degrees: a ray in y crosses the axis plane 2 f behind it (c cos^2 of
    the section), but the light comes to its line focus at f. No single focal length or
    f-number is given, so none can be taken for a spherical lens's (review of #365)."""
    state = bench(plano_convex(cylinder=True, rotation_deg=45.0))
    both = section_summaries(state)
    assert both.y is None and both.x is None and both.differ
    assert both.unavailable_reason == TURNED_CYLINDERS_REASON
    collimation = compute_collimation(state)
    assert availability.first_order(state, trace_fast(state).summary, collimation) == (None, None)

    # Square to the axes there are numbers, even for crossed cylinders whose focal lengths
    # happen to agree; any cylinder marks them as the sections'.
    assert turned_cylinder_reason(bench(plano_convex(True, 90.0))) == ""
    assert turned_cylinder_reason(bench(plano_convex(True, 0.0))) == ""
    assert turned_cylinder_reason(state) == TURNED_CYLINDERS_REASON


def test_separated_turned_cylinders_show_no_wrong_paraxial_focus():
    """Two cylinders at 45 and 135 degrees, 50 mm apart, couple x and y: the section's
    paraxial trace said BFL 28.54 mm, the real ray crosses the axis plane 20.06 mm behind
    (the reviewer's case). Neither is shown now."""
    first = plano_convex(True, 45.0, z=10.0)
    second = plano_convex(True, 135.0, z=first.back_z + 50.0)
    state = bench(first, second)
    real_y_mm = axis_crossing_behind_lens_mm(state, 0.0, SMALL_HEIGHT_MM)
    assert real_y_mm == pytest.approx(20.06, abs=0.01)
    assert section_summaries(state).y is None
    collimation = compute_collimation(state)
    summary, f_number = availability.first_order(state, trace_fast(state).summary, collimation)
    assert summary is None and f_number is None


def test_autofocus_finds_the_line_focus_of_a_cylinder():
    """A line focus narrows the RMS radius only to about 1/sqrt(2): it still counts as a focus
    with a cylinder (review of #365), at the power section's focus."""
    state = bench(plano_convex(cylinder=True))
    state.fields = [BeamField(diameter_mm=1.0, wavelength_nm=WAVELENGTH_NM)]
    behind_mm = focusing.focus_z(state) - state.lenses[-1].back_z
    assert behind_mm == pytest.approx(BACK_FOCAL_LENGTH_MM, abs=0.05)
    turned = bench(plano_convex(cylinder=True, rotation_deg=30.0))
    turned.fields = state.fields
    assert focusing.focus_z(turned) - turned.lenses[-1].back_z == pytest.approx(behind_mm)


# ------------------------------------------------------------ crossed


def plate_like(lens: PlacedLens) -> PlacedLens:
    """A flat plate of the lens's glass and thickness in its place."""
    plate = copy.deepcopy(lens)
    plate.surfaces = [
        LensSurface(math.inf, THICKNESS_MM, "N-BK7"),
        LensSurface(math.inf, 0.0, "air"),
    ]
    plate.rotation_deg = 0.0
    return plate


def test_crossed_cylinders_focus_each_section_as_a_sphere_with_the_other_as_glass():
    """Two identical cylinders crossed and in contact act, near the axis, as one spherical lens
    in each section, but for the glass of the other: in y the second cylinder is a 5 mm plate
    behind the first, so that the y focus is 46.70 - t / n behind the pair."""
    first = plano_convex(cylinder=True, z=10.0)
    second = plano_convex(cylinder=True, rotation_deg=90.0, z=first.back_z)
    crossed = bench(first, second)

    in_y = bench(plano_convex(cylinder=False, z=10.0), plate_like(second))
    in_x = bench(plate_like(first), plano_convex(cylinder=False, z=first.back_z))
    focus_y = axis_crossing_behind_lens_mm(crossed, 0.0, SMALL_HEIGHT_MM)
    focus_x = axis_crossing_behind_lens_mm(crossed, SMALL_HEIGHT_MM, 0.0)
    assert focus_y == pytest.approx(axis_crossing_behind_lens_mm(in_y, 0.0, SMALL_HEIGHT_MM))
    assert focus_x == pytest.approx(axis_crossing_behind_lens_mm(in_x, 0.0, SMALL_HEIGHT_MM))
    index = float(optic_builder.glass("N-BK7").n(WAVELENGTH_NM / 1000.0)[0])
    assert focus_y == pytest.approx(BACK_FOCAL_LENGTH_MM - THICKNESS_MM / index, abs=0.01)
    assert focus_x == pytest.approx(BACK_FOCAL_LENGTH_MM, abs=0.01)

    # The paraxial sections agree.
    both = section_summaries(crossed)
    assert both.y.back_focal_length == pytest.approx(focus_y, abs=0.01)
    assert both.x.back_focal_length == pytest.approx(focus_x, abs=0.01)


def test_crossed_cylinders_bend_a_skew_ray_as_their_two_sections_do():
    """Near the axis the pair is a lens: a ray from (x, y) is bent in x as the ray from (x, 0)
    and in y as the ray from (0, y)."""
    first = plano_convex(cylinder=True, z=10.0)
    second = plano_convex(cylinder=True, rotation_deg=90.0, z=first.back_z)
    crossed = bench(first, second)
    skew = trace_rays(crossed, 0.05, 0.03)
    assert skew.L[0] == pytest.approx(trace_rays(crossed, 0.05, 0.0).L[0], rel=1e-5)
    assert skew.M[0] == pytest.approx(trace_rays(crossed, 0.0, 0.03).M[0], rel=1e-5)


# ------------------------------------------------------------ sections and rules


@pytest.mark.parametrize("angle_deg", [0.0, 30.0, 60.0, 89.0])
def test_a_section_of_a_cylinder_is_its_curve_at_the_height_along_its_power(angle_deg):
    surface = LensSurface(RADIUS_MM, 0.0, "air", conic=-0.5, aspheric_coefficients=(0.0, 1e-5))
    surface.is_cylinder = True
    section = section_surface(surface, angle_deg)
    heights = np.linspace(0.0, 12.0, 25)
    cosine = math.cos(math.radians(angle_deg))
    np.testing.assert_allclose(
        surface_sag(section, heights), surface_sag(surface, heights * cosine), atol=1e-12
    )


def test_a_cylinder_seen_along_its_axis_is_a_slab():
    lens = plano_convex(cylinder=True, rotation_deg=90.0)
    assert all(surface.is_flat for surface in side_section(lens).surfaces)
    assert side_section(lens).thickness == THICKNESS_MM


def test_a_turned_rectangle_is_drawn_as_far_as_its_section_reaches():
    lens = plano_convex(cylinder=True)
    lens.rectangle_mm = (30.0, 20.0)
    lens.semi_aperture = 10.0
    assert side_section(lens).semi_aperture == 10.0
    lens.rotation_deg = 90.0
    assert side_section(lens).semi_aperture == 15.0
    assert lens_section(lens, 0.0).semi_aperture == 10.0


def test_only_a_lens_that_is_not_round_can_be_turned():
    state = bench(plano_convex(cylinder=False), plano_convex(cylinder=True, z=30.0))
    with pytest.raises(ValueError, match="cylindrical or rectangular"):
        set_lens_rotation(state, 0, 10.0)
    set_lens_rotation(state, 1, -30.0)
    assert state.elements[1].rotation_deg == 150.0  # half a turn is the same lens


def test_the_x_section_state_turns_only_the_cylinders():
    state = bench(plano_convex(cylinder=False), plano_convex(cylinder=True, z=30.0))
    turned = x_section_state(state)
    assert [lens.rotation_deg for lens in turned.lenses] == [0.0, 90.0]
    assert [lens.rotation_deg for lens in state.lenses] == [0.0, 0.0]


def test_what_assumes_one_focus_is_refused_and_the_rest_is_not():
    state = bench(plano_convex(cylinder=True))
    assert all(cylinder_reason(state, kind) == CYLINDER_REASON for kind in NOT_FOR_CYLINDERS)
    assert cylinder_reason(state, "spot_diagram") == ""
    assert cylinder_reason(bench(plano_convex(cylinder=False)), "mtf") == ""


# ------------------------------------------------------------ the fast path


def best_time_s(state, repeats: int = 5) -> float:
    trace_fast(state)  # glass loaded, caches warm
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        trace_fast(state)
        times.append(time.perf_counter() - start)
    return min(times)


def test_a_cylinder_costs_the_fast_trace_little_more_than_a_sphere():
    """The toroid is met by iteration (Newton's method), a sphere exactly: what a drag redraws
    may take longer, but not much (measured: about 1.1 times, a few ms)."""
    sphere = bench(plano_convex(cylinder=False))
    cylinder = bench(plano_convex(cylinder=True, rotation_deg=30.0))
    for state in (sphere, cylinder):
        state.rays_per_field = 21
    assert best_time_s(cylinder) < 2.0 * best_time_s(sphere) + 0.005
