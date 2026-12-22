"""Cylindrical lenses turned by 0 or 90 degrees about the axis (#365, #403): the physics checks.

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

from raycrafter.core import focusing, optic_builder
from raycrafter.core.analysis import system_summary, trace_fast, trace_spot
from raycrafter.core.cylinder_focus import section_summaries
from raycrafter.core.cylinders import (
    CYLINDER_REASON,
    NOT_FOR_CYLINDERS,
    checked_rotation_deg,
    cylinder_reason,
    power_angle_deg,
    power_axis,
    set_lens_rotation,
    side_section,
    x_section_state,
)
from raycrafter.core.distortion import compute_distortion
from raycrafter.core.focus_curves import compute_field_curvature
from raycrafter.core.prescription import LensSurface
from raycrafter.core.replacement import lenses_alone
from raycrafter.core.singlet_design import PLANO, SingletSpec, design_singlet
from raycrafter.core.spots import airy_radius, airy_ring, single_airy_radius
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


def test_autofocus_finds_the_line_focus_of_a_cylinder():
    """A line focus narrows the RMS radius only to about 1/sqrt(2): it still counts as a focus
    with a cylinder (review of #365), at the power section's focus."""
    state = bench(plano_convex(cylinder=True))
    state.fields = [BeamField(diameter_mm=1.0, wavelength_nm=WAVELENGTH_NM)]
    behind_mm = focusing.focus_z(state) - state.lenses[-1].back_z
    assert behind_mm == pytest.approx(BACK_FOCAL_LENGTH_MM, abs=0.05)
    turned = bench(plano_convex(cylinder=True, rotation_deg=90.0))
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


def test_only_a_lens_that_is_not_round_can_be_turned():
    state = bench(plano_convex(cylinder=False), plano_convex(cylinder=True, z=30.0))
    with pytest.raises(ValueError, match="cylindrical or rectangular"):
        set_lens_rotation(state, 0, 90.0)
    set_lens_rotation(state, 1, -90.0)
    assert state.elements[1].rotation_deg == 90.0  # half a turn is the same lens
    assert power_axis(state.elements[1]) == "x" and power_angle_deg(state.elements[1]) == 0.0
    set_lens_rotation(state, 1, 180.0)
    assert state.elements[1].rotation_deg == 0.0 and power_axis(state.elements[1]) == "y"


@pytest.mark.parametrize("angle_deg", [45.0, 30.0, 89.9, 1e-6, math.nan])
def test_a_lens_is_turned_by_0_or_90_degrees_only(angle_deg):
    """Rob's decision (#403): any other turn couples x and y, so neither section would have
    paraxial numbers of its own."""
    state = bench(plano_convex(cylinder=True))
    with pytest.raises(ValueError, match="0° or 90°|finite"):
        set_lens_rotation(state, 0, angle_deg)
    assert state.elements[0].rotation_deg == 0.0
    assert checked_rotation_deg(270.0) == 90.0 and checked_rotation_deg(-0.0) == 0.0


def test_the_x_section_state_turns_only_the_shaped_lenses_by_a_quarter_turn():
    rectangle = plano_convex(cylinder=False, z=50.0)
    rectangle.rectangle_mm = (30.0, 20.0)
    state = bench(
        plano_convex(cylinder=False), plano_convex(cylinder=True, z=30.0, rotation_deg=90.0)
    )
    state.elements.append(rectangle)
    turned = x_section_state(state)
    assert [lens.rotation_deg for lens in turned.lenses] == [0.0, 0.0, 90.0]
    assert [lens.rotation_deg for lens in state.lenses] == [0.0, 90.0, 0.0]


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
    cylinder = bench(plano_convex(cylinder=True, rotation_deg=90.0))
    for state in (sphere, cylinder):
        state.rays_per_field = 21
    assert best_time_s(cylinder) < 2.0 * best_time_s(sphere) + 0.005


# ------------------------------------------------------------ first order of each section (#404)


def biconvex(cylinder: bool, rotation_deg: float, z: float, thickness_mm: float = 12.0):
    """A thick N-BK7 biconvex lens (radii 40 and -60 mm), cylindrical or spherical."""
    surfaces = [
        LensSurface(40.0, thickness_mm, "N-BK7", is_cylinder=cylinder),
        LensSurface(-60.0, 0.0, "air", is_cylinder=cylinder),
    ]
    return PlacedLens("BCX", surfaces, 12.7, z, rotation_deg=rotation_deg)


def real_section_numbers(state, section: str) -> tuple[float, float]:
    """The effective and back focal lengths (mm) of a section, from a real ray parallel to the
    axis at ``SMALL_HEIGHT_MM`` in it: f = -h / tan(u') and the axis crossing behind the last
    lens."""
    in_x = section == "x"
    rays = trace_rays(state, SMALL_HEIGHT_MM if in_x else 0.0, 0.0 if in_x else SMALL_HEIGHT_MM)
    slope = float((rays.L if in_x else rays.M)[0] / rays.N[0])
    if abs(slope) < 1e-15:
        return math.inf, math.inf  # no power in this section (but for rounding)
    height = float((rays.x if in_x else rays.y)[0])
    back_mm = state.image_z - height / slope - state.lenses[-1].back_z
    return -SMALL_HEIGHT_MM / slope, back_mm


def separated_crossed_pair():
    """A plano-convex cylinder with its power in y, and 30 mm behind it a thick biconvex one
    with its power in x."""
    first = plano_convex(cylinder=True, z=10.0)
    return bench(first, biconvex(True, 90.0, first.back_z + 30.0))


def thick_mixed_train():
    """A spherical lens, a thick cylinder in y 20 mm behind it, then a thick cylinder in x."""
    sphere = biconvex(False, 0.0, 10.0)
    in_y = biconvex(True, 0.0, sphere.back_z + 20.0, thickness_mm=8.0)
    return bench(sphere, in_y, biconvex(True, 90.0, in_y.back_z + 5.0))


@pytest.mark.parametrize(
    "make_state",
    [
        lambda: bench(plano_convex(cylinder=True)),
        lambda: bench(plano_convex(cylinder=True, rotation_deg=90.0)),
        lambda: bench(
            plano_convex(cylinder=True, z=10.0),
            plano_convex(cylinder=True, rotation_deg=90.0, z=15.0),
        ),
        separated_crossed_pair,
        thick_mixed_train,
    ],
    ids=["power in y", "power in x", "crossed in contact", "crossed apart", "thick, mixed"],
)
def test_each_section_has_the_focal_lengths_of_its_real_rays(make_state):
    """With every turn 0 or 90 degrees, a ray in either section stays in it, so the paraxial
    numbers of each section are those of a paraxial ray traced for real in it (#404)."""
    state = make_state()
    both = section_summaries(state)
    for section, summary in (("y", both.y), ("x", both.x)):
        effective_mm, back_mm = real_section_numbers(state, section)
        if math.isinf(summary.effective_focal_length):
            assert math.isinf(effective_mm)  # no power in this section: the ray stays parallel
            continue
        assert summary.effective_focal_length == pytest.approx(effective_mm, rel=1e-5)
        assert summary.back_focal_length == pytest.approx(back_mm, abs=1e-4)
    # The single numbers are the y section's.
    assert both.y == system_summary(state, optic_builder.build_optic(state))


def test_the_crossed_pair_in_contact_keeps_its_reference_focus():
    """The check of #365: y focus 46.70 - t / n = 43.41 mm, x focus 46.70 mm."""
    first = plano_convex(cylinder=True, z=10.0)
    both = section_summaries(bench(first, plano_convex(True, 90.0, z=first.back_z)))
    assert both.y.back_focal_length == pytest.approx(43.407, abs=0.001)
    assert both.x.back_focal_length == pytest.approx(BACK_FOCAL_LENGTH_MM, abs=0.01)


def test_each_section_has_the_f_number_of_its_own_beam_width():
    """A rectangular cylinder 6 mm tall cuts a 10 mm beam in y only: each section's f-number
    is its own focal length over the width that gets through along it."""
    first = plano_convex(cylinder=True, z=10.0)
    first.rectangle_mm, first.semi_aperture = (30.0, 6.0), 3.0
    state = bench(first, biconvex(True, 90.0, first.back_z + 30.0))
    state.fields = [BeamField(diameter_mm=10.0, wavelength_nm=WAVELENGTH_NM)]
    both = section_summaries(state)
    effective_y_mm, _ = real_section_numbers(state, "y")
    effective_x_mm, _ = real_section_numbers(state, "x")
    assert both.y_f_number.beam_is_clipped and not both.x_f_number.beam_is_clipped
    assert both.y_f_number.transmitted_beam_diameter == pytest.approx(6.0, rel=0.01)
    assert both.x_f_number.transmitted_beam_diameter == pytest.approx(10.0, rel=1e-9)
    assert both.y_f_number.f_number == pytest.approx(effective_y_mm / 6.0, rel=0.01)
    assert both.x_f_number.f_number == pytest.approx(effective_x_mm / 10.0, rel=1e-5)


def test_a_section_with_no_power_has_no_f_number():
    both = section_summaries(bench(plano_convex(cylinder=True)))
    assert both.y_f_number is not None and both.x_f_number is None


# ------------------------------------------------------------ the Airy ring (#477)


def test_the_airy_ring_of_crossed_cylinders_is_each_sections_own():
    """Each section's half width is 0.61 lambda / NA of that section alone, the NA being the
    sine of the angle of the beam's edge ray in that section (traced here on its own)."""
    state = separated_crossed_pair()
    state.image_z = state.lenses[-1].back_z + 40.0
    ring = airy_ring(state, trace_fast(state).spot)
    edge = 0.999 * state.fields[0].diameter_mm / 2.0
    rays = trace_rays(state, [edge, 0.0], [0.0, edge])
    wavelength_mm = WAVELENGTH_NM * 1e-6
    assert ring.x_mm == pytest.approx(0.61 * wavelength_mm / abs(float(rays.L[0])), rel=2e-3)
    assert ring.y_mm == pytest.approx(0.61 * wavelength_mm / abs(float(rays.M[1])), rel=2e-3)
    assert not ring.is_circle  # the sections differ (3 % here)
    assert single_airy_radius(state, trace_fast(state).spot) is None


def test_a_single_cylinder_has_no_airy_ring_as_one_section_is_parallel():
    state = bench(plano_convex(cylinder=True))
    assert airy_ring(state, trace_fast(state).spot) is None


def test_a_round_lens_keeps_its_airy_circle():
    state = bench(plano_convex(cylinder=False))
    spot = trace_fast(state).spot
    ring = airy_ring(state, spot)
    assert ring.is_circle and ring.x_mm == airy_radius(spot)
    assert ring.text_um() == f"{airy_radius(spot) * 1000:.1f} µm"


# ------------------------------------------------------------ field curvature, distortion (#401)


def off_axis(state, angle_deg: float = 2.0):
    """``state`` with a second beam at ``angle_deg`` in y, so there is a field to sweep."""
    state.fields = [*state.fields, BeamField(diameter_mm=4.0, angle_deg=angle_deg)]
    for light in state.fields:
        light.wavelength_nm = WAVELENGTH_NM
    return state


def test_field_curvature_on_the_axis_is_each_sections_own_focus():
    """On the axis the tangential (y) and sagittal (x) foci are the sections' own back foci,
    traced alone, as Zemax's Field Curvature gives them (checked against Zemax on the
    evaluation's cylinder designs)."""
    state = off_axis(separated_crossed_pair())
    curvature = compute_field_curvature(state)
    assert not curvature.unavailable_reason and not curvature.note
    for shift, section in ((curvature.tangential_shift, "y"), (curvature.sagittal_shift, "x")):
        _focal, back_mm = real_section_numbers(state, section)
        focus_z = state.lenses[-1].back_z + back_mm
        assert shift[0] == pytest.approx(focus_z - state.image_z, abs=2e-3)


def test_a_section_with_no_power_has_no_field_curvature():
    state = off_axis(bench(plano_convex(cylinder=True)))
    curvature = compute_field_curvature(state)
    assert (
        np.isnan(curvature.sagittal_shift).all() and np.isfinite(curvature.tangential_shift).all()
    )
    assert curvature.note == "No sagittal focus"


def test_the_grid_distortion_scales_each_axis_by_its_own_section():
    """Zemax's Grid Distortion predicts each axis by its section's paraxial image height at the
    image plane (checked against Zemax on the evaluation's cylinder designs). With the image at
    the y-z section's focus, y's scale is that section's focal length; x's is not, as the x-z
    section's focus is elsewhere."""
    state = off_axis(separated_crossed_pair())
    focal_y, back_y = real_section_numbers(state, "y")
    state.image_z = state.lenses[-1].back_z + back_y
    distortion = compute_distortion(state)
    assert distortion.magnification == pytest.approx(focal_y, rel=1e-4)
    assert distortion.magnification_x != pytest.approx(distortion.magnification, rel=0.01)
    assert np.nanmax(np.abs(distortion.grid_distortion_percent)) < 0.1  # a nearly ideal pair


def test_the_grid_distortion_of_a_round_lens_is_its_radial_distortion():
    """For a design of revolution the image point moves along its radius only, so Zemax's
    measure (the distance moved) is the radial distortion, as before #401; it is kept."""
    state = off_axis(bench(plano_convex(cylinder=False)), 8.0)
    distortion = compute_distortion(state)
    assert distortion.magnification_x is None
    with np.errstate(invalid="ignore", divide="ignore"):  # 0 / 0 on the axis
        radial = 100.0 * (
            np.hypot(distortion.image_x, distortion.image_y)
            / np.hypot(distortion.ideal_x, distortion.ideal_y)
            - 1.0
        )
    finite = np.isfinite(radial)
    np.testing.assert_allclose(
        distortion.grid_distortion_percent[finite], radial[finite], atol=1e-9
    )


def test_with_a_cylinder_the_grid_distortion_is_the_distance_moved():
    """Zemax's Grid Distortion: 100 |real - ideal| / |ideal|, signed by the radial change
    (checked against Zemax's listing of the evaluation's cylinder designs to 1e-6 %)."""
    state = off_axis(separated_crossed_pair())
    distortion = compute_distortion(state)
    moved = np.hypot(
        distortion.image_x - distortion.ideal_x, distortion.image_y - distortion.ideal_y
    )
    ideal = np.hypot(distortion.ideal_x, distortion.ideal_y)
    corner = (0, 0)
    assert abs(distortion.grid_distortion_percent[corner]) == pytest.approx(
        100.0 * moved[corner] / ideal[corner], rel=1e-9
    )


# ------------------------------------------------------------ focal points of each section (#404)


def test_each_cylinders_focal_points_are_in_its_power_section_alone():
    from raycrafter.core import key_planes

    state = crossed_pair_far_apart()
    first = key_planes.focal_planes(state, (0,))
    second = key_planes.focal_planes(state, (1,))

    assert [plane.symbol for plane in first] == ["F (y-z)", "F′ (y-z)"]
    assert [plane.symbol for plane in second] == ["F (x-z)", "F′ (x-z)"]
    for lens, planes in zip(state.lenses, (first, second), strict=True):
        rear = planes[1]
        assert rear.z_mm - lens.back_z == pytest.approx(BACK_FOCAL_LENGTH_MM, abs=0.01)
        assert rear.label == f"{rear.symbol} of PCX"


def test_a_round_lens_has_one_pair_of_focal_points_with_no_section():
    from raycrafter.core import key_planes

    state = bench(plano_convex(False))
    planes = key_planes.focal_planes(state, (0,))
    assert [(plane.symbol, plane.section) for plane in planes] == [("F", ""), ("F′", "")]


def test_the_source_goes_on_f_of_a_cylinder_with_its_power_in_x():
    from raycrafter.core import focal_links

    state = bench(plano_convex(True, rotation_deg=90.0, z=60.0))
    state.fields = [
        BeamField(diameter_mm=4.0, wavelength_nm=WAVELENGTH_NM, angle_deg=1.0),
        BeamField(diameter_mm=4.0, wavelength_nm=WAVELENGTH_NM),
    ]
    state.source_z = 0.0
    state.source_gap_locked = False
    focal_links.put_source_on_focus(state)
    front = focal_links.source_link(state)
    assert front is not None and front.is_on


def crossed_pair_far_apart():
    """A cylinder with its power in y at z = 10 mm, and one with its power in x at 100 mm."""
    return bench(plano_convex(True), plano_convex(True, rotation_deg=90.0, z=100.0))
