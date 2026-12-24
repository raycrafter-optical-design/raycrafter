"""A beam that overfills a scanner's face with corners lights all of the face (#507)."""

import math
from dataclasses import replace

import numpy as np
import pytest

from raycrafter.core import (
    OpticalModel,
    apertures,
    design_summary,
    detector,
    field_sweep,
    placement,
    scanner_face,
    scanner_parts,
    scanners,
    telecentricity,
    wavefront_map,
    wavefront_results,
    zernike,
)
from raycrafter.core.analysis import compute_f_number, compute_ray_fan, trace_fast, trace_spot
from raycrafter.core.beam_profile import ray_weights
from raycrafter.core.field_launch import give_scan_angles
from raycrafter.core.fields import swung_to_angle
from raycrafter.core.optic_builder import build_optic
from raycrafter.core.ray_launch import launch_fields, launch_rays, trace_rays
from raycrafter.core.state import BeamField, MirrorShape, OpticalState
from raycrafter.core.vignetting import compute_vignetting

MIRROR_Z = 40.0
FOCAL_LENGTH_MM = 50.0
HALF_WIDTH_MM, HALF_LENGTH_MM = 2.0, 3.0


def add_lens_behind(model: OpticalModel) -> None:
    """A wide ideal lens 50 mm behind the scanner, and the image plane at its focus."""
    behind = max(element.z for element in model.state.elements) + 50.0
    lens = placement.make_paraxial_lens(FOCAL_LENGTH_MM, z=behind, diameter_mm=80.0)
    model.state.elements.append(lens)
    model.state.image_z = behind + FOCAL_LENGTH_MM


def rectangle_bench(
    beam_mm: float,
    profile: str = "uniform",
    turn_deg: float = 90.0,
    scan_deg: float = 5.0,
    pivot_depth_mm: float = 0.0,
) -> OpticalModel:
    """A beam on a 4 x 6 mm rectangular scanner at 45 degrees, with a lens behind it."""
    model = OpticalModel(empty=True)
    mirror = model.add_mirror(turn_deg=turn_deg)
    mirror.z = MIRROR_Z
    mirror.shape = MirrorShape.RECTANGLE
    mirror.width_mm, mirror.length_mm = 2.0 * HALF_WIDTH_MM, 2.0 * HALF_LENGTH_MM
    model.state.fields[0].diameter_mm = beam_mm
    model.set_mirror_scan(0, max_angle_deg=scan_deg, angle_count=3, pivot_depth_mm=pivot_depth_mm)
    model.set_beam_profile(profile)  # after the scan, which makes it Gaussian
    add_lens_behind(model)
    return model


def part_bench(part_number: str, beam_mm: float, profile: str = "uniform") -> OpticalModel:
    """A beam on a catalogue scanner, with a lens behind it."""
    model = OpticalModel(empty=True)
    model.add_scanner(part_number)
    model.set_beam_profile(profile)  # after the scanner, which makes it Gaussian
    for light in model.state.fields:
        light.diameter_mm = beam_mm
    add_lens_behind(model)
    return model


def share_past_scanner(state: OpticalState, light, number: int = 0) -> float:
    """The share of a beam's power past a scanner, found by brute force: rays evenly over
    the whole beam as typed (2 radii of a Gaussian), clipped by the traced outline."""
    x, y = detector.pupil_points(60000)
    reach = 2.0 if state.beam_profile == "gaussian" else 1.0
    # A plain collimated beam, launched without the scanners' window.
    whole = replace(light, diameter_mm=reach * light.diameter_mm)
    optic = build_optic(state)
    launch_state = replace(state, elements=[], beam_profile="uniform")
    rays = launch_rays(launch_state, replace(whole, scan_angles_deg=()), optic, x, y)
    give_scan_angles(rays, state, [light], np.zeros(x.size, dtype=int))
    trace_rays(optic, rays)
    mirror = state.elements.index(scanners.scanning_mirrors(state)[number])
    through = np.asarray(optic.surfaces.intensity)[state.surface_range(mirror)[1]] > 0.0
    weights = np.exp(-2.0 * (reach**2) * (x**2 + y**2)) if reach > 1.0 else np.ones(x.size)
    power_launched = 1.0 - math.exp(-2.0 * reach**2) if reach > 1.0 else 1.0
    return power_launched * float(weights[through].sum() / weights.sum())


@pytest.mark.parametrize("profile", ["uniform", "gaussian"])
@pytest.mark.parametrize(
    "make",
    [
        lambda profile: rectangle_bench(8.0, profile, pivot_depth_mm=3.0, scan_deg=20.0),
        lambda profile: rectangle_bench(5.0, profile, turn_deg=30.0),
        lambda profile: part_bench("QS7X-AG", 12.0, profile),
        # Its first mirror's outline is not centred on the beam.
        lambda profile: part_bench("GVS002", 10.0, profile),
    ],
)
def test_the_power_share_is_what_the_traced_outline_passes(make, profile):
    """``face_power_share`` against a dense beam launched as typed and clipped in the trace, at
    rest and at both ends of the scan (the turned face is met off its middle)."""
    state = make(profile).state
    seen = {light.scan_angles_deg[0]: light for light in state.fields}
    assert len(seen) == 3
    for light in seen.values():
        expected = share_past_scanner(state, light)
        assert expected < 0.95  # the face cuts the beam
        assert scanners.face_power_share(state, light) == pytest.approx(expected, abs=2e-3)


@pytest.mark.parametrize("turn_deg", [90.0, 30.0])
@pytest.mark.parametrize("beam_mm", [4.5, 6.0, 20.0])
def test_every_part_of_the_face_the_beam_lights_is_lit(turn_deg, beam_mm):
    """The rays past the face cover all of the face (or of the beam on it): their area is that
    of the two shapes' overlap, corners and all; the ellipse inside the face left out 21 %."""
    state = rectangle_bench(beam_mm, turn_deg=turn_deg, scan_deg=0.0).state
    light = state.fields[0]
    x, y = detector.pupil_points(40000)
    across, along = scanners.launch_window(state, light)
    launched_area = math.pi * across * along * (0.5 * beam_mm) ** 2
    lit_area = launched_area * float(np.mean(ray_weights(state, light, x, y)))
    share = scanners.face_power_share(state, light)
    assert lit_area == pytest.approx(share * math.pi * (0.5 * beam_mm) ** 2, rel=2e-3)
    if beam_mm == 20.0:  # the whole face, seen at 45 degrees
        assert lit_area == pytest.approx(
            4.0 * HALF_WIDTH_MM * HALF_LENGTH_MM * math.cos(math.radians(45.0)), rel=2e-3
        )


@pytest.mark.parametrize(
    "make",
    [
        lambda: rectangle_bench(8.0, turn_deg=30.0, pivot_depth_mm=3.0, scan_deg=20.0),
        lambda: part_bench("GVS002", 10.0),
        lambda: part_bench("QS7X-AG", 8.0, "gaussian"),
    ],
)
def test_the_rays_with_light_are_those_the_trace_passes(make):
    """A ray carries light if, and only if, the traced face passes it."""
    state = make().state
    x, y = detector.pupil_points(4000)
    first = state.elements.index(scanners.scanning_mirrors(state)[0])
    for light in state.fields:
        optic = build_optic(state)
        trace_rays(optic, launch_fields(state, [light], optic, x, y)[0])
        passed = np.asarray(optic.surfaces.intensity)[state.surface_range(first)[1]] > 0.0
        assert 0.4 < passed.mean() < 1.0
        assert np.array_equal(ray_weights(state, light, x, y) > 0.0, passed)


def test_a_beam_within_the_face_is_launched_as_typed():
    state = rectangle_bench(3.0).state
    for light in state.fields:
        assert scanners.face_window(state, light) == (1.0, 1.0)
        assert scanners.on_first_face(state, light, np.ones(1), np.zeros(1)) is None
        assert scanners.face_power_share(state, light) == pytest.approx(1.0)


@pytest.mark.parametrize("beam_reach_mm", [3.7, 4.0, 4.3, 5.0, 20.0])
def test_the_launch_ellipse_holds_the_lit_face_and_stays_in_the_beam(beam_reach_mm):
    corners = np.array([[2.0, 3.0], [-2.0, 3.0], [-2.0, -3.0], [2.0, -3.0]])
    outline = scanner_face.SeenOutline.from_corners(corners)
    across, along = scanner_face.launch_ellipse(outline, beam_reach_mm)
    assert max(across, along) <= beam_reach_mm * (1.0 + 1e-12)
    # The edge of what is lit, all round: the nearer of the face's edge and the beam's.
    angle = np.linspace(0.0, 2.0 * math.pi, 721)
    reach = np.minimum(outline.reach_mm(np.cos(angle), np.sin(angle)), beam_reach_mm)
    outside = np.hypot(reach * np.cos(angle) / across, reach * np.sin(angle) / along)
    assert outside.max() <= 1.0 + 1e-9
    if beam_reach_mm == 20.0:
        assert (across, along) == pytest.approx((2.0 * math.sqrt(2.0), 3.0 * math.sqrt(2.0)))


def test_the_spot_of_an_overfilled_rectangle_is_the_whole_rectangle_s():
    """With the image plane out of focus by d the spot of an ideal lens is the face's shadow,
    scaled by d / f: its RMS radius is that of a rectangle, sqrt((a^2 + b^2) / 3)."""
    model = rectangle_bench(12.0, scan_deg=0.0)
    defocus_mm = 2.0
    model.state.image_z += defocus_mm
    half_along_mm = HALF_LENGTH_MM * math.cos(math.radians(45.0))
    rectangle_mm = math.hypot(HALF_WIDTH_MM, half_along_mm) / math.sqrt(3.0)
    expected_mm = rectangle_mm * defocus_mm / FOCAL_LENGTH_MM
    exact = trace_spot(model.state).rms_radius
    assert exact == pytest.approx(expected_mm, rel=0.01)
    # While dragged, and once settled, it is drawn corners and all, and its NA is the face's.
    for exact_lit_pupil, tolerance in ((False, 0.05), (True, 0.01)):
        spot = trace_fast(model.state, exact_lit_pupil=exact_lit_pupil).spot
        assert spot.rms_radius == pytest.approx(expected_mm, rel=tolerance)
        assert np.hypot(spot.x, spot.y).max() > 0.8 * math.sqrt(3.0) * expected_mm
        sine = math.sin(math.atan(half_along_mm / FOCAL_LENGTH_MM))
        assert spot.numerical_aperture == pytest.approx(sine, rel=2e-3)


def test_rays_beside_the_face_are_not_light_lost_on_the_way():
    """Missing the corners of the launch is no vignetting: no share is lost, no point of a sweep
    is marked as cut, and nothing is said to block the light."""
    model = rectangle_bench(8.0)
    state = model.state
    sweep = field_sweep.compute_rms_vs_field(state)
    assert not sweep.vignetted.any()
    assert not wavefront_results.compute_wavefront_vs_field(state).vignetted.any()
    losses = compute_vignetting(state)
    assert losses.transmitted == pytest.approx(1.0)
    assert not losses.blockers
    assert wavefront_results.compute_psf(state).fraction_through == pytest.approx(1.0, abs=5e-3)
    # An aperture behind the scanner, too small for the beam, still counts.
    state.elements.insert(1, apertures.make_aperture(MIRROR_Z + 20.0, 3.0))
    assert field_sweep.compute_rms_vs_field(state).vignetted.all()
    assert compute_vignetting(state).blockers


def test_the_power_past_the_scanner_is_counted_once():
    state = rectangle_bench(8.0, "gaussian").state
    result = field_sweep.compute_back_aperture(state, 1, 5.0, 5)
    lights = [replace(state.fields[1], scan_angles_deg=(a,)) for a in result.mirror_angles_deg]
    expected = [scanners.face_power_share(state, light) for light in lights]
    assert result.mirror_share == pytest.approx(expected)
    assert result.share_inside == pytest.approx(np.ones(5))  # the wide lens loses nothing


def test_the_power_past_both_mirrors_of_a_pair():
    """The first face's share times what the traced launch leaves past the second, against
    brute force."""
    state = part_bench("GVS002", 9.2, "gaussian").state
    result = field_sweep.compute_back_aperture(state, 2, 5.0, 3)
    for number, angle_deg in enumerate(result.mirror_angles_deg):
        light = swung_to_angle(state, state.selected_field, angle_deg)
        past_first, past_both = (share_past_scanner(state, light, each) for each in (0, 1))
        assert result.launched_share[number] == pytest.approx(past_first, abs=2e-3)
        assert result.mirror_share[number] == pytest.approx(past_both, abs=5e-3)


def test_rays_that_stand_for_the_beam_s_width_end_at_the_face_s_edge():
    """The drawn fan, the marginal rays, the footprint's rim and the transmitted beam."""
    state = rectangle_bench(12.0).state
    state.selected_field_index = 1
    half_along_mm = HALF_LENGTH_MM * math.cos(math.radians(45.0))
    path = trace_fast(state).paths[1]
    assert np.isfinite(path.y[-1]).all()
    assert path.y[0].max() == pytest.approx(half_along_mm, abs=1e-5)
    assert path.y[0].min() == pytest.approx(-half_along_mm, abs=1e-5)
    marginal = telecentricity.compute_incident_angles(state).angles_deg
    assert np.isfinite(marginal).all()
    (footprint,), _ = field_sweep.trace_to_surface(state, 1, [state.selected_field])
    assert np.isfinite(footprint.rim_x).all()
    corner_mm = math.hypot(HALF_WIDTH_MM, half_along_mm)
    assert np.hypot(footprint.rim_x, footprint.rim_y).max() == pytest.approx(corner_mm, rel=1e-3)
    f_number = compute_f_number(state)
    assert not f_number.beam_is_clipped
    assert f_number.transmitted_beam_diameter < 2.0 * corner_mm


@pytest.mark.parametrize(
    ("part_number", "largest_mm"),
    [
        ("CRS 4 kHz", 2.0 * 6.35),  # an ellipse, seen round or narrower
        ("QG4Y-AG", 2.0 * 2.87),
        ("QS7Y-AG", 2.0 * 5.3),
    ],
)
def test_the_rated_beam_is_never_wider_than_the_face(part_number, largest_mm):
    """At no scan the face alone limits the beam; the search ran to its limit, 99.9 mm (#507)."""
    entry = scanner_parts.scanner_catalogue.find_scanner(part_number)
    state = OpticalState(elements=[], fields=[BeamField(diameter_mm=1.0)], image_z=310.0)
    scanner_parts.insert_scanner(state, entry, 30.0)
    mirror = state.elements[0]
    seen_mm = 2.0 * min(
        mirror.half_width_mm,
        mirror.half_length_mm * math.cos(math.radians(mirror.incidence_deg)),
    )
    at_rest_mm = scanner_parts.passing_beam_mm(part_number, None, (0.0,))
    assert at_rest_mm <= min(seen_mm, largest_mm)
    assert at_rest_mm > 0.9 * seen_mm if part_number == "CRS 4 kHz" else at_rest_mm > 0.0
    # Scanning, it passes less, and not suddenly.
    small = scanner_parts.passing_beam_mm(part_number, None, (1.0,))
    assert at_rest_mm - 0.5 <= small <= at_rest_mm


def ellipse_bench(beam_mm: float, **settings) -> OpticalModel:
    """A beam on an elliptical scanner, 8 mm across the tilt and seen 4.2 mm along it at rest."""
    model = rectangle_bench(beam_mm, **settings)
    mirror = model.state.elements[0]
    mirror.shape = MirrorShape.ELLIPSE_FREE
    mirror.width_mm = 8.0
    return model


@pytest.mark.parametrize("pivot_depth_mm", [0.0, 3.0])
@pytest.mark.parametrize("profile", ["uniform", "gaussian"])
def test_an_ellipse_wider_one_way_than_the_beam_is_lit_all_over(profile, pivot_depth_mm):
    """The rays were launched over an ellipse as wide as the beam one way and as the face the
    other, which left out up to 11 % of the light, where the two edges cross (#532)."""
    beam_mm = 5.0 if profile == "uniform" else 4.0
    state = ellipse_bench(
        beam_mm, profile=profile, scan_deg=20.0, pivot_depth_mm=pivot_depth_mm
    ).state
    x, y = detector.pupil_points(40000)
    for light in state.fields:
        across, along = scanners.launch_window(state, light)
        weights = ray_weights(state, light, x, y)
        # The power the rays carry over the whole beam's: exp(-2 r^2) integrates to pi / 2.
        whole_beam = 1.0 if profile == "uniform" else 0.5
        carried = across * along * float(np.mean(weights)) / whole_beam
        expected = share_past_scanner(state, light)
        assert scanners.face_power_share(state, light) == pytest.approx(expected, abs=2e-3)
        # A Gaussian's rays end at 1.5 of its 1/e^2 radii, short of up to exp(-4.5) of its power.
        beyond_the_rays = 0.0 if profile == "uniform" else math.exp(-4.5)
        assert expected - beyond_the_rays - 2e-3 < carried < expected + 2e-3
        # A ray carries light if, and only if, the traced face passes it.
        optic = build_optic(state)
        trace_rays(optic, launch_fields(state, [light], optic, x, y)[0])
        passed = np.asarray(optic.surfaces.intensity)[state.surface_range(0)[1]] > 0.0
        assert np.array_equal(weights > 0.0, passed)


def test_an_ellipse_wider_or_narrower_than_the_beam_both_ways_is_launched_as_before():
    small, large = ellipse_bench(4.0, scan_deg=0.0).state, ellipse_bench(12.0, scan_deg=0.0).state
    assert scanners.face_window(small, small.fields[0]) == (1.0, 1.0)
    half_along_mm = HALF_LENGTH_MM * math.cos(math.radians(45.0))
    assert scanners.face_window(large, large.fields[0]) == pytest.approx(
        (4.0 / 6.0, half_along_mm / 6.0)
    )
    for state in (small, large):
        assert not scanners.is_cut_to_outline(state, state.fields[0])


def test_the_ray_and_opd_fans_cover_the_face_and_end_where_it_does():
    """They ended at 0.7 of the plot, the rest blank (#532). Out of focus by d, the ray error of
    an ideal lens is the ray's height on the face times d / f."""
    model = rectangle_bench(12.0, scan_deg=0.0)
    defocus_mm = 2.0
    model.state.image_z += defocus_mm
    fan = compute_ray_fan(model.state)
    half_along_mm = HALF_LENGTH_MM * math.cos(math.radians(45.0))  # along y
    for pupil, error_mm, half_mm in (
        (fan.pupil, fan.tangential_error, half_along_mm),
        (fan.sagittal_pupil, fan.sagittal_error, HALF_WIDTH_MM),
    ):
        assert pupil[[0, -1]] == pytest.approx([-1.0, 1.0])
        assert error_mm == pytest.approx(-pupil * half_mm * defocus_mm / FOCAL_LENGTH_MM, abs=1e-6)
    opd = wavefront_map.compute_opd_fan(model.state)
    assert np.isfinite(opd.tangential_waves).all() and np.isfinite(opd.sagittal_waves).all()
    # Defocus: as the square of the ray's height on the face.
    ratio = opd.tangential_waves[0, -1] / opd.sagittal_waves[0, -1]
    assert ratio == pytest.approx((half_along_mm / HALF_WIDTH_MM) ** 2, rel=0.01)


def test_the_fan_s_shorter_side_ends_short_of_one_on_a_face_off_the_beam_s_middle():
    """GVS002's first face reaches 3.4 mm one way across the tilt and 4.6 mm the other."""
    state = part_bench("GVS002", 12.0).state
    state.selected_field_index = 4  # both mirrors at rest
    fan = compute_ray_fan(state)
    ends = [sorted(np.abs(pupil[[0, -1]])) for pupil in (fan.pupil, fan.sagittal_pupil)]
    assert min(ends)[0] == pytest.approx(3.4 / 4.6, abs=1e-3)
    assert [end[1] for end in ends] == pytest.approx([1.0, 1.0])


def test_the_summary_says_how_many_rays_are_part_of_the_beam():
    """Rays launched beside the face are not light lost: as many get through as set out (#532)."""
    summary = design_summary.compute_design_summary(rectangle_bench(12.0).state)
    assert summary.rays_transmitted == summary.rays_launched
    assert summary.rays_launched[0] < 127  # the whole pattern
    whole = design_summary.compute_design_summary(rectangle_bench(3.0).state)
    assert whole.rays_transmitted == whole.rays_launched == [127, 127, 127]


def test_zernike_terms_are_refused_for_the_face_s_shape_and_not_as_a_cut():
    overfilled = rectangle_bench(12.0).state
    assert zernike.compute_zernike(overfilled).unavailable_reason == zernike.SCANNER_FACE_REASON
    overfilled.elements.insert(1, apertures.make_aperture(MIRROR_Z + 20.0, 3.0))
    assert zernike.compute_zernike(overfilled).unavailable_reason == zernike.CUT_PUPIL_REASON
    assert not zernike.compute_zernike(rectangle_bench(3.0).state).unavailable_reason


def test_the_fill_has_the_face_s_corners_as_the_beam_sees_them():
    fill = scanners.beam_fill(rectangle_bench(5.0).state)
    half_along_mm = HALF_LENGTH_MM * math.cos(math.radians(45.0))
    assert np.abs(fill.corners_mm) == pytest.approx(np.tile([HALF_WIDTH_MM, half_along_mm], (4, 1)))
    assert fill.edges_across_mm == pytest.approx((-HALF_WIDTH_MM, HALF_WIDTH_MM))
    lopsided = scanners.beam_fill(part_bench("GVS002", 8.0).state)
    assert len(lopsided.corners_mm) == 8
    assert lopsided.edges_across_mm == pytest.approx((-3.4, 4.6), abs=0.01)
    ellipse = scanners.beam_fill(ellipse_bench(5.0).state)
    assert ellipse.corners_mm == () and ellipse.edges_across_mm == (-4.0, 4.0)
