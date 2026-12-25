"""The Seidel terms are for the bench's own chief ray (#503): where the beams cross the axis,
against the stop-shift formulas by hand, a real stop there, the traced light and Zemax."""

import copy
import math

import numpy as np
import pytest

from raycrafter.core import OpticalModel, scanners
from raycrafter.core.field_launch import launch_as_described
from raycrafter.core.materials import WATER
from raycrafter.core.media import SOURCE_GAP_INDEX
from raycrafter.core.optic_builder import build_optic, build_optic_for_beam
from raycrafter.core.ray_launch import trace_rays
from raycrafter.core.seidel import FOCUS_ON_LENS_REASON, compute_seidel
from raycrafter.core.seidel_chief_ray import (
    ACROSS_NOTE,
    DIFFERENT_PIVOTS_NOTE,
    ON_AXIS_OFFSET_NOTE,
    PIVOT_AT_FOCUS_NOTE,
    chief_ray_crossing,
)
from raycrafter.core.state import LensAberrations, MirrorScan, ObjectPoint
from raycrafter.core.stop import set_stop
from raycrafter.core.wavefront_map import compute_opd_fan
from raycrafter.report.aberration_report import seidel_card

LENS_Z = 100.0
BEAM_MM = 8.0
ANGLE_DEG = 3.0


def bench(
    pivot_distance_mm: float = 0.0,
    part: str = "LA1509-A",
    angle_deg: float = ANGLE_DEG,
    lens_z_mm: float = LENS_Z,
) -> OpticalModel:
    """A lens at ``lens_z_mm`` under a beam at 0 and ``angle_deg``, in two colours, whose beams
    cross the axis in the source plane, ``pivot_distance_mm`` in front of the lens."""
    model = OpticalModel(empty=True)
    model.insert_element(model.make_lens(part, lens_z_mm))
    state = model.state
    state.source_z = lens_z_mm - pivot_distance_mm
    state.selected_field.diameter_mm = BEAM_MM
    state.selected_field.wavelength_nm = 587.6
    tilted = model.add_field()
    tilted.angle_deg, tilted.wavelength_nm = angle_deg, 587.6
    blue = model.add_field()
    blue.wavelength_nm, blue.angle_deg = 486.1, 0.0
    model.select_field(0)
    assert [light.offset_mm for light in state.fields] == [0.0] * 3
    state.image_z = lens_z_mm + 100.0
    return model


def stop_shifted(terms: np.ndarray, shift: float) -> np.ndarray:
    """The rows of terms with the chief ray raised by ``shift`` times the marginal ray."""
    s1, s2, s3, s4, s5, axial, lateral = terms.T
    return np.column_stack(
        [
            s1,
            s2 + shift * s1,
            s3 + 2 * shift * s2 + shift**2 * s1,
            s4,
            s5 + shift * (3 * s3 + s4) + 3 * shift**2 * s2 + shift**3 * s1,
            axial,
            lateral + shift * axial,
        ]
    )


# --------------------------------------------------------------------------- analytic checks


@pytest.mark.parametrize("pivot_distance_mm", [40.0, -25.0])  # in front of the lens, and behind
def test_a_thin_singlet_has_welfords_terms_shifted_to_the_beams_pivot(pivot_distance_mm):
    """Welford's thin lens at the stop ("Aberrations of Optical Systems", ch. 12), plano-convex
    with its convex side to a collimated beam, then the stop shift by hand: at the lens the
    chief ray is d tan(theta) high."""
    model = bench(pivot_distance_mm)
    lens = model.state.lenses[0]
    lens.surfaces[0].thickness_after = 1e-4
    index = float(np.ravel(build_optic(model.state).surfaces.n(0.5876))[1])
    power = (index - 1.0) / lens.surfaces[0].radius
    height, slope = BEAM_MM / 2.0, math.tan(math.radians(ANGLE_DEG))
    invariant = -height * slope  # Welford's H = n (u hbar - ubar h)
    bending, conjugate = 1.0, -1.0  # convex side first; the object at infinity
    n = index
    spherical = (n / (n - 1)) ** 2 - n / (n + 2) * conjugate**2
    spherical += (
        (n + 2) / (n * (n - 1) ** 2) * (bending + 2 * (n**2 - 1) / (n + 2) * conjugate) ** 2
    )
    coma = (n + 1) / (n * (n - 1)) * bending + (2 * n + 1) / n * conjugate
    at_lens = [
        height**4 * power**3 / 4 * spherical,
        -(height**2) * power**2 * invariant / 2 * coma,
        invariant**2 * power,
        invariant**2 * power / n,
        0.0,
        0.0,
        0.0,
    ]
    expected = stop_shifted(np.array([at_lens]), pivot_distance_mm * slope / height)[0]
    sums = compute_seidel(model.state).sums
    assert sums[:5] == pytest.approx(expected[:5], rel=1e-3)
    assert abs(expected[4]) > 1e-4  # the shift is what gives a thin lens distortion


@pytest.mark.parametrize("part", ["LA1509-A", "AC254-100-A"])
def test_beams_that_pivot_in_front_have_the_terms_of_a_real_stop_there(part):
    distance_mm = 40.0
    at_lens = compute_seidel(bench(part=part).state)
    pivoted = compute_seidel(bench(distance_mm, part).state)
    stopped = bench(part=part)
    aperture = stopped.make_aperture(LENS_Z - distance_mm, BEAM_MM)
    set_stop(stopped.state, stopped.insert_element(aperture))
    stopped.set_fields_fill_stop(True)
    by_stop = compute_seidel(stopped.state)

    assert pivoted.surface_labels == by_stop.surface_labels
    np.testing.assert_allclose(pivoted.terms, by_stop.terms, rtol=1e-9, atol=1e-15)
    shift = distance_mm * math.tan(math.radians(ANGLE_DEG)) / (BEAM_MM / 2.0)
    expected = stop_shifted(at_lens.terms, shift)
    np.testing.assert_allclose(pivoted.terms, expected, rtol=1e-9, atol=1e-15)
    # Spherical aberration, Petzval curvature and axial colour do not know where the stop is.
    np.testing.assert_allclose(
        pivoted.terms[:, [0, 3, 5]], at_lens.terms[:, [0, 3, 5]], rtol=1e-12, atol=1e-18
    )
    assert np.abs(pivoted.sums - at_lens.sums)[[1, 2, 4, 6]].min() > 1e-6
    assert pivoted.field_notes == []


def test_beams_through_the_middle_of_the_first_lens_keep_optilands_terms():
    model = bench(part="AC254-100-A")
    by_stop = bench(part="AC254-100-A")
    set_stop(by_stop.state, 0)
    by_stop.set_fields_fill_stop(True)
    by_stop.state.elements[0].semi_aperture = (
        BEAM_MM / 2.0
    )  # filled, it is Optiland's stop as it is
    assert chief_ray_crossing(by_stop.state) == (None, [])
    np.testing.assert_allclose(
        compute_seidel(model.state).terms,
        compute_seidel(by_stop.state).terms,
        rtol=1e-9,
        atol=1e-15,
    )


def test_a_beam_in_water_pivoting_in_front_of_the_lens_matches_zemax():
    """The evaluation's immersion_collimated_from_water: its file has the stop at the beams' pivot
    (40 mm in front of ACT508-200-A). Seidel had S2, S3, S5 = 0.000144, 0.000410, -0.001644."""
    zemax = [-3.43112e-5, 1.24363e-4, 5.59658e-4, 2.70237e-4, -6.76751e-4]
    model = OpticalModel(empty=True)
    model.insert_element(model.make_lens("ACT508-200-A", 40.0))
    model.state.source_z = 0.0
    model.set_gap_medium(SOURCE_GAP_INDEX, WATER)
    model.state.selected_field.diameter_mm = 10.0
    model.state.selected_field.wavelength_nm = 550.0
    model.add_field().angle_deg = 4.0
    model.select_field(0)
    assert compute_seidel(model.state).sums[:5] == pytest.approx(zemax, abs=2e-9)


# --------------------------------------------------------------------------- the traced light


def test_the_shifted_terms_are_those_of_the_traced_light():
    """The traced fans of the tilted beam at the paraxial focus give W131, W220 and W222, and its
    chief ray's height there, less the paraxial one, is S5 / (2 u'). The beams of the model pivot
    50 mm in front of the lens, which changes all of them."""
    angle_deg = 1.5  # what is left is of 5th order: it falls as the angle and beam squared
    model = bench(50.0, angle_deg=angle_deg)
    state = model.state
    state.fields.pop()  # one wavelength: one fan
    optic = build_optic_for_beam(state, state.fields[0], field_angles=[angle_deg])
    heights, slopes = (np.ravel(each) for each in optic.paraxial.marginal_ray())
    state.image_z = state.last_back_z() - heights[-2] / slopes[-2]
    result = compute_seidel(state)
    expected = result.wavefront_coefficients_waves
    at_lens = compute_seidel(bench(angle_deg=angle_deg).state).wavefront_coefficients_waves

    model.select_field(1)
    fan = compute_opd_fan(state)
    fit = np.polynomial.polynomial.polyfit
    tangential = fit(fan.pupil, fan.tangential_waves[0], 6)
    sagittal = fit(fan.pupil, fan.sagittal_waves[0], 6)
    traced = {
        "W131": tangential[3],
        "W220": sagittal[2],
        "W222": tangential[2] - sagittal[2],
    }
    for name, value in traced.items():
        assert value == pytest.approx(expected[name], rel=0.02), name
    assert abs(expected["W131"] - at_lens["W131"]) > 0.5 * abs(at_lens["W131"])

    # The paraxial height of the chief ray at the focus: H = n' h' u', the invariant h tan(theta).
    built = build_optic(state)
    chief = launch_as_described(state, state.fields[1], built, np.zeros(1), np.zeros(1))
    traced_height = float(np.ravel(trace_rays(built, chief).y)[0])
    paraxial_height = -(BEAM_MM / 2.0) * math.tan(math.radians(angle_deg)) / slopes[-2]
    distortion = result.sums[4] / (2.0 * slopes[-2])
    assert traced_height - paraxial_height == pytest.approx(distortion, rel=0.02)


# ------------------------------------------------------------------- which chief ray, and notes


def test_an_offset_and_an_angle_together_say_where_the_beam_pivots():
    slope = math.tan(math.radians(ANGLE_DEG))
    pivoted = compute_seidel(bench(40.0).state)
    # The same beams described at the lens: 40 mm behind their pivot the tilted one is up there.
    at_lens = bench()
    at_lens.state.fields[1].offset_mm = 40.0 * slope
    result = compute_seidel(at_lens.state)
    np.testing.assert_allclose(result.terms, pivoted.terms, rtol=1e-9, atol=1e-15)
    assert result.field_notes == []
    # Leaning the other way, or in x, it is the same beam turned about the axis.
    turned = bench()
    tilted = turned.state.fields[1]
    tilted.angle_deg, tilted.angle_x_deg, tilted.offset_x_mm = 0.0, -ANGLE_DEG, -40.0 * slope
    np.testing.assert_allclose(
        compute_seidel(turned.state).terms, pivoted.terms, rtol=1e-9, atol=1e-15
    )


def test_an_offset_that_is_no_pivot_is_left_out_and_said():
    plain = compute_seidel(bench().state)
    across = bench()
    across.state.fields[1].offset_x_mm = 2.0  # across its lean in y: it never meets the axis
    result = compute_seidel(across.state)
    np.testing.assert_allclose(result.terms, plain.terms, rtol=1e-9, atol=1e-15)
    assert result.field_notes == [ACROSS_NOTE]
    assert result.to_dict()["field_notes"] == [ACROSS_NOTE]
    assert "leans is left out</li>" in seidel_card(across.state)["body"]  # under the report's card

    # Every field along the axis: a decentred beam has no field angle.
    on_axis = bench()
    on_axis.state.fields[1].angle_deg = 0.0
    centred = compute_seidel(on_axis.state)
    assert centred.field_notes == []
    for light in on_axis.state.fields:
        light.offset_mm = 2.0
    decentred = compute_seidel(on_axis.state)
    assert decentred.field_notes == [ON_AXIS_OFFSET_NOTE]
    np.testing.assert_allclose(decentred.terms, centred.terms, rtol=1e-12)

    # Fields that cross the axis at different places: the largest one's terms.
    different = bench()
    different.state.fields[0].offset_mm = 2.0
    result = compute_seidel(different.state)
    np.testing.assert_allclose(result.terms, plain.terms, rtol=1e-9, atol=1e-15)
    assert result.field_notes == [DIFFERENT_PIVOTS_NOTE]


def test_a_pivot_where_a_converging_beam_focuses_is_no_stop():
    model = bench()
    for light in model.state.fields:
        light.vergence_dioptres = -20.0  # from a point 50 mm in front of the lens
    plain = compute_seidel(model.state)
    model.state.fields[1].offset_mm = 50.0 * math.tan(math.radians(ANGLE_DEG))
    model.state.fields.pop()  # its offset is its own
    result = compute_seidel(model.state)
    assert PIVOT_AT_FOCUS_NOTE in result.field_notes
    np.testing.assert_allclose(result.terms[:, :5], plain.terms[:, :5], rtol=1e-9, atol=1e-15)


def test_object_points_are_aimed_at_the_first_lens_wherever_the_source_plane_is():
    model = bench(150.0)
    model.state.fields = [
        ObjectPoint(numerical_aperture=0.03),
        ObjectPoint(height_y_mm=5.0, numerical_aperture=0.03),
    ]
    model.state.image_z = LENS_Z + 300.0
    assert chief_ray_crossing(model.state) == (LENS_Z, [])
    result = compute_seidel(model.state)
    model.set_stop(0)
    radius_mm = 150.0 * math.tan(math.asin(0.03))
    model.state.elements[0].semi_aperture = radius_mm  # as wide as the cone is there
    model.set_fields_fill_stop(True)
    filled = compute_seidel(model.state)
    np.testing.assert_allclose(result.terms, filled.terms, rtol=1e-9, atol=1e-15)


def test_a_scanning_mirror_in_front_of_the_lens_is_the_stop():
    distance_mm = 40.0
    pivoted = compute_seidel(bench(distance_mm).state)
    scanned = bench(90.0)  # the source plane is in front of the mirror
    state = scanned.state
    state.fields = [copy.copy(state.fields[0])]
    mirror = scanned.make_mirror(LENS_Z - distance_mm, diameter_mm=25.4)
    mirror.scan = MirrorScan(max_angle_deg=ANGLE_DEG, angle_count=3)
    scanned.insert_element(mirror)
    scanners.sync_fields(state)
    assert not scanners.scanner_behind_lens(state)
    result = compute_seidel(state)
    np.testing.assert_allclose(result.terms[:, :5], pivoted.terms[:, :5], rtol=1e-9, atol=1e-15)


def test_a_mirror_a_paraxial_and_an_aberrated_lens_follow_the_shift_as_glass_does():
    """Rows of their own (a curved mirror's, an ideal lens's, the dialled terms) are for the same
    chief ray as the glass's: each as with a real stop where the beams pivot."""

    def design() -> OpticalModel:
        model = bench()
        aberrations = LensAberrations(5.0, 1.0, 0.5, 0.3, 0.2, 0.1)
        aberrated = model.make_paraxial_lens(150.0, LENS_Z + 30.0, 25.4, aberrations=aberrations)
        model.insert_element(aberrated)
        model.insert_element(
            model.make_mirror(LENS_Z + 60.0, diameter_mm=25.4, radius_mm=400.0, conic=-0.5)
        )
        model.state.image_z = LENS_Z + 100.0
        return model

    pivoted = design()
    pivoted.state.source_z = LENS_Z - 40.0
    stopped = design()
    aperture = stopped.make_aperture(LENS_Z - 40.0, BEAM_MM)
    set_stop(stopped.state, stopped.insert_element(aperture))
    stopped.set_fields_fill_stop(True)
    by_pivot, by_stop = compute_seidel(pivoted.state), compute_seidel(stopped.state)
    assert len(by_pivot.terms) == 4 and not by_pivot.unavailable_reason
    np.testing.assert_allclose(by_pivot.terms, by_stop.terms, rtol=1e-9, atol=1e-15)
    assert np.abs(by_pivot.terms[2:, 1:5]).min() > 0.0  # a term of each to compare


# ------------------------------------------------ beams that converge or diverge on the way (#539)

# (vergence at the source plane in dioptres, source plane to lens in mm): converging, diverging,
# and converging on a point between the two, from which the beam diverges onto the lens.
VERGENT_BEAMS = [(2.0, 100.0), (-4.0, 60.0), (5.0, 400.0)]
VERGENT_LENS_Z = 500.0  # room for the source plane in front


def vergent_bench(vergence_dioptres: float, distance_mm: float, **kwargs) -> OpticalModel:
    """``bench`` with the lens at ``VERGENT_LENS_Z`` and every beam launched ``distance_mm`` in
    front of it with a vergence."""
    model = bench(distance_mm, lens_z_mm=VERGENT_LENS_Z, **kwargs)
    for light in model.state.fields:
        light.vergence_dioptres = vergence_dioptres
    return model


def test_the_issues_beam_has_its_width_and_vergence_at_the_lens():
    """#539: 8 mm and 2 dioptres 100 mm in front of LA1509-A are 6.4 mm and 2.5 dioptres at it.
    S1 was 4.96e-4 mm, that of the beam as launched, wherever it was launched."""
    launched_at_lens = vergent_bench(2.0, 0.0)
    described_there = bench(lens_z_mm=VERGENT_LENS_Z)
    for light in described_there.state.fields:
        light.vergence_dioptres = 2.5
    described_there.state.selected_field.diameter_mm = 6.4
    s1 = compute_seidel(vergent_bench(2.0, 100.0).state).sums[0]
    assert s1 == pytest.approx(compute_seidel(described_there.state).sums[0], rel=1e-9)
    assert s1 == pytest.approx(2.017e-4, rel=1e-3)
    assert compute_seidel(launched_at_lens.state).sums[0] == pytest.approx(4.957e-4, rel=1e-3)


@pytest.mark.parametrize("vergence_dioptres", [5.0, 6.0, 7.0])
def test_a_beam_focused_on_the_lens_is_refused_also_after_rounding(vergence_dioptres):
    """1 - V d is not exactly 0 for every V with d = 1 / V: 6 and 7 dioptres leave 1e-16 of the
    beam at the lens, whose terms were 1e10 to 1e43 mm. A beam 1e-5 of its width there still has
    terms."""
    distance_mm = 1000.0 / vergence_dioptres
    focused = compute_seidel(vergent_bench(vergence_dioptres, distance_mm).state)
    assert focused.unavailable_reason == FOCUS_ON_LENS_REASON
    near = compute_seidel(vergent_bench(vergence_dioptres, distance_mm * (1 - 1e-5)).state)
    assert not near.unavailable_reason
    assert np.all(np.abs(near.sums) < 1.0)


@pytest.mark.parametrize(("vergence_dioptres", "distance_mm"), VERGENT_BEAMS)
def test_a_thin_singlet_under_a_vergent_beam_has_welfords_terms(vergence_dioptres, distance_mm):
    """Welford's thin lens at the stop with its conjugate factor C = (u + u') / (u - u') and
    shape factor B = 1, then shifted to the source plane, where the beams pivot. Every ray of
    the beam leaves the source plane at height p and slope tan(theta) - V p, so the marginal
    ray reaches the lens at h = h0 (1 - V d) (below the axis after a focus) with slope
    u = -V h0, and the chief ray at d tan(theta), still at the field's angle."""
    model = vergent_bench(vergence_dioptres, distance_mm)
    lens = model.state.lenses[0]
    lens.surfaces[0].thickness_after = 1e-4
    n = float(np.ravel(build_optic(model.state).surfaces.n(0.5876))[1])
    power = (n - 1.0) / lens.surfaces[0].radius
    start_height = BEAM_MM / 2.0
    slope = -vergence_dioptres / 1000.0 * start_height
    height = start_height + distance_mm * slope
    slope_behind = slope - height * power
    chief_slope = math.tan(math.radians(ANGLE_DEG))
    chief_height = distance_mm * chief_slope
    invariant = slope * chief_height - chief_slope * height  # H = n (u hbar - ubar h)
    bending, conjugate = 1.0, (slope + slope_behind) / (slope - slope_behind)
    spherical = (n / (n - 1)) ** 2 - n / (n + 2) * conjugate**2
    spherical += (
        (n + 2) / (n * (n - 1) ** 2) * (bending + 2 * (n**2 - 1) / (n + 2) * conjugate) ** 2
    )
    coma = (n + 1) / (n * (n - 1)) * bending + (2 * n + 1) / n * conjugate
    at_lens = [
        height**4 * power**3 / 4 * spherical,
        -(height**2) * power**2 * invariant / 2 * coma,
        invariant**2 * power,
        invariant**2 * power / n,
        0.0,
        0.0,
        0.0,
    ]
    expected = stop_shifted(np.array([at_lens]), chief_height / height)[0]
    sums = compute_seidel(model.state).sums
    assert sums[:5] == pytest.approx(expected[:5], rel=1e-3)


@pytest.mark.parametrize(("vergence_dioptres", "distance_mm"), VERGENT_BEAMS)
def test_vergent_beams_have_the_terms_of_a_real_stop_where_they_are_launched(
    vergence_dioptres, distance_mm
):
    """The same beams through a filled stop in the source plane: Optiland's own chief ray and
    pupil there, described at the lens (as wide as the beam is there, with its vergence)."""
    pivoted = compute_seidel(
        vergent_bench(vergence_dioptres, distance_mm, part="AC254-100-A").state
    )
    width_factor = 1.0 - vergence_dioptres / 1000.0 * distance_mm
    stopped = vergent_bench(vergence_dioptres / width_factor, 0.0, part="AC254-100-A")
    stopped.state.selected_field.diameter_mm = BEAM_MM * abs(width_factor)
    aperture = stopped.make_aperture(VERGENT_LENS_Z - distance_mm, BEAM_MM)
    set_stop(stopped.state, stopped.insert_element(aperture))
    stopped.set_fields_fill_stop(True)
    by_stop = compute_seidel(stopped.state)
    np.testing.assert_allclose(pivoted.terms, by_stop.terms, rtol=1e-9, atol=1e-15)
    assert pivoted.field_notes == []


@pytest.mark.parametrize(("vergence_dioptres", "distance_mm"), [(2.0, 50.0), (-2.0, 50.0)])
def test_vergent_beams_terms_are_those_of_the_traced_light(vergence_dioptres, distance_mm):
    """The traced fans of the on-axis and tilted beams at the paraxial focus give W040, W131,
    W220 and W222, as for a collimated beam (above). The focus is found by hand: the beam
    reaches the lens as from a point at 1 / V - d, and the lens images it."""
    angle_deg = 1.5
    model = vergent_bench(vergence_dioptres, distance_mm, angle_deg=angle_deg)
    state = model.state
    state.fields.pop()
    width_factor = 1.0 - vergence_dioptres / 1000.0 * distance_mm
    at_lens = vergent_bench(vergence_dioptres / width_factor, 0.0).state.fields[0]
    at_lens.diameter_mm = BEAM_MM * abs(width_factor)
    optic = build_optic_for_beam(state, at_lens, field_angles=[angle_deg])
    heights, slopes = (np.ravel(each) for each in optic.paraxial.marginal_ray())
    state.image_z = state.last_back_z() - heights[-2] / slopes[-2]
    expected = compute_seidel(state).wavefront_coefficients_waves

    fit = np.polynomial.polynomial.polyfit
    on_axis = compute_opd_fan(state)
    assert fit(on_axis.pupil, on_axis.tangential_waves[0], 6)[4] == pytest.approx(
        expected["W040"], rel=0.02
    )
    model.select_field(1)
    fan = compute_opd_fan(state)
    tangential = fit(fan.pupil, fan.tangential_waves[0], 6)
    sagittal = fit(fan.pupil, fan.sagittal_waves[0], 6)
    traced = {"W131": tangential[3], "W220": sagittal[2], "W222": tangential[2] - sagittal[2]}
    for name, value in traced.items():
        assert value == pytest.approx(expected[name], rel=0.02), name
