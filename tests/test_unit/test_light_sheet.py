"""A light sheet's profile across a line focus (#439, ``core.light_sheet``), against closed
forms: an evenly lit 1D focus (sinc squared) and an underfilled Gaussian beam, each with the
focal shift of its Fresnel number (the waist a little towards the lens)."""

import math

import numpy as np
import pytest
from scipy.optimize import brentq, minimize_scalar

from raycrafter.core.beam_profile import set_beam_profile, set_fill_factor
from raycrafter.core.light_sheet import (
    FOCUS_IN_BOTH_REASON,
    NOT_CYLINDRICAL_REASON,
    LightSheetStopped,
    compute_light_sheet,
    finish_light_sheet,
    full_width,
    prepare_light_sheet,
    trapezoid_weights,
)
from raycrafter.core.state import BeamField
from tests.act508 import act508_model
from tests.test_unit.test_section_view import cylinder_model

WAVELENGTH_MM = 587.6e-6
SINC_SQUARED_FWHM = 0.885893  # in units of its first zero, wavelength / (2 NA)


def back_face_half_width_mm(state, numerical_aperture: float) -> float:
    """The beam's half-width at the lens's back face, from its NA and the distance to the image
    (where the paraxial focus is)."""
    gap_mm = state.image_z - state.last_back_z_ignoring_mirrors()
    return gap_mm * math.tan(math.asin(numerical_aperture))


def converging_slit_waist_mm(half_width_mm: float, distance_mm: float) -> float:
    """Where a perfect, evenly lit cylindrical wave converging on a point ``distance_mm`` from
    its slit (half-width ``half_width_mm``) is thinnest, from that point (mm; less than 0:
    towards the slit). From the exact 2D Rayleigh-Sommerfeld kernel, an independent sum."""
    wavenumber = 2.0 * np.pi / WAVELENGTH_MM
    slit = np.linspace(-half_width_mm, half_width_mm, 4001)
    weights = trapezoid_weights(slit)
    across = np.linspace(-40e-3, 40e-3, 801)
    path_in = -np.hypot(distance_mm, slit)

    def fwhm(z_mm: float) -> float:
        reach = distance_mm + z_mm
        r = np.hypot(across[:, None] - slit[None, :], reach)
        field = (np.exp(1j * wavenumber * (path_in + r - r[:, :1] - path_in[0])) / r**1.5) @ weights
        return full_width(across, np.abs(field) ** 2, 0.5)

    return float(minimize_scalar(fwhm, bounds=(-0.5, 0.2), method="bounded").x)


def narrow_beam_model(diameter_mm: float = 2.0, turn_deg: float = 0.0):
    """The plano-convex cylinder of ``test_section_view`` with a narrow beam: NA 0.02, so the
    paraxial closed forms hold."""
    model = cylinder_model()
    model.state.fields = [BeamField(diameter_mm=diameter_mm, wavelength_nm=587.6)]
    if turn_deg:
        model.set_lens_rotation(0, turn_deg)
    return model


def paraxial_length_in_depths() -> float:
    """The length over which an evenly lit 1D focus's FWHM stays within sqrt(2) of its waist's,
    in units of wavelength / NA^2, from the paraxial integral over the pupil (an independent
    sum, by the trapezoid rule)."""
    pupil = np.linspace(-1.0, 1.0, 1001)
    weights = trapezoid_weights(pupil)
    across = np.linspace(-1.5, 1.5, 3001)  # in wavelength / NA

    def fwhm(depths: float) -> float:
        field_sum = np.exp(2j * np.pi * (np.outer(across, pupil) - 0.5 * depths * pupil**2))
        return full_width(across, np.abs(field_sum @ weights) ** 2, 0.5)

    waist = fwhm(0.0)
    return 2.0 * brentq(lambda depths: fwhm(depths) - math.sqrt(2.0) * waist, 0.5, 1.2)


@pytest.mark.parametrize("turn_deg", [0.0, 90.0])
def test_an_evenly_lit_sheet_is_as_thin_and_as_long_as_the_closed_forms(turn_deg):
    result = compute_light_sheet(narrow_beam_model(turn_deg=turn_deg).state)

    assert result.unavailable_reason == ""
    assert result.across == ("x" if turn_deg else "y")
    numerical_aperture = result.numerical_aperture
    assert numerical_aperture == pytest.approx(0.020, rel=0.01)
    sinc_fwhm_um = SINC_SQUARED_FWHM * WAVELENGTH_MM / (2.0 * numerical_aperture) * 1000.0
    assert result.waist_fwhm_um == pytest.approx(sinc_fwhm_um, rel=0.002)
    depth_mm = WAVELENGTH_MM / numerical_aperture**2
    assert result.length_mm == pytest.approx(paraxial_length_in_depths() * depth_mm, rel=0.003)
    # The waist is a little short of the paraxial line focus (the image plane here): at a
    # Fresnel number of 30 it is 0.08 of a depth towards the lens, as for a perfect converging
    # wave. (The plane-wave sum this replaced put it at the image plane.)
    state = narrow_beam_model(turn_deg=turn_deg).state
    distance_mm = state.image_z - state.last_back_z_ignoring_mirrors()
    half_width_mm = back_face_half_width_mm(state, numerical_aperture)
    expected_mm = converging_slit_waist_mm(half_width_mm, distance_mm)
    assert expected_mm < -0.05 * depth_mm
    assert result.waist_z_mm == pytest.approx(expected_mm, abs=0.02 * depth_mm)


def test_an_underfilled_gaussian_sheet_is_a_gaussian_beams():
    model = narrow_beam_model()
    set_beam_profile(model.state, "gaussian")
    set_fill_factor(model.state, 0.25)  # the cut at the edge is negligible

    result = compute_light_sheet(model.state)

    # The beam's 1/e^2 radius at the lens's back face is the fill factor times the edge's
    # half-width there; it converges on the image, distance d away. A Gaussian beam's waist is
    # then w0 = w / sqrt(1 + N^2), N = pi w^2 / (lambda d), at d / (1 + 1/N^2): short of the
    # image (w0 is lambda / (pi theta), 1.2% wider, only far from the lens).
    state = model.state
    distance_mm = state.image_z - state.last_back_z_ignoring_mirrors()
    radius_mm = 0.25 * back_face_half_width_mm(state, result.numerical_aperture)
    fresnel = math.pi * radius_mm**2 / (WAVELENGTH_MM * distance_mm)
    waist_radius_mm = radius_mm / math.sqrt(1.0 + fresnel**2)
    waist_z_mm = distance_mm / (1.0 + 1.0 / fresnel**2) - distance_mm
    assert result.waist_e2_width_um == pytest.approx(2000.0 * waist_radius_mm, rel=0.003)
    assert result.waist_z_mm == pytest.approx(
        waist_z_mm, abs=0.02 * rayleigh_range(waist_radius_mm)
    )
    fwhm_mm = waist_radius_mm * math.sqrt(2.0 * math.log(2.0))
    assert result.waist_fwhm_um == pytest.approx(1000.0 * fwhm_mm, rel=0.003)
    assert result.length_mm == pytest.approx(2.0 * rayleigh_range(waist_radius_mm), rel=0.003)


def rayleigh_range(waist_radius_mm: float) -> float:
    """A Gaussian beam's Rayleigh range (mm), pi w0^2 / lambda."""
    return math.pi * waist_radius_mm**2 / WAVELENGTH_MM


def test_the_widths_span_three_lengths_about_the_waist():
    result = compute_light_sheet(narrow_beam_model().state)
    assert result.z_mm[-1] - result.z_mm[0] == pytest.approx(3.0 * result.length_mm)
    assert np.nanmin(result.fwhm_um) == pytest.approx(result.waist_fwhm_um, rel=0.01)
    assert result.image_profile.max() == 1.0 and result.image_offset_um.size > 0


def test_a_round_lens_has_no_light_sheet():
    assert compute_light_sheet(act508_model().state).unavailable_reason == NOT_CYLINDRICAL_REASON


def test_crossed_cylinders_focusing_together_have_no_single_line_focus():
    # The same cylinder twice, the second turned: power in both sections.
    model = cylinder_model()
    model.insert_element(
        model.state.elements[0].__class__(**{**vars(model.state.elements[0]), "z": 20.0})
    )
    model.set_lens_rotation(1, 90.0)
    model.state.image_z = model.state.elements[1].back_z + 20.0
    assert compute_light_sheet(model.state).unavailable_reason == FOCUS_IN_BOTH_REASON


def test_full_width_takes_the_outermost_crossings():
    offsets = np.linspace(-5.0, 5.0, 1001)
    # A flat top with a dip to 0.3 in the middle: the width is that of the whole top.
    profile = np.where(np.abs(offsets) < 2.0, 1.0, 0.0)
    profile[np.abs(offsets) < 0.5] = 0.3
    assert full_width(offsets, profile, 0.5) == pytest.approx(4.0, abs=0.02)


def test_the_profile_at_a_plane_is_the_sinc_squared_at_the_waist():
    from raycrafter.core.light_sheet import profile_at

    state = narrow_beam_model().state
    result = compute_light_sheet(state)
    offsets_um, profile = profile_at(state, result.waist_z_mm, half_window_um=60.0)
    assert profile.max() == 1.0 and offsets_um[0] == pytest.approx(-60.0)
    zero_um = WAVELENGTH_MM / (2.0 * result.numerical_aperture) * 1000.0
    expected = np.sinc(offsets_um / zero_um) ** 2
    assert np.max(np.abs(profile - expected)) < 0.005


def test_a_beam_at_an_angle_across_the_sheet_makes_the_same_sheet():
    # Its rays start on a plane across the axis, not on the beam's wavefront: without their
    # paths there (wavefront.path_at_start) the sum tilted and the profile ran off its window.
    on_axis = compute_light_sheet(narrow_beam_model().state)
    model = narrow_beam_model()
    model.state.fields = [BeamField(diameter_mm=2.0, wavelength_nm=587.6, angle_deg=1.0)]
    tilted = compute_light_sheet(model.state)
    assert tilted.waist_fwhm_um == pytest.approx(on_axis.waist_fwhm_um, rel=0.01)
    assert tilted.length_mm == pytest.approx(on_axis.length_mm, rel=0.02)


def test_a_prepared_light_sheet_is_finished_as_computed_whole_and_can_be_stopped():
    # The GUI traces on its own thread and sums on another (``prepare`` and ``finish``).
    model = narrow_beam_model()
    plan = prepare_light_sheet(model.state)
    assert plan.fan is not None and plan.depth_mm > 0.0
    whole = compute_light_sheet(model.state)
    finished = finish_light_sheet(plan)
    assert finished.waist_fwhm_um == whole.waist_fwhm_um
    assert finished.length_mm == whole.length_mm
    assert np.isnan(plan.result.waist_fwhm_um)  # the plan's own result is left as it was
    with pytest.raises(LightSheetStopped):
        finish_light_sheet(plan, should_stop=lambda: True)


def exact_profile_past_a_plano_convex_cylinder(state, z_mm: float, offsets_um: np.ndarray):
    """The profile across the sheet of ``cylinder_model``'s lens (curved face first, flat back)
    lit by an even, collimated beam, at ``z_mm`` from the image plane, peak 1: each ray traced by
    hand to the flat back face, and the wave there carried on by the exact 2D Rayleigh-Sommerfeld
    kernel. Shares no code with ``core.light_sheet``."""
    lens = state.elements[0]
    radius_mm, thickness_mm = lens.surfaces[0].radius, lens.surfaces[0].thickness_after
    front_z, back_z = lens.z, lens.z + thickness_mm
    half_beam_mm = state.fields[0].diameter_mm / 2.0
    wavelength_um2 = (WAVELENGTH_MM * 1000.0) ** 2
    index = math.sqrt(  # N-BK7, Schott's Sellmeier coefficients
        1.0
        + 1.03961212 * wavelength_um2 / (wavelength_um2 - 0.00600069867)
        + 0.231792344 * wavelength_um2 / (wavelength_um2 - 0.0200179144)
        + 1.01046945 * wavelength_um2 / (wavelength_um2 - 103.560653)
    )
    height = np.linspace(-half_beam_mm, half_beam_mm, 20001)
    sag = radius_mm - np.sqrt(radius_mm**2 - height**2)
    normal = np.stack([-height / radius_mm, (radius_mm - sag) / radius_mm])  # into the glass
    cos_in = normal[1]
    cos_out = np.sqrt(1.0 - (1.0 - cos_in**2) / index**2)
    inside = (
        np.stack([np.zeros_like(height), np.ones_like(height)]) / index
        + (cos_out - cos_in / index) * normal
    )
    length = (back_z - front_z - sag) / inside[1]
    across_mm = height + length * inside[0]
    path_mm = sag + index * length  # from the plane of the front vertex
    sine = index * inside[0]
    # Light conserved: amplitude^2 cos(angle) d(across) = d(height).
    amplitude = np.sqrt(np.gradient(height, across_mm) / np.sqrt(1.0 - sine**2))
    weight = amplitude * np.gradient(across_mm)
    reach_mm = state.image_z + z_mm - back_z
    wavenumber = 2.0 * np.pi / WAVELENGTH_MM
    r = np.hypot(offsets_um[:, None] / 1000.0 - across_mm[None, :], reach_mm)
    phase = path_mm[None, :] + r
    field = (np.exp(1j * wavenumber * (phase - phase[:, :1])) / r**1.5) @ weight
    intensity = np.abs(field) ** 2
    return intensity / intensity.max()


def test_the_profile_away_from_the_waist_is_the_exact_diffraction_integrals():
    # A 10 mm beam (NA 0.1), 0.1 mm past the image, where the profile has a shoulder and fine
    # ripples from the beam's edges. Summing the rays as plane waves (Debye's integral) missed
    # the edges' diffraction there: 0.034 of the peak out (evaluation's cylinder_pcx, #439).
    from raycrafter.core.light_sheet import profile_at

    model = narrow_beam_model(diameter_mm=10.0)
    offsets_um, profile = profile_at(model.state, 0.10, half_window_um=40.0)
    exact = exact_profile_past_a_plano_convex_cylinder(model.state, 0.10, offsets_um)
    assert np.max(np.abs(profile - exact)) < 0.005


def test_a_strongly_aberrated_waists_width_is_found_closely():
    # At NA 0.19 the spherical aberration spreads the rays over +-325 um at the waist, so the
    # profile's points there are 1.6 um apart, two to the 3.1 um waist: its FWHM came out 1.2%
    # narrow before the peak and the crossings were looked at closely.
    model = narrow_beam_model(diameter_mm=18.0)
    result = compute_light_sheet(model.state)
    offsets_um = np.linspace(-15.0, 15.0, 3001)
    exact = exact_profile_past_a_plano_convex_cylinder(model.state, result.waist_z_mm, offsets_um)
    assert result.waist_fwhm_um == pytest.approx(full_width(offsets_um, exact, 0.5), rel=0.003)


def test_a_wide_window_has_no_ghost_of_the_sheet():
    # Across a window of +-6 mm the waves' whole phase step from ray to ray reached a wave: the
    # sum added up a ghost as bright as the sheet (0.63 of the peak out) while the step less
    # the middle ray's looked small. The whole step is now kept under a quarter of a wave.
    from raycrafter.core import light_sheet

    plan = light_sheet.prepare_light_sheet(narrow_beam_model().state)
    wavenumber = 2.0 * np.pi / plan.wavelength_mm
    offsets_mm = np.linspace(-6.0, 6.0, 401)
    chosen = light_sheet._fine_enough(plan.fan, wavenumber, -0.11, 6.0)
    profile = light_sheet._intensity(chosen, wavenumber, -0.11, offsets_mm)
    reference = light_sheet._intensity(chosen.finer(4), wavenumber, -0.11, offsets_mm)
    assert np.max(np.abs(profile - reference)) < 0.01 * reference.max()


def test_a_peak_between_the_points_still_gives_a_width():
    # A flat-first lens at NA 0.2 (strong spherical aberration): at this plane two caustic
    # spikes are narrower than the points' step, and the width came out NaN.
    from raycrafter.core import light_sheet

    model = cylinder_model()
    model.flip_lens(0)
    model.state.fields = [BeamField(diameter_mm=18.0, wavelength_nm=587.6)]
    plan = light_sheet.prepare_light_sheet(model.state)
    wavenumber = 2.0 * np.pi / plan.wavelength_mm
    z_mm = 2.6142
    window_mm = light_sheet._window_mm(plan.fan, z_mm, plan.wavelength_mm)
    fwhm_mm, _ = light_sheet._widths(plan.fan, wavenumber, z_mm, window_mm)
    chosen = light_sheet._fine_enough(plan.fan, wavenumber, z_mm, window_mm)
    offsets_mm = np.linspace(-window_mm, window_mm, 8001)
    finely = light_sheet._intensity(chosen, wavenumber, z_mm, offsets_mm)
    assert fwhm_mm == pytest.approx(full_width(offsets_mm, finely, 0.5), rel=0.005)


def test_a_sheet_still_thin_at_the_lens_has_no_length_before_it():
    # A weak, underfilled Gaussian: the sheet is as long as the gap. Planes before the last
    # element are not searched (the length started 11 mm inside and before the lens), and the
    # dark rays at the fan's ends are left out (the search took 41 s).
    model = narrow_beam_model(diameter_mm=2.0)
    set_beam_profile(model.state, "gaussian")
    set_fill_factor(model.state, 0.1)
    result = compute_light_sheet(model.state)
    gap_mm = model.state.image_z - model.state.last_back_z_ignoring_mirrors()
    assert not result.length_start_mm < -gap_mm  # NaN, or after the lens
    assert np.all(np.isnan(result.fwhm_um[result.z_mm < -gap_mm]))


def test_a_traced_ray_beside_a_gap_stays_lit():
    from dataclasses import replace

    from raycrafter.core import light_sheet

    fan = light_sheet.prepare_light_sheet(narrow_beam_model().state).fan
    keep = np.abs(fan.pupil) >= 0.3
    names = ["pupil", "sine", "axial", "other_sine", "eikonal", "heights", "slopes", "weights"]
    with_gap = replace(fan, **{name: getattr(fan, name)[keep] for name in names})
    finer = with_gap.finer(2)
    for edge in (with_gap.pupil[with_gap.pupil < 0][-1], with_gap.pupil[with_gap.pupil > 0][0]):
        assert edge in finer.pupil  # the traced rays stay
        assert finer.weights[finer.pupil == edge][0] > 0.0
    inside = np.abs(finer.pupil) < 0.29
    assert np.all(finer.weights[inside] == 0.0)
