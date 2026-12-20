"""A light sheet's profile across a line focus (#439, ``core.light_sheet``), against closed
forms: an evenly lit 1D focus (sinc squared) and an underfilled Gaussian beam."""

import math

import numpy as np
import pytest
from scipy.optimize import brentq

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
    # The waist is the paraxial line focus, at the image plane here (to a twentieth of a depth).
    assert abs(result.waist_z_mm) < 0.05 * depth_mm


def test_an_underfilled_gaussian_sheet_is_a_gaussian_beams():
    model = narrow_beam_model()
    set_beam_profile(model.state, "gaussian")
    set_fill_factor(model.state, 0.25)  # the cut at the edge is negligible

    result = compute_light_sheet(model.state)

    # The 1/e^2 half-angle is the fill factor times the edge's NA: w0 = lambda / (pi theta).
    theta = 0.25 * result.numerical_aperture
    waist_radius_mm = WAVELENGTH_MM / (math.pi * theta)
    assert result.waist_e2_width_um == pytest.approx(2000.0 * waist_radius_mm, rel=0.003)
    fwhm_mm = waist_radius_mm * math.sqrt(2.0 * math.log(2.0))
    assert result.waist_fwhm_um == pytest.approx(1000.0 * fwhm_mm, rel=0.003)
    rayleigh_range_mm = math.pi * waist_radius_mm**2 / WAVELENGTH_MM
    assert result.length_mm == pytest.approx(2.0 * rayleigh_range_mm, rel=0.003)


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
