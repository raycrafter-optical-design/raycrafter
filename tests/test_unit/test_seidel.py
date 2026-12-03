"""The Seidel coefficients (#229) against paraxial formulas and the traced wavefront."""

import numpy as np
import pytest

from raycrafter.core import OpticalModel, examples
from raycrafter.core.optic_builder import build_optic
from raycrafter.core.seidel import IDEAL_LENS_REASON, compute_seidel
from raycrafter.core.wavefront_map import compute_opd_fan

FRONT_RADIUS_MM = 51.51  # LA1509-A: plano-convex, f = 100 mm, convex side first


def singlet(beam_diameter_mm: float, field_angle_deg: float = 0.0) -> OpticalModel:
    """An LA1509-A with a collimated beam, and a second field at ``field_angle_deg``."""
    model = OpticalModel(add_default_lens=False)
    model.add_lens("LA1509-A")
    model.state.selected_field.diameter_mm = beam_diameter_mm
    if field_angle_deg:
        model.add_field().angle_deg = field_angle_deg
        model.select_field(0)
    model.autofocus()
    return model


def test_petzval_term_is_the_lagrange_invariant_squared_times_the_surface_power():
    # S4 = H^2 sum c (n' - n) / (n n'); the flat back adds nothing. With the stop at the lens
    # and a collimated beam of radius h at angle theta, H = h tan(theta).
    model = singlet(beam_diameter_mm=10.0, field_angle_deg=5.0)
    index = float(np.asarray(build_optic(model.state).surfaces.n(0.555))[1])
    invariant = 5.0 * np.tan(np.radians(5.0))
    expected = invariant**2 * (index - 1.0) / (index * FRONT_RADIUS_MM)

    result = compute_seidel(model.state)
    assert result.sums[3] == pytest.approx(expected, rel=1e-3)
    assert result.terms[1, 3] == pytest.approx(0.0, abs=1e-12)  # the flat face


def test_axial_colour_is_the_thin_lens_value():
    # C_L = h^2 phi / V for a thin lens; the 3.6 mm thick LA1509-A is within 1 %.
    model = singlet(beam_diameter_mm=10.0)
    for wavelength_nm in (486.13, 656.27):
        model.add_field().wavelength_nm = wavelength_nm
    model.select_field(0)
    abbe_number = 64.17  # N-BK7 across F and C
    result = compute_seidel(model.state)
    assert result.colour_wavelengths_nm == (486.13, 656.27)
    assert result.sums[5] == pytest.approx(5.0**2 / 100.0 / abbe_number, rel=0.01)


def test_spherical_term_is_the_traced_wavefront_at_paraxial_focus():
    # W040 = S1 / 8 is the wavefront error at the rim of the pupil, measured from the paraxial
    # focus. Our OPD (as Zemax's) is the reference sphere less the wavefront: minus W.
    model = singlet(beam_diameter_mm=6.0)
    from raycrafter.core.optic_builder import build_optic_for_beam

    heights, slopes = build_optic_for_beam(
        model.state, model.state.selected_field
    ).paraxial.marginal_ray()
    last_height, last_slope = np.ravel(heights)[-2], np.ravel(slopes)[-2]
    model.state.image_z = model.state.last_back_z() - last_height / last_slope

    w040 = compute_seidel(model.state).wavefront_coefficients_waves["W040"]
    rim_opd = compute_opd_fan(model.state).tangential_waves[0, 0]
    assert w040 > 0.0  # undercorrected, as a simple positive lens is
    assert rim_opd == pytest.approx(-w040, rel=0.01)


def test_a_design_with_an_ideal_lens_is_refused():
    result = compute_seidel(examples.basic_microscope())
    assert result.unavailable_reason == IDEAL_LENS_REASON
    assert result.terms.size == 0


def test_rows_are_the_lens_surfaces_named():
    result = compute_seidel(OpticalModel().state)  # one ACT508-200-A doublet
    assert result.surface_labels == ["ACT508-200-A s1", "ACT508-200-A s2", "ACT508-200-A s3"]
    assert result.terms.shape == (3, 7)
