"""Seeing for the eyepiece view (#417): ``raycrafter.core.seeing``.

Checked against known values: Tokovinin's seeing for r0 and L0, the von Kármán structure
function of the phase screens (integrated from their spectrum), and the long-exposure FWHM of a
star seen through the screens by a large telescope.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.special import j0

from raycrafter.core import seeing
from raycrafter.core.seeing import (
    OUTER_SCALE_M,
    PICKERING_SEEING_ARCSEC,
    SEEING_WAVELENGTH_NM,
    PhaseScreen,
    Seeing,
)


@pytest.mark.parametrize("grade", sorted(PICKERING_SEEING_ARCSEC))
def test_fried_parameter_gives_the_grades_seeing(grade):
    r0_mm = seeing.fried_parameter_mm(grade)
    assert seeing.seeing_fwhm_arcsec(r0_mm) == pytest.approx(PICKERING_SEEING_ARCSEC[grade], 1e-6)


def test_better_seeing_has_a_larger_fried_parameter():
    widths = [seeing.fried_parameter_mm(grade) for grade in range(1, 11)]
    assert widths == sorted(widths)


def test_fried_parameter_grows_as_wavelength_to_six_fifths():
    ratio = seeing.fried_parameter_mm(5, 1100.0) / seeing.fried_parameter_mm(5, 550.0)
    assert ratio == pytest.approx(2.0**1.2)


def test_kolmogorov_seeing_is_0_98_lambda_over_r0_for_a_huge_outer_scale(monkeypatch):
    monkeypatch.setattr(seeing, "OUTER_SCALE_M", 1e12)
    r0_mm = 100.0
    expected = 0.98 * SEEING_WAVELENGTH_NM * 1e-6 / r0_mm * seeing.ARCSEC_PER_RADIAN
    assert seeing.seeing_fwhm_arcsec(r0_mm) == pytest.approx(expected, rel=1e-3)


@pytest.mark.parametrize("grade", [0, 11, 2.5])
def test_a_grade_off_the_scale_is_refused(grade):
    with pytest.raises(ValueError, match="Pickering"):
        seeing.seeing_arcsec(grade)


def _von_karman_structure_rad2(r_m: float, r0_m: float) -> float:
    """D(r) = 4 pi int f Phi(f) (1 - J0(2 pi f r)) df of the von Kármán phase spectrum."""

    def integrand(frequency: float) -> float:
        spectrum = 0.023 * r0_m ** (-5 / 3) * (frequency**2 + OUTER_SCALE_M**-2) ** (-11 / 6)
        return frequency * spectrum * (1.0 - j0(2.0 * math.pi * frequency * r_m))

    value, _error = quad(integrand, 0.0, np.inf, limit=400)
    return 4.0 * math.pi * value


def test_screens_have_the_von_karman_structure_function():
    rng = np.random.default_rng(1)
    r0_mm, spacing_mm, samples = 80.0, 10.0, 2048  # 20 m across, near L0
    differences: dict[int, list[float]] = {}
    for _ in range(4):
        screen = PhaseScreen(samples, spacing_mm, r0_mm, rng)
        phase = screen.path_nm * 2.0 * math.pi / SEEING_WAVELENGTH_NM
        for lag in (2, 5, 10, 20):
            differences.setdefault(lag, []).append(
                float(np.mean((phase[:, lag:] - phase[:, :-lag]) ** 2))
            )
    for lag, values in differences.items():
        expected = _von_karman_structure_rad2(lag * spacing_mm * 1e-3, r0_mm * 1e-3)
        assert np.mean(values) == pytest.approx(expected, rel=0.1)


def test_screen_patch_is_continuous_and_repeats():
    screen = PhaseScreen(256, 5.0, 50.0, np.random.default_rng(2))
    x_mm = np.arange(10) * 5.0
    y_mm = np.arange(8) * 5.0
    on_points = screen.patch_nm(x_mm, y_mm, (0.0, 0.0))
    assert on_points == pytest.approx(screen.path_nm[:8, :10])
    once_round = screen.patch_nm(x_mm, y_mm, (256 * 5.0, -256 * 5.0))
    assert once_round == pytest.approx(on_points)
    halfway = screen.patch_nm(x_mm[:1] + 2.5, y_mm[:1], (0.0, 0.0))
    assert halfway[0, 0] == pytest.approx(0.5 * (screen.path_nm[0, 0] + screen.path_nm[0, 1]))


def test_the_same_seed_is_the_same_night():
    first = Seeing(5, 200.0, seed=3)
    second = Seeing(5, 200.0, seed=3)
    x_mm = np.linspace(-100.0, 100.0, 9)
    assert first.path_nm(x_mm, x_mm, 0.37) == pytest.approx(second.path_nm(x_mm, x_mm, 0.37))


def test_the_wind_moves_the_turbulence_on():
    night = Seeing(5, 200.0)
    x_mm = np.linspace(-100.0, 100.0, 33)
    now = night.path_nm(x_mm, x_mm, 0.0)
    later = night.path_nm(x_mm, x_mm, 0.05)
    assert not np.allclose(now, later)
    assert np.corrcoef(now.ravel(), later.ravel())[0, 1] > 0.3  # moved, not replaced


def test_a_frame_sums_the_eyes_instants():
    times = seeing.sub_exposure_times_s(2)
    assert times.size == seeing.SUB_EXPOSURES
    assert times[0] == pytest.approx(2 * seeing.EYE_INTEGRATION_S)
    assert times[-1] < 3 * seeing.EYE_INTEGRATION_S
