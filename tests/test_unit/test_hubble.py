"""The Hubble Space Telescope instrument (#422): ``raycrafter.core.hubble_design`` and
``raycrafter.core.hubble``.

The published figures are those of the Allen report (NASA, 1990), Appendix E (Tables E-1 and
E-2) and Section 5 (Figure 5-1), and Lallo's review (arXiv:1203.0002, Table 1): the focal
length and f-number, the central obscuration, the flaw's RMS wavefront (0.4 wave at 632.8 nm,
0.253 um at best focus, up to 0.277 um by later phase retrieval) and the encircled energy.
They are compared with RayCrafter's own trace of the telescope on the bench (Optiland), not the
designer's. Only the on-axis flaw is compared: the report calls its own figures preliminary.
"""

from __future__ import annotations

import numpy as np
import pytest

from raycrafter.api import Bench
from raycrafter.core import hubble, instruments
from raycrafter.core.encircled_energy import compute_encircled_energy
from raycrafter.core.fold_mirrors import hole_radius_mm
from raycrafter.core.hubble_design import (
    CORRECTED,
    ORIGINAL,
    TEST_WAVELENGTH_NM,
    design_hubble,
    wavelengths_of_error,
)
from raycrafter.core.model import OpticalModel
from raycrafter.core.state import PlacedAperture, PlacedMirror, PlacedObstruction

HUBBLE = hubble.KIND.name
ARCSEC_PER_RAD = 206264.806
APERTURE_MM = 2400.0


def bench(mirror: str, wavelength_nm: float = 550.0, **inputs) -> Bench:
    """An empty bench with a Hubble on it, its beam at ``wavelength_nm``."""
    telescope = Bench(empty=True)
    telescope.add_instrument(HUBBLE, mirror=mirror, **inputs)
    telescope.set_field_wavelengths([wavelength_nm])
    return telescope


def encircled_share(telescope: Bench, radius_arcsec: float) -> float:
    """The share of the on-axis light within ``radius_arcsec`` (RayCrafter's diffraction curve)."""
    result = compute_encircled_energy(telescope._tools.model.state)
    focal_length_mm = telescope.summary().effective_focal_length_mm
    radius_um = radius_arcsec / ARCSEC_PER_RAD * focal_length_mm * 1000.0
    return float(np.interp(radius_um, result.radius_um, result.diffraction))


# ------------------------------------------------------------------ the prescription


@pytest.mark.parametrize("mirror", [ORIGINAL, CORRECTED])
def test_the_focal_length_and_f_number_are_the_published(mirror):
    """Allen Table E-1 gives f/24.00125 (design) and E-2 f/24.00666 (as built); Lallo, 57.6 m
    and f/24. RayCrafter traces 57.61 m on the bench."""
    summary = bench(mirror).summary()
    assert summary.effective_focal_length_mm == pytest.approx(57600.0, rel=3e-4)
    assert summary.f_number == pytest.approx(24.0, rel=3e-4)
    assert summary.f_number == pytest.approx(24.00666, rel=3e-4)
    assert design_hubble(mirror).focal_length_mm == pytest.approx(
        summary.effective_focal_length_mm, rel=1e-5
    )


def test_the_focus_is_about_1500_mm_behind_the_primary():
    """Table E-1: 1500 mm, set by the instruments; the best focus of the flawed primary is a
    little further (Allen, observation 5)."""
    corrected = design_hubble(CORRECTED)
    original = design_hubble(ORIGINAL)
    assert corrected.back_focus_mm == pytest.approx(1500.0, abs=1.0)
    assert 1500.0 < original.back_focus_mm < 1540.0
    shown = {result.name: result.value for result in hubble.results({"mirror": ORIGINAL})}
    assert shown["back_focus_mm"] == pytest.approx(original.back_focus_mm)


def test_the_elements_are_an_obstruction_the_stop_and_the_secondary():
    model = OpticalModel(empty=True)
    model.add_instrument(HUBBLE, {})
    shadow, hole, primary, secondary, back = model.state.elements
    # ESA: a two-foot (0.6 m) hole, inside the secondary baffle's shadow.
    assert isinstance(hole, PlacedObstruction) and isinstance(back, PlacedAperture)
    assert hole.diameter_mm == back.diameter_mm == 600.0 < shadow.diameter_mm
    assert hole_radius_mm(model.state, primary) == 300.0
    assert back.z == pytest.approx(primary.z + 2 * 4906.888)
    assert isinstance(shadow, PlacedObstruction) and shadow.vane_count == 0
    # Lallo, Table 1: 33 % obscuration by diameter.
    assert shadow.diameter_mm / APERTURE_MM == pytest.approx(0.33)
    assert isinstance(primary, PlacedMirror) and primary.is_stop
    assert primary.diameter_mm == APERTURE_MM
    assert primary.radius_mm == pytest.approx(11041.70) and primary.radius_mm > 0
    assert primary.conic == pytest.approx(-1.013236)  # Table E-2, as built
    assert secondary.radius_mm == pytest.approx(-1358.065)  # convex
    assert secondary.conic == pytest.approx(-1.496)
    assert secondary.z - primary.z == pytest.approx(4906.888)
    shown = {result.name: result.value for result in instruments.instrument_results(model.state, 0)}
    assert shown["obstruction_percent"] == pytest.approx(33.0)
    assert shown["aperture_mm"] == APERTURE_MM


def test_the_corrected_primary_has_the_intended_conic():
    model = OpticalModel(empty=True)
    model.add_instrument(HUBBLE, {"mirror": CORRECTED})
    assert model.state.elements[2].conic == pytest.approx(-1.0022985)  # Table E-1
    # Only the primary's figure differs: the secondary and the spacing are the same.
    assert model.state.elements[3].conic == pytest.approx(-1.496)
    assert model.state.elements[3].z - model.state.elements[2].z == pytest.approx(4906.888)


# ------------------------------------------------------------------ the flaw


def test_the_original_primary_has_the_published_spherical_aberration():
    """Allen: 0.4 wave RMS at 632.8 nm, 0.253 um at best focus; later estimates up to 0.277 um.
    Traced on the bench by Optiland (PSF) and by the designer's own conic ray trace."""
    original = design_hubble(ORIGINAL)
    assert original.rms_wavefront_nm == pytest.approx(253.0, rel=0.1)
    assert wavelengths_of_error(original) == pytest.approx(0.4, rel=0.1)
    psf = bench(ORIGINAL, TEST_WAVELENGTH_NM).psf()
    # Optiland's RMS wavefront, mean and tilt removed, at the image the instrument sets.
    assert psf.rms_wavefront_waves * TEST_WAVELENGTH_NM == pytest.approx(
        original.rms_wavefront_nm, rel=0.05
    )
    assert psf.strehl < 0.2  # Marechal: exp(-(2 pi 0.4)^2) is far below the 0.8 limit


def test_the_original_primary_puts_little_light_in_the_core():
    """Allen's Figure 5-1: a few tens of per cent within 0.5 arcsec, about 70 % within 0.7
    arcsec (onboard data at an average focal position), and around 10 to 15 % within
    0.1 arcsec instead of the specified 70 %. At RayCrafter's best focus, in 550 nm light,
    70 % is within about 0.5 arcsec."""
    telescope = bench(ORIGINAL)
    assert 0.08 < encircled_share(telescope, 0.1) < 0.18
    assert 0.55 < encircled_share(telescope, 0.5) < 0.8
    assert encircled_share(telescope, 0.7) > 0.7


def test_the_corrected_primary_is_diffraction_limited_on_the_axis():
    """Allen observation (2): with the design conic the images would be ideal. The Strehl ratio
    is above 0.8 (the limit) and the 0.1 arcsec specification of 70 % encircled energy is met."""
    corrected = design_hubble(CORRECTED)
    assert corrected.rms_wavefront_nm < 0.01 * TEST_WAVELENGTH_NM  # a hundredth of a wave
    telescope = bench(CORRECTED)
    assert telescope.psf().strehl > 0.95
    assert encircled_share(telescope, 0.1) > 0.7


# ------------------------------------------------------------------ the instrument


def test_a_25_mm_plossl_gives_about_2300_times():
    """f / f_eyepiece = 57.6 m / 25 mm = 2304, an exit pupil of D / M = 1.04 mm."""
    model = OpticalModel(empty=True)
    model.add_instrument(
        HUBBLE, {"eyepiece": "plossl", "eyepiece_focal_length_mm": 25.0, "mirror": CORRECTED}
    )
    shown = {result.name: result.value for result in instruments.instrument_results(model.state, 0)}
    assert shown["magnification"] == pytest.approx(2304.0, rel=3e-4)
    assert shown["exit_pupil_mm"] == pytest.approx(1.04, rel=0.01)


def test_a_rebuild_follows_the_mirror_input():
    model = OpticalModel(empty=True)
    model.add_instrument(HUBBLE, {})
    assert model.state.elements[2].conic == pytest.approx(-1.013236)
    model.set_instrument_inputs(0, {"mirror": CORRECTED})
    assert model.state.elements[2].conic == pytest.approx(-1.0022985)


def test_a_mirror_that_is_neither_is_refused():
    model = OpticalModel(empty=True)
    with pytest.raises(ValueError, match="Primary mirror must be one of"):
        model.add_instrument(HUBBLE, {"mirror": "costar"})


@pytest.mark.parametrize("mirror", [ORIGINAL, CORRECTED])
def test_the_telescope_has_a_real_focus_far_behind_its_last_mirror(mirror):
    """The focus is about 6.4 m behind the secondary, beyond the 3 m that a lens focus counts
    up to; it counts as the light converges to it at f/24, faster than f/100 (#422, #167).
    Through-focus and rays through focus are then available, and spot and wavefront autofocus
    both find the focus, where the instrument puts its image."""
    from raycrafter.core import focusing
    from raycrafter.core.analysis import trace_spot

    telescope = bench(mirror)
    state = telescope._tools.model.state
    secondary_z = state.elements[3].z
    focus_z = focusing.real_focus_z(state, trace_spot(state))

    assert focus_z is not None
    assert focus_z - secondary_z > focusing.FURTHEST_FOCUS_MM
    assert focus_z == pytest.approx(state.image_z, abs=5.0)
    assert telescope.rays_through_focus().unavailable_reason == ""
    assert not telescope.through_focus().unavailable_reason
    assert telescope.autofocus("spot") == pytest.approx(state.image_z, abs=10.0)
    wavefront_z = telescope.autofocus("wavefront")
    assert wavefront_z == pytest.approx(state.image_z, abs=10.0)
