"""Tests of the analyses with an immersion medium (#188), each against a known value."""

import numpy as np
import pytest

from raycrafter.core import OpticalModel, key_planes
from raycrafter.core.analysis import compute_f_number, system_summary
from raycrafter.core.availability import mtf_reason
from raycrafter.core.dispersion import compute_dispersion, group_velocity_dispersion
from raycrafter.core.gaps import SOURCE_GAP_INDEX
from raycrafter.core.glass_path import central_ray_path
from raycrafter.core.materials import WATER
from raycrafter.core.media import medium_index
from raycrafter.core.mtf import compute_mtf
from raycrafter.core.optic_builder import build_optic
from raycrafter.core.spots import airy_radius
from raycrafter.core.state import BeamField, OpticalState
from raycrafter.core.transmission import compute_transmission
from raycrafter.core.wavefront_results import compute_psf
from tests.act508 import act508_model


def ideal_lens(medium_behind: str = "air", beam_diameter_mm: float = 20.0) -> OpticalModel:
    """A 100 mm ideal lens at z = 10 mm, focused, with a medium behind it."""
    model = act508_model()
    model.state = OpticalState(
        elements=[model.make_paraxial_lens(100.0, z=10.0, diameter_mm=40.0)],
        fields=[BeamField(diameter_mm=beam_diameter_mm)],
        image_z=200.0,
    )
    model.set_gap_medium(0, medium_behind)
    model.autofocus()
    return model


# --------------------------------------------------------------------- the path in a medium


def test_the_path_through_water_runs_to_the_image_plane():
    model = ideal_lens(WATER)
    (piece,) = central_ray_path(model.state).media
    assert piece.glass == WATER and piece.element_index == 0
    assert piece.length_mm == pytest.approx(model.state.image_z - 10.0, rel=1e-6)


def test_the_path_from_the_source_plane_starts_there():
    model = ideal_lens()
    model.state.source_z, model.state.source_gap_locked = 0.0, False
    model.set_gap_medium(SOURCE_GAP_INDEX, WATER)
    (piece,) = central_ray_path(model.state).media
    assert piece.element_index == SOURCE_GAP_INDEX
    assert piece.length_mm == pytest.approx(10.0, rel=1e-6)


def test_water_absorbs_as_hale_and_querry_measured():
    """At 800 nm water's k is 1.25e-7 (Hale and Querry 1973): an absorption coefficient of
    4 pi k / wavelength = 0.0196 /cm."""
    model = ideal_lens(WATER)
    model.state.fields[0].wavelength_nm = 800.0
    model.autofocus()
    result = compute_transmission(model.state)
    (water,) = result.media
    expected = np.exp(-4.0 * np.pi * 1.25e-7 * water.length_mm / 800e-6)
    assert water.internal_transmission == pytest.approx(expected, rel=1e-3)
    assert result.total == pytest.approx(expected, rel=1e-3)  # an ideal lens loses nothing


def test_water_adds_its_gdd_along_the_path():
    model = ideal_lens(WATER)
    model.state.fields[0].wavelength_nm = 800.0
    model.autofocus()
    result = compute_dispersion(model.state)
    (water,) = result.media
    gvd = group_velocity_dispersion(WATER, 800.0)[0]  # 24.9 fs^2/mm, see test_glass
    assert result.gdd_fs2 == pytest.approx(gvd * water.length_mm)


# --------------------------------------------------------------------- the image in a medium


def test_an_ideal_lens_keeps_its_focal_length_and_f_number_in_water():
    """f is the power in air (#186): the focus is n f away, but the f-number and EFL, which
    go with the power, are unchanged: n' sin(theta') is the same."""
    in_air, in_water = ideal_lens(), ideal_lens(WATER)
    for model in (in_air, in_water):
        summary = system_summary(model.state, build_optic(model.state))
        assert summary.effective_focal_length == pytest.approx(100.0)
        assert compute_f_number(model.state).f_number == pytest.approx(5.0)
    index = medium_index(WATER, in_water.state.selected_field.wavelength_nm)
    water_summary = system_summary(in_water.state, build_optic(in_water.state))
    assert water_summary.back_focal_length == pytest.approx(100.0 * index)


def test_the_na_in_water_is_n_sin_theta_and_sets_the_airy_radius():
    model = ideal_lens(WATER)
    spot = model.trace_fast().spots[0]
    index = medium_index(WATER, model.state.selected_field.wavelength_nm)
    sine = np.sin(np.arctan(10.0 / (100.0 * index)))  # the edge ray, 10 mm out
    assert spot.image_index == pytest.approx(index)
    assert spot.numerical_aperture == pytest.approx(index * sine, rel=1e-4)
    wavelength_mm = model.state.selected_field.wavelength_nm * 1e-6
    assert airy_radius(spot) == pytest.approx(0.61 * wavelength_mm / (index * sine), rel=1e-4)
    assert spot.depth_of_focus_mm == pytest.approx(
        index * wavelength_mm / (index * sine) ** 2, rel=1e-4
    )


@pytest.mark.parametrize("angle_deg", [0.0, 3.0])
def test_an_ideal_lens_focusing_into_water_is_diffraction_limited(angle_deg):
    model = ideal_lens(WATER)
    model.state.fields[0].angle_deg = angle_deg
    model.autofocus()
    psf = compute_psf(model.state)
    assert psf.strehl == pytest.approx(1.0, abs=1e-6)
    assert psf.rms_wavefront_waves < 1e-6
    spot = model.trace_fast().spots[0]
    assert psf.airy_radius_um == pytest.approx(airy_radius(spot) * 1000.0, rel=0.02)


def test_a_real_lens_focusing_into_water_is_as_good_as_in_air():
    """An ACT508-200-A with an 8 mm beam is diffraction limited; water behind its back face
    weakens it, but leaves it so."""
    model = act508_model()
    model.state.fields[0] = BeamField(diameter_mm=8.0)
    model.set_gap_medium(0, WATER)
    model.autofocus()
    assert compute_psf(model.state).strehl > 0.99
    mtf = compute_mtf(model.state)
    quarter = mtf.frequency.max() / 4.0
    assert np.interp(quarter, mtf.frequency, mtf.tangential) == pytest.approx(
        np.interp(quarter, mtf.frequency, mtf.limit_tangential), abs=0.01
    )


def test_an_ideal_lens_beside_a_medium_has_a_diffraction_limited_mtf():
    """The MTF was withheld here while it came from Optiland, which is wrong beside a medium
    (#188); RayCrafter's own wavefronts allow for it (#174)."""
    assert mtf_reason(ideal_lens(WATER).state) == ""
    model = ideal_lens(WATER)
    model.autofocus()
    mtf = compute_mtf(model.state)
    assert not mtf.unavailable_reason
    np.testing.assert_allclose(mtf.tangential, mtf.limit_tangential, atol=0.01)


# --------------------------------------------------------------------- focal points (#181)


def test_the_focal_points_of_an_ideal_lens_lie_n_f_away_in_water():
    model = ideal_lens(WATER)
    model.state.source_z, model.state.source_gap_locked = 0.0, False
    model.set_gap_medium(SOURCE_GAP_INDEX, WATER)
    index = medium_index(WATER, model.state.selected_field.wavelength_nm)
    front, rear = key_planes.focal_planes(model.state, (0,))
    assert front.z_mm == pytest.approx(10.0 - 100.0 * index)
    assert rear.z_mm == pytest.approx(10.0 + 100.0 * index)


def test_the_rear_focal_point_of_a_real_lens_in_water_is_where_it_focuses():
    model = act508_model()  # an ACT508-200-A
    model.state.fields[0] = BeamField(diameter_mm=2.0)  # paraxial: no spherical aberration
    model.set_gap_medium(0, WATER)
    model.autofocus()
    _front, rear = key_planes.focal_planes(model.state, (0,))
    assert rear.z_mm == pytest.approx(model.state.image_z, abs=0.05)
