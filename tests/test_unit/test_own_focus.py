"""Each point of the field judged at its own best focus (#646): checked against ideal lenses with
known aberrations, and against the far field's refocused Strehl ratio."""

from dataclasses import replace

import numpy as np
import pytest

from raycrafter.core import OpticalModel, examples, own_focus
from raycrafter.core.aberrated_lens import from_waves
from raycrafter.core.cut_pupil_quadrature import with_cut_quadrature
from raycrafter.core.placement import make_paraxial_lens
from raycrafter.core.state import BeamField, OpticalState
from raycrafter.core.wavefront import PSF_PUPIL_SAMPLES, trace_wavefronts, with_quadrature
from raycrafter.core.wavefront_results import compute_psf

WAVELENGTH_NM = 632.8
FOCAL_LENGTH_MM = 100.0
BEAM_MM = 10.0
EDGE_DEG = 5.0


def waves_at(
    aberrations: dict[str, float],
    angle_deg: float = EDGE_DEG,
    image_shift_mm: float = 0.0,
    wavelengths_nm: tuple[float, ...] = (WAVELENGTH_NM,),
):
    """The waves at an angle, one for each wavelength, behind an ideal lens with these Seidel
    aberrations (in waves, at ``EDGE_DEG``)."""
    lens = make_paraxial_lens(
        FOCAL_LENGTH_MM,
        10.0,
        diameter_mm=BEAM_MM,
        aberrations=from_waves(aberrations, EDGE_DEG, WAVELENGTH_NM),
    )
    state = OpticalState(
        elements=[lens],
        fields=[
            BeamField(diameter_mm=BEAM_MM, wavelength_nm=each, angle_deg=angle_deg)
            for each in wavelengths_nm
        ],
        source_z=10.0,
        image_z=10.0 + FOCAL_LENGTH_MM + image_shift_mm,
        source_gap_locked=False,
    )
    waves = with_quadrature(
        state, state.fields, trace_wavefronts(state, state.fields, PSF_PUPIL_SAMPLES)
    )
    return with_cut_quadrature(state, state.fields, waves)


def test_pure_field_curvature_costs_nothing():
    """The whole field is sharp, on a curved surface."""
    (flat,) = waves_at({"W220": 1.0})
    assert flat.strehl(over_quadrature=True)[0] < 0.1
    point = own_focus.at_own_focus([flat])
    assert point.strehl[0] == pytest.approx(1.0, abs=1e-3)
    assert point.rms_waves[0] == pytest.approx(0.0, abs=2e-3)
    # W220 waves at the rim: a focus 8 N^2 W away
    expected_mm = 8.0 * (FOCAL_LENGTH_MM / BEAM_MM) ** 2 * WAVELENGTH_NM * 1e-6
    assert abs(point.shift_mm) == pytest.approx(expected_mm, rel=0.03)


def test_an_image_plane_in_the_wrong_place_costs_nothing():
    (wave,) = waves_at({}, angle_deg=0.0, image_shift_mm=0.3)
    point = own_focus.at_own_focus([wave])
    assert point.strehl[0] == pytest.approx(1.0, abs=1e-3)
    assert point.shift_mm == pytest.approx(-0.3, rel=5e-3)  # one step: 1 um off after 300


def test_astigmatism_still_counts():
    """W222 cos^2 is half defocus: at the best focus W222 / 2 cos(2 theta) rho^2 is left, of RMS
    W222 / sqrt(24)."""
    waves = 0.4
    (wave,) = waves_at({"W222": waves})
    point = own_focus.at_own_focus([wave])
    assert point.rms_waves[0] == pytest.approx(waves / np.sqrt(24.0), rel=0.01)
    assert point.strehl[0] == pytest.approx(
        np.exp(-((2 * np.pi * point.rms_waves[0]) ** 2)), abs=0.02
    )


def test_strong_astigmatism_is_brightest_away_from_the_smallest_rms():
    """The Strehl ratio is the highest of any plane, found here by trying them all; field
    curvature on top changes nothing."""
    (wave,) = waves_at({"W222": 3.0})
    point = own_focus.at_own_focus([wave])
    planes_mm = point.shift_mm + np.linspace(-1.2, 1.2, 81)
    strehls = [wave.refocused(mm).strehl(over_quadrature=True)[0] for mm in planes_mm]
    assert point.strehl[0] == pytest.approx(max(strehls), abs=0.003)
    at_smallest_rms = wave.refocused(point.shift_mm).strehl(over_quadrature=True)[0]
    assert point.strehl[0] > at_smallest_rms + 0.02
    (curved,) = waves_at({"W222": 3.0, "W220": 1.0})
    with_curvature = own_focus.at_own_focus([curved])
    assert with_curvature.strehl[0] == pytest.approx(point.strehl[0], abs=0.003)
    assert with_curvature.rms_waves[0] == pytest.approx(point.rms_waves[0], rel=0.01)


def test_it_never_makes_a_point_worse():
    for aberrations in ({"W040": 1.5}, {"W131": 1.0}, {"W222": 1.0, "W220": -0.5}):
        (wave,) = waves_at(aberrations)
        point = own_focus.at_own_focus([wave])
        assert point.strehl[0] >= wave.strehl(over_quadrature=True)[0] - 1e-6
        assert point.rms_waves[0] <= wave.rms_waves + 1e-4  # the sphere moves with the plane


def test_wavelengths_used_together_share_the_focus():
    """Two colours focused 2 D apart cannot both be sharp on one plane; each alone is."""
    (first, second) = waves_at({}, angle_deg=0.0, wavelengths_nm=(WAVELENGTH_NM, 500.0))
    apart_mm = 0.2
    second = second.refocused(apart_mm)
    alone = [own_focus.at_own_focus([each]).strehl[0] for each in (first, second)]
    assert alone == pytest.approx([1.0, 1.0], abs=1e-3)
    together = own_focus.at_own_focus([first, second])
    assert together.strehl.max() < 0.97
    assert together.strehl[0] == pytest.approx(together.strehl[1], abs=0.01)  # a fair compromise
    assert -apart_mm < together.shift_mm < 0.0


def test_light_that_leaves_parallel_agrees_with_the_far_field():
    """The far field's refocused Strehl ratio (#596) is the same thing, for a single field."""
    first = make_paraxial_lens(
        50.0,
        10.0,
        diameter_mm=4.0,
        aberrations=from_waves({"W222": 2.0, "W220": 1.0}, EDGE_DEG, WAVELENGTH_NM),
    )
    second = make_paraxial_lens(100.0, 160.0, diameter_mm=80.0)
    beam = BeamField(diameter_mm=4.0, wavelength_nm=WAVELENGTH_NM, angle_deg=EDGE_DEG)
    state = OpticalState(
        elements=[first, second],
        fields=[beam],
        source_z=10.0,
        image_z=460.0,
        source_gap_locked=False,
    )
    waves = [
        wave.against_plane_wave() for wave in trace_wavefronts(state, [beam], PSF_PUPIL_SAMPLES)
    ]
    waves = with_cut_quadrature(state, [beam], with_quadrature(state, [beam], waves))
    far = compute_psf(state).far_field
    assert far is not None and far.strehl_refocused < 0.6
    point = own_focus.at_own_focus(waves)
    assert point.strehl[0] == pytest.approx(far.strehl_refocused, abs=0.003)


def test_no_light_has_no_numbers():
    (wave,) = waves_at({})
    dark = replace(wave, unavailable_reason="No light")
    point = own_focus.at_own_focus([wave, dark])
    assert np.isnan(point.strehl).all() and np.isnan(point.shift_mm)


# --------------------------------------------------------------- whether a design is judged so


def test_a_design_that_scans_is_judged_so_until_the_user_chooses():
    model = OpticalModel()
    assert not own_focus.ignores_field_curvature(model.state)
    model.set_ignore_field_curvature(True)
    assert own_focus.ignores_field_curvature(model.state)
    model.set_ignore_field_curvature(None)
    assert not own_focus.ignores_field_curvature(model.state)
    scanned = examples.galvo_pair_scan_tube_catalogue()
    assert own_focus.ignores_field_curvature(scanned)
    own_focus.set_ignore_field_curvature(scanned, False)
    assert not own_focus.ignores_field_curvature(scanned)


@pytest.mark.parametrize("choice", [True, False, None])
def test_the_choice_is_saved_and_older_files_open_without_one(tmp_path, choice):
    model = OpticalModel()
    model.set_ignore_field_curvature(choice)
    path = tmp_path / "design.raycrafter"
    model.save_project(path)
    assert ("ignore_field_curvature" in path.read_text()) == (choice is not None)
    opened = OpticalModel()
    opened.load_project(path)
    assert opened.state.ignore_field_curvature is choice


def test_a_hopeless_wave_is_not_searched_for_its_brightest_focus(monkeypatch):
    """The search takes memory with the aberrations: gigabytes at a thousand waves."""
    (wave,) = waves_at({"W222": 30.0})
    monkeypatch.setattr(own_focus, "_brightest_shift_mm", lambda *_args: pytest.fail("searched"))
    point = own_focus.at_own_focus([wave])
    assert point.rms_waves[0] > own_focus.SEARCHED_UP_TO_RMS_WAVES
    assert not point.strehl[0] > 0.1
