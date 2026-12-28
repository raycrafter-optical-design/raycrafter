"""The focus found from one fan of rays (``axial_focus``) is that of the full analyses, and the
ideal lens for light from both sides (``sine_lens.FourierLens``) makes a relay with no errors."""

from __future__ import annotations

import pytest

from raycrafter.core import remote_focusing
from raycrafter.core.axial_focus import axial_focus
from raycrafter.core.model import OpticalModel
from raycrafter.core.placement import make_ideal_relay_lens
from raycrafter.core.state import BeamField, BeamProfile, OpticalState
from raycrafter.core.two_photon import compute_two_photon_spot
from raycrafter.core.wavefront_results import compute_psf


@pytest.mark.parametrize(
    "system, mirror_mm, beam_mm",
    [
        ("rupprecht_1", -2.0, 9.6),
        ("rupprecht_2", 0.5, 9.6),
        ("same_objective", 0.03, 14.0),
        ("matched_pair", -0.1, 14.0),
    ],
)
def test_it_agrees_with_the_psf_and_the_two_photon_spot(system, mirror_mm, beam_mm):
    """On a bench, whose rays, pupil and best focus are worked out in quite another way."""
    model = OpticalModel(empty=True)
    model.add_instrument(
        "remote_focusing",
        {"system": system, "mirror_mm": mirror_mm, "beam_mm": beam_mm, "scan_um": 0.0},
    )
    focus = axial_focus(model.state)
    assert focus.z_mm == pytest.approx(model.state.image_z, abs=1e-6)
    assert focus.strehl == pytest.approx(compute_psf(model.state, 0).strehl, abs=0.01)
    length_um = compute_two_photon_spot(model.state).width_um[2]
    assert focus.two_photon_length_um == pytest.approx(length_um, rel=0.02)


@pytest.mark.parametrize("profile", [BeamProfile.UNIFORM, BeamProfile.GAUSSIAN])
def test_a_perfect_lens_has_a_perfect_focus_at_its_na(profile):
    lens = make_ideal_relay_lens(10.0, 0.0, 30.0)
    state = OpticalState(
        fields=[BeamField(diameter_mm=8.0, wavelength_nm=920.0)],
        elements=[lens],
        source_z=-20.0,
        image_z=10.0,
        beam_profile=profile,
    )
    focus = axial_focus(state)
    assert focus.strehl == pytest.approx(1.0, abs=1e-6)
    assert focus.z_mm == pytest.approx(10.0, abs=1e-5)
    assert focus.numerical_aperture == pytest.approx(0.4, abs=0.002)
    assert focus.fraction_through == pytest.approx(1.0, abs=1e-6)


@pytest.mark.parametrize("shift_um", [-300.0, 100.0, 300.0])
def test_two_perfect_lenses_undo_each_other_wherever_the_mirror_is(shift_um):
    """A perfect lens in air in front of the mirror and another in front of the sample, with the
    rule met: no errors but those of the cube's glass, which the light goes through on its way back
    when it is not parallel (1 wave at the rim of a 14 mm beam, nothing to speak of here)."""
    system = remote_focusing.RemoteFocusSystem(
        remote_focusing.LensChoice("", 12.0),
        (remote_focusing.LensChoice("", 75.0), remote_focusing.LensChoice("", 300.0)),
        remote_focusing.LensChoice("", 50.0),
        remote_focusing.LensChoice("", 200.0),
        objective=remote_focusing.LensChoice("", 12.0),
        sample_medium="air",
    )
    mirror_mm = shift_um / 2000.0
    focus = remote_focusing.measure(system, mirror_mm, 9.6)[0]
    assert focus.strehl > 0.995
    # the mirror's move, twice over
    assert remote_focusing.focus_shift_um(system, mirror_mm, 9.6) == pytest.approx(
        shift_um, rel=0.01
    )


def test_a_lens_for_both_ways_is_kept_in_a_file(tmp_path):
    model = OpticalModel(empty=True)
    model.add_instrument("remote_focusing_play")
    path = tmp_path / "play.raycrafter"
    model.save_project(path)
    reopened = OpticalModel(empty=True)
    reopened.load_project(path)
    before = [getattr(element, "both_ways", None) for element in model.state.elements]
    after = [getattr(element, "both_ways", None) for element in reopened.state.elements]
    assert before == after and True in after
    assert axial_focus(reopened.state).strehl == pytest.approx(axial_focus(model.state).strehl)
