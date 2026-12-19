"""The OAP scanner relay instrument (#367, ``raycrafter.core.oap_scanner_relay``), with the
scanners on the OAPs' axes (``layout`` "on_axes"); the parabolic scan engine, with them at the
foci, and the checks against the paper both follow are in ``test_oap_scanner_relay_paper``.

Physics: on the axis the two off-axis parabolas relay a collimated beam perfectly (a paraboloid
focuses a beam along its parent axis to a point, and the second sends it out collimated), in
the Z and in the U, scaled by RFL2/RFL1. Scanned, the OAPs are not ideal lenses: the Z of two
identical OAPs cancels the aberrations that grow linearly with the scan angle (coma and linear
astigmatism) and the second-order walk, so its wavefront error grows as the square of the angle
and its walk as the cube; in the U they add, and grow as the angle and its square. With RFL1 != RFL2
the Z still cancels the linear aberrations, but walks as the square of the angle. The Z bends
the scan line as the square of the angle; the U of identical OAPs does not. Mirrors have
no dispersion, so the walk and the optical path differences are the same at every wavelength.
The numbers pinned here (a 5 mm beam, RFL 50.8 mm, 90 degrees) are the ones proposed for the
Zemax evaluation of #367. Then the layout and results, with the second scanner sized for the
beam it receives and a warning for OAPs too small for the scan (#408).
"""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pytest

from raycrafter.core import fold_path, instruments, oap_scanner_relay
from raycrafter.core.model import OpticalModel
from raycrafter.core.optic_builder import build_optic
from raycrafter.core.project_file import project_from_dict, project_to_dict
from raycrafter.core.ray_launch import (
    join_rays,
    launch_fields_reporting,
    trace_rays,
)
from raycrafter.core.state import BeamField, OpticalState, PlacedMirror
from raycrafter.core.wavefront import trace_wavefronts

RELAY = oap_scanner_relay.KIND.name
BEAM_MM = 5.0  # smaller than the 10 mm scanners, so that no scanned ray is clipped
SECOND_SCANNER = 3  # the element index of the second scanner on an empty bench
WAVEFRONT_SAMPLES = 33
# The relay these tests were written for, before the PSE became the default (#367): the
# scanners on the axes, in a Z, of two Thorlabs MPD129 (RFL 50.8 mm, 1 in. across).
ON_AXES_RELAY = {
    "layout": oap_scanner_relay.ON_AXES,
    "arrangement": "Z",
    "rfl1_mm": 50.8,
    "rfl2_mm": 50.8,
    "oap_diameter_mm": 25.4,
}


def relay_state(angle_deg: float = 4.0, **inputs) -> OpticalState:
    """An empty bench with an OAP scanner relay (``ON_AXES_RELAY`` unless ``inputs`` say
    otherwise) whose first scanner reaches +/- ``angle_deg`` (3 angles) and whose second
    stands still; the beams are BEAM_MM across, at 550 nm."""
    model = OpticalModel(empty=True)
    model.add_instrument(
        RELAY,
        {
            **ON_AXES_RELAY,
            "scanner_1_max_angle_deg": angle_deg,
            "scanner_2_angle_count": 1.0,
            **inputs,
        },
    )
    state = model.state
    state.fields = [
        replace(light, diameter_mm=BEAM_MM, wavelength_nm=550.0) for light in state.fields
    ]
    return state


def field_at(state: OpticalState, first_deg: float) -> BeamField:
    """The field with the first scanner at ``first_deg`` (the second at rest)."""
    return next(light for light in state.fields if light.scan_angles_deg == (first_deg, 0.0))


def rays_at_second_scanner(
    state: OpticalState, lights: list[BeamField], pupil_x: np.ndarray, pupil_y: np.ndarray
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """The rays of the fields (rows) at these pupil points (columns) where they meet the
    second scanner (x, y, z) and just before it (the direction cosines L, M, N)."""
    optic = build_optic(state)
    launched, _unaimable = launch_fields_reporting(state, lights, optic, pupil_x, pupil_y)
    trace_rays(optic, join_rays(launched))
    surface = state.surface_range(SECOND_SCANNER)[0]
    shape = (len(lights), len(pupil_x))
    at = {
        name: np.asarray(getattr(optic.surfaces, name), dtype=float)[surface].reshape(shape)
        for name in "xyz"
    }
    before = {
        name: np.asarray(getattr(optic.surfaces, name), dtype=float)[surface - 1].reshape(shape)
        for name in "LMN"
    }
    return at, before


def walk_mm(state: OpticalState, first_deg: float) -> float:
    """How far from the second scanner's pivot the chief ray of the first scanner's angle
    meets it, across the beam (as an objective's back aperture imaged there would see it)."""
    at, _before = rays_at_second_scanner(
        state, [field_at(state, first_deg)], np.zeros(1), np.zeros(1)
    )
    return math.hypot(at["x"][0, 0], at["y"][0, 0])


def rms_wavefront_waves(state: OpticalState, light: BeamField) -> float:
    """The RMS wavefront error (waves) of the beam leaving the relay, against a plane wave."""
    (wave,) = trace_wavefronts(state, [light], WAVEFRONT_SAMPLES)
    assert not wave.some_rays_cut
    return wave.against_plane_wave().rms_waves


# ------------------------------------------------------------------ physics


@pytest.mark.parametrize("arrangement", ["Z", "U"])
@pytest.mark.parametrize("rfl1_mm, rfl2_mm", [(50.8, 50.8), (50.8, 101.6), (101.6, 50.8)])
def test_on_axis_the_beam_on_the_second_scanner_is_collimated_and_unaberrated(
    arrangement, rfl1_mm, rfl2_mm
):
    """At rest: every ray parallel and no wavefront error, the beam about the pivot. In the Z
    it is exactly RFL2/RFL1 as wide; in the U the OAPs' pupil distortions add, so a round beam
    leaves a little out of round (radii up to 5 % off, for these 5 mm beams). The scanners
    are 15 mm, so that the beam magnified 2 times fits."""
    state = relay_state(
        arrangement=arrangement, rfl1_mm=rfl1_mm, rfl2_mm=rfl2_mm, mirror_diameter_mm=15.0
    )
    rest = field_at(state, 0.0)
    rim = np.linspace(0.0, 2.0 * np.pi, 13)[:-1]
    pupil_x = np.concatenate([[0.0], np.cos(rim)])
    pupil_y = np.concatenate([[0.0], np.sin(rim)])
    at, before = rays_at_second_scanner(state, [rest], pupil_x, pupil_y)
    directions = np.stack([before["L"][0], before["M"][0], before["N"][0]])
    np.testing.assert_allclose(directions - directions[:, :1], 0.0, atol=1e-12)
    assert math.hypot(at["x"][0, 0], at["y"][0, 0]) == pytest.approx(0.0, abs=1e-9)
    radii = np.hypot(at["x"][0, 1:], at["y"][0, 1:]) / (0.5 * BEAM_MM * rfl2_mm / rfl1_mm)
    if arrangement == "Z":
        np.testing.assert_allclose(radii, 1.0, rtol=1e-9)
    else:
        assert 0.01 < np.max(np.abs(radii - 1.0)) < 0.06
    assert rms_wavefront_waves(state, rest) < 1e-6


@pytest.mark.parametrize("arrangement", ["Z", "U"])
@pytest.mark.parametrize("rfl1_mm, rfl2_mm", [(50.8, 50.8), (50.8, 101.6), (101.6, 50.8)])
def test_near_the_axis_the_slopes_are_scaled_by_rfl1_over_rfl2(arrangement, rfl1_mm, rfl2_mm):
    """As the lens relay's: a slope tan(a) reaches the second scanner as -(RFL1/RFL2) tan(a).
    At 0.1 degrees the U is 3e-6 off it (the Z of identical OAPs 1e-11)."""
    state = relay_state(0.1, arrangement=arrangement, rfl1_mm=rfl1_mm, rfl2_mm=rfl2_mm)
    light = field_at(state, 0.1)
    _at, before = rays_at_second_scanner(state, [light], np.zeros(1), np.zeros(1))
    expected = -(rfl1_mm / rfl2_mm) * math.tan(math.radians(0.1))
    assert before["L"][0, 0] / before["N"][0, 0] == pytest.approx(expected, rel=1e-5)
    results = {
        result.name: result.value
        for result in oap_scanner_relay.results(state.instruments[1].inputs)
    }
    assert results["beam_magnification"] == pytest.approx(rfl2_mm / rfl1_mm)
    assert results["scan_angle_at_second_mirror_deg"] == pytest.approx(
        math.degrees(math.atan(-expected))
    )


def test_identical_oaps_in_a_z_keep_the_slope_scaling_far_off_the_axis():
    """The Z of two identical OAPs is symmetric about the focus: the slope is -tan(a) to 1e-5
    even at 8 degrees, where the U is 2 % off."""
    for arrangement, tolerance in (("Z", 1e-5), ("U", None)):
        state = relay_state(8.0, arrangement=arrangement)
        _at, before = rays_at_second_scanner(
            state, [field_at(state, 8.0)], np.zeros(1), np.zeros(1)
        )
        slope = before["L"][0, 0] / before["N"][0, 0]
        if tolerance:
            assert slope == pytest.approx(-math.tan(math.radians(8.0)), rel=tolerance)
        else:
            assert abs(slope / -math.tan(math.radians(8.0)) - 1.0) > 0.01


def test_scanned_the_z_walks_the_beam_as_the_cube_of_the_angle_and_the_u_as_its_square():
    """The walk on the second scanner (the ideal lens relay has none, ``test_scanner_relay``).
    The Z cancels the second-order term; the numbers at 4 degrees are those proposed for Zemax."""
    walks = {
        arrangement: [
            walk_mm(relay_state(angle, arrangement=arrangement), angle) for angle in (0.5, 1.0, 4.0)
        ]
        for arrangement in ("Z", "U")
    }
    assert walks["Z"][1] / walks["Z"][0] == pytest.approx(8.0, rel=0.02)
    assert walks["U"][1] / walks["U"][0] == pytest.approx(4.0, rel=0.02)
    assert walks["Z"][2] == pytest.approx(0.035765, rel=1e-4)
    assert walks["U"][2] == pytest.approx(0.252539, rel=1e-4)
    for z_walk, u_walk in zip(walks["Z"], walks["U"]):
        assert z_walk < u_walk


def test_scanned_the_z_wavefront_grows_as_the_square_of_the_angle_and_the_u_linearly():
    """The Z of identical OAPs cancels the aberrations linear in the scan angle (coma and
    linear astigmatism); the U doubles them. A 5 mm beam is diffraction limited (0.072 waves)
    to about 2 degrees in the Z, and not at 0.5 degrees in the U."""
    rms = {}
    for arrangement in ("Z", "U"):
        rms[arrangement] = []
        for angle in (0.5, 1.0, 4.0):
            state = relay_state(angle, arrangement=arrangement)
            rms[arrangement].append(rms_wavefront_waves(state, field_at(state, angle)))
    assert rms["Z"][1] / rms["Z"][0] == pytest.approx(4.0, rel=0.02)
    assert rms["U"][1] / rms["U"][0] == pytest.approx(2.0, rel=0.02)
    assert rms["Z"][2] == pytest.approx(0.3217, rel=1e-3)
    assert rms["U"][2] == pytest.approx(6.296, rel=1e-3)
    assert rms["Z"][1] < 0.072 < rms["U"][0]


def test_the_z_bends_the_scan_line_as_the_square_of_the_angle_and_the_u_does_not():
    """Scanner 1 scans across the OAPs' plane (x); the Z sends the beam out with a slope in
    that plane (y) of 0.14, 0.56 and 2.3 degrees at 2, 4 and 8 degrees: a bow, as the square
    of the angle. The U of identical OAPs has none."""
    bows_deg = []
    for angle in (2.0, 4.0, 8.0):
        for arrangement in ("Z", "U"):
            state = relay_state(angle, arrangement=arrangement)
            _at, before = rays_at_second_scanner(
                state, [field_at(state, angle)], np.zeros(1), np.zeros(1)
            )
            bow_deg = math.degrees(math.atan(before["M"][0, 0] / before["N"][0, 0]))
            if arrangement == "Z":
                bows_deg.append(bow_deg)
            else:
                assert bow_deg == pytest.approx(0.0, abs=1e-9)
    assert bows_deg == pytest.approx([0.13991, 0.56307, 2.30822], rel=1e-4)
    assert bows_deg[1] / bows_deg[0] == pytest.approx(4.0, rel=0.02)


@pytest.mark.parametrize("rfl1_mm, rfl2_mm", [(50.8, 101.6), (101.6, 50.8)])
def test_the_z_cancels_the_linear_aberrations_with_unequal_focal_lengths(rfl1_mm, rfl2_mm):
    """With the same off-axis angle, the Z's wavefront error grows as the square of the scan
    angle even with RFL1 != RFL2 (the U's linearly); the walk then grows as the square."""
    rms = {}
    for arrangement in ("Z", "U"):
        rms[arrangement] = []
        for angle in (0.5, 1.0):
            state = relay_state(
                angle,
                arrangement=arrangement,
                rfl1_mm=rfl1_mm,
                rfl2_mm=rfl2_mm,
                mirror_diameter_mm=15.0,
            )
            rms[arrangement].append(rms_wavefront_waves(state, field_at(state, angle)))
    assert rms["Z"][1] / rms["Z"][0] == pytest.approx(4.0, rel=0.02)
    assert rms["U"][1] / rms["U"][0] == pytest.approx(2.0, rel=0.02)
    walks = [
        walk_mm(relay_state(angle, rfl1_mm=rfl1_mm, rfl2_mm=rfl2_mm), angle) for angle in (0.5, 1.0)
    ]
    assert walks[1] / walks[0] == pytest.approx(4.0, rel=0.02)


@pytest.mark.parametrize("arrangement", ["Z", "U"])
def test_no_chromatic_shift(arrangement):
    """Mirrors have no dispersion: at 550 and 1000 nm the walk is the same and so is the
    wavefront error in mm (in waves it scales as 1 / wavelength)."""
    state = relay_state(4.0, arrangement=arrangement)
    light = field_at(state, 4.0)
    walks, paths_mm = [], []
    for wavelength_nm in (550.0, 1000.0):
        coloured = replace(light, wavelength_nm=wavelength_nm)
        at, _before = rays_at_second_scanner(state, [coloured], np.zeros(1), np.zeros(1))
        walks.append((at["x"][0, 0], at["y"][0, 0]))
        paths_mm.append(rms_wavefront_waves(state, coloured) * wavelength_nm * 1e-6)
    assert walks[0] == pytest.approx(walks[1], abs=1e-12)
    assert paths_mm[0] == pytest.approx(paths_mm[1], rel=1e-9)


# ------------------------------------------------------------------ layout and results


@pytest.mark.parametrize("arrangement, second_turn_deg", [("Z", 90.0), ("U", 270.0)])
def test_it_is_two_oaps_where_the_lenses_of_a_4f_relay_would_be(arrangement, second_turn_deg):
    state = relay_state(arrangement=arrangement, rfl1_mm=50.8, rfl2_mm=101.6)
    first, oap_1, oap_2, second = state.elements
    assert all(isinstance(element, PlacedMirror) for element in state.elements)
    assert first.scan is not None and second.scan is not None
    assert [oap_1.z - first.z, oap_2.z - oap_1.z, second.z - oap_2.z] == pytest.approx(
        [50.8, 152.4, 101.6]
    )
    assert (oap_1.is_off_axis, oap_1.collimates, oap_2.collimates) == (True, False, True)
    assert (oap_1.off_axis_deg, oap_2.off_axis_deg) == (90.0, 90.0)
    assert (oap_1.focal_length_mm, oap_2.focal_length_mm) == pytest.approx((50.8, 101.6))
    assert oap_1.diameter_mm == oap_2.diameter_mm == 25.4
    assert (oap_1.turn_deg, oap_2.turn_deg) == (90.0, second_turn_deg)

    # The light between the OAPs and the scanners: on in a Z, back in a U.
    legs = fold_path.legs(state)
    towards_oap_1, beyond_oap_2 = legs[1].frame[:, 2], legs[3].frame[:, 2]
    sign = 1.0 if arrangement == "Z" else -1.0
    np.testing.assert_allclose(beyond_oap_2, sign * towards_oap_1, atol=1e-12)

    results = {
        result.name: result.value
        for result in oap_scanner_relay.results(state.instruments[1].inputs)
    }
    assert results["length_mm"] == pytest.approx(304.8)
    assert results["parent_focal_length_1_mm"] == pytest.approx(25.4)
    assert results["parent_focal_length_2_mm"] == pytest.approx(50.8)
    # Twice the chief ray's reach on OAP 1 (a little under RFL1 tan(4 deg), the face curving
    # up to meet it; test_oap_scanner_relay_paper traces it) + 12 mm x 2, the beam on OAP 2.
    reach_mm = oap_scanner_relay.chief_ray_offset_mm(state.instruments[1].inputs)
    assert 3.54 < reach_mm < 50.8 * math.tan(math.radians(4.0))
    assert results["oap_diameter_needed_mm"] == pytest.approx(2.0 * reach_mm + 24.0)
    # The second scanner follows the beam: RFL2/RFL1 = 2 times the first (#408).
    assert (first.diameter_mm, second.diameter_mm) == (12.0, 24.0)
    assert results["mirror_2_diameter_mm"] == 24.0


def test_an_oap_too_small_for_the_scan_is_a_warning():
    """ "OAP ⌀ needed" larger than the OAPs warns (#408), and the relay's trace of the bench's
    beams names the OAP that loses their rim; with OAPs large enough, neither."""
    state = relay_state(angle_deg=8.0, oap_diameter_mm=12.0)
    results = instruments.instrument_results(state, 0)
    assert results[0].text() == "OAP ⌀ needed = 26.14 mm, more than its 12 mm"
    warnings = [result.text() for result in results if result.warning]
    assert "OAP 1 clips the beam" in warnings
    assert "OAP 1 clips the beam" in instruments.describe(state, 1)

    state = relay_state(angle_deg=8.0, oap_diameter_mm=50.8)  # 26.1 mm needed
    assert not any(result.warning for result in instruments.instrument_results(state, 0))


def test_its_defaults_are_a_thorlabs_pair_as_a_parabolic_scan_engine():
    """Two MPD269 (RFL 152.4 mm, 2 in. across) with the scanners at their foci, in a U."""
    inputs = oap_scanner_relay.KIND.default_inputs()
    assert (inputs["rfl1_mm"], inputs["rfl2_mm"], inputs["off_axis_deg"]) == (152.4, 152.4, 90.0)
    assert (inputs["oap_diameter_mm"], inputs["arrangement"]) == (50.8, "U")
    assert inputs["layout"] == oap_scanner_relay.AT_FOCI


def test_a_rebuild_changes_the_arrangement_and_the_layout_in_place():
    model = OpticalModel(empty=True)
    model.add_instrument(RELAY)
    front_z = model.state.elements[0].z
    _first, oap_1, oap_2, _second = model.state.elements
    assert (oap_1.collimates, oap_2.collimates, oap_2.turn_deg) == (True, False, 270.0)
    model.set_instrument_inputs(0, {"arrangement": "Z", "rfl2_mm": 76.2, "layout": "on_axes"})
    first, oap_1, oap_2, second = model.state.elements
    assert first.z == front_z
    assert oap_2.turn_deg == 90.0 and oap_2.focal_length_mm == pytest.approx(76.2)
    assert (oap_1.collimates, oap_2.collimates) == (False, True)
    assert second.z - first.z == pytest.approx(2.0 * (152.4 + 76.2))


def test_a_file_saved_before_the_layout_input_opens_with_the_scanners_on_the_axes():
    """Files saved before the PSE (#367) hold the relay with the scanners on the axes and no
    "layout": it opens as that (``InputSpec.when_absent``), not as the new default, and a
    rebuild leaves its elements as they were."""
    state = relay_state()
    data = project_to_dict(state)
    (entry,) = data["instruments"]
    del entry["inputs"]["layout"]
    opened = project_from_dict(data)
    assert opened.instruments[1].inputs["layout"] == oap_scanner_relay.ON_AXES
    assert opened.elements == state.elements
    model = OpticalModel(empty=True)
    model.state = opened
    model.set_instrument_inputs(0, {"oap_diameter_mm": 25.4})  # a rebuild, changing nothing
    assert model.state.elements[1].collimates is False  # OAP 1 focuses: on the axes
    assert [element.z for element in model.state.elements] == [
        element.z for element in state.elements
    ]
    spec = oap_scanner_relay.KIND.input_spec("layout")
    assert spec.may_be_absent and spec.default == oap_scanner_relay.AT_FOCI


def test_the_pse_layout_and_its_results():
    """Scanners at the foci: OAP 1 collimates (its focus on the first scanner) and OAP 2
    focuses (on the second), at the same places as on the axes. The OAPs need twice the
    farthest a chief ray meets OAP 1 from its middle (2 RFL1 sin(a / 2) across the OAPs'
    plane, for 90 degree OAPs) and the beam; an OAP smaller warns."""
    state = relay_state(layout=oap_scanner_relay.AT_FOCI, arrangement="U", rfl2_mm=101.6)
    first, oap_1, oap_2, second = state.elements
    assert (oap_1.collimates, oap_2.collimates) == (True, False)
    assert (oap_1.turn_deg, oap_2.turn_deg) == (90.0, 270.0)
    assert [oap_1.z - first.z, oap_2.z - oap_1.z, second.z - oap_2.z] == pytest.approx(
        [50.8, 152.4, 101.6]
    )
    results = {result.name: result for result in instruments.instrument_results(state, 0)}
    needed_mm = 2.0 * 2.0 * 50.8 * math.sin(math.radians(2.0)) + 12.0 * 2.0
    assert results["oap_diameter_needed_mm"].value == pytest.approx(needed_mm)
    assert results["oap_diameter_needed_mm"].warning  # 31.1 mm, more than 25.4
