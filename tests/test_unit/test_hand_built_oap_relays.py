"""The parabolic scan engine (PSE) and the Z relay built by hand from catalogue parts (#495, stage
3 of #483), as a user would, checked against the paper and the chief rays.

The benches here are made only through the model's public editing calls (``hand_built`` in
``test_parabolic_scan_engine_paper``: ``make_mirror`` with a catalogue part number,
``insert_element``, ``insert_scanner``, ``set_mirror_scan``, scan pattern, fields):

- Two Thorlabs MPD249-P01 (90 degrees, RFL 101.6 mm, parent focal length 50.8 mm, 2 in. across)
  and two plain scanning mirrors (pivot on the face, 7 mm ellipses): the PSE (scanners at the
  OAPs' foci, a U), with every chief ray on the second pivot and 0.0069 waves RMS, and the Z on
  the axes, whose beam walks.
- The same with the catalogue's real galvos, a QS7X-AG in front and a QS7Y-AG behind, whose
  mirrors turn about an axis 0.5 mm behind the face. Each is placed with its face where the
  plain mirror was, the way ``insert_scanner`` does it. A pivot behind the face moves the beam
  only in second order, so the chief rays still meet the second scanner to a few micrometres
  (``test_a_real_galvo_barely_moves_the_chief_rays``) and the PSE is as good as with plain
  mirrors. Putting the pivot rather than the face on the focus is *worse*
  (``test_the_face_not_the_pivot_belongs_on_the_focus``).
- The example ``parabolic_scan_engine_catalogue`` is the PSE of this kind, with a scan lens.

The light is the paper's (``test_parabolic_scan_engine_paper``): 5 mm beams at 790 nm, 40 mm in
front of the first scanner, a 25-point grid of +/-10 degrees optical (5 angles each), and a 20 mm
back aperture 15 mm behind the second scanner.
"""

from __future__ import annotations

import copy
import math

import numpy as np
import pytest

from raycrafter.core import examples, key_planes
from raycrafter.core.optic_builder import build_optic
from raycrafter.core.ray_launch import join_rays, launch_fields_reporting, trace_rays
from raycrafter.core.state import BeamProfile, OpticalState, PlacedLens, PlacedMirror
from raycrafter.core.wavefront import trace_wavefronts
from tests.test_unit.test_parabolic_scan_engine_paper import (
    DIFFRACTION_LIMIT_WAVES,
    FIRST_SCANNER_Z_MM,
    PART,
    PSE,
    SECOND_SCANNER,
    WAVEFRONT_SAMPLES,
    Z_RELAY,
    field_at,
    hand_built,
    misses_mm,
)

PIVOT_DEPTH_MM = 0.5  # QS7X-AG and QS7Y-AG


def wavefronts(state: OpticalState) -> tuple[list[float], list[bool]]:
    """Each field's RMS wavefront error (waves; piston and tilt away) and whether some of its
    rays were cut (by an outline), over the whole scan."""
    waves = trace_wavefronts(state, state.fields, WAVEFRONT_SAMPLES)
    return (
        [wave.against_plane_wave().rms_waves for wave in waves],
        [bool(wave.some_rays_cut) for wave in waves],
    )


def traced(state: OpticalState) -> tuple[object, np.ndarray]:
    """The optic with every field's chief ray traced, and the surface after scanner 2."""
    optic = build_optic(state)
    launched, unaimable = launch_fields_reporting(
        state, state.fields, optic, np.zeros(1), np.zeros(1)
    )
    assert not unaimable
    trace_rays(optic, join_rays(launched))
    return optic, np.array(state.surface_range(SECOND_SCANNER))


def arriving_miss_mm(state: OpticalState) -> np.ndarray:
    """How far each field's chief ray, as it arrives at the second scanner, passes from where
    the field at rest meets that scanner's face (mm), square to the ray.

    ``test_parabolic_scan_engine_paper.misses_mm`` measures the point where the ray meets the
    *turned* face, which a scanner with its pivot off the face (and the Z's walk) puts off the
    arriving ray; this is the ray itself, from the surface before.
    """
    optic, (first_surface, _last) = traced(state)
    surfaces = optic.surfaces

    def column(names: str, index: int) -> np.ndarray:
        return np.column_stack([np.asarray(getattr(surfaces, n))[index] for n in names])

    rest = column("xyz", first_surface)[field_at(state, 0.0, 0.0)]
    before, heading = column("xyz", first_surface - 1), column("LMN", first_surface - 1)
    return np.linalg.norm(np.cross(rest - before, heading), axis=1)


def leaving_spread_mm(state: OpticalState) -> float:
    """How far the chief rays leaving the second scanner pass from the point nearest to them
    all (mm, the farthest): zero if they come from one point, as the scan lens wants."""
    optic, (_first, last_surface) = traced(state)
    surfaces = optic.surfaces
    points = np.column_stack([np.asarray(getattr(surfaces, n))[last_surface] for n in "xyz"])
    headings = np.column_stack([np.asarray(getattr(surfaces, n))[last_surface] for n in "LMN"])
    across = [np.eye(3) - np.outer(heading, heading) for heading in headings]
    nearest = np.linalg.solve(sum(across), sum(each @ point for each, point in zip(across, points)))
    return max(
        float(np.linalg.norm(each @ (nearest - point))) for each, point in zip(across, points)
    )


# ------------------------------------------------------------------ plain mirrors


def test_the_hand_built_pse_is_diffraction_limited_with_every_chief_ray_on_the_pivot():
    """The PSE of two MPD249-P01: every chief ray meets the second scanner's pivot to 1e-9 mm,
    and all 25 scan points have 0.0069 waves RMS (RFL 101.6 mm: a little less than the 0.0073
    of RFL 100), nothing cut."""
    state = hand_built(*PSE)
    assert np.max(misses_mm(state)) < 1e-9
    rms, cut = wavefronts(state)
    assert not any(cut)
    assert rms == pytest.approx([0.00694] * 25, abs=1e-4)
    assert max(rms) < DIFFRACTION_LIMIT_WAVES


def test_the_hand_built_z_walks():
    """The Z on the axes (Fig. 9): the chief ray misses the second pivot by 1.20 mm at 10 degrees
    of the first scanner, and by 0.139 mm at 5 (8.6 times less: about the cube of the angle)."""
    state = hand_built(*Z_RELAY)
    misses = arriving_miss_mm(state)
    assert misses[field_at(state, 10.0)] == pytest.approx(1.196, abs=0.002)
    assert misses[field_at(state, 5.0)] == pytest.approx(0.1386, abs=0.0005)
    assert misses[field_at(state, 0.0, 10.0)] < 1e-9  # the second scanner alone does not walk


# ------------------------------------------------------------------------ real galvos


def test_a_real_galvo_barely_moves_the_chief_rays():
    """The PSE with a QS7X-AG and a QS7Y-AG (pivots 0.5 mm behind the face), each face where
    the plain mirror's was: the chief rays meet the second scanner's face to 3 um (4.5 um by the
    turned face's measure) and leave it from a point to 2.3 um, over the whole scan, and the PSE
    is as good as with plain mirrors: 0.0069 waves RMS, nothing cut.

    Why. The beam meets the face where the pivot's axis does (the face's middle is the foot of
    the axis), so as the mirror turns by a half-angle phi that point moves only along the
    normal, by d (1 - cos phi) (d = 0.5 mm): 1.9 um at the largest scan (phi = 5 degrees), and
    the reflected ray with it by 2 d (1 - cos phi) sin 45 degrees = 2.7 um sideways. (Its
    move *along* the face, d sin phi = 44 um, is no change to a flat mirror's reflection.) The
    first scanner's shift reaches the second as an equal miss, as an off-focus source point of
    the paraboloid's would (two OAPs of one parent focal length), so scanner 1 alone makes 2.9
    um at 10 degrees optical, and 0.70 um at 5, 4.2 times less: the square of the angle. The
    second scanner's own shift (2.7 um) is a spread of the chief rays after it, not a miss
    of the ray arriving.
    """
    state = hand_built(*PSE, galvos=True)
    assert [m.scan.pivot_depth_mm for m in state.elements if getattr(m, "scan", None)] == [
        PIVOT_DEPTH_MM,
        PIVOT_DEPTH_MM,
    ]
    arriving = arriving_miss_mm(state)
    assert arriving.max() == pytest.approx(0.0029, abs=0.0002)
    assert misses_mm(state).max() == pytest.approx(0.0045, abs=0.0003)
    assert leaving_spread_mm(state) == pytest.approx(0.0023, abs=0.0002)

    def shift_um(half_angle_deg: float) -> float:
        """Sideways move of a reflected ray (um): 2 d (1 - cos phi) sin 45 degrees."""
        d_um = 1e3 * PIVOT_DEPTH_MM
        return 2.0 * d_um * (1.0 - math.cos(math.radians(half_angle_deg))) * math.sin(math.pi / 4)

    at_10, at_5 = arriving[field_at(state, 10.0)], arriving[field_at(state, 5.0)]
    assert 1e3 * at_10 == pytest.approx(shift_um(5.0), rel=0.1)  # 2.7 um by hand
    assert 1e3 * at_5 == pytest.approx(shift_um(2.5), rel=0.1)
    assert at_10 / at_5 == pytest.approx(4.2, abs=0.2)
    rms, cut = wavefronts(state)
    assert not any(cut)
    assert rms == pytest.approx([0.00694] * 25, abs=1e-4)
    assert max(rms) < DIFFRACTION_LIMIT_WAVES


def test_the_face_not_the_pivot_belongs_on_the_focus():
    """Where to put a galvo: its face's middle on the OAP's parent focus, as for a plain mirror.
    The tempting alternative, the pivot on the focus (the face 0.5 / cos 45 = 0.71 mm in front of
    it, the beam then passing the pivot's depth behind), is worse: moving one face by the
    pivot's depth along the path makes the chief rays miss the second scanner by that distance
    times tan(10 degrees) = 0.125 mm. Both faces moved together, which keeps the relay's
    geometry (they are an even number of RFL from each other), change nothing (4.3 um)."""
    one_face = 0.5 / math.cos(math.pi / 4)
    for first, second in ((one_face, 0.0), (0.0, one_face)):
        state = hand_built(
            *PSE, galvos=True, first_face_shift_mm=first, second_face_shift_mm=second
        )
        miss = max(arriving_miss_mm(state).max(), misses_mm(state).max())
        assert miss == pytest.approx(one_face * math.tan(math.radians(10.0)), rel=0.05)
    both = hand_built(
        *PSE, galvos=True, first_face_shift_mm=-one_face, second_face_shift_mm=-one_face
    )
    assert misses_mm(both).max() < 0.005


def test_real_galvos_in_the_z_walk_as_plain_mirrors_do():
    """In the Z the walk is the relay's (1.20 mm), not the galvos': they change it by 2 um.
    The QS7Y-AG is wider than the plain 7 mm mirror, so no ray of the scan is cut (the plain
    relay's 10 outer points are)."""
    plain, galvo = hand_built(*Z_RELAY), hand_built(*Z_RELAY, galvos=True)
    assert arriving_miss_mm(galvo).max() == pytest.approx(arriving_miss_mm(plain).max(), abs=0.003)
    assert leaving_spread_mm(galvo) == pytest.approx(0.9214, abs=0.001)
    assert any(wavefronts(plain)[1])
    assert not any(wavefronts(galvo)[1])


# ------------------------------------------------------------------------ the example


def test_the_catalogue_example_is_the_hand_built_pse_with_real_galvos_and_a_scan_lens():
    """``parabolic_scan_engine_catalogue``: the same four parts as the hand-built PSE with
    galvos, at the same places and turns (its parts named), the paper's light and scan; then a
    scan lens (Edmund 49390, flipped, as Rob placed it, 261222) with its front focal point on
    the second galvo, the back aperture, and the image plane at its focus. The second galvo
    sends the light to -y (Rob, 261222)."""
    state = examples.parabolic_scan_engine_catalogue()
    by_hand = hand_built(*PSE, galvos=True, scanner_turns_deg=(0.0, 270.0))  # Rob, 261222
    mirrors = [e for e in state.elements if isinstance(e, PlacedMirror)]
    expected = [e for e in by_hand.elements if isinstance(e, PlacedMirror)]
    for mine, theirs in zip(mirrors, expected):
        assert (mine.z, mine.turn_deg, mine.collimates) == pytest.approx(
            (theirs.z, theirs.turn_deg, theirs.collimates)
        )
        assert mine.oap_part == theirs.oap_part
        assert mine.scan == theirs.scan
    assert [m.label for m in mirrors] == ["QS7X-AG", "", "", "QS7Y-AG"]
    assert [m.oap_part.part_number for m in mirrors[1:3]] == [PART, PART]
    assert [light.scan_angles_deg for light in state.fields] == [
        light.scan_angles_deg for light in by_hand.fields
    ]
    assert {(light.diameter_mm, light.wavelength_nm) for light in state.fields} == {(5.0, 790.0)}
    assert state.source_z == pytest.approx(FIRST_SCANNER_Z_MM - 40.0)
    assert arriving_miss_mm(state).max() < 0.005

    lens = state.elements[-1]
    assert isinstance(lens, PlacedLens)
    assert (lens.part_number, lens.vendor, lens.flipped) == ("49390", "Edmund Optics", True)
    assert [e for e in state.elements if getattr(e, "is_back_aperture", False)] == [lens]
    front, rear = key_planes.focal_planes(state, (len(state.elements) - 1,))
    assert front.z_mm == pytest.approx(mirrors[-1].z)
    assert state.image_z == pytest.approx(rear.z_mm, abs=0.1)  # traced focus, near F′
    # The lens focuses the light, so the reference is the sphere about the image, not a plane.
    # Over an evenly lit beam: the example's Gaussian one is traced out to 1.5 times its radius.
    assert state.beam_profile == BeamProfile.GAUSSIAN
    state.beam_profile = BeamProfile.UNIFORM
    rms = [wave.rms_waves for wave in trace_wavefronts(state, state.fields, WAVEFRONT_SAMPLES)]
    assert rms[12] < 0.01  # on axis
    assert max(rms) == pytest.approx(0.869, abs=0.01)  # the scan's corners, the lens's field

    # The relay alone, to just behind the second galvo, is as the hand-built one.
    relay = copy.deepcopy(state)
    relay.elements = relay.elements[:4]
    relay.image_z = relay.elements[-1].z + 15.0
    rms, cut = wavefronts(relay)
    assert not any(cut)
    assert rms == pytest.approx([0.00694] * 25, abs=1e-4)
    assert (
        examples.EXAMPLES["Parabolic scan engine from catalogue parts"]
        is examples.parabolic_scan_engine_catalogue
    )
