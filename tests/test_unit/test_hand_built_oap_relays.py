"""The parabolic scan engine (PSE) and the Z relay built by hand from catalogue parts (#495, stage
3 of #483), as a user would, and held against the OAP scanner relay instrument (#367).

The benches here are made only through the model's public editing calls (``make_mirror`` with a
catalogue part number, ``insert_element``, ``insert_scanner``, ``set_mirror_scan``, scan pattern,
fields), never through ``oap_scanner_relay.build``:

- Two Thorlabs MPD249-P01 (90 degrees, RFL 101.6 mm, parent focal length 50.8 mm, 2 in. across)
  and two plain scanning mirrors (pivot on the face, 7 mm ellipses, as the instrument's) are the
  instrument's relay part for part, with the same chief-ray misses and the same RMS wavefront:
  the PSE (scanners at the OAPs' foci, a U) and the Z on the axes.
- The same with the catalogue's real galvos, a QS7X-AG in front and a QS7Y-AG behind, whose
  mirrors turn about an axis 0.5 mm behind the face. Each is placed with its face where the
  plain mirror was, the way ``insert_scanner`` does it. A pivot behind the face moves the beam
  only in second order, so the chief rays still meet the second scanner to a few micrometres
  (``test_a_real_galvo_barely_moves_the_chief_rays``) and the PSE is as good as with plain
  mirrors. Putting the pivot rather than the face on the focus is *worse*
  (``test_the_face_not_the_pivot_belongs_on_the_focus``).
- The example ``parabolic_scan_engine_catalogue`` is the PSE of this kind.

The light is the paper's (``test_oap_scanner_relay_paper``): 5 mm beams at 790 nm, 40 mm in
front of the first scanner, a 25-point grid of +/-10 degrees optical (5 angles each), and a 20 mm
back aperture 15 mm behind the second scanner.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from raycrafter.core import examples
from raycrafter.core import oap_scanner_relay as relay
from raycrafter.core.model import OpticalModel
from raycrafter.core.optic_builder import build_optic
from raycrafter.core.ray_launch import join_rays, launch_fields_reporting, trace_rays
from raycrafter.core.state import OpticalState, PlacedMirror
from raycrafter.core.wavefront import trace_wavefronts
from tests.test_unit.test_oap_scanner_relay_paper import (
    DIFFRACTION_LIMIT_WAVES,
    SECOND_SCANNER,
    WAVEFRONT_SAMPLES,
    example_with,
    field_at,
    misses_mm,
)

PART = "MPD249-P01"
RFL_MM = 101.6
FIRST_SCANNER_Z_MM = 60.0
MIRROR_MM = 7.0  # the instrument's scanning mirrors (the paper example's)
SCAN_DEG = 10.0
PIVOT_DEPTH_MM = 0.5  # QS7X-AG and QS7Y-AG
GALVOS = ("QS7X-AG", "QS7Y-AG")

# (layout, arrangement): the PSE, and the Z of the paper's Fig. 4a.
PSE = (relay.AT_FOCI, "U")
Z_RELAY = (relay.ON_AXES, "Z")


def hand_built(
    layout: str,
    arrangement: str,
    galvos: bool = False,
    first_face_shift_mm: float = 0.0,
    second_face_shift_mm: float = 0.0,
) -> OpticalState:
    """The relay put together from parts through the model, as a user would.

    Along the path (z, mm): scanner 1 at ``FIRST_SCANNER_Z_MM``, OAP 1 one RFL on, OAP 2 three,
    scanner 2 four (each face's middle is where the axis meets it; the OAP's parent focus is one
    RFL from its face's middle along the light). Which way each OAP turns the light sets the
    arrangement: both to +y (turn 90) is a Z, the second turned the other way (270) a U. In the
    PSE (``at_foci``) OAP 1 ``collimates``, OAP 2 does not; on the axes it is the other way
    round. The scanners are plain mirrors (7 mm, pivot depth 0) or the catalogue's galvos,
    scanner 1 turning about the light's own axis ("x", turn 0) and scanner 2 in the plane ("y",
    turn 90). ``..._face_shift_mm`` moves a scanner's face along the path from where it was.
    """
    model = OpticalModel(empty=True)
    at_foci = layout == relay.AT_FOCI
    second_turn_deg = 270.0 if arrangement == "U" else 90.0
    first_z = FIRST_SCANNER_Z_MM + first_face_shift_mm
    last_z = FIRST_SCANNER_Z_MM + 4.0 * RFL_MM + second_face_shift_mm
    if galvos:
        model.insert_scanner(GALVOS[0], first_z, rotation_deg=0.0)
    else:
        model.insert_element(model.make_mirror(first_z, turn_deg=0.0, diameter_mm=MIRROR_MM))
    model.insert_element(
        model.make_mirror(FIRST_SCANNER_Z_MM + RFL_MM, PART, turn_deg=90.0, collimates=at_foci)
    )
    model.insert_element(
        model.make_mirror(
            FIRST_SCANNER_Z_MM + 3.0 * RFL_MM,
            PART,
            turn_deg=second_turn_deg,
            collimates=not at_foci,
        )
    )
    if galvos:
        model.insert_scanner(GALVOS[1], last_z, rotation_deg=90.0)
    else:
        model.insert_element(model.make_mirror(last_z, turn_deg=90.0, diameter_mm=MIRROR_MM))
    for index in (0, 3):
        model.set_mirror_scan(
            index,
            True,
            max_angle_deg=SCAN_DEG,
            angle_count=5,
            **({} if galvos else {"pivot_depth_mm": 0.0}),
        )
    model.set_scan_pattern("grid")
    # A galvo's placing fits the beam to what it passes (7.6 mm here): the paper's is 5 mm.
    model.set_all_fields("diameter_mm", 5.0)
    model.set_all_fields("wavelength_nm", 790.0)
    model.set_source_gap_locked(False)
    model.set_source_z(FIRST_SCANNER_Z_MM - 40.0)
    aperture = model.make_aperture(last_z + 15.0, 20.0)
    model.insert_element(aperture)
    model.set_back_aperture(4)
    model.set_gap(4, 1.0)
    return model.state


def instrument_relay(layout: str, arrangement: str) -> OpticalState:
    """The instrument with the hand-built relay's parts (its example's light and scan)."""
    return example_with(
        layout=layout,
        arrangement=arrangement,
        rfl1_mm=RFL_MM,
        rfl2_mm=RFL_MM,
        oap_diameter_mm=50.8,
    )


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

    ``test_oap_scanner_relay_paper.misses_mm`` measures the point where the ray meets the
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


# ----------------------------------------------------------- the instrument, part for part


@pytest.mark.parametrize("layout, arrangement", [PSE, Z_RELAY])
def test_the_hand_built_relay_is_the_instruments_part_for_part(layout, arrangement):
    """Two MPD249-P01 and two plain scanning mirrors, put on the bench by hand, are the
    instrument's four mirrors (position, turn, which way round, radius of curvature, size,
    scan), and the instrument's scan points, chief-ray misses (nil in the PSE, 1.28 mm in the Z
    at its worst) and RMS wavefront errors (0.0069 waves in the PSE, up to 0.75 in the Z, whose
    outer points the 7 mm mirrors cut)."""
    by_hand, by_instrument = hand_built(layout, arrangement), instrument_relay(layout, arrangement)
    mirrors = [e for e in by_hand.elements if isinstance(e, PlacedMirror)]
    expected = [e for e in by_instrument.elements if isinstance(e, PlacedMirror)]
    assert len(mirrors) == len(expected) == 4
    for mine, theirs in zip(mirrors, expected):
        for name in (
            "z",
            "turn_deg",
            "collimates",
            "radius_mm",
            "conic",
            "off_axis_deg",
            "incidence_deg",
            "shape",
            "diameter_mm",
            "scan",
        ):
            assert getattr(mine, name) == pytest.approx(getattr(theirs, name)), name
    assert [m.oap_part is not None for m in mirrors] == [False, True, True, False]
    assert [light.scan_angles_deg for light in by_hand.fields] == [
        light.scan_angles_deg for light in by_instrument.fields
    ]
    assert len(by_hand.fields) == 25
    assert misses_mm(by_hand) == pytest.approx(misses_mm(by_instrument), abs=1e-9)
    assert arriving_miss_mm(by_hand) == pytest.approx(arriving_miss_mm(by_instrument), abs=1e-9)
    rms_by_hand, cut_by_hand = wavefronts(by_hand)
    rms_by_instrument, cut_by_instrument = wavefronts(by_instrument)
    assert rms_by_hand == pytest.approx(rms_by_instrument, abs=1e-6)
    assert cut_by_hand == cut_by_instrument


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


def test_the_hand_built_z_walks_as_the_instruments_does():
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


def test_the_catalogue_example_is_the_hand_built_pse_with_real_galvos():
    """``parabolic_scan_engine_catalogue``: the same four parts as the hand-built PSE with
    galvos, at the same places and turns (its parts named), the paper's light and scan, a back
    aperture, 25 scan points each 0.0069 waves, nothing cut."""
    state = examples.parabolic_scan_engine_catalogue()
    by_hand = hand_built(*PSE, galvos=True)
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
    assert sum(1 for e in state.elements if getattr(e, "is_back_aperture", False)) == 1
    assert [light.scan_angles_deg for light in state.fields] == [
        light.scan_angles_deg for light in by_hand.fields
    ]
    assert {(light.diameter_mm, light.wavelength_nm) for light in state.fields} == {(5.0, 790.0)}
    assert state.source_z == pytest.approx(FIRST_SCANNER_Z_MM - 40.0)
    rms, cut = wavefronts(state)
    assert not any(cut)
    assert rms == pytest.approx([0.00694] * 25, abs=1e-4)
    assert arriving_miss_mm(state).max() < 0.005
    assert examples.EXAMPLES["Parabolic scan engine (catalogue parts)"] is (
        examples.parabolic_scan_engine_catalogue
    )
