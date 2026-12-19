"""Physics checks of a scanning mirror part way along the path (#375, ``scanner_optiland``).

The unfolded trace is checked against an independent reflection off the turned face in 3D, then
unfolded through the face at rest; against the fold mirror it is at rest; in an ideal 4f relay
(no walk at the conjugate, slope scaled by f1/f2); against a hand formula for the walk a pivot
behind the face gives; and for the optical path: a perfect lens behind a scanner has no
wavefront error at any angle, and a scanned beam is the same as a beam tilted about the mirror.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from raycrafter.core import fold_mirrors, placement
from raycrafter.core.field_launch import (
    local_z,
    pupil_points,
)
from raycrafter.core.optic_builder import build_optic
from raycrafter.core.ray_launch import (
    join_rays,
    launch_fields,
    trace_rays,
)
from raycrafter.core.state import BeamField, MirrorScan, OpticalState
from raycrafter.core.wavefront import trace_wavefronts

MIRROR_Z = 60.0
IMAGE_Z = 200.0


def _bench(
    turn_deg: float = 90.0, incidence_deg: float = 45.0, depth_mm: float = 0.0
) -> tuple[OpticalState, str]:
    """A bench holding one scanning mirror and nothing else, with its id."""
    mirror = fold_mirrors.make_mirror(
        MIRROR_Z, turn_deg=turn_deg, incidence_deg=incidence_deg, diameter_mm=40.0
    )
    mirror.scan = MirrorScan(10.0, 3, depth_mm)
    return OpticalState(elements=[mirror], image_z=IMAGE_Z, source_gap_locked=False), (
        mirror.element_id
    )


def _traced(state: OpticalState, lights: list[BeamField], pupil_x, pupil_y):
    """The launched rays' start points and directions, and the traced rays."""
    optic = build_optic(state)
    rays = join_rays(launch_fields(state, lights, optic, pupil_x, pupil_y))
    start = np.column_stack([np.array(getattr(rays, name), dtype=float) for name in "xyz"])
    heading = np.column_stack([np.array(getattr(rays, name), dtype=float) for name in "LMN"])
    trace_rays(optic, rays)
    return optic, start, heading, rays


def _reflected_and_unfolded(mirror, angle_deg, depth_mm, origin_z, start, heading, image_z):
    """An independent reflection off the turned face, unfolded through the face at rest, carried
    to the plane ``image_z``: points, directions and optical paths from the start."""
    axes = fold_mirrors.face_axes(mirror)
    across, normal = axes[:, 0], axes[:, 2]
    centre = np.array([0.0, 0.0, origin_z])
    pivot = centre + depth_mm * normal
    phi = math.radians(0.5 * angle_deg)
    # Rodrigues: the normal turned by phi about the line across the tilt.
    turned = (
        normal * math.cos(phi)
        + np.cross(across, normal) * math.sin(phi)
        + across * np.dot(across, normal) * (1.0 - math.cos(phi))
    )
    on_turned_face = pivot + (
        (centre - pivot) * math.cos(phi)
        + np.cross(across, centre - pivot) * math.sin(phi)
        + across * np.dot(across, centre - pivot) * (1.0 - math.cos(phi))
    )
    step = ((on_turned_face - start) @ turned) / (heading @ turned)
    hit = start + step[:, None] * heading
    reflected = heading - 2.0 * (heading @ turned)[:, None] * turned[None, :]

    def unfold(points):
        return points - 2.0 * ((points - centre) @ normal)[:, None] * normal[None, :]

    point, direction = unfold(hit), reflected - 2.0 * (reflected @ normal)[:, None] * normal
    onward = (image_z - point[:, 2]) / direction[:, 2]
    return point + onward[:, None] * direction, direction, step + onward


@pytest.mark.parametrize("turn_deg", [0.0, 90.0, 180.0, 270.0, 45.0])
@pytest.mark.parametrize("incidence_deg", [45.0, 30.0])
@pytest.mark.parametrize("depth_mm", [0.0, 3.0, 10.0])
def test_trace_matches_a_vector_reflection(turn_deg, incidence_deg, depth_mm):
    """Points, directions and optical paths at the image equal those of the turned mirror
    worked out separately, for beams on and off the axis."""
    state, element_id = _bench(turn_deg, incidence_deg, depth_mm)
    mirror = state.elements[0]
    pupil_x, pupil_y = pupil_points("hexapolar", 19)
    for angle_deg in (-7.0, 3.0):
        beam = BeamField(
            diameter_mm=6.0,
            angle_deg=1.0,
            angle_x_deg=-0.5,
            offset_mm=1.0,
            scan_angles_deg=(angle_deg,),
        )
        optic, start, heading, rays = _traced(state, [beam], pupil_x, pupil_y)
        origin_z = local_z(state, optic, MIRROR_Z)
        image_z = local_z(state, optic, IMAGE_Z)
        point, direction, path = _reflected_and_unfolded(
            mirror, angle_deg, depth_mm, origin_z, start, heading, image_z
        )
        traced = np.column_stack([np.array(getattr(rays, n), dtype=float) for n in "xyz"])
        traced_direction = np.column_stack([np.array(getattr(rays, n), dtype=float) for n in "LMN"])
        np.testing.assert_allclose(traced, point, atol=1e-10)
        np.testing.assert_allclose(traced_direction, direction, atol=1e-13)
        np.testing.assert_allclose(np.array(rays.opd, dtype=float), path, atol=1e-10)


@pytest.mark.parametrize("turn_deg", [90.0, 0.0, 45.0])
@pytest.mark.parametrize("depth_mm", [0.0, 6.0])
def test_the_drawn_turned_face_is_the_one_traced(turn_deg, depth_mm):
    """#388: the face the drawings show at the ends of the scan (``fold_mirrors.turned_face``
    and ``swing_rims``) is the face the trace reflects off: rays reflected off the drawn face
    and unfolded through the face at rest land where the traced rays do."""
    state, _element_id = _bench(turn_deg, depth_mm=depth_mm)
    mirror = state.elements[0]
    rest_rim = fold_mirrors.rim_points(mirror)
    rims = fold_mirrors.swing_rims(mirror)
    assert len(rims) == 2
    pupil_x, pupil_y = pupil_points("hexapolar", 19)
    for angle_deg, rim in zip((-10.0, 10.0), rims, strict=True):
        rotation, pivot = fold_mirrors.turned_face(mirror, angle_deg)
        np.testing.assert_allclose(rim, (rest_rim - pivot) @ rotation.T + pivot, atol=1e-12)
        beam = BeamField(diameter_mm=6.0, offset_mm=1.0, scan_angles_deg=(angle_deg,))
        optic, start, heading, rays = _traced(state, [beam], pupil_x, pupil_y)
        # The drawn face in the optic's frame (its z differs from the bench's by a shift).
        shift = np.array([0.0, 0.0, local_z(state, optic, MIRROR_Z) - MIRROR_Z])
        normal = fold_mirrors.face_axes(mirror)[:, 2]
        turned_normal = rotation @ normal
        on_face = rim[0] + shift
        step = ((on_face - start) @ turned_normal) / (heading @ turned_normal)
        hit = start + step[:, None] * heading
        reflected = heading - 2.0 * (heading @ turned_normal)[:, None] * turned_normal
        centre = np.array([0.0, 0.0, MIRROR_Z]) + shift
        point = hit - 2.0 * ((hit - centre) @ normal)[:, None] * normal
        direction = reflected - 2.0 * (reflected @ normal)[:, None] * normal
        image_z = local_z(state, optic, IMAGE_Z)
        landed = point + ((image_z - point[:, 2]) / direction[:, 2])[:, None] * direction
        traced = np.column_stack([np.array(getattr(rays, n), dtype=float) for n in "xyz"])
        np.testing.assert_allclose(traced, landed, atol=1e-9)
    state.elements[0].scan = None
    assert fold_mirrors.swing_rims(state.elements[0]) == []


def test_positive_angle_turns_the_light_the_mirrors_way():
    """A positive optical angle turns the light towards the mirror's turn direction, by that
    angle."""
    for turn_deg, (along_x, along_y) in ((90.0, (0, 1)), (0.0, (1, 0)), (270.0, (0, -1))):
        state, element_id = _bench(turn_deg)
        beam = BeamField(diameter_mm=2.0, scan_angles_deg=(4.0,))
        _optic, _start, _heading, rays = _traced(state, [beam], np.zeros(1), np.zeros(1))
        sine = math.sin(math.radians(4.0))
        assert float(rays.L[0]) == pytest.approx(along_x * sine, abs=1e-14)
        assert float(rays.M[0]) == pytest.approx(along_y * sine, abs=1e-14)


def test_at_rest_it_is_the_fold_mirror_bit_for_bit():
    """With no scan angle, a scanning mirror traces exactly as the fold mirror does."""
    pupil_x, pupil_y = pupil_points("hexapolar", 37)
    beam = BeamField(diameter_mm=30.0, angle_deg=3.0)  # its rim is cut by the outline
    traced = []
    for scanning in (False, True):
        state, _element_id = _bench(depth_mm=5.0)
        if not scanning:
            state.elements[0].scan = None
        _optic, _start, _heading, rays = _traced(state, [beam], pupil_x, pupil_y)
        traced.append([np.array(getattr(rays, n), dtype=float) for n in "xyzLMNi"] + [rays.opd])
    for scanning_values, fold_values in zip(*traced, strict=True):
        assert np.array_equal(scanning_values, fold_values)


def test_the_outline_clips_at_the_turned_face():
    """A ray just inside the face at rest is blocked once the face turns away under it: the
    outline is that of the turned face."""
    state, element_id = _bench(depth_mm=0.0)
    mirror = state.elements[0]
    mirror.diameter_mm = 10.0  # the ellipse is 10 mm across and 14.1 mm along the tilt
    # A ray 4.9 mm above the axis meets the face at rest 6.93 mm along the tilt, inside it.
    # Turned, the same ray meets the face further along, beyond its edge.
    rays_in = [
        BeamField(diameter_mm=0.001, offset_mm=4.9, scan_angles_deg=angles)
        for angles in ((), (10.0,))
    ]
    _optic, _start, _heading, rays = _traced(state, rays_in, np.zeros(1), np.zeros(1))
    assert float(rays.i[0]) > 0.0 and float(rays.i[1]) == 0.0


def _relay(f1_mm: float, f2_mm: float, depth_mm: float = 0.0) -> tuple[OpticalState, str]:
    """A scanner, then an ideal 4f relay imaging it onto the image plane."""
    mirror = fold_mirrors.make_mirror(50.0, diameter_mm=40.0)
    mirror.scan = MirrorScan(10.0, 3, depth_mm)
    first = placement.make_paraxial_lens(f1_mm, z=50.0 + f1_mm, diameter_mm=200.0)
    second = placement.make_paraxial_lens(f2_mm, z=50.0 + 2 * f1_mm + f2_mm, diameter_mm=200.0)
    state = OpticalState(
        elements=[mirror, first, second],
        image_z=50.0 + 2 * (f1_mm + f2_mm),
        source_gap_locked=False,
    )
    return state, mirror.element_id


@pytest.mark.parametrize(("f1_mm", "f2_mm"), [(50.0, 50.0), (100.0, 50.0)])
def test_4f_relay_beam_does_not_walk_and_its_angle_scales(f1_mm, f2_mm):
    """In an ideal 4f relay the beam's centre stays on the axis at the scanner's image at every
    angle, and the angle there is scaled by f1/f2 (and reversed)."""
    state, element_id = _relay(f1_mm, f2_mm)
    for angle_deg in (-5.0, 2.0, 5.0):
        beam = BeamField(diameter_mm=4.0, scan_angles_deg=(angle_deg,))
        _optic, _start, _heading, rays = _traced(state, [beam], np.zeros(1), np.zeros(1))
        assert abs(float(rays.y[0])) < 1e-12
        slope = float(rays.M[0] / rays.N[0])
        assert slope == pytest.approx(-math.tan(math.radians(angle_deg)) * f1_mm / f2_mm, rel=1e-12)


@pytest.mark.parametrize("angle_deg", [4.0, 10.0])
def test_pivot_behind_the_face_walks_the_beam_as_the_hand_formula(angle_deg):
    """A pivot t behind a 45-degree face moves the face as it turns by phi (half the optical
    angle): the axial ray meets it s = t (1 - cos phi) / cos(45 + phi) further on, and its image
    in a unit 4f relay is s from the axis (the reflected ray leaves s along the fold, unfolded
    across the axis)."""
    depth_mm = 3.0
    state, element_id = _relay(50.0, 50.0, depth_mm)
    beam = BeamField(diameter_mm=4.0, scan_angles_deg=(angle_deg,))
    _optic, _start, _heading, rays = _traced(state, [beam], np.zeros(1), np.zeros(1))
    phi = math.radians(0.5 * angle_deg)
    walk_mm = depth_mm * (1.0 - math.cos(phi)) / math.cos(math.radians(45.0) + phi)
    assert abs(float(rays.y[0])) == pytest.approx(walk_mm, rel=1e-9)
    # 2.7 um at 2 degrees and 17.8 um at 5 degrees of the mirror (stage 0: 2.5 and 15).
    assert abs(float(rays.y[0])) < 0.02


def _focused(angle_deg: float, scanned: bool) -> tuple[OpticalState, BeamField]:
    """A collimated beam turned by a scanner (or tilted as if, about the same point) and
    focused by an ideal lens."""
    state, element_id = _bench()
    lens = placement.make_paraxial_lens(100.0, z=110.0, diameter_mm=200.0)
    state.elements.append(lens)
    state.image_z = 210.0
    if scanned:
        beam = BeamField(diameter_mm=8.0, scan_angles_deg=(angle_deg,))
    else:
        state.elements[0].scan = None
        beam = BeamField(
            diameter_mm=8.0,
            angle_deg=angle_deg,
            round_across_beam=True,  # the turned beam stays round across itself
            offset_mm=-(MIRROR_Z - state.source_z) * math.tan(math.radians(angle_deg)),
        )
    return state, beam


@pytest.mark.parametrize("angle_deg", [-6.0, 0.0, 3.0, 8.0])
def test_a_perfect_lens_behind_a_scanner_has_no_wavefront_error(angle_deg):
    """The optical path after the turned mirror is right: an ideal lens focuses the scanned
    beam with no wavefront error at every angle."""
    state, beam = _focused(angle_deg, scanned=True)
    (wave,) = trace_wavefronts(state, [beam], 17)
    assert wave.rms_waves < 1e-6


@pytest.mark.parametrize("angle_deg", [-6.0, 4.0])
def test_scanned_beam_is_the_beam_tilted_about_the_mirror(angle_deg):
    """A beam turned by a scanner with its pivot on the face is the same light as a beam
    launched at that angle through the mirror's centre: the same spot and wavefront."""
    scanned_state, scanned = _focused(angle_deg, scanned=True)
    tilted_state, tilted = _focused(angle_deg, scanned=False)
    (scanned_wave,) = trace_wavefronts(scanned_state, [scanned], 17)
    (tilted_wave,) = trace_wavefronts(tilted_state, [tilted], 17)
    np.testing.assert_allclose(scanned_wave.image_mm, tilted_wave.image_mm, atol=1e-10)
    np.testing.assert_allclose(scanned_wave.phase_mm, tilted_wave.phase_mm, atol=1e-10)


def test_joined_fields_trace_as_each_alone():
    """Fields at different scan angles traced together give each field's own rays."""
    state, element_id = _relay(50.0, 50.0, depth_mm=2.0)
    lights = [BeamField(diameter_mm=4.0, scan_angles_deg=(angle,)) for angle in (-5, 0, 5)]
    pupil_x, pupil_y = pupil_points("hexapolar", 7)
    _optic, _start, _heading, together = _traced(state, lights, pupil_x, pupil_y)
    for number, light in enumerate(lights):
        _optic, _start, _heading, alone = _traced(state, [light], pupil_x, pupil_y)
        own = slice(number * pupil_x.size, (number + 1) * pupil_x.size)
        for name in "xyzLMN":
            assert np.array_equal(
                np.array(getattr(together, name))[own], np.array(getattr(alone, name))
            )
