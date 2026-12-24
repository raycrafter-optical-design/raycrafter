"""The two lens relays built by hand from catalogue parts (#483, stage 3), as a user would, and
held against ideal-lens relays of the same focal lengths (the scanner relay instrument they were
first held to, #366, was removed in #453).

The benches are made through the model's editing calls and the key planes' snapping
(``key_planes.snap``: each part dropped a little off, as dragging it near a plane does):

- **A close-coupled pair, a scan lens and a tube lens**: a Thorlabs GVS002 (mirrors 9.83 mm
  apart along the beam), an AC508-100-A (f 100 mm) with its front focal point on the pair's
  midpoint, an ACT508-300-A (f 300 mm, so 4f magnifying 3 times) and an aperture 25 mm across
  on the tube lens's back focal plane, where a microscope objective's back aperture goes. Two
  mirrors cannot both be imaged there, so each walks the beam by (the distance from its pivot
  to the plane the scan lens has its focal point on) x tan(angle) x the magnification: the
  d tan(a) M with the focal point on the second mirror
  (``test_with_the_focal_point_on_the_second_mirror_the_walk_is_d_tan_a_m``), half of
  that for each mirror with it on the midpoint. 2 in. lenses, because the scan's corner (f tan
  5 degrees = 8.7 mm on both axes) and the beam cut the rim of a 1 in. one.
- **A 4f relay between two single galvos** (a QS7X-AG, an AC254-075-A, an AC508-150-A and a
  QS10Y-AG): an ideal 4f relay with the lenses' real focal lengths. The beam does not walk
  on the second galvo, the slopes are scaled by f1/f2 and the beam by f2/f1, up to what the
  real lenses do (their distortion and the aberration of the pupil, which grow as the cube of
  the angle) and the galvos' pivots (which hardly matter).

Both relays have their second lens turned round (``flipped``): it takes the light from a
focus and sends it out collimated, so its curved face goes to the collimated side. The wrong
way round, the beam at rest has 0.102 waves RMS (the pair) and 0.019 (the relay) instead of
0.004 and 0.002.

The light is the parts' own: the beam a part passes at 5 degrees (``fit_beams_to_scanners``),
555 nm, the scan 5 degrees optical each way in 3 angles, the grid of 9 scan points.
"""

from __future__ import annotations

import copy
import math

import numpy as np
import pytest

from raycrafter.core import (
    assemblies,
    examples,
    key_planes,
    placement,
    scanner_parts,
    scanners,
)
from raycrafter.core.field_sweep import compute_back_aperture
from raycrafter.core.model import OpticalModel
from raycrafter.core.optic_builder import build_optic
from raycrafter.core.ray_launch import join_rays, launch_fields_reporting, trace_rays
from raycrafter.core.state import OpticalState, PlacedAperture, PlacedLens
from raycrafter.core.wavefront import trace_wavefronts
from raycrafter.lenscatalog import scanners as scanner_catalogue

PAIR = "GVS002"
SCAN_LENS, TUBE_LENS = "AC508-100-A", "ACT508-300-A"
FIRST_Z_MM = 60.0
SCAN_DEG = 5.0
WAVELENGTH_NM = 555.0
DIFFRACTION_LIMIT_WAVES = 1.0 / 14.0
RELAY_SCANNERS = ("QS7X-AG", "QS10Y-AG")
RELAY_LENSES = ("AC254-075-A", "AC508-150-A")
SECOND_GALVO = 3  # the element index of the second galvo in the relay


# ---------------------------------------------------------------- building as a user does


def dropped(
    model: OpticalModel,
    new_element,
    near_z: float,
    anchor_name: str,
    plane_label_start: str,
) -> float:
    """The front z that dropping ``new_element`` at ``near_z`` snaps to (within 2 mm of a plane
    of the bench whose label starts with ``plane_label_start``, by the anchor ``anchor_name``)."""
    state = model.state
    anchors = [
        each
        for each in key_planes.new_element_anchors(state, new_element)
        if each.name == anchor_name
    ]
    planes = [
        each for each in key_planes.targets(state) if each.label.startswith(plane_label_start)
    ]
    snapped = key_planes.snap(near_z, anchors, planes, 2.0)
    assert snapped is not None, f"nothing within 2 mm of {plane_label_start} at {near_z}"
    return snapped[0]


def plane_z(model: OpticalModel, label_start: str) -> float:
    """The z (mm) of the key plane of the bench whose label starts with ``label_start``."""
    (plane,) = [p for p in key_planes.targets(model.state) if p.label.startswith(label_start)]
    return plane.z_mm


def made_lens(model: OpticalModel, part_number: str, z: float, flipped: bool) -> PlacedLens:
    """A catalogue lens at ``z`` (front vertex), turned round if ``flipped``."""
    lens = model.make_lens(part_number, z)
    if flipped:
        bench = OpticalState(elements=[lens])
        assemblies.flip_lens(bench, 0)
    return lens


def put_lens(
    model: OpticalModel,
    part_number: str,
    plane_label_start: str,
    near_offset_mm: float,
    flipped: bool = False,
) -> None:
    """Drop a lens ``near_offset_mm`` away from where its front focal point is on a plane: it
    snaps so that the focal point is exactly on the plane. A lens that takes the light from a
    focus and sends it out collimated is ``flipped``: its curved face to the collimated side."""
    lens = made_lens(model, part_number, 0.0, flipped)
    (front_focal,) = [
        each for each in key_planes.new_element_anchors(model.state, lens) if each.name == "its F"
    ]
    near_z = plane_z(model, plane_label_start) - front_focal.offset_mm + near_offset_mm
    z = dropped(model, lens, near_z, "its F", plane_label_start)
    model.insert_element(made_lens(model, part_number, z, flipped))


def pair_bench(focus_on: str = "the midpoint of") -> OpticalModel:
    """The GVS002, then the scan lens with its front focal point on ``focus_on`` (the pair's
    midpoint, or its second mirror), the tube lens with its on the scan lens's back one, and
    an aperture 25 mm across on the tube lens's back focal plane, marked as the back aperture."""
    model = OpticalModel(empty=True)
    model.insert_scanner(PAIR, FIRST_Z_MM)
    model.set_beam_profile("uniform")  # placing a scanner made it Gaussian
    model.set_scan_pattern("grid")
    put_lens(model, SCAN_LENS, focus_on, 1.5)
    put_lens(model, TUBE_LENS, f"F′ of {SCAN_LENS}", -1.0, flipped=True)
    aperture = model.make_aperture(0.0)
    near_z = plane_z(model, f"F′ of {TUBE_LENS}") + 0.8
    model.insert_element(
        model.make_aperture(dropped(model, aperture, near_z, "itself", f"F′ of {TUBE_LENS}"), 25.0)
    )
    model.set_back_aperture(len(model.state.elements) - 1)
    return model


def relay_bench() -> OpticalModel:
    """A QS7X-AG, a 4f relay of an AC254-075-A and an AC508-150-A with the galvo's face on the
    first lens's front focal point, and a QS10Y-AG with its face on the second lens's back focal
    point, each dropped a little off and snapped; the beam 3.5 mm, as the example's."""
    model = OpticalModel(empty=True)
    model.insert_scanner(RELAY_SCANNERS[0], FIRST_Z_MM, rotation_deg=0.0)
    model.set_beam_profile("uniform")  # placing a scanner made it Gaussian
    put_lens(model, RELAY_LENSES[0], f"the {RELAY_SCANNERS[0]}", 1.2)
    put_lens(model, RELAY_LENSES[1], f"F′ of {RELAY_LENSES[0]}", -0.7, flipped=True)
    second = scanner_parts.make_scanner(
        scanner_catalogue.find_scanner(RELAY_SCANNERS[1]), 0.0, 90.0, mirrors_before=1
    )[0]
    near_z = plane_z(model, f"F′ of {RELAY_LENSES[1]}") + 0.9
    second.z = dropped(model, second, near_z, "itself", f"F′ of {RELAY_LENSES[1]}")
    model.insert_element(second)
    for index in (0, SECOND_GALVO):
        model.set_mirror_scan(index, True, max_angle_deg=SCAN_DEG, angle_count=3)
    model.set_scan_pattern("grid")
    model.set_all_fields("diameter_mm", 3.5)
    aperture = model.make_aperture(second.z + 15.0, 15.0)
    model.insert_element(aperture)
    model.set_back_aperture(len(model.state.elements) - 1)
    return model


# ---------------------------------------------------------------------------- measuring


def traced(state: OpticalState, pupil_x=(0.0,), pupil_y=(0.0,)):
    """The traced optic, with every field's rays at the pupil points."""
    optic = build_optic(state)
    launched, unaimable = launch_fields_reporting(
        state, state.fields, optic, np.asarray(pupil_x), np.asarray(pupil_y)
    )
    assert not unaimable
    trace_rays(optic, join_rays(launched))
    return optic


def columns(optic, names: str, surface: int) -> np.ndarray:
    return np.column_stack([np.asarray(getattr(optic.surfaces, n))[surface] for n in names])


def chief_ray(state: OpticalState, element_index: int) -> tuple[np.ndarray, np.ndarray]:
    """Where each field's chief ray meets the element's first surface (x, y, z), and its
    direction cosines (L, M, N) as it arrives."""
    optic = traced(state)
    surface = state.surface_range(element_index)[0]
    return columns(optic, "xyz", surface), columns(optic, "LMN", surface - 1)


def field_at(state: OpticalState, *angles_deg: float) -> int:
    """The index of the field with these scan angles."""
    return next(n for n, light in enumerate(state.fields) if light.scan_angles_deg == angles_deg)


def walks_mm(state: OpticalState, element_index: int) -> np.ndarray:
    """How far each field's chief ray meets the element from where the field at rest does (mm)."""
    points, _directions = chief_ray(state, element_index)
    at_rest = next(n for n, light in enumerate(state.fields) if not any(light.scan_angles_deg))
    return np.linalg.norm(points - points[at_rest], axis=1)


def focal_length_mm(model: OpticalModel, part_number: str) -> float:
    index = next(n for n, e in enumerate(model.state.elements) if e.name == part_number)
    return model.lens_focal_length_mm(index)


def wavefront_rms_waves(state: OpticalState) -> list[float]:
    """The RMS wavefront error (waves, piston and tilt away) of each field as it leaves."""
    waves = trace_wavefronts(state, state.fields, 33)
    return [wave.against_plane_wave().rms_waves for wave in waves]


# ------------------------------------------------------- the pair, scan lens and tube lens


def paraxial_reference(model: OpticalModel) -> OpticalState:
    """The bench with each lens made an ideal thin lens of its real focal length, its front
    focal point where the real lens's is (``ideal_scan_and_tube_lens``)."""
    state = copy.deepcopy(model.state)
    scan_mm = focal_length_mm(model, SCAN_LENS)
    tube_mm = focal_length_mm(model, TUBE_LENS)
    scan_z = key_planes.all_focal_planes(state)[0].z_mm + scan_mm  # F of the scan lens
    tube_z = scan_z + scan_mm + tube_mm
    state.elements[2:] = [
        placement.make_paraxial_lens(scan_mm, z=scan_z, diameter_mm=100.0),
        placement.make_paraxial_lens(tube_mm, z=tube_z, diameter_mm=100.0),
        PlacedAperture(z=tube_z + tube_mm, diameter_mm=40.0),
    ]
    return state


def ideal_scan_and_tube_lens(state: OpticalState, scan_mm: float, tube_mm: float) -> int:
    """Put ideal scan and tube lenses (f ``scan_mm``, ``tube_mm``) behind the last element as a
    4f relay with its front focal plane on it, and an aperture on its back focal plane; return the
    aperture's index."""
    last_z = state.elements[-1].z
    tube_z = last_z + 2.0 * scan_mm + tube_mm
    state.elements += [
        placement.make_paraxial_lens(scan_mm, z=last_z + scan_mm, diameter_mm=100.0),
        placement.make_paraxial_lens(tube_mm, z=tube_z, diameter_mm=100.0),
        PlacedAperture(z=tube_z + tube_mm, diameter_mm=40.0),
    ]
    state.image_z = tube_z + tube_mm + 30.0
    return len(state.elements) - 1


def lone_galvo_bench(pair_model: OpticalModel) -> OpticalModel:
    """A lone QS7X-AG with its face where the pair's midpoint is, and the pair bench's lenses
    and aperture where they were: nothing walks, so every chief ray's move at the back aperture
    is the lenses'."""
    pair_state = pair_model.state
    midpoint_z = 0.5 * (pair_state.elements[0].z + pair_state.elements[1].z)
    lone = OpticalModel(empty=True)
    lone.insert_scanner("QS7X-AG", midpoint_z, rotation_deg=0.0)
    lone.set_beam_profile("uniform")
    lone.set_all_fields("diameter_mm", pair_state.fields[0].diameter_mm)
    for element in pair_state.elements[2:]:
        lone.insert_element(copy.deepcopy(element))
    assert [e.z for e in lone.state.elements[1:]] == pytest.approx(
        [e.z for e in pair_state.elements[2:]]
    )
    return lone


def test_the_pair_is_laid_out_on_focal_planes_by_snapping_alone():
    """Scan lens F on the pair's midpoint, tube lens F on the scan lens's F′, aperture on the
    tube lens's F′: exactly, each from a drop a millimetre or so off."""
    model = pair_bench()
    state = model.state
    fast, slow, scan_lens, tube_lens, aperture = state.elements
    assert [e.name for e in (fast, slow)] == ["GVS002 fast", "GVS002 slow"]
    assert fast.assembly_id is not None and fast.assembly_id == slow.assembly_id
    gap_mm = slow.z - fast.z
    assert gap_mm == pytest.approx(10.5 - 2 * 0.475 * math.cos(math.pi / 4))  # 9.828 mm
    planes = {p.label: p.z_mm for p in key_planes.all_focal_planes(state)}
    assert planes[f"F of {SCAN_LENS}"] == pytest.approx(fast.z + gap_mm / 2, abs=1e-9)
    assert planes[f"F′ of {SCAN_LENS}"] == pytest.approx(planes[f"F of {TUBE_LENS}"], abs=1e-9)
    assert aperture.z == pytest.approx(planes[f"F′ of {TUBE_LENS}"], abs=1e-9)
    assert isinstance(aperture, PlacedAperture) and aperture.is_back_aperture
    assert [lens.flipped for lens in (scan_lens, tube_lens)] == [False, True]
    assert len(state.fields) == 9


def test_the_pair_example_is_the_snapped_bench():
    """``galvo_pair_scan_tube_catalogue`` has the hand-built bench's parts at its places."""
    state = examples.galvo_pair_scan_tube_catalogue()
    by_hand = pair_bench().state
    assert [e.name for e in state.elements] == [e.name for e in by_hand.elements]
    assert [e.z for e in state.elements] == pytest.approx([e.z for e in by_hand.elements])
    assert [light.scan_angles_deg for light in state.fields] == [
        light.scan_angles_deg for light in by_hand.fields
    ]
    assert (state.fields[0].diameter_mm, state.fields[0].wavelength_nm) == (5.7, WAVELENGTH_NM)
    assert state.elements[-1].is_back_aperture
    name = "Galvo pair, scan and tube lens"
    assert examples.EXAMPLES[name] is examples.galvo_pair_scan_tube_catalogue


def test_each_pair_mirror_walks_the_beam_half_the_gap_tan_a_times_the_magnification():
    """The scan lens's focal point on the pair's midpoint: a mirror's pivot is half the gap
    from the plane the lens images from, so on that plane the chief ray is d/2 tan(a) off, and
    M = f_tube / f_scan times that at the back aperture: 1.29 mm at 5 degrees for either mirror
    (hand calculation). Ideal lenses of the same focal lengths do that to 5 um. The real ones
    add what they do to a lone galvo (the next test): 0.56 mm to the fast mirror's walk (1.85
    mm) and take 0.49 mm off the slow mirror's (0.80 mm)."""
    model = pair_bench()
    state = model.state
    magnification = focal_length_mm(model, TUBE_LENS) / focal_length_mm(model, SCAN_LENS)
    assert magnification == pytest.approx(3.0, rel=0.01)
    gap_mm = state.elements[1].z - state.elements[0].z
    expected_mm = magnification * 0.5 * gap_mm * math.tan(math.radians(SCAN_DEG))
    assert expected_mm == pytest.approx(1.29, abs=0.01)

    reference = paraxial_reference(model)
    ideal = walks_mm(reference, len(reference.elements) - 1)
    for scan in ((5.0, 0.0), (-5.0, 0.0), (0.0, 5.0), (0.0, -5.0)):
        assert ideal[field_at(state, *scan)] == pytest.approx(expected_mm, abs=0.005)
    # Both mirrors turning together: the two walks, at right angles in the folded space.
    assert ideal[field_at(state, 5.0, 5.0)] == pytest.approx(math.sqrt(2.0) * expected_mm, abs=0.01)

    real = walks_mm(state, len(state.elements) - 1)
    assert real[field_at(state, 5.0, 0.0)] == pytest.approx(1.846, abs=0.01)
    assert real[field_at(state, 0.0, 5.0)] == pytest.approx(0.800, abs=0.01)
    assert real[field_at(state, 5.0, 5.0)] == pytest.approx(2.378, abs=0.01)


def test_the_real_lenses_move_the_chief_rays_as_they_do_for_a_lone_galvo():
    """What the achromats add to the pair's walk is not the pair's: a lone QS7X-AG with its
    face on the scan lens's front focal point (nothing walks) has its chief ray 0.52 mm off at
    5 degrees on the aperture, all the lenses' aberration of the pupil, and the pair's walks
    differ from the hand's by that (0.56 and -0.49 mm: the second mirror's scan is mirrored
    by the first fold, so it goes the other way). The aberration is an a^3 effect: half the
    angle, an eighth."""
    pair = pair_bench()
    lone = lone_galvo_bench(pair)
    last = len(lone.state.elements) - 1
    residual_mm = walks_mm(lone.state, last)[field_at(lone.state, 5.0)]
    assert residual_mm == pytest.approx(0.521, abs=0.005)

    walks = walks_mm(pair.state, len(pair.state.elements) - 1)
    hand_mm = 1.2915
    assert walks[field_at(pair.state, 5.0, 0.0)] - hand_mm == pytest.approx(residual_mm, abs=0.07)
    assert hand_mm - walks[field_at(pair.state, 0.0, 5.0)] == pytest.approx(residual_mm, abs=0.07)

    half = copy.deepcopy(lone.state)
    scanners.change_scan(half, 0, True, {"max_angle_deg": 2.5})
    assert residual_mm / walks_mm(half, last)[field_at(half, 2.5)] == pytest.approx(8.0, rel=0.15)


def test_with_the_focal_point_on_the_second_mirror_the_walk_is_d_tan_a_m():
    """The textbook layout: the scan lens's front focal point on the last mirror. The
    first mirror walks the beam by M d tan(a) at the back aperture, twice the midpoint's (2.58
    mm), the second not at all. Ideal lenses behind the pair's two mirrors
    (``ideal_scan_and_tube_lens``) gives that to 5 um; the real lenses add the lone galvo's 0.52 mm to
    each (0.52 mm is the whole of the second mirror's walk)."""
    model = pair_bench("the GVS002 slow")
    state = model.state
    scan_mm, tube_mm = focal_length_mm(model, SCAN_LENS), focal_length_mm(model, TUBE_LENS)
    gap_mm = state.elements[1].z - state.elements[0].z
    expected_mm = (tube_mm / scan_mm) * gap_mm * math.tan(math.radians(SCAN_DEG))
    assert expected_mm == pytest.approx(2.58, abs=0.01)

    ideal = OpticalModel(empty=True)
    ideal.insert_scanner(PAIR, FIRST_Z_MM)
    ideal.set_beam_profile("uniform")
    ideal.set_scan_pattern("grid")
    aperture_index = ideal_scan_and_tube_lens(ideal.state, scan_mm, tube_mm)
    ideal.state.selected_field_index = field_at(ideal.state, 5.0, 0.0)
    swept = compute_back_aperture(ideal.state, aperture_index)
    assert swept.max_walk_mm == pytest.approx(expected_mm, abs=0.005)

    real = walks_mm(state, len(state.elements) - 1)
    assert real[field_at(state, 5.0, 0.0)] == pytest.approx(expected_mm + 0.59, abs=0.02)
    assert real[field_at(state, 0.0, 5.0)] == pytest.approx(0.521, abs=0.01)


def test_the_chief_rays_arrive_at_the_back_aperture_at_the_demagnified_angle():
    """Behind the tube lens a scan point of angle a leaves at atan(tan(a) f_scan / f_tube): the
    magnification M = 3 divides the angle (1.67 degrees at 5), whichever mirror turns the beam;
    the real lenses' 1 % less (their distortion)."""
    model = pair_bench()
    state = model.state
    scan_mm, tube_mm = focal_length_mm(model, SCAN_LENS), focal_length_mm(model, TUBE_LENS)
    _points, directions = chief_ray(state, len(state.elements) - 1)
    expected_deg = math.degrees(math.atan(math.tan(math.radians(SCAN_DEG)) * scan_mm / tube_mm))
    assert expected_deg == pytest.approx(1.668, abs=0.005)
    for scan in ((5.0, 0.0), (-5.0, 0.0), (0.0, 5.0), (0.0, -5.0)):
        direction = directions[field_at(state, *scan)]
        angle_deg = math.degrees(math.atan(math.hypot(direction[0], direction[1]) / direction[2]))
        assert angle_deg == pytest.approx(expected_deg, rel=0.02)


def test_the_pair_leaves_a_collimated_beam_the_scan_lens_aberrates_at_the_edge_of_the_scan():
    """The beam leaves the tube lens a plane wave 17 mm across (three times the 5.7 mm), inside
    the 25 mm aperture, nothing cut: at rest its RMS wavefront error is 0.004 waves, far under
    1/14. A scanned beam is not: the scan lens, one achromat, meets it 5 degrees off axis
    (0.44 waves RMS on the axes, 0.91 at the grid's corners): the design needs a better scan
    lens than one achromat for diffraction-limited scanning, which a real one is."""
    state = pair_bench().state
    waves = trace_wavefronts(state, state.fields, 33)
    rms = [wave.against_plane_wave().rms_waves for wave in waves]
    assert not any(wave.some_rays_cut for wave in waves)
    assert rms[field_at(state, 0.0, 0.0)] == pytest.approx(0.004, abs=0.002)
    assert rms[field_at(state, 5.0, 0.0)] == pytest.approx(0.447, abs=0.02)
    assert rms[field_at(state, 5.0, 5.0)] == pytest.approx(0.906, abs=0.02)
    assert state.fields[0].diameter_mm * 3.0 < state.elements[-1].diameter_mm
    result = compute_back_aperture(state, len(state.elements) - 1)
    assert not result.unavailable_reason


# ------------------------------------------------------ the 4f relay between two galvos


def ideal_relay(first_mm: float, second_mm: float) -> OpticalState:
    """A 4f relay of two ideal lenses of these focal lengths between two plain scanning mirrors
    (x then y, 10 mm, pivot on the face): mirror, f1, lens 1, f1 + f2, lens 2, f2, mirror. The
    hand-built relay's scan (5 degrees, 3 angles)."""
    model = OpticalModel(empty=True)
    second_lens_z = FIRST_Z_MM + 2.0 * first_mm + second_mm
    model.insert_element(model.make_mirror(FIRST_Z_MM, turn_deg=0.0, diameter_mm=10.0))
    model.insert_element(
        model.make_paraxial_lens(first_mm, z=FIRST_Z_MM + first_mm, diameter_mm=100.0)
    )
    model.insert_element(model.make_paraxial_lens(second_mm, z=second_lens_z, diameter_mm=100.0))
    model.insert_element(
        model.make_mirror(second_lens_z + second_mm, turn_deg=90.0, diameter_mm=10.0)
    )
    for index in (0, 3):
        model.set_mirror_scan(
            index, True, max_angle_deg=SCAN_DEG, angle_count=3, pivot_depth_mm=0.0
        )
    model.set_beam_profile("uniform")  # placing a scanner made it Gaussian
    model.set_scan_pattern("grid")
    return model.state


def misses_mm(state: OpticalState, element_index: int) -> np.ndarray:
    """How far each field's chief ray, as it arrives at the element, passes from where the
    field at rest meets its face (mm), square to the ray (as the OAP tests measure it, for a
    galvo's turned face)."""
    optic = traced(state)
    surface = state.surface_range(element_index)[0]
    at_rest = next(n for n, light in enumerate(state.fields) if not any(light.scan_angles_deg))
    rest = columns(optic, "xyz", surface)[at_rest]
    before, heading = columns(optic, "xyz", surface - 1), columns(optic, "LMN", surface - 1)
    return np.linalg.norm(np.cross(rest - before, heading), axis=1)


def test_the_relay_is_laid_out_on_focal_planes_by_snapping_alone():
    """Galvo 1 on lens 1's F, lens 2's F on lens 1's F′, galvo 2 on lens 2's F′, from drops
    about a millimetre off. The ideal layout is galvo, f1, f1 + f2, f2; with thick
    lenses each focal length is measured from a principal plane, so the galvos are 2 (f1 + f2)
    plus the two lenses' principal planes' separation (4 and 8 mm) apart."""
    model = relay_bench()
    state = model.state
    first, lens_1, lens_2, second, aperture = state.elements
    planes = {p.label: p.z_mm for p in key_planes.all_focal_planes(state)}
    assert planes[f"F of {RELAY_LENSES[0]}"] == pytest.approx(first.z, abs=1e-9)
    assert planes[f"F′ of {RELAY_LENSES[0]}"] == pytest.approx(
        planes[f"F of {RELAY_LENSES[1]}"], abs=1e-9
    )
    assert second.z == pytest.approx(planes[f"F′ of {RELAY_LENSES[1]}"], abs=1e-9)
    assert (first.turn_deg, second.turn_deg) == (0.0, 90.0)  # x then y
    assert (lens_1.flipped, lens_2.flipped) == (False, True)
    first_mm, second_mm = (focal_length_mm(model, part) for part in RELAY_LENSES)
    assert (first_mm, second_mm) == pytest.approx((74.87, 148.78), abs=0.01)
    separation_mm = second.z - first.z
    assert separation_mm - 2.0 * (first_mm + second_mm) == pytest.approx(8.5, abs=1.0)
    assert len(state.fields) == 9


def test_the_relay_example_is_the_snapped_bench():
    """``relay_4f_galvos_catalogue`` has the hand-built bench's parts at its places."""
    state = examples.relay_4f_galvos_catalogue()
    by_hand = relay_bench().state
    assert [e.name for e in state.elements] == [e.name for e in by_hand.elements]
    assert [e.z for e in state.elements] == pytest.approx([e.z for e in by_hand.elements])
    assert {(light.diameter_mm, light.wavelength_nm) for light in state.fields} == {
        (3.5, WAVELENGTH_NM)
    }
    assert [light.scan_angles_deg for light in state.fields] == [
        light.scan_angles_deg for light in by_hand.fields
    ]
    name = "4f relay between two galvos"
    assert examples.EXAMPLES[name] is examples.relay_4f_galvos_catalogue


def test_the_chief_rays_meet_the_second_galvo_within_a_third_of_a_millimetre():
    """An ideal relay (lenses of the same focal lengths): every chief ray meets
    the second scanner on its pivot, to 1e-9 mm. The hand-built relay's are 0.29 mm off at 5
    degrees on galvo 1: 3 % of the 10 mm face and 4 % of the beam on it. It is all the real
    lenses (the pivots: next test): the aberration of the pupil is an a^3 effect, 0.0023 mm at
    1 degree, 0.036 at 2.5 and 0.29 at 5 (8 times for each doubling). The second galvo alone
    does not walk the beam."""
    model = relay_bench()
    state = model.state
    first_mm, second_mm = (focal_length_mm(model, part) for part in RELAY_LENSES)
    assert misses_mm(ideal_relay(first_mm, second_mm), 3).max() < 1e-9

    misses = misses_mm(state, SECOND_GALVO)
    assert misses[field_at(state, 5.0, 0.0)] == pytest.approx(0.288, abs=0.003)
    assert misses[field_at(state, -5.0, 0.0)] == pytest.approx(0.288, abs=0.003)
    assert misses[field_at(state, 0.0, 5.0)] < 0.002
    assert misses.max() < 0.03 * 10.0

    by_angle = {}
    for angle_deg in (1.0, 2.5):
        scaled = copy.deepcopy(state)
        for index in (0, SECOND_GALVO):
            scanners.change_scan(scaled, index, True, {"max_angle_deg": angle_deg})
        by_angle[angle_deg] = misses_mm(scaled, SECOND_GALVO)[field_at(scaled, angle_deg, 0.0)]
    assert by_angle[1.0] == pytest.approx(0.00225, abs=0.0003)
    assert by_angle[2.5] == pytest.approx(0.0358, abs=0.002)
    assert misses[field_at(state, 5.0, 0.0)] / by_angle[2.5] == pytest.approx(8.0, rel=0.1)


def test_the_pivots_hardly_matter_to_the_relay():
    """The galvos' mirrors turn about an axis behind the face (0.5 mm and 1.0 mm), but the beam
    meets the face where that axis does, so a pivot's depth moves a chief ray only in second
    order (``test_hand_built_oap_relays``): with the pivots on the faces the largest miss is the
    same to 2 um."""
    state = relay_bench().state
    plain = copy.deepcopy(state)
    for index in (0, SECOND_GALVO):
        mirror = plain.elements[index]
        mirror.scan = type(mirror.scan)(**{**mirror.scan.__dict__, "pivot_depth_mm": 0.0})
    assert [plain.elements[i].scan.pivot_depth_mm for i in (0, SECOND_GALVO)] == [0.0, 0.0]
    assert [state.elements[i].scan.pivot_depth_mm for i in (0, SECOND_GALVO)] == [0.5, 1.016]
    assert misses_mm(plain, SECOND_GALVO).max() == pytest.approx(
        misses_mm(state, SECOND_GALVO).max(), abs=0.002
    )


def test_the_slopes_reach_the_second_galvo_scaled_by_f1_over_f2_and_the_beam_by_f2_over_f1():
    """A scan angle a of galvo 1 reaches galvo 2 at atan((f1/f2) tan a): 2.5210 degrees at 5
    for these lenses' own focal lengths (74.87 and 148.78 mm, ideal lenses), 2.4961 for the
    hand-built relay with its real lenses (1 % less: their distortion; at 1 degree the ratio
    is the focal lengths', 0.5031 against 0.5032). The beam is 7 mm there, 3.5 mm x f2/f1."""
    model = relay_bench()
    state = model.state
    first_mm, second_mm = (focal_length_mm(model, part) for part in RELAY_LENSES)
    ideal_state = ideal_relay(first_mm, second_mm)
    _p, hand = chief_ray(state, SECOND_GALVO)
    _p, ideal = chief_ray(ideal_state, 3)

    def angle_deg(direction: np.ndarray) -> float:
        return math.degrees(math.atan(direction[0] / direction[2]))

    ideal_deg = angle_deg(ideal[field_at(ideal_state, 5.0, 0.0)])
    expected_deg = math.degrees(math.atan(first_mm / second_mm * math.tan(math.radians(5.0))))
    assert ideal_deg == pytest.approx(-expected_deg, abs=1e-9)  # the lens turns the slope over
    assert angle_deg(hand[field_at(state, 5.0, 0.0)]) == pytest.approx(-2.4961, abs=0.002)
    assert angle_deg(hand[field_at(state, 5.0, 0.0)]) == pytest.approx(ideal_deg, rel=0.015)
    assert angle_deg(hand[field_at(state, -5.0, 0.0)]) == pytest.approx(2.4961, abs=0.002)
    assert hand[field_at(state, 0.0, 5.0)][0] == pytest.approx(0.0, abs=1e-9)

    # The beam: rays round the pupil's rim as they leave lens 2 (collimated), their distance
    # from the chief ray, across the ray.
    rim = np.linspace(0.0, 2.0 * np.pi, 13)[:-1]
    optic = traced(state, np.cos(rim), np.sin(rim))
    surface = state.surface_range(2)[1]
    count = len(state.fields)
    points = columns(optic, "xyz", surface).reshape(count, -1, 3)
    headings = columns(optic, "LMN", surface).reshape(count, -1, 3)
    at_rest = field_at(state, 0.0, 0.0)
    across = points[at_rest] - points[at_rest].mean(axis=0)
    heading = headings[at_rest].mean(axis=0)
    across -= np.outer(across @ heading, heading)
    diameter_mm = 2.0 * np.linalg.norm(across, axis=1).mean()
    assert diameter_mm == pytest.approx(3.5 * second_mm / first_mm, rel=0.02)


def test_the_relay_leaves_a_collimated_beam_the_first_lens_aberrates_when_scanned():
    """The beam is a plane wave again behind the relay: 0.002 waves RMS at rest and when only
    galvo 2 scans (it sits at the second lens's focus, a stop in its focal plane). When galvo 1
    scans, the first lens meets a 5 degree field: 0.24 waves, over 1/14, of the f/21 beam (a
    pair of achromats is no scan relay for diffraction-limited 5 degrees)."""
    state = relay_bench().state
    waves = trace_wavefronts(state, state.fields, 33)
    rms = [wave.against_plane_wave().rms_waves for wave in waves]
    assert not any(wave.some_rays_cut for wave in waves)
    for scan in ((0.0, 0.0), (0.0, 5.0), (0.0, -5.0)):
        assert rms[field_at(state, *scan)] < DIFFRACTION_LIMIT_WAVES
    assert rms[field_at(state, 5.0, 0.0)] == pytest.approx(0.244, abs=0.01)


def test_no_example_beam_is_wider_than_its_galvos_pass():
    """Each example keeps within its parts' ratings: no warning of a beam too wide for a scanner
    (the relay's 3.5 mm on the QS7X-AG; the 7 mm behind it is under the QS10Y-AG's 10 mm)."""
    for build in (examples.galvo_pair_scan_tube_catalogue, examples.relay_4f_galvos_catalogue):
        assert scanner_parts.beam_warnings(build()) == []
