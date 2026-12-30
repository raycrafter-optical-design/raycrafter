"""Catalogue scanners on the bench (#451, ``core.scanner_parts``).

The physics is checked against values worked out apart from the code: the plates' places in
space against the vendors' CAD (numbers measured by ``scripts/measure_scanners.py``, copied
below), the shafts' distance against the catalogue's, the walk of the beam on the second mirror
against a 3D reflection off the turned face, and the clipping against an independent polygon
test.
"""

from __future__ import annotations

import dataclasses
import itertools
import math

import numpy as np
import pytest

from raycrafter.core import (
    OpticalModel,
    assemblies,
    fold_mirrors,
    fold_path,
    key_planes,
    mirror_outline,
    placement,
    scanner_parts,
    scanners,
    user_parts,
)
from raycrafter.core.field_launch import local_z, pupil_points
from raycrafter.core.optic_builder import build_optic
from raycrafter.core.project_file import project_from_dict, project_to_dict
from raycrafter.core.ray_launch import join_rays, launch_fields, trace_rays
from raycrafter.core.state import (
    BeamField,
    BeamProfile,
    LightGuide,
    OpticalState,
    PlacedMirror,
    ScannerPart,
)
from raycrafter.lenscatalog.catalog import LensCatalog
from raycrafter.lenscatalog.scanners import find_scanner, load_scanners

PAIRS = [name for name, entry in load_scanners().items() if entry.is_pair]
PAIRS_IN_CAD = [name for name in PAIRS if name != "LSKGG4/M"]  # a kit with no STEP file
SINGLES = [name for name, entry in load_scanners().items() if not entry.is_pair]

# What the vendors' STEP files say of each pair, in the CAD's own frame: for each mirror, where
# the beam's axis meets its face (relative to the first mirror's), the shaft's direction u (from
# the motor to the mirror) and the face's outward normal n. ``v = n x u`` is the catalogue's
# second axis. From ``scripts/measure_scanners.py`` (261220), rounded.
CAD_MIRRORS = {
    "GVS002": (
        ((0.0, 0.0, 0.0), (-1.0, 0.0, 0.0), (0.0, 0.7071, 0.7071)),
        ((-0.336, 9.828, -0.336), (0.0, 0.0, 1.0), (-0.7071, -0.7071, 0.0)),
    ),
    "GVS012/M": (
        ((0.0, 0.0, 0.0), (0.9659, 0.2588, 0.0), (-0.183, 0.683, -0.7071)),
        ((-3.54, 14.661, 0.53), (0.0, 0.0, -1.0), (0.7071, -0.7071, 0.0)),
    ),
    "QS7XY-AG": (
        ((0.0, 0.0, 0.0), (0.0, 0.2588, 0.9659), (0.7071, 0.683, -0.183)),
        ((-0.748, 8.129, -1.512), (1.0, 0.0, 0.0), (0.0, -0.6088, 0.7934)),
    ),
    "QS10XY-AG": (
        ((0.0, 0.0, 0.0), (-0.0, 0.2588, 0.9659), (0.7071, 0.683, -0.183)),
        ((-0.7184, 13.4083, -2.9524), (1.0, -0.0, 0.0), (-0.0, -0.6088, 0.7934)),
    ),
    "QS15XY-AG": (
        ((0.0, 0.0, 0.0), (0.0, 0.2588, 0.9659), (0.7071, 0.683, -0.183)),
        ((-0.9878, 19.2719, -4.2834), (1.0, -0.0, 0.0), (0.0, -0.6088, 0.7934)),
    ),
    "QS20XY-AG": (
        ((0.0, 0.0, 0.0), (0.0, -0.0, 1.0), (0.7071, 0.7071, 0.0)),
        ((-1.4142, 25.2838, 1.2139), (1.0, -0.0, 0.0), (0.0, -0.7934, 0.6088)),
    ),
    "QS30XY-AG": (
        ((0.0, 0.0, 0.0), (-0.0, 0.2588, 0.9659), (0.7071, 0.683, -0.183)),
        ((-1.4099, 35.395, -8.2274), (1.0, -0.0, 0.0), (0.0, -0.6088, 0.7934)),
    ),
    "QS45XY-AG": (
        ((0.0, 0.0, 0.0), (0.0, 0.2588, 0.9659), (0.7071, 0.683, -0.183)),
        ((-1.6051, 44.4497, -9.6729), (1.0, -0.0, -0.0), (-0.0, -0.6088, 0.7934)),
    ),
    "Saturn 1B-3mm": (
        ((0.0, 0.0, 0.0), (-0.9659, 0.2588, 0.0), (0.183, 0.683, 0.7071)),
        ((1.079, 5.095, -0.321), (0.0, 0.0, 1.0), (-0.7934, -0.6088, 0.0)),
    ),
    "Saturn 5B-5mm": (
        ((0.0, 0.0, 0.0), (-0.9659, 0.2588, 0.0), (0.183, 0.683, 0.7071)),
        ((1.982, 8.434, -0.312), (0.0, 0.0, 1.0), (-0.7934, -0.6088, 0.0)),
    ),
    "Saturn 9B-10mm": (
        ((0.0, 0.0, 0.0), (0.0, 0.2588, 0.9659), (0.7071, 0.683, -0.183)),
        ((-0.382, 16.381, -4.049), (1.0, 0.0, 0.0), (0.0, -0.6088, 0.7934)),
    ),
}
# How far (RMS, mm) the plates may be from the CAD's after the best rigid motion: the bench
# makes both mirrors exactly 45 degrees to the beam, the CAD's pose is sometimes a few degrees
# off (the second mirror of the GVS012 at 30, the Saturns' at 37.5).
FIT_TOLERANCE_MM = 1.2
WRONG_FIT_MM = 2.5  # a plate that is the wrong way round misses by more than this


def fit_limits_mm(name: str) -> tuple[float, float]:
    """(good, wrong) misfit limits for a pair: the two above, or more for a big unit (the QS30
    and QS45 pairs, whose CAD pose is a few degrees off 45, so the misfit grows with the size)."""
    size_mm = find_scanner(name).pivot_spacing_mm
    return max(FIT_TOLERANCE_MM, 0.04 * size_mm), max(WRONG_FIT_MM, 0.06 * size_mm)


def scanner_bench(name: str, mirrors_in_front: int = 0, **choices) -> OpticalState:
    """A bench with a fold mirror in front (or two, ...) and the scanner behind them."""
    state = OpticalState(source_gap_locked=False)
    for number in range(mirrors_in_front):
        mirror = fold_mirrors.make_mirror(
            40.0 + 10.0 * number, turn_deg=37.0 * (number + 1), diameter_mm=40.0
        )
        placement.append_element(state, mirror)
    scanner_parts.place_scanner(state, find_scanner(name), **choices)
    return state


def scanner_mirrors(state: OpticalState) -> list[PlacedMirror]:
    """The scanning mirrors of the bench, in path order."""
    return scanners.scanning_mirrors(state)


# ---------------------------------------------------------------- the plates in space


def face_in_space(state: OpticalState, mirror: PlacedMirror) -> tuple[np.ndarray, np.ndarray]:
    """Where the axis meets the mirror's face in space, and the face's axes there as columns
    (across the tilt, along it, the normal): the mirror's path axes carried to space by the
    legs of the folded path (``fold_path``)."""
    legs = fold_path.legs(state)
    number = leg_before(state, mirror)
    centre = np.array(fold_path.to_space(legs, 0.0, 0.0, mirror.z, leg=number)).ravel()
    return centre, legs[number].frame @ fold_mirrors.face_axes(mirror)


def plate_in_space(state: OpticalState, mirror: PlacedMirror) -> np.ndarray:
    """The polygon's corners in space (n x 3, mm)."""
    centre, axes = face_in_space(state, mirror)
    corners = np.asarray(mirror.outline_mm, dtype=float)
    return centre + corners[:, :1] * axes[:, 0] + corners[:, 1:] * axes[:, 1]


def cad_plates(name: str) -> np.ndarray:
    """The pair's plates as the vendor's CAD has them: the catalogue outline (u, v) on each
    mirror's measured origin, shaft and face (all corners of both, first mirror first)."""
    plates = []
    for (origin, shaft, normal), mirror in zip(
        CAD_MIRRORS[name], find_scanner(name).mirrors, strict=True
    ):
        origin, shaft, normal = (np.array(vector) for vector in (origin, shaft, normal))
        across = np.cross(normal, shaft)
        corners = np.asarray(mirror.outline.vertices_mm)
        plates.append(origin + corners[:, :1] * shaft + corners[:, 1:] * across)
    return np.vstack(plates)


def rigid_misfit_mm(moved: np.ndarray, fixed: np.ndarray) -> float:
    """The RMS distance (mm) between two sets of points after the best proper rotation and
    shift of the first onto the second (Kabsch)."""
    moved_centred = moved - moved.mean(axis=0)
    fixed_centred = fixed - fixed.mean(axis=0)
    left, _scale, right_t = np.linalg.svd(moved_centred.T @ fixed_centred)
    correction = np.diag([1.0, 1.0, np.sign(np.linalg.det(right_t.T @ left.T))])
    rotation = right_t.T @ correction @ left.T
    residual = moved_centred @ rotation.T - fixed_centred
    return float(np.sqrt((residual**2).sum(axis=1).mean()))


def bench_plates(state: OpticalState) -> np.ndarray:
    """Both plates of the pair on the bench, in space, first mirror first."""
    return np.vstack([plate_in_space(state, mirror) for mirror in scanner_mirrors(state)])


@pytest.mark.parametrize("mirrors_in_front", [0, 1, 2])
@pytest.mark.parametrize("name", PAIRS_IN_CAD)
def test_the_plates_lie_in_space_as_in_the_vendors_cad(name, mirrors_in_front):
    """Whatever stands in front of the unit, the two plates, which are off the beam's middle
    and off the shafts' middle, are where the CAD has them, up to one rigid motion: the sign of
    each plate's u and v, and the sense of the second mirror's turn, are the ones the module
    docstring gives. One plate turned over, or the turn the other way, misses by millimetres."""
    state = scanner_bench(name, mirrors_in_front)
    cad = cad_plates(name)
    good_mm, wrong_mm = fit_limits_mm(name)
    assert rigid_misfit_mm(bench_plates(state), cad) < good_mm
    first, second = scanner_mirrors(state)
    for wrong_mirror, flipped in itertools.product((first, second), (0, 1)):
        trial = dataclasses.replace(
            wrong_mirror,
            outline_mm=tuple(
                (-u, v) if flipped == 0 else (u, -v) for u, v in wrong_mirror.outline_mm or ()
            ),
        )
        crooked = [trial if mirror is wrong_mirror else mirror for mirror in scanner_mirrors(state)]
        plates = np.vstack([plate_in_space(state, mirror) for mirror in crooked])
        assert rigid_misfit_mm(plates, cad) > wrong_mm
    wrong_turn = dataclasses.replace(second, turn_deg=(360.0 - second.turn_deg) % 360.0)
    plates = np.vstack([plate_in_space(state, first), plate_in_space(state, wrong_turn)])
    assert rigid_misfit_mm(plates, cad) > wrong_mm


@pytest.mark.parametrize("rotation_deg", [0.0, 90.0, 180.0, 270.0])
@pytest.mark.parametrize("mirrors_in_front", [0, 1])
def test_turning_the_unit_about_the_light_moves_it_as_one_piece(rotation_deg, mirrors_in_front):
    """``rotation_deg`` turns the GVS002 as a whole: the plates still match the CAD."""
    state = scanner_bench("GVS002", mirrors_in_front, rotation_deg=rotation_deg)
    assert rigid_misfit_mm(bench_plates(state), cad_plates("GVS002")) < FIT_TOLERANCE_MM


@pytest.mark.parametrize("rotation_deg", [0.0, 90.0, 180.0, 270.0])
def test_each_mirrors_turn_is_the_rotation_and_the_units_handedness(rotation_deg):
    """The first mirror turns the light the way the unit is turned; the second, the catalogue's
    270 degrees (the unit's handedness) further round; after one mirror, which turns the unit
    over, the same unit's second mirror is that many degrees the other way."""
    entry = find_scanner("GVS002")
    assert entry.mirrors[1].turn_deg == 270.0
    first, second = scanner_mirrors(scanner_bench("GVS002", rotation_deg=rotation_deg))
    assert first.turn_deg == rotation_deg
    assert second.turn_deg == (rotation_deg + 270.0) % 360.0
    first, second = scanner_mirrors(scanner_bench("GVS002", 1, rotation_deg=rotation_deg))
    assert first.turn_deg == rotation_deg
    assert second.turn_deg == (rotation_deg - 270.0) % 360.0


def test_the_handedness_of_the_gvs002_from_its_cad_numbers():
    """By hand, from the CAD numbers above: both plates of the GVS002 reach further towards their
    motors (-u: 4.6 against 3.4 mm, 7.7 against 6.8), and with the beam b = +y between the
    mirrors (motor 1 x motor 2) . b = +1. The bench's unit, wherever it stands, has the same
    handedness, worked out from where its plates reach further in space."""
    (_o1, u1, _n1), (_o2, u2, _n2) = CAD_MIRRORS["GVS002"]
    beam = np.array([0.0, 1.0, 0.0])
    assert float(np.cross(-np.array(u1), -np.array(u2)) @ beam) == pytest.approx(1.0)
    for mirrors_in_front in (0, 1, 2):
        state = scanner_bench("GVS002", mirrors_in_front)
        first, second = scanner_mirrors(state)
        (centre1, axes1), (centre2, axes2) = (
            face_in_space(state, each) for each in (first, second)
        )
        longer_sides = []
        for mirror, axes in ((first, axes1), (second, axes2)):
            reach = np.asarray(mirror.outline_mm)[:, 0]
            longer_sides.append(axes[:, 0] * (-1.0 if -reach.min() > reach.max() else 1.0))
        along_beam = (centre2 - centre1) / np.linalg.norm(centre2 - centre1)
        assert float(np.cross(longer_sides[0], longer_sides[1]) @ along_beam) == pytest.approx(
            1.0, abs=0.1
        )


# ---------------------------------------------------------------- placing


@pytest.mark.parametrize("name", PAIRS)
def test_a_pair_is_two_tagged_mirrors_in_a_locked_assembly_named_after_the_part(name):
    entry = find_scanner(name)
    state = scanner_bench(name)
    first, second = state.elements
    assert [mirror.scan.part for mirror in (first, second)] == [
        ScannerPart(entry.maker, name, 0),
        ScannerPart(entry.maker, name, 1),
    ]
    assert first.assembly_id == second.assembly_id is not None
    assert first.locked_to_next
    assert state.assembly_names[first.assembly_id] == name
    assert (first.incidence_deg, second.incidence_deg) == (45.0, 45.0)
    assert [mirror.name for mirror in (first, second)] == [f"{name} fast", f"{name} slow"]
    assert [mirror.scan.pivot_depth_mm for mirror in (first, second)] == [
        mirror.pivot_depth_mm for mirror in entry.mirrors
    ]
    assert first.shape == "polygon"
    assert first.outline_mm is not None and second.outline_mm is not None


def test_lskgg4_is_a_qg4x_and_a_qg4y_4_33_mm_apart():
    """The LSKGG4/M guide: QG4X-AG and QG4Y-AG, 4.33 mm between the mirrors along the beam."""
    kit, first, second = (find_scanner(name) for name in ("LSKGG4/M", "QG4X-AG", "QG4Y-AG"))
    assert scanner_parts.internal_gap_mm(kit) == pytest.approx(4.33, abs=0.001)
    for mirror, single in zip(kit.mirrors, (first, second), strict=True):
        alone = single.mirrors[0]
        assert mirror.outline == alone.outline
        assert (mirror.thickness_mm, mirror.pivot_depth_mm) == (
            alone.thickness_mm,
            alone.pivot_depth_mm,
        )
    assert scanner_mirrors(scanner_bench("LSKGG4/M"))[1].z - scanner_mirrors(
        scanner_bench("LSKGG4/M")
    )[0].z == pytest.approx(4.33, abs=0.001)


def test_the_gap_is_the_shafts_distance_less_what_their_depths_take_off_along_the_beam():
    """The pair's gap is measured along the beam between the faces; the shafts are a depth
    behind each, at 45 degrees. From the shafts' lines in space the common perpendicular of
    the two is the catalogue's pivot spacing (10.5 mm for the GVS002), and it runs along the
    beam."""
    entry = find_scanner("GVS002")
    state = scanner_bench("GVS002")
    first, second = scanner_mirrors(state)
    assert second.z - first.z == pytest.approx(10.5 - 2 * 0.475 * math.cos(math.radians(45.0)))
    assert second.z - first.z == pytest.approx(9.828, abs=1e-3)
    assert entry.face_spacing_mm == pytest.approx(9.84, abs=0.02)  # the straight distance
    (centre1, axes1), (centre2, axes2) = face_in_space(state, first), face_in_space(state, second)
    pivot1 = centre1 + first.scan.pivot_depth_mm * axes1[:, 2]
    pivot2 = centre2 + second.scan.pivot_depth_mm * axes2[:, 2]
    shaft1, shaft2 = axes1[:, 0], axes2[:, 0]
    assert float(shaft1 @ shaft2) == pytest.approx(0.0, abs=1e-12)
    common = np.cross(shaft1, shaft2)
    assert abs((pivot2 - pivot1) @ common) == pytest.approx(entry.pivot_spacing_mm, abs=1e-9)
    beam = (centre2 - centre1) / np.linalg.norm(centre2 - centre1)
    assert abs(beam @ common) == pytest.approx(1.0)  # the beam runs along the common perpendicular


def test_the_chief_ray_goes_through_both_faces_where_the_axis_meets_them():
    """A ray along the axis leaves the first face towards the second one's centre and the
    second towards the leg on after it (a reflection worked out in space)."""
    state = scanner_bench("GVS002")
    first, second = scanner_mirrors(state)
    (centre1, axes1), (centre2, axes2) = face_in_space(state, first), face_in_space(state, second)
    legs = fold_path.legs(state)
    heading = legs[0].frame[:, 2]
    # axes[:, 2] is the face normal on the side the unfolded light goes on to: against the
    # outward normal
    reflected = heading - 2.0 * (heading @ axes1[:, 2]) * axes1[:, 2]
    np.testing.assert_allclose(
        reflected, (centre2 - centre1) / np.linalg.norm(centre2 - centre1), atol=1e-9
    )
    leaving = reflected - 2.0 * (reflected @ axes2[:, 2]) * axes2[:, 2]
    np.testing.assert_allclose(leaving, legs[2].frame[:, 2], atol=1e-9)


@pytest.mark.parametrize("name", SINGLES)
def test_a_single_scanner_is_one_tagged_mirror_with_the_measured_face(name):
    entry = find_scanner(name)
    state = scanner_bench(name)
    (mirror,) = state.elements
    assert mirror.assembly_id is None
    assert mirror.scan.part == ScannerPart(entry.maker, name, 0)
    assert mirror.name == name
    assert mirror.scan.pivot_depth_mm == entry.mirrors[0].pivot_depth_mm
    outline = entry.mirrors[0].outline
    if outline.kind == "ellipse":
        assert (mirror.shape, mirror.width_mm, mirror.length_mm) == (
            "ellipse_free",
            outline.width_mm,
            outline.length_mm,
        )
    else:
        assert mirror.shape == "polygon"
        areas = [
            abs(mirror_outline.signed_area_mm2(each))
            for each in (mirror.outline_mm, outline.vertices_mm)
        ]
        assert areas[0] == pytest.approx(areas[1])


def test_a_new_scanner_scans_five_degrees_or_what_its_part_allows():
    for name, entry in load_scanners().items():
        for mirror in scanner_bench(name).elements:
            index = mirror.scan.part.mirror_index
            assert mirror.scan.angle_count == 3
            assert mirror.scan.max_angle_deg == min(5.0, entry.mirrors[index].max_optical_angle_deg)
    small = dataclasses.replace(
        find_scanner("GVS001"),
        mirrors=(
            dataclasses.replace(find_scanner("GVS001").mirrors[0], max_optical_angle_deg=3.0),
        ),
    )
    (mirror,) = scanner_parts.make_scanner(small, 0.0)
    assert mirror.scan.max_angle_deg == 3.0


def test_choices_the_part_does_not_have_are_refused():
    pair = find_scanner("GVS002")
    with pytest.raises(ValueError, match="0, 90, 180 or 270"):
        scanner_parts.make_scanner(pair, 0.0, rotation_deg=45.0)
    with pytest.raises(TypeError):
        scanner_parts.make_scanner(pair, 0.0, order="slow then fast")  # no such choice any more


def test_a_second_scanner_of_the_same_part_is_named_apart():
    model = OpticalModel(empty=True)
    model.add_scanner("GVS002")
    model.add_scanner("GVS002")
    model.add_scanner("QS7X-AG")
    model.add_scanner("QS7X-AG")
    names = [element.name for element in model.state.elements]
    assert names == [
        "GVS002 fast",
        "GVS002 slow",
        "GVS002 fast 2",
        "GVS002 slow 2",
        "QS7X-AG",
        "QS7X-AG 2",
    ]


def test_a_scanner_goes_between_elements_and_makes_the_fields():
    state = OpticalState(source_gap_locked=False)
    placement.insert_elements(state, [placement.make_paraxial_lens(50.0, z=60.0, diameter_mm=20.0)])
    placement.insert_elements(
        state, [placement.make_paraxial_lens(50.0, z=200.0, diameter_mm=20.0)]
    )
    indices = scanner_parts.insert_scanner(state, find_scanner("GVS002"), 100.0)
    assert indices == [1, 2]
    assert len(state.fields) == 9  # 3 x 3 angles of the pair, one beam
    assert all(light.scan_angles_deg for light in state.fields)
    with pytest.raises(ValueError, match="overlap"):
        scanner_parts.insert_scanner(state, find_scanner("GVS002"), 195.0)


def test_a_scanner_is_refused_where_a_scanner_cannot_be():
    state = OpticalState(source_gap_locked=False)
    state.light_guide = LightGuide()
    with pytest.raises(ValueError, match="laser beam"):
        scanner_parts.place_scanner(state, find_scanner("GVS002"))
    assert state.elements == []


# ---------------------------------------------------------------- rules


def test_the_scan_cannot_go_beyond_the_part_and_says_so():
    state = scanner_bench("GVS002")
    model = OpticalModel(empty=True)
    model.state = state
    model.set_mirror_scan(0, True, max_angle_deg=25.0)  # the part's own limit
    with pytest.raises(ValueError, match=r"GVS002 scans at most 25 degrees.*not 26"):
        model.set_mirror_scan(0, True, max_angle_deg=26.0)
    assert state.elements[0].scan.max_angle_deg == 25.0
    # beyond what a plain mirror may do (45), a part with a larger limit (Saturn: 55) may
    saturn = OpticalModel(empty=True)
    saturn.state = scanner_bench("Saturn 9B-10mm")
    saturn.set_mirror_scan(0, True, max_angle_deg=55.0)
    with pytest.raises(ValueError, match="at most 55 degrees"):
        saturn.set_mirror_scan(0, True, max_angle_deg=55.5)
    plain = OpticalModel(empty=True)
    plain.add_mirror()
    with pytest.raises(ValueError, match="from 0 to 45"):
        plain.set_mirror_scan(0, True, max_angle_deg=50.0)
    # a scan set straight on the state
    with pytest.raises(ValueError, match="at most 25 degrees"):
        scanners.set_scan(state, 0, dataclasses.replace(state.elements[0].scan, max_angle_deg=30.0))


def test_the_count_and_pivot_are_kept_when_the_angle_changes():
    state = scanner_bench("GVS002")
    model = OpticalModel(empty=True)
    model.state = state
    model.set_mirror_scan(1, True, max_angle_deg=10.0, angle_count=5)
    scan = state.elements[1].scan
    assert (scan.max_angle_deg, scan.angle_count) == (10.0, 5)
    assert scan.part == ScannerPart("Thorlabs", "GVS002", 1)
    assert scan.pivot_depth_mm == 0.475


def test_a_mirror_of_a_part_cannot_be_curved_resized_reshaped_or_stopped():
    state = scanner_bench("GVS002")
    for change in (
        {"radius_mm": 200.0},
        {"shape": "round"},
        {"diameter_mm": 10.0},
        {"width_mm": 12.0},
        {"length_mm": 14.0},
        {"outline_mm": ((-1.0, -1.0), (1.0, -1.0), (0.0, 1.0))},
        {"offset_mm": 1.0},
        {"off_axis_deg": 90.0},
        {"scan": None},
    ):
        with pytest.raises(ValueError, match="GVS002"):
            fold_mirrors.set_mirror(state, 1, **change)
    assert state.elements[1].shape == "polygon"
    # what it has already, sent back whole, is no change; its angles and place are free
    mirror = state.elements[1]
    fold_mirrors.set_mirror(state, 1, **fold_mirrors.mirror_settings(mirror))
    fold_mirrors.set_mirror(state, 1, incidence_deg=40.0)
    assert mirror.incidence_deg == 40.0
    with pytest.raises(ValueError, match="Turn the GVS002 by its first mirror"):
        fold_mirrors.set_mirror(state, 1, turn_deg=180.0)
    fold_mirrors.set_mirror(state, 0, turn_deg=90.0)  # turning the unit turns the second mirror
    assert mirror.turn_deg == 0.0  # (90 + 270) % 360
    with pytest.raises(ValueError, match="catalogue part"):
        scanners.set_scan(
            state, 1, dataclasses.replace(mirror.scan, part=ScannerPart("Thorlabs", "GVS001", 0))
        )


def test_splitting_the_assembly_keeps_the_tags_and_the_names():
    state = scanner_bench("GVS002")
    assemblies.split_assembly(state, 0)
    assert [mirror.assembly_id for mirror in state.elements] == [None, None]
    assert [mirror.scan.part.mirror_index for mirror in state.elements] == [0, 1]
    scanners.sync_fields(state)
    assert [mirror.name for mirror in state.elements] == ["GVS002 fast", "GVS002 slow"]


def test_fields_and_legends_name_scanners_by_element_name():
    state = scanner_bench("GVS002")
    labels = {scanners.scan_label(state, light) for light in state.fields}
    assert "scan GVS002 fast -5°, GVS002 slow 5°" in labels
    state.elements[0].label = "Resonant"
    assert "scan Resonant -5°, GVS002 slow 5°" in {
        scanners.scan_label(state, light) for light in state.fields
    }
    plain = OpticalState(source_gap_locked=False)
    assert scanners.scan_label(plain, plain.fields[0]) == ""


# ---------------------------------------------------------------- undo and files


def test_adding_and_undoing_a_scanner():
    model = OpticalModel(empty=True)
    model.record_undo_step()
    model.add_scanner("GVS002", rotation_deg=90.0)
    model.record_undo_step()
    assert len(model.state.elements) == 2 and len(model.state.fields) == 9
    model.undo()
    assert model.state.elements == [] and len(model.state.fields) == 1
    model.redo()
    first, second = model.state.elements
    assert (first.scan.part.part_number, first.turn_deg, second.name) == (
        "GVS002",
        90.0,
        "GVS002 slow",
    )


@pytest.mark.parametrize("name", ["GVS002", "GVS001", "CRS 8 kHz", "Saturn 5B-5mm"])
def test_a_scanner_survives_the_project_file(name):
    state = scanner_bench(name, 1, rotation_deg=270.0)
    state.elements[-1].scan = dataclasses.replace(state.elements[-1].scan, max_angle_deg=4.0)
    scanners.sync_fields(state)
    loaded = project_from_dict(project_to_dict(state))
    assert loaded.elements == state.elements
    assert loaded.fields == state.fields
    assert [mirror.scan.part for mirror in scanner_mirrors(loaded)] == [
        mirror.scan.part for mirror in scanner_mirrors(state)
    ]
    assert loaded.assembly_names == state.assembly_names


def test_a_file_from_before_the_part_tags_loads_with_plain_scanners():
    model = OpticalModel(empty=True)
    model.add_mirror()
    model.add_mirror()
    model.set_mirror_scan(0, True)
    model.set_mirror_scan(1, True)
    data = project_to_dict(model.state)
    for element in data["design"]["elements"] if "design" in data else data["elements"]:
        if element.get("scan"):
            del element["scan"]["part"]
    loaded = project_from_dict(data)
    assert all(mirror.scan.part is None for mirror in scanner_mirrors(loaded))


def test_a_file_naming_a_part_that_is_not_in_the_catalogue_is_refused():
    state = scanner_bench("GVS001")
    data = project_to_dict(state)
    elements = data["design"]["elements"] if "design" in data else data["elements"]
    elements[0]["scan"]["part"]["part_number"] = "GVS999"
    with pytest.raises(ValueError, match="GVS999"):
        project_from_dict(data)


def test_a_part_with_a_scanner_in_it_keeps_the_tags(tmp_path):
    state = scanner_bench("GVS002")
    part = user_parts.part_from_bench(state, 0, "Scanner kit", LensCatalog([]))
    path = user_parts.save_part(part, tmp_path)
    loaded = user_parts.load_part(path)
    assert [mirror.scan for mirror in loaded.elements] == [mirror.scan for mirror in state.elements]
    assert [mirror.outline_mm for mirror in loaded.elements] == [
        mirror.outline_mm for mirror in state.elements
    ]
    # on another bench it makes the fields again
    other = OpticalState(source_gap_locked=False)
    for element in loaded.elements:
        element.z += 100.0
    placement.insert_elements(other, loaded.elements, assembly_name="Scanner kit")
    assert len(other.fields) == 9


# ---------------------------------------------------------------- the beam through the pair


def trace_beam(state: OpticalState, beam: BeamField, pupil_x, pupil_y):
    """The optic, the launched rays' start points and directions (optic frame) and the rays
    after the trace."""
    optic = build_optic(state)
    rays = join_rays(launch_fields(state, [beam], optic, pupil_x, pupil_y))
    start = np.column_stack([np.array(getattr(rays, name), dtype=float) for name in "xyz"])
    heading = np.column_stack([np.array(getattr(rays, name), dtype=float) for name in "LMN"])
    trace_rays(optic, rays)
    return optic, start, heading, rays


def leg_before(state: OpticalState, mirror: PlacedMirror) -> int:
    """The number of the leg of the path in front of this mirror."""
    folds = [fold.element_index for fold in fold_path.folds(state)]
    return folds.index(state.element_index(mirror.element_id))


def turned_normal_and_pivot(state, mirror, angle_deg, centre, axes):
    """The face's normal after it turns by the optical ``angle_deg`` about its shaft, and a point
    of the turned face (where the axis met it at rest, turned with it), in space. The turn is by
    half the angle, positive towards the mirror's turn direction in the path's axes; in space,
    after an odd number of mirrors (left-handed axes), that is the other way round."""
    sense = float(np.linalg.det(fold_path.legs(state)[leg_before(state, mirror)].frame))
    phi = sense * math.radians(0.5 * angle_deg)
    shaft, normal = axes[:, 0], axes[:, 2]
    pivot = centre + mirror.scan.pivot_depth_mm * normal

    def turn(vector):  # Rodrigues
        return (
            vector * math.cos(phi)
            + np.cross(shaft, vector) * math.sin(phi)
            + shaft * (shaft @ vector) * (1.0 - math.cos(phi))
        )

    return turn(normal), pivot + turn(centre - pivot)


def independent_second_face_hit(state: OpticalState, fast_deg: float) -> np.ndarray:
    """Where, in space, a ray along the axis meets the second face when only the first mirror is
    turned (by the optical angle ``fast_deg``): reflection off the first face turned about the
    shaft through its pivot, then the second face's plane at rest, all in space. No part of the
    trace is used."""
    first, second = scanner_mirrors(state)
    centre1, axes1 = face_in_space(state, first)
    centre2, axes2 = face_in_space(state, second)
    turned_normal, on_turned_face = turned_normal_and_pivot(state, first, fast_deg, centre1, axes1)
    heading = fold_path.legs(state)[leg_before(state, first)].frame[:, 2]
    start = centre1 - 5.0 * heading
    along = ((on_turned_face - start) @ turned_normal) / (heading @ turned_normal)
    hit = start + along * heading
    leaving = heading - 2.0 * (heading @ turned_normal) * turned_normal
    along = ((centre2 - hit) @ axes2[:, 2]) / (leaving @ axes2[:, 2])
    return hit + along * leaving


@pytest.mark.parametrize("mirrors_in_front", [0, 1])
@pytest.mark.parametrize("fast_deg", [-25.0, -10.0, 10.0, 25.0])
def test_the_beam_walks_on_the_second_mirror_by_the_distance_times_the_tangent(
    fast_deg, mirrors_in_front
):
    """Turning the first mirror by a (optical) moves the beam on the second face along its
    shaft by d tan a, d the gap along the beam (9.828 mm), to within what the pivot behind the
    face adds (a few hundredths of a mm). The point is the one an independent reflection in
    space gives, and it is on the line the trace gives after the second mirror."""
    state = scanner_bench("GVS002", mirrors_in_front)  # also behind a fold mirror
    first, second = scanner_mirrors(state)
    gap_mm = second.z - first.z
    centre2, axes2 = face_in_space(state, second)
    hit = independent_second_face_hit(state, fast_deg)
    assert abs(float((hit - centre2) @ axes2[:, 2])) < 1e-9  # it is on the face
    walk_along_shaft = float((hit - centre2) @ axes2[:, 0])
    assert abs(walk_along_shaft) == pytest.approx(
        abs(gap_mm * math.tan(math.radians(fast_deg))), abs=0.05
    )
    # The trace: the traced ray after the second mirror, carried to space, passes through it.
    beam = BeamField(diameter_mm=1.0, scan_angles_deg=(fast_deg, 0.0))
    optic, *_ = trace_beam(state, beam, np.zeros(1), np.zeros(1))
    _optic, _start, _heading, rays = trace_beam(state, beam, np.zeros(1), np.zeros(1))
    legs = fold_path.legs(state)
    last = len(legs) - 1
    shift = local_z(state, optic, 0.0)  # the optic's z less the bench's
    point = np.array(
        fold_path.to_space(
            legs, float(rays.x[0]), float(rays.y[0]), float(rays.z[0]) - shift, leg=last
        )
    ).ravel()
    heading = legs[last].frame @ np.array([float(rays.L[0]), float(rays.M[0]), float(rays.N[0])])
    onward = (hit - point) @ heading
    np.testing.assert_allclose(point + onward * heading, hit, atol=1e-8)


@pytest.mark.parametrize("angle_deg", [-25.0, 25.0, 6.0])
def test_the_pivot_depth_of_a_part_moves_the_beam_as_the_hand_formula(angle_deg):
    """A GVS001 (pivot 0.475 mm behind its 45-degree face) turned by an optical angle a: the
    axial ray meets the turned face s = t (1 - cos phi) / cos(45 + phi) back of the face at
    rest (``test_scanning_mirror``), phi = a / 2, and the trace is a reflection off the face
    turned about a line that depth behind it, unfolded through the face at rest."""
    depth_mm = find_scanner("GVS001").mirrors[0].pivot_depth_mm
    state = scanner_bench("GVS001")
    (mirror,) = state.elements
    assert mirror.scan.pivot_depth_mm == depth_mm == 0.475
    state.image_z = mirror.z + 80.0
    beam = BeamField(diameter_mm=1.0, scan_angles_deg=(angle_deg,))
    optic, start, heading, rays = trace_beam(state, beam, np.zeros(1), np.zeros(1))
    shift = local_z(state, optic, 0.0)
    axes = fold_mirrors.face_axes(mirror)
    centre = np.array([0.0, 0.0, mirror.z + shift])  # in the optic's frame
    turned_normal, on_turned_face = turned_normal_and_pivot(state, mirror, angle_deg, centre, axes)
    phi = math.radians(0.5 * angle_deg)
    direction = heading[0]
    step = float((on_turned_face - start[0]) @ turned_normal / (direction @ turned_normal))
    rest_step = float((centre - start[0]) @ axes[:, 2] / (direction @ axes[:, 2]))
    assert step - rest_step == pytest.approx(
        -depth_mm * (1.0 - math.cos(phi)) / math.cos(math.radians(45.0) + phi), rel=1e-9
    )
    hit = start[0] + step * direction
    leaving = direction - 2.0 * (direction @ turned_normal) * turned_normal
    # unfolded through the face at rest (z -> -z in the face's axes), then on to the image plane
    unfold = lambda vector, about: vector - 2.0 * ((vector - about) @ axes[:, 2]) * axes[:, 2]  # noqa: E731
    point = unfold(hit, centre)
    unfolded_direction = leaving - 2.0 * (leaving @ axes[:, 2]) * axes[:, 2]
    traced_point = np.array([float(getattr(rays, name)[0]) for name in "xyz"])
    onward = (traced_point[2] - point[2]) / unfolded_direction[2]
    np.testing.assert_allclose(point + onward * unfolded_direction, traced_point, atol=1e-9)
    traced_direction = np.array([float(getattr(rays, name)[0]) for name in "LMN"])
    np.testing.assert_allclose(traced_direction, unfolded_direction, atol=1e-12)


def inscribed_diameter_mm(vertices) -> float:
    """The largest circular beam, centred on the face's origin and arriving at 45 degrees, whose
    elliptical footprint (u = r cos t, v = r sqrt 2 sin t) lies inside the polygon."""
    outline = mirror_outline.ConvexOutline(vertices)
    angles = np.linspace(0.0, 2.0 * np.pi, 1441)
    low, high = 0.0, 100.0
    for _ in range(60):
        radius = 0.5 * (low + high)
        inside = outline.contains(radius * np.cos(angles), radius * math.sqrt(2.0) * np.sin(angles))
        low, high = (radius, high) if inside.all() else (low, radius)
    return 2.0 * low


def surviving_fraction(state: OpticalState, diameter_mm: float, fast_deg: float, slow_deg: float):
    """The share of a collimated beam's rays that pass both mirrors with them turned."""
    pupil_x, pupil_y = pupil_points("hexapolar", 40)
    beam = BeamField(diameter_mm=diameter_mm, scan_angles_deg=(fast_deg, slow_deg))
    rays = trace_beam(state, beam, pupil_x, pupil_y)[3]
    return float((np.array(rays.i, dtype=float) > 0.0).mean())


def test_a_beam_that_fills_the_fast_mirror_is_clipped_by_the_slow_one_of_the_gvs002():
    """RECORDED, not a specification (see issue #451): a collimated beam that just fills the
    GVS002's fast mirror (6.8 mm, set by the plate's short side, u = +3.4) does not pass its slow
    mirror whole, even at rest: the slow plate is 8.5 mm along the tilt, which a beam at 45
    degrees fills at 8.5 / sqrt 2 = 6.0 mm. Scanned to the 25-degree (optical) maximum of both
    it loses about 40 percent. A beam of 3.3 mm passes every one of the 25 scan combinations of the
    five angles each way."""
    state = scanner_bench("GVS002")
    state.beam_profile = BeamProfile.UNIFORM  # rays to the beam's edge, not beyond it
    fill = inscribed_diameter_mm(state.elements[0].outline_mm)
    assert fill == pytest.approx(6.8, abs=0.01)
    assert surviving_fraction(state, fill * 0.999, 0.0, 0.0) == pytest.approx(0.95, abs=0.02)
    assert surviving_fraction(state, fill * 0.999, -25.0, 25.0) < 0.65
    for fast_deg, slow_deg in itertools.product((-25.0, -12.5, 0.0, 12.5, 25.0), repeat=2):
        assert surviving_fraction(state, 3.3, fast_deg, slow_deg) == 1.0


# ---------------------------------------------------------------- rigid hardware


def assert_fits_cad(state: OpticalState, name: str) -> None:
    assert rigid_misfit_mm(bench_plates(state), cad_plates(name)) < FIT_TOLERANCE_MM


def a_fold_mirror() -> PlacedMirror:
    return fold_mirrors.make_mirror(40.0, turn_deg=37.0, diameter_mm=40.0)


@pytest.mark.parametrize("name", ["GVS002", "Saturn 9B-10mm"])
def test_a_pair_stays_as_the_cad_has_it_when_mirrors_come_and_go_in_front(name, tmp_path):
    """Add a fold mirror in front, undo and redo, save and load, take it away: after each step
    the plates are where the CAD has them."""
    model = OpticalModel(empty=True)
    model.insert_scanner(name, 100.0, rotation_deg=90.0)
    model.record_undo_step()
    assert_fits_cad(model.state, name)
    model.insert_element(a_fold_mirror())
    model.record_undo_step()
    assert_fits_cad(model.state, name)
    first, second = scanner_mirrors(model.state)
    assert (first.turn_deg, second.turn_deg) == (90.0, (90.0 - 270.0) % 360.0)
    model.undo()
    assert_fits_cad(model.state, name)
    assert scanner_mirrors(model.state)[1].turn_deg == 0.0
    model.redo()
    assert_fits_cad(model.state, name)
    path = tmp_path / "bench.raycrafter"
    model.save_project(path)
    other = OpticalModel(empty=True)
    other.load_project(path)
    assert_fits_cad(other.state, name)
    other.delete_element(0)  # the fold mirror
    assert_fits_cad(other.state, name)
    assert scanner_mirrors(other.state)[1].turn_deg == 0.0


def test_a_mirror_dragged_past_a_pair_turns_it_over_correctly():
    model = OpticalModel(empty=True)
    model.insert_element(a_fold_mirror())
    model.insert_scanner("GVS002", 100.0)
    assert_fits_cad(model.state, "GVS002")
    model.move_element(0, 200.0)  # behind the scanner now
    assert_fits_cad(model.state, "GVS002")
    assert scanner_mirrors(model.state)[1].turn_deg == 270.0


def test_the_resync_leaves_a_right_element_alone():
    state = scanner_bench("GVS002", 1)
    before = [(id(mirror.outline_mm), mirror.turn_deg) for mirror in state.elements[1:]]
    scanner_parts.resync_parts(state)
    assert before == [(id(mirror.outline_mm), mirror.turn_deg) for mirror in state.elements[1:]]


def plate_relative_to_the_light(state: OpticalState, mirror: PlacedMirror) -> np.ndarray:
    """The plate's corners in the frame of the light at the face: along the light's travel over
    the face, across it (outward normal x travel), and the outward normal. Physical, so it must
    not depend on what stands in front."""
    centre, axes = face_in_space(state, mirror)
    outward = -axes[:, 2]
    travel = axes[:, 1]
    across = np.cross(outward, travel)
    corners = plate_in_space(state, mirror) - centre
    return np.column_stack([corners @ travel, corners @ across, corners @ outward])


@pytest.mark.parametrize("name", ["QS10Y-AG", "GVS001"])
def test_a_single_scanner_plate_does_not_change_when_a_mirror_is_put_in_front(name):
    model = OpticalModel(empty=True)
    model.insert_scanner(name, 100.0)
    (mirror,) = scanner_mirrors(model.state)
    alone = plate_relative_to_the_light(model.state, mirror)
    stored = mirror.outline_mm
    model.insert_element(a_fold_mirror())
    (mirror,) = scanner_mirrors(model.state)
    np.testing.assert_allclose(plate_relative_to_the_light(model.state, mirror), alone, atol=1e-9)
    assert mirror.outline_mm != stored  # it was turned over to keep the plate as it is


# ---------------------------------------------------------------- the rated beam


def test_each_part_has_the_beam_it_is_rated_for():
    rated = {
        "GVS001": 5.0, "GVS002": 5.0, "GVS011/M": 10.0, "GVS012/M": 10.0, "QG4X-AG": 4.0,
        "QG5Y-AG": 5.0, "QS7X-AG": 7.0, "QS7XY-AG": 7.0, "QS10Y-AG": 10.0, "QS15X-AG": 15.0,
        "QS20X-AG": 20.0, "QS30X-AG": 30.0, "QS45X-AG": 45.0, "Saturn 1B-3mm": 3.0,
        "Saturn 5B-5mm": 5.0, "Saturn 9B-10mm": 10.0, "CRS 4 kHz": None, "CRS 12 kHz": None,
        "QS15Y-AG": 15.0, "QS20Y-AG": 20.0, "QS30Y-AG": 30.0, "QS45Y-AG": 45.0,
        "QS10XY-AG": 10.0, "QS15XY-AG": 15.0, "QS20XY-AG": 20.0, "QS30XY-AG": 30.0,
        "QS45XY-AG": 45.0, "GRS8-AG": 5.0, "LSKGG4/M": 4.0,
    }  # fmt: skip
    for name, beam_mm in rated.items():
        entry = find_scanner(name)
        assert entry.max_beam_diameter_mm == beam_mm
        assert entry.beam_rating["status"]  # says how sure it is


@pytest.mark.parametrize(("diameter_mm", "warns"), [(6.0, True), (5.7, False), (4.0, False)])
def test_a_beam_wider_than_the_part_passes_is_a_warning(diameter_mm, warns):
    state = scanner_bench("GVS002")  # at the default +/-5 deg the GVS002 passes 5.7 mm
    state.fields = [dataclasses.replace(light, diameter_mm=diameter_mm) for light in state.fields]
    warnings = scanner_parts.scanner_warnings(state)
    if warns:
        assert warnings == [
            "GVS002: the beam is 6 mm across, more than the 5.7 mm it passes at this scan range"
        ]
    else:
        assert warnings == []


def test_the_first_scanner_makes_the_beams_gaussian_and_the_user_may_change_that():
    """What scanners scan is a laser beam. The part is still filled to its rated width."""
    model = OpticalModel(empty=True)
    assert model.state.beam_profile == "uniform"
    model.add_scanner("Saturn 5B-5mm")
    assert model.state.beam_profile == "gaussian"
    assert model.state.fields[0].diameter_mm == pytest.approx(4.9)
    model.set_beam_profile("uniform")
    model.add_scanner("QG4X-AG")
    assert model.state.beam_profile == "uniform"  # only the first scanner sets it


def test_a_plain_mirror_made_to_scan_makes_the_beams_gaussian():
    model = OpticalModel(empty=True)
    model.add_mirror()
    assert model.state.beam_profile == "uniform"
    model.set_mirror_scan(0)
    assert model.state.beam_profile == "gaussian"


def test_the_widest_beam_follows_the_scan_range():
    # Rob (261221): realistic for the scan set; at a pair's corners its second mirror is missed
    assert scanner_parts.passing_beam_mm("GVS002", None, (5.0, 5.0)) == 5.7
    assert scanner_parts.passing_beam_mm("GVS002", None, (25.0, 25.0)) == 3.3
    assert scanner_parts.passing_beam_mm("Saturn 9B-10mm", None, (55.0, 55.0)) == 0.0
    # a 12.7 mm disc at 45 deg turned 6 deg more shows 12.7 cos 51 = 8.0 mm along its tilt
    assert scanner_parts.passing_beam_mm("CRS 4 kHz", None, (12.0,)) == pytest.approx(7.9, abs=0.1)


def test_the_rated_beam_is_not_judged_behind_a_lens():
    state = scanner_bench("GVS002")
    state.fields = [dataclasses.replace(light, diameter_mm=8.0) for light in state.fields]
    lens = placement.make_paraxial_lens(50.0, z=50.0, diameter_mm=30.0)
    state.elements.insert(0, lens)  # the lens is in front: the beam at the mirror is unknown
    assert scanner_parts.scanner_warnings(state) == []


def test_the_resonant_scanners_have_their_measured_plates():
    # Rob (261220): the 8 and 12 kHz mirrors are 0.09 in (2.3 mm) thick and the 4 kHz one
    # 0.56 mm at its edge, each turning about its mid-plane. Novanta rates no beam: the bench
    # works out what passes (scanner_parts.passing_beam_mm)
    for name, thickness_mm, beam_mm in (
        ("CRS 4 kHz", 0.56, None),
        ("CRS 8 kHz", 2.3, None),
        ("CRS 12 kHz", 2.3, None),
    ):
        entry = find_scanner(name)
        (mirror,) = entry.mirrors
        assert mirror.thickness_mm == thickness_mm
        assert mirror.pivot_depth_mm == pytest.approx(thickness_mm / 2)
        assert entry.max_beam_diameter_mm == beam_mm
        assert entry.notes == ()


# ---------------------------------------------------------------- default rotation (Rob, 261220)


@pytest.mark.parametrize("name", ["CRS 8 kHz", "QS7X-AG", "GVS001"])
def test_a_single_scanner_first_on_the_bench_scans_in_the_side_views_plane(name):
    """Unturned by the user, a single scanner turns the light up, as a new fold mirror does, so
    its scan moves the beam in y (the side view's plane) and not in x."""
    state = scanner_bench(name)
    (mirror,) = scanner_mirrors(state)
    assert mirror.turn_deg == scanner_parts.SINGLE_DEFAULT_ROTATION_DEG == 90.0
    assert mirror.turn_deg == fold_mirrors.make_mirror(0.0).turn_deg
    scanned = max(state.fields, key=lambda light: light.scan_angles_deg[0])
    at_rest = BeamField(diameter_mm=scanned.diameter_mm, scan_angles_deg=(0.0,))
    centre = np.zeros(1)
    _optic, _start, _heading, moved = trace_beam(state, scanned, centre, centre)
    _optic, _start, _heading, still = trace_beam(state, at_rest, centre, centre)
    slope_y = float(np.asarray(moved.M)[0]) - float(np.asarray(still.M)[0])
    slope_x = float(np.asarray(moved.L)[0]) - float(np.asarray(still.L)[0])
    assert abs(slope_y) > 0.01
    assert abs(slope_x) < 1e-9


def test_a_pair_is_not_turned_unless_asked_and_a_chosen_rotation_is_kept():
    state = scanner_bench("GVS002")
    assert scanner_mirrors(state)[0].turn_deg == scanner_parts.PAIR_DEFAULT_ROTATION_DEG
    state = scanner_bench("QS7X-AG", rotation_deg=0.0)
    assert scanner_mirrors(state)[0].turn_deg == 0.0


# ---------------------------------------------------------------- a split pair is two scanners (#487)


def test_the_second_mirror_of_a_split_pair_turns_freely_and_stays():
    model = OpticalModel(empty=True)
    model.add_scanner("GVS002")
    with pytest.raises(ValueError, match="first mirror"):
        model.set_mirror(1, turn_deg=123.0)  # while a pair, its turn follows the first's
    model.split_assembly(0)
    model.set_mirror(1, turn_deg=123.0)
    assert model.state.elements[1].turn_deg == 123.0
    scanners.sync_fields(model.state)  # the resync that runs after every edit
    model.set_mirror(0, turn_deg=180.0)  # turning the first no longer drags the second
    assert model.state.elements[1].turn_deg == 123.0
    # Each outline is still the part's, per mirror.
    entry = find_scanner("GVS002")
    for number, mirror in enumerate(model.state.elements):
        wanted = scanner_parts.face_settings(entry.mirrors[number], number)
        assert mirror.outline_mm == wanted["outline_mm"]


def test_one_mirror_of_a_pair_is_placed_alone_as_a_single_scanner():
    entry = find_scanner("Saturn 5B-5mm")
    model = OpticalModel(empty=True)
    (index,) = model.add_scanner("Saturn 5B-5mm", mirror_index=1)
    (mirror,) = model.state.elements
    assert (index, mirror.name) == (0, "Saturn 5B-5mm mirror 2")
    assert mirror.assembly_id is None and not model.state.assembly_names
    assert mirror.scan.part == ScannerPart(entry.maker, entry.part_number, 1)
    assert mirror.turn_deg == scanner_parts.SINGLE_DEFAULT_ROTATION_DEG
    assert mirror.scan.max_angle_deg <= entry.mirrors[1].max_optical_angle_deg
    wanted = scanner_parts.face_settings(entry.mirrors[1], 0)
    assert mirror.outline_mm == wanted["outline_mm"]
    model.set_mirror(0, turn_deg=0.0)  # free
    assert model.state.elements[0].turn_deg == 0.0
    model.add_scanner("Saturn 5B-5mm", mirror_index=0)
    assert [element.name for element in model.state.elements] == [
        "Saturn 5B-5mm mirror 2",
        "Saturn 5B-5mm mirror 1",
    ]
    assert model.state.elements[1].turn_deg == scanner_parts.SINGLE_DEFAULT_ROTATION_DEG
    with pytest.raises(ValueError, match="no mirror"):
        model.add_scanner("Saturn 5B-5mm", mirror_index=2)


def test_the_pair_rules_apply_only_while_both_mirrors_share_an_assembly():
    model = OpticalModel(empty=True)
    model.add_scanner("GVS002")
    model.add_scanner("QG4X-AG")  # a single galvo with a much smaller face (31.5 mm2 against 66.5)
    assert scanners.fast_mirror(model.state).name == "GVS002 fast"  # rule b beats rule c
    midpoints = [
        plane for plane in key_planes.scanner_planes(model.state) if "midpoint" in plane.label
    ]
    assert len(midpoints) == 1
    model.split_assembly(0)
    assert scanners.fast_mirror(model.state).name == "QG4X-AG"  # rule b is gone: rule c decides
    assert not [p for p in key_planes.scanner_planes(model.state) if "midpoint" in p.label]
    assert [anchor.name for anchor in key_planes.anchors(model.state, 0)] == ["itself"]


def assembly_with_lone_mirrors(*mirror_indices: int) -> OpticalModel:
    """A lens with a lone mirror of a Saturn pair on each side of it (or on one), all in one
    assembly, as in a scan engine whose scanners were swapped."""
    model = OpticalModel(empty=True)
    model.add_scanner("Saturn 5B-5mm", mirror_index=mirror_indices[0])
    model.append_element(model.make_paraxial_lens(50.0))
    for mirror_index in mirror_indices[1:]:
        model.add_scanner("Saturn 5B-5mm", mirror_index=mirror_index)
    for element in model.state.elements:
        element.assembly_id = 1
        element.locked_to_next = True
    return model


@pytest.mark.parametrize("mirror_indices", [(0,), (1,), (0, 1), (1, 0)])
def test_a_lone_mirror_of_a_pair_in_a_larger_assembly_is_a_single_scanner(mirror_indices):
    model = assembly_with_lone_mirrors(*mirror_indices)
    state = model.state
    for index in range(0, len(state.elements), 2):
        assert scanners.pair_partner(state, state.elements[index]) is None
        model.set_mirror(index, turn_deg=270.0)  # free, and kept by the resync
        scanners.sync_fields(state)
        assert state.elements[index].turn_deg == 270.0
        assert "its partner" not in [a.name for a in key_planes.anchors(state, index)]
    assert not [p for p in key_planes.scanner_planes(state) if "midpoint" in p.label]


def test_a_whole_pair_in_a_larger_assembly_is_still_a_pair():
    model = OpticalModel(empty=True)
    model.add_scanner("GVS002")
    model.append_element(model.make_paraxial_lens(50.0))
    for element in model.state.elements:
        element.assembly_id = 1
    first, second, _lens = model.state.elements
    assert scanners.pair_partner(model.state, first) is second
    assert scanners.pair_partner(model.state, second) is first
    with pytest.raises(ValueError, match="first mirror"):
        model.set_mirror(1, turn_deg=123.0)


def test_an_aperture_between_a_pairs_mirrors_leaves_them_a_pair():
    model = OpticalModel(empty=True)
    model.add_scanner("GVS002")
    first, second = model.state.elements
    model.insert_element(model.make_aperture(0.5 * (first.z + second.z), 20.0))
    assert model.state.elements[1].name not in (first.name, second.name)  # it is in the gap
    assert scanners.pair_partner(model.state, first) is second
    assert scanners.pair_partner(model.state, second) is first
    model.set_mirror(0, turn_deg=90.0)  # the second still follows
    alone = OpticalModel(empty=True)
    alone.add_scanner("GVS002", rotation_deg=90.0)
    assert second.turn_deg == alone.state.elements[1].turn_deg


# ---------------------------------------------------------------- beams for scanners (#487)


def test_switching_the_light_to_beams_makes_straight_centred_beams():
    model = OpticalModel()
    model.set_finite_object(True)
    model.switch_light_to_beams()
    state = model.state
    assert scanner_parts.light_is_beams(state)
    assert all(
        (light.angle_deg, light.angle_x_deg, light.offset_mm, light.offset_x_mm) == (0, 0, 0, 0)
        for light in state.fields
    )
    assert all(light not in state.fields[:number] for number, light in enumerate(state.fields))
    model.set_light_guide()
    model.switch_light_to_beams()
    assert model.state.light_guide is None
    model.insert_scanner("QS7X-AG", 20.0)  # now allowed


def test_a_scanner_placed_on_three_wavelengths_keeps_the_first():
    model = OpticalModel(empty=True)
    model.set_field_wavelengths([488.0, 561.0, 640.0])
    model.insert_scanner("GVS002", 20.0)
    assert {light.wavelength_nm for light in model.state.fields} == {488.0}
    with pytest.raises(ValueError, match="one wavelength"):
        model.set_field_wavelengths([488.0, 561.0])
    with pytest.raises(ValueError, match="scanning mirrors make the fields"):
        model.add_field()


def test_switching_the_light_to_beams_ends_with_one_wavelength():
    model = OpticalModel(empty=True)
    model.set_field_wavelengths([488.0, 561.0])
    model.set_finite_object(True)
    model.switch_light_to_beams()
    assert {light.wavelength_nm for light in model.state.fields} == {488.0}


def test_the_rated_beam_is_the_smallest_before_any_power():
    assert scanner_parts.rated_beam_mm(OpticalModel(empty=True).state) is None
    state = scanner_bench("GVS002")
    assert scanner_parts.rated_beam_mm(state) == 5.7
    model = OpticalModel(empty=True)
    model.insert_scanner("QS7X-AG", 20.0)
    model.insert_scanner("GVS002", 60.0)
    assert scanner_parts.rated_beam_mm(model.state) == 5.7  # the QS7X-AG passes more
    model.state.elements.insert(0, placement.make_paraxial_lens(50.0, z=5.0, diameter_mm=30.0))
    assert scanner_parts.rated_beam_mm(model.state) is None  # behind a lens: not known
