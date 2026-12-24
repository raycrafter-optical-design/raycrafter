"""Scanning mirrors part way along the path in ZMX files (#387, ``zmx_scanner``).

The written file is checked against something outside the code under test: Optiland's own
Zemax reader, which follows the file's coordinate breaks and reflects real rays off the turned
mirror (as Zemax does), must put every ray on the image plane where RayCrafter's unfolded trace
of the scanned field does, for each configuration. The configurations are applied to the text
here, by this test, as Zemax would (``PRAM`` rows set a break's ``PARM``), since Optiland reads
only the surfaces as saved. The round trip through the importer then checks that the file reads
back as the same bench.
"""

from __future__ import annotations

import re
import warnings
from pathlib import Path

import numpy as np
import pytest
from optiland.fileio import load_zemax_file
from optiland.rays import RealRays

from raycrafter.core import OpticalModel, fold_mirrors, fold_path, scanners
from raycrafter.core.field_launch import (
    local_z,
    pupil_points,
)
from raycrafter.core.media import set_gap_medium
from raycrafter.core.optic_builder import build_optic
from raycrafter.core.ray_launch import (
    join_rays,
    launch_fields,
    trace_rays,
)
from raycrafter.core.state import (
    BeamField,
    BeamProfile,
    MirrorScan,
    OpticalState,
    PlacedLens,
    PlacedMirror,
    ScanPattern,
)
from raycrafter.core.zmx_export import save_zmx
from raycrafter.core.zmx_import import ZmxImportError, load_zmx
from raycrafter.core.zmx_scanner import SCANNER_MARKER

MODEL = OpticalModel(empty=True)
CATALOG = MODEL.catalog
TOLERANCE_MM = 1e-9


# ------------------------------------------------------------------------------ the benches


def _bench(elements, image_z: float, source_z: float, angles=(0.0,)) -> OpticalState:
    return OpticalState(
        elements=list(elements),
        image_z=image_z,
        source_z=source_z,
        source_gap_locked=False,
        fields=[
            BeamField(diameter_mm=4.0, angle_deg=angle, wavelength_nm=550.0) for angle in angles
        ],
    )


def _scanning(state: OpticalState, scans: dict[int, MirrorScan]) -> OpticalState:
    for index, scan in scans.items():
        scanners.set_scan(state, index, scan)
    return state


def behind_a_lens(
    pivot_mm: float = 0.0, turn_deg: float = 90.0, image_z: float = 180.0
) -> OpticalState:
    """A 4f relay of ideal lenses (f = 50 and 40) with one scanner in the middle, behind the
    first lens, and a plain fold after it; beams on the axis and at 1 degree.

    Ideal lenses, so that the check sees only the mirrors: a glass lens read by Optiland from
    the file has Optiland's catalogue index, which differs from RayCrafter's by about 1e-7
    (1e-5 mm at this image, with the scanner at rest); glass behind fold mirrors is checked in
    ``test_zmx_fold_export``, against Optiland's own straight file. The fold puts the second
    lens behind two mirrors: Optiland 0.6.3's thin lens sent back a ray travelling towards -z
    (behind an odd number of mirrors), evaluation#21, fixed in 0.7.0 (optiland#1109). The file
    is right: Zemax agrees with RayCrafter there (``fold_SMOD45`` in the evaluation, rays to
    4e-15 mm)."""
    first = MODEL.make_paraxial_lens(50.0, z=50.0)
    scanner = fold_mirrors.make_mirror(100.0, diameter_mm=25.0, turn_deg=turn_deg)
    fold = fold_mirrors.make_mirror(115.0, diameter_mm=40.0, turn_deg=0.0)
    second = MODEL.make_paraxial_lens(40.0, z=140.0)
    state = _bench(
        [first, scanner, fold, second], image_z=image_z, source_z=50.0, angles=(0.0, 1.0)
    )
    return _scanning(state, {1: MirrorScan(6.0, 5, pivot_mm)})


def pivot_behind_the_face() -> OpticalState:
    """The relay above with the scanner turning 5 mm behind its face, folding down, and the
    image 20 mm past the focus: at the focus a ray's place depends on its angle alone, so the
    walk a pivot gives would not be seen there."""
    return behind_a_lens(pivot_mm=5.0, turn_deg=270.0, image_z=200.0)


def xy_pair(pattern: ScanPattern = ScanPattern.LINES_AND_OUTLINE) -> OpticalState:
    """Two scanners close coupled, 12 mm apart (the first folds up, the second sideways, with a
    pivot 2 mm behind its face: after one mirror, where Zemax's z points back), then a scan
    lens (an ideal lens, f = 100) and the image 30 mm past its focus (where the walk shows)."""
    first = fold_mirrors.make_mirror(60.0, diameter_mm=15.0, turn_deg=90.0)
    second = fold_mirrors.make_mirror(72.0, diameter_mm=15.0, turn_deg=0.0)
    lens = MODEL.make_paraxial_lens(100.0, z=172.0)
    state = _bench([first, second, lens], image_z=302.0, source_z=40.0)
    state.scan_pattern = pattern
    return _scanning(state, {0: MirrorScan(8.0, 3, 0.0), 1: MirrorScan(4.0, 3, 2.0)})


def _with_curved_mirror(elements, image_z: float, scanner_index: int, pivot_mm: float = 0.0):
    state = _bench(elements, image_z=image_z, source_z=40.0)
    return _scanning(state, {scanner_index: MirrorScan(6.0, 5, pivot_mm)})


def concave(z: float) -> PlacedMirror:
    """A concave sphere, R = 200 mm (f = 100), at normal incidence (#373)."""
    return fold_mirrors.make_mirror(z, radius_mm=200.0, diameter_mm=40.0)


def scanner_fold_curved() -> OpticalState:
    """A scanner, a flat fold, then a concave mirror that focuses the scan (image 10 mm past
    the focus): the break that ends the fold comes right before the curved mirror's surface."""
    return _with_curved_mirror(
        [
            fold_mirrors.make_mirror(60.0, diameter_mm=20.0, turn_deg=90.0),
            fold_mirrors.make_mirror(80.0, diameter_mm=30.0, turn_deg=0.0),
            concave(120.0),
        ],
        image_z=230.0,
        scanner_index=0,
    )


def fold_curved_scanner() -> OpticalState:
    """A flat fold, a concave mirror, then a scanner in the converging light."""
    return _with_curved_mirror(
        [
            fold_mirrors.make_mirror(60.0, diameter_mm=20.0, turn_deg=90.0),
            concave(100.0),
            fold_mirrors.make_mirror(150.0, diameter_mm=25.0, turn_deg=0.0),
        ],
        image_z=210.0,
        scanner_index=2,
    )


def folds_round_curved_scanner() -> OpticalState:
    """A flat fold, a concave mirror, another flat fold, then a scanner with a pivot 3 mm
    behind its face: the scanner is the third flat mirror, and must not be taken for the
    second."""
    return _with_curved_mirror(
        [
            fold_mirrors.make_mirror(60.0, diameter_mm=20.0, turn_deg=90.0),
            concave(100.0),
            fold_mirrors.make_mirror(130.0, diameter_mm=30.0, turn_deg=180.0),
            fold_mirrors.make_mirror(160.0, diameter_mm=25.0, turn_deg=270.0),
        ],
        image_z=215.0,
        scanner_index=3,
        pivot_mm=3.0,
    )


def in_water(state: OpticalState) -> OpticalState:
    """The bench with water round its mirrors (#201): from the first lens on, or the source."""
    first_is_lens = isinstance(state.elements[0], PlacedLens)
    set_gap_medium(state, 0 if first_is_lens else -1, "WATER")
    return state


BENCHES = {
    "behind a lens": behind_a_lens,
    "xy pair": xy_pair,
    "pivot behind the face": pivot_behind_the_face,
    "scanner, fold, curved mirror": scanner_fold_curved,
    "fold, curved mirror, scanner": fold_curved_scanner,
    "fold, curved mirror, fold, scanner": folds_round_curved_scanner,
    "behind a lens, in water": lambda: in_water(behind_a_lens()),
    "xy pair in water": lambda: in_water(xy_pair()),
    "fold, curved mirror, scanner in water": lambda: in_water(fold_curved_scanner()),
}


# ------------------------------------------------------------------------- the file, natively


def exported(state: OpticalState, tmp_path: Path, name: str = "scanner.zmx") -> Path:
    path = tmp_path / name
    save_zmx(state, str(path))
    return path


def configurations(text: str) -> tuple[int, list[tuple[int, int, float, int]]]:
    """The file's configuration count and its rows: (surface, configuration, value, PARM)."""
    count = int(re.search(r"(?m)^MNUM (\d+)", text).group(1))
    rows = [
        (int(surface), int(configuration), float(value), int(parameter))
        for surface, configuration, value, parameter in re.findall(
            r"(?m)^PRAM\s+(\d+)\s+(\d+)\s+(\S+)\s+\S+\s+(\d+)", text
        )
    ]
    return count, rows


def in_configuration(text: str, number: int) -> str:
    """The file as Zemax shows it in configuration ``number``: each row's value in its PARM."""
    _count, rows = configurations(text)
    blocks = re.split(r"(?m)^(?=SURF )", text)
    for surface, configuration, value, parameter in rows:
        if configuration != number:
            continue
        block = blocks[surface + 1]
        block, replaced = re.subn(
            rf"(?m)^  PARM {parameter} .*$", f"  PARM {parameter} {value!r}", block
        )
        assert replaced == 1
        blocks[surface + 1] = block
    return "".join(blocks)


def read_in_optiland(path: Path):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return load_zemax_file(str(path))


def largest_difference_mm(state: OpticalState, tmp_path: Path) -> float:
    """The largest distance on the image plane between a ray of Optiland's native trace of each
    configuration of the written (folded) file and the same ray of RayCrafter's unfolded trace
    of that scan position's fields (every ray of every field, at every scan point)."""
    text = exported(state, tmp_path).read_text(encoding="ascii")
    count, _rows = configurations(text)
    points = scanners.scan_points(state)
    assert count == len(points)
    legs = fold_path.legs(state)
    pupil_x, pupil_y = pupil_points("hexapolar", 37)
    worst = 0.0
    for number, point in enumerate(points, start=1):
        path = tmp_path / f"configuration_{number}.zmx"
        path.write_text(in_configuration(text, number), encoding="ascii")
        folded = read_in_optiland(path)

        ours = build_optic(state)
        lights = [light for light in state.fields if light.scan_angles_deg == point]
        rays = join_rays(launch_fields(state, lights, ours, pupil_x, pupil_y))
        start = [np.array(getattr(rays, name), dtype=float) for name in "xyzLMN"]
        trace_rays(ours, rays)
        assert np.all(np.asarray(rays.i) > 0)  # nothing clipped: every ray is compared
        want = np.column_stack([np.asarray(rays.x, float), np.asarray(rays.y, float)])

        # The same rays in Optiland's space for the folded file: before the first mirror the
        # path axes are space's, up to a shift that the image plane gives.
        image = np.asarray(folded.surfaces.surfaces[-1].geometry.cs.position_in_gcs, float)
        shift = image.ravel() - np.array(fold_path.to_space(legs, 0.0, 0.0, state.image_z))
        bench_z = start[2] - local_z(state, ours, 0.0)
        native = RealRays(
            x=start[0] + shift[0],
            y=start[1] + shift[1],
            z=bench_z + shift[2],
            L=start[3],
            M=start[4],
            N=start[5],
            intensity=np.ones_like(start[0]),
            wavelength=np.asarray(rays.w, float),
        )
        folded.surfaces.trace(native)
        hit = [
            np.asarray(getattr(native, name), float) - offset for name, offset in zip("xyz", shift)
        ]
        x, y, _ = fold_path.to_path(legs, *hit, leg=len(legs) - 1)
        got = np.column_stack([x, y])
        assert np.all(np.isfinite(got))
        worst = max(worst, float(np.max(np.abs(got - want))))
    return worst


@pytest.mark.parametrize("make_state", list(BENCHES.values()), ids=list(BENCHES))
def test_optilands_reader_traces_every_configuration_as_raycrafter_scans(tmp_path, make_state):
    state = make_state()
    in_a_medium = any(element.medium_after != "air" for element in state.elements)
    # The file's water is a model glass, its index within 1e-6 of the bench's (``zmx_media``).
    tolerance_mm = 1e-3 if in_a_medium else TOLERANCE_MM
    assert largest_difference_mm(state, tmp_path) < tolerance_mm


def test_the_scan_moves_the_spot_so_the_check_has_teeth(tmp_path):
    """The configurations differ: the scanned spots are millimetres apart, so a wrong sign or a
    pivot left out would be seen far above the tolerance."""
    state = behind_a_lens()
    optic = build_optic(state)
    ends = []
    for angle in (-6.0, 6.0):
        (light,) = [
            each
            for each in state.fields
            if each.scan_angles_deg == (angle,) and each.angle_deg == 0.0
        ]
        rays = join_rays(launch_fields(state, [light], optic, np.zeros(1), np.zeros(1)))
        trace_rays(optic, rays)
        ends.append(float(rays.y[0]))
    assert abs(ends[1] - ends[0]) > 5.0


# ------------------------------------------------------------------------------ what is written


def blocks_of(path: Path) -> list[list[str]]:
    text = path.read_text(encoding="ascii")
    return [
        [line.strip() for line in block.split("\n") if line.strip()]
        for block in re.split(r"(?m)^(?=SURF )", text)[1:]
    ]


def parm(block: list[str], number: int) -> float:
    (value,) = [
        float(line.split()[2]) for line in block if line.split()[:2] == ["PARM", str(number)]
    ]
    return value


def thickness(block: list[str]) -> float:
    (value,) = [float(line.split()[1]) for line in block if line.split()[:1] == ["DISZ"]]
    return value


def test_a_scanner_is_its_fold_with_breaks_that_turn_the_mirror_about_the_pivot(tmp_path):
    path = exported(pivot_behind_the_face(), tmp_path)
    blocks = blocks_of(path)
    mirror = next(
        n for n, block in enumerate(blocks) if "GLAS MIRROR 0 0 1.5 40 0 0 0 0 0 0" in block
    )
    fold, to_pivot, turning = blocks[mirror - 3 : mirror]
    back_to_pivot, returning, second = blocks[mirror + 1 : mirror + 4]
    assert parm(fold, 3) == parm(second, 3) == -45.0  # folding down (turn 270)
    assert (thickness(to_pivot), thickness(turning)) == (5.0, -5.0)
    assert (thickness(back_to_pivot), thickness(returning)) == (5.0, -5.0)
    assert any(line.startswith(f"COMM {SCANNER_MARKER} ") for line in turning)
    # Saved in the configuration at rest; 5 configurations, the third active.
    assert parm(turning, 3) == parm(returning, 3) == 0.0
    text = path.read_text(encoding="ascii")
    assert "MNUM 5 3" in text
    _count, rows = configurations(text)
    turns = [value for surface, _c, value, _p in rows if surface == mirror - 1]
    # A positive angle is a larger incidence: half the angle more tilt, here about -x.
    assert turns == [3.0, 1.5, 0.0, -1.5, -3.0]


def test_a_design_without_scanners_has_no_configurations(tmp_path):
    state = behind_a_lens()
    scanners.set_scan(state, 1, None)
    assert "MNUM" not in exported(state, tmp_path).read_text(encoding="ascii")


# ------------------------------------------------------------------------------ the round trip


def round_trip(state: OpticalState, tmp_path: Path):
    return load_zmx(str(exported(state, tmp_path)), CATALOG)


def assert_same_scan(original: OpticalState, loaded: OpticalState) -> None:
    """The same elements at the same distances, the same scanners and scan, the same fields."""
    assert [type(element) for element in loaded.elements] == [
        type(element) for element in original.elements
    ]
    shift = loaded.elements[0].z - original.elements[0].z
    assert loaded.source_medium == original.source_medium
    for before, after in zip(original.elements, loaded.elements, strict=True):
        assert after.medium_after == before.medium_after
        assert after.z - shift == pytest.approx(before.z, abs=1e-9)
        if isinstance(before, PlacedMirror):
            assert (after.incidence_deg, after.turn_deg) == pytest.approx(
                (before.incidence_deg, before.turn_deg), abs=1e-9
            )
            assert after.scan == before.scan
        if isinstance(before, PlacedLens):
            assert (after.part_number, after.is_paraxial) == (
                before.part_number,
                before.is_paraxial,
            )
    assert loaded.image_z - shift == pytest.approx(original.image_z, abs=1e-9)
    assert loaded.scan_pattern == original.scan_pattern
    assert [
        (light.scan_angles_deg, light.angle_deg, light.diameter_mm, light.wavelength_nm)
        for light in loaded.fields
    ] == [
        (light.scan_angles_deg, light.angle_deg, light.diameter_mm, light.wavelength_nm)
        for light in original.fields
    ]


@pytest.mark.parametrize("make_state", list(BENCHES.values()), ids=list(BENCHES))
def test_a_design_with_scanners_comes_back(tmp_path, make_state):
    state = make_state()
    loaded = round_trip(state, tmp_path)
    assert_same_scan(state, loaded.state)
    assert any("became scanning mirrors" in note for note in loaded.notes)
    assert not any("Only configuration" in note for note in loaded.notes)


@pytest.mark.parametrize("pattern", [ScanPattern.LINES_AND_CORNERS, ScanPattern.GRID])
def test_each_scan_pattern_comes_back(tmp_path, pattern):
    state = xy_pair(pattern)
    scanners.set_scan(state, 0, MirrorScan(8.0, 5, 0.0))
    scanners.set_scan(state, 1, MirrorScan(4.0, 5, 2.0))  # 5 x 5: the patterns differ
    assert_same_scan(state, round_trip(state, tmp_path).state)


@pytest.mark.parametrize("profile", ["gaussian", "uniform"])
def test_the_beam_comes_back_as_wide_and_with_its_profile(tmp_path, profile):
    """A scanned Gaussian beam is written with a pupil 1.5 times its 1/e^2 width, and came back
    that much wider."""
    state = behind_a_lens()
    state.beam_profile = BeamProfile(profile)
    loaded = round_trip(state, tmp_path).state
    assert loaded.beam_profile == profile
    assert loaded.gaussian_fill_factor == 1.0
    assert [light.diameter_mm for light in loaded.fields] == pytest.approx([4.0] * 10)


def test_a_scanner_first_in_collimated_light_comes_back_as_a_scanner(tmp_path):
    """Without RayCrafter's marker, a first galvo in collimated light is imported as beams
    (``zmx_galvo``); RayCrafter's own scanner comes back as itself."""
    state = xy_pair()
    loaded = round_trip(state, tmp_path).state
    assert [element.scan is not None for element in loaded.elements[:2]] == [True, True]


def test_a_mirror_turned_part_way_along_comes_back_as_a_scanner_without_the_marker(tmp_path):
    """Another program's file: no marker, but the mirror is not first, so it is a scanner."""
    state = behind_a_lens(pivot_mm=2.0)
    path = exported(state, tmp_path)
    text = re.sub(rf"(?m)^  COMM {SCANNER_MARKER} .*\n", "", path.read_text(encoding="ascii"))
    assert SCANNER_MARKER not in text
    path.write_text(text, encoding="ascii")
    assert_same_scan(state, load_zmx(str(path), CATALOG).state)


def test_the_configuration_nearest_rest_is_active_and_selected_on_import(tmp_path):
    state = behind_a_lens()
    loaded = round_trip(state, tmp_path).state
    assert loaded.selected_field.scan_angles_deg == (0.0,)


# ------------------------------------------------------------------------------ refused files


def edited(tmp_path: Path, state: OpticalState, change) -> str:
    """The file written for ``state`` with ``change`` made to its text, as the import's message."""
    path = exported(state, tmp_path)
    path.write_text(change(path.read_text(encoding="ascii")), encoding="ascii")
    with pytest.raises(ZmxImportError) as error:
        load_zmx(str(path), CATALOG)
    return str(error.value)


def with_row(text: str, operand: int, configuration: int, value: float) -> str:
    """The text with one configuration's value of the scanner's break (operand 0) or of its
    return break (operand 1) changed."""
    _count, rows = configurations(text)
    surface = sorted({row[0] for row in rows})[operand]
    (old,) = [row[2] for row in rows if row[:2] == (surface, configuration)]
    start = f"PRAM {surface:3d} {configuration:3d} "
    return text.replace(start + f"{old:.12E}", start + f"{value:.12E}")


def test_uneven_angles_are_refused_with_the_angles(tmp_path):
    message = edited(
        tmp_path,
        behind_a_lens(),
        lambda text: with_row(with_row(text, 0, 4, 1.0), 1, 4, -1.0),
    )
    assert "optical angles -6, -3, 0, 2, 6 degrees" in message


def test_configurations_that_change_anything_else_are_refused(tmp_path):
    message = edited(
        tmp_path,
        behind_a_lens(),
        lambda text: text + '\nTHIC   2   1 1.0E+01 0 0 0 1 1 1.0E+00 0.0E+00 0 "" 0',
    )
    assert "change more than the scanning mirrors' turns" in message


def test_a_return_break_that_does_not_follow_is_refused(tmp_path):
    message = edited(tmp_path, behind_a_lens(), lambda text: with_row(text, 1, 1, -2.0))
    assert "does not undo its turn" in message


def test_a_mirror_turned_out_of_its_plane_part_way_along_is_refused(tmp_path):
    """A TWINKLE-kind galvo turns about the other axis; part way along the path RayCrafter's
    scanner turns in its plane of incidence only."""

    state = behind_a_lens()
    path = exported(state, tmp_path)
    blocks = re.split(r"(?m)^(?=SURF )", path.read_text(encoding="ascii"))
    # Tilt the scanner's own break about y instead of x (the fold tilts about x).
    turning = next(n for n, block in enumerate(blocks) if SCANNER_MARKER in block)
    blocks[turning] = blocks[turning].replace("  PARM 4 0\n", "  PARM 4 1.0\n")
    path.write_text("".join(blocks), encoding="ascii")
    with pytest.raises(ZmxImportError, match="out of its plane of incidence"):
        load_zmx(str(path), CATALOG)


def test_a_mirror_tilted_in_its_fold_with_no_configurations_is_refused_as_such(tmp_path):
    """Another program's file: an extra tilt pair round a mirror part way along, fixed (no
    configurations). The reason names the fixed tilt, not a scan."""
    path = exported(behind_a_lens(), tmp_path)
    text = re.sub(r"(?m)^(MNUM|PRAM).*\n?", "", path.read_text(encoding="ascii"))
    blocks = re.split(r"(?m)^(?=SURF )", text)
    turning = next(n for n, block in enumerate(blocks) if SCANNER_MARKER in block)
    blocks[turning] = blocks[turning].replace("  PARM 3 0\n", "  PARM 3 1.5\n")
    blocks[turning + 2] = blocks[turning + 2].replace("  PARM 3 0\n", "  PARM 3 -1.5\n")
    path.write_text("".join(blocks), encoding="ascii")
    with pytest.raises(ZmxImportError, match="tilted 1.5 degrees more than its fold") as error:
        load_zmx(str(path), CATALOG)
    assert "configuration" in str(error.value) and "-max" not in str(error.value)


def test_a_scanner_s_name_is_written_as_an_ascii_comment(tmp_path):
    """A user's name for a scanner goes into the ZMX comment as ASCII on one line, as a fold
    mirror's does (review before main)."""
    state = pivot_behind_the_face()
    scanner = next(element for element in state.elements if getattr(element, "scan", None))
    scanner.label = "Galvo é\n1"
    text = exported(state, tmp_path).read_text(encoding="utf-8", errors="replace")
    assert f"COMM {SCANNER_MARKER} Galvo e 1" in text
