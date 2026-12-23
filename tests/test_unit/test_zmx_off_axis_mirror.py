"""Off-axis parabolas in ZMX files (#376): Thorlabs' own files, export and round trip.

Thorlabs' MPD129-G01 and MPD269-G01 (``tests/data/zemax``, evaluation#196) are imported and
traced to Zemax's 1-degree RMS spot radii. Written files are traced by Optiland's own reader
(real reflection off the decentred paraboloid, negative thicknesses) to the bench's spots, and
read back to the same bench.
"""

from __future__ import annotations

import math
import warnings
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from optiland.fileio import load_zemax_file

from raycrafter.core import fold_mirrors, off_axis_parabola, pupil_fit, zmx_off_axis_mirror
from raycrafter.core.analysis import SPOT_RINGS, spot_pupil, trace_fast
from raycrafter.core.examples import make_paraxial_lens
from raycrafter.core.field_launch import (
    pupil_points,
    transmitted,
)
from raycrafter.core.fields import swung_to_angle
from raycrafter.core.media import set_gap_medium
from raycrafter.core.model import OpticalModel
from raycrafter.core.optic_builder import build_optic
from raycrafter.core.project_file import load_project, save_project
from raycrafter.core.ray_launch import (
    launch_rays,
    trace_rays,
)
from raycrafter.core.spots import PATTERN
from raycrafter.core.state import (
    BeamField,
    MirrorShape,
    ObjectPoint,
    OpticalState,
    PlacedMirror,
)
from raycrafter.core.stop import set_stop
from raycrafter.core.zmx_errors import ZmxImportError
from raycrafter.core.zmx_export import save_zmx
from raycrafter.core.zmx_import import load_zmx
from raycrafter.core.zmx_left_out import left_out_of_zmx
from tests.test_unit.test_parabolic_scan_engine_paper import ON_AXES, hand_built

DATA = Path(__file__).parents[1] / "data" / "zemax"
CATALOG = OpticalModel(empty=True).catalog
RINGS = 12  # Zemax's hexapolar 12 rings: 469 rays, its "same rays" spot


def rms_radius_um(points: np.ndarray) -> float:
    centred = points - points.mean(axis=0)
    return 1e3 * math.sqrt(float(np.mean(np.sum(centred**2, axis=1))))


def bench_spot_um(state: OpticalState, angle_deg: float) -> float:
    """The RMS spot radius (um) at the image of the first beam swung to ``angle_deg``."""
    optic = build_optic(state)
    pupil_x, pupil_y = pupil_points("hexapolar", RINGS)
    beam = swung_to_angle(state, state.fields[0], angle_deg)
    rays = trace_rays(optic, launch_rays(state, beam, optic, pupil_x, pupil_y))
    assert np.all(np.asarray(rays.i) > 0)
    return rms_radius_um(np.column_stack([np.asarray(rays.x), np.asarray(rays.y)]))


# ------------------------------------------------------------------------- Thorlabs' files


@pytest.mark.parametrize(
    "part, reflected_mm, diameter_mm, zemax_spot_um",
    [("MPD129-G01", 50.8, 25.4, 144.804), ("MPD269-G01", 152.4, 50.8, 287.605)],
)
def test_thorlabs_files_import_with_zemax_spots(part, reflected_mm, diameter_mm, zemax_spot_um):
    """Zemax's numbers (evaluation#196, same rays): its EFL is the parent f (25.4, 76.2 mm);
    RayCrafter's focal length is the reflected one, which is the distance to the focus."""
    imported = load_zmx(DATA / f"thorlabs_{part}.zmx", CATALOG)
    state = imported.state
    (mirror,) = state.elements
    assert isinstance(mirror, PlacedMirror) and mirror.is_off_axis
    assert (mirror.off_axis_deg, mirror.collimates, mirror.is_stop) == (90.0, False, True)
    assert mirror.focal_length_mm == pytest.approx(reflected_mm)
    assert mirror.diameter_mm == pytest.approx(diameter_mm)
    assert state.image_z - mirror.z == pytest.approx(reflected_mm)
    assert any("entrance pupil" in note for note in imported.notes)
    assert bench_spot_um(state, 0.0) < 1e-6
    assert bench_spot_um(state, 1.0) == pytest.approx(zemax_spot_um, rel=1e-3)


def test_real_ray_aiming_on_an_oap_stop_is_not_copied_and_says_so(tmp_path):
    """#463: with RAIM real, Zemax aims each beam at the parent's vertex, off the mirror (406 of
    469 rays miss it on the axis; evaluation ``oap_MPD129_real_ray_aiming``). RayCrafter keeps
    the beams on the mirror, pivoting where the light meets it, and says so."""
    text = (DATA / "thorlabs_MPD129-G01.zmx").read_bytes().decode("utf-16")
    assert text.count("RAIM 0 0 ") == 1
    path = tmp_path / "real_aiming.zmx"
    path.write_text(text.replace("RAIM 0 0 ", "RAIM 0 2 "))
    imported = load_zmx(path, CATALOG)

    assert any("parent paraboloid's vertex" in note for note in imported.notes)
    assert not any("makes no difference" in note for note in imported.notes)
    (mirror,) = imported.state.elements
    # No pivot of its own: the beams pivot on the source plane, which is on the mirror.
    assert imported.state.fields[0].pivot_z_mm is None
    assert imported.state.source_z == pytest.approx(mirror.z)
    assert bench_spot_um(imported.state, 0.0) < 1e-6
    assert bench_spot_um(imported.state, 1.0) > 0.0  # every ray reaches the image


def test_a_break_behind_that_misses_the_reflected_light_is_refused(tmp_path):
    text = (DATA / "thorlabs_MPD129-G01.zmx").read_bytes().decode("utf-16")
    assert "PARM 3 -90" in text
    path = tmp_path / "turned.zmx"
    path.write_text(text.replace("PARM 3 -90", "PARM 3 -80"))
    with pytest.raises(ZmxImportError, match="does not turn the axes onto the reflected light"):
        load_zmx(path, CATALOG)


def _oap_file(tmp_path: Path, mirror_lines: str, to_mirror_mm: float, break_lines: str) -> Path:
    """A 90 degree off-axis parabola of a 101.6 or 95.3 mm parent as its vendor writes it: a
    dummy surface, the mirror surface with its own decentre, a coordinate break, the image."""
    path = tmp_path / "vendor.zmx"
    path.write_text(
        "MODE SEQ\nUNIT MM X W X CM MR CPMM\nENPD 25.4\nGCAT SCHOTT\nRAIM 0 0 1 1 0 0 0 0 0 1\n"
        "FTYP 0 0 1 1 0 0 0 1\nXFLN 0\nYFLN 0\nFWGN 1\nWAVM 1 0.55 1\nPWAV 1\n"
        "SURF 0\n  TYPE STANDARD\n  CURV 0.0\n  DISZ INFINITY\n"
        f"SURF 1\n  TYPE STANDARD\n  CURV 0.0\n  DISZ {to_mirror_mm}\n"
        f"SURF 2\n  STOP\n  TYPE STANDARD\n{mirror_lines}  GLAS MIRROR 0 0\n  CONI -1\n"
        f"SURF 3\n  TYPE COORDBRK\n{break_lines}  DISZ 0\n"
        "SURF 4\n  TYPE STANDARD\n  CURV 0.0\n  DISZ 0\n"
    )
    return path


def test_a_dummy_surface_behind_the_point_the_light_meets_is_left_out(tmp_path):
    """#533: Thorlabs' MPD189-P01 has its first surface 76.2 mm in front of the parent's vertex,
    but the light meets the mirror 101.6 mm in front of it."""
    path = _oap_file(
        tmp_path,
        "  COMM MPD189-P01\n  CURV -4.921259842519684971E-03\n  SCBD 1 0 0 0 -203.2 0 0 0\n"
        "  DISZ -101.6\n  CLAP 0 12.7 0\n  OBDC 0 203.2\n",
        76.2,
        "  PARM 3 -90\n",
    )
    imported = load_zmx(path, CATALOG)
    (mirror,) = imported.state.elements
    assert mirror.oap_part is not None and mirror.oap_part.part_number == "MPD189-P01"
    assert mirror.focal_length_mm == pytest.approx(203.2)
    assert imported.state.image_z - mirror.z == pytest.approx(203.2)
    assert bench_spot_um(imported.state, 0.0) < 1e-6
    assert any("25.4 mm out of order" in note for note in imported.notes)


def test_an_edmund_file_that_takes_its_decentre_back(tmp_path):
    """#533: Edmund's files take the mirror's decentre back behind it (a second SCBD), and
    36599's is decentred by 190.5 mm for a mirror drawn for 190.6 mm. Its image is then 0.1 mm
    beyond the focus: Zemax's largest ray height there, its DIAM, is 0.0144109 mm."""
    path = _oap_file(
        tmp_path,
        "  COMM 36599\n  CURV -5.246589716684160222E-03\n  SCBD 1 0 0 0 -190.5 0 0 0\n"
        "  SCBD 2 0 0 0 190.5 0 0 0\n  DISZ -95.299999999999926\n  CLAP 0 25.4 0\n"
        "  OBDC 0 190.5\n",
        150.0,
        "  PARM 2 -190.6\n  PARM 3 -89.969931368040946\n",
    )
    path.write_text(path.read_text().replace("ENPD 25.4", "ENPD 50.8"))
    state = load_zmx(path, CATALOG).state
    (mirror,) = state.elements
    assert mirror.oap_part is not None and mirror.oap_part.part_number == "36599"
    assert state.image_z - mirror.z == pytest.approx(190.6, abs=1e-3)
    optic = build_optic(state)
    angles = np.linspace(0.0, 2.0 * np.pi, 361)
    rim = launch_rays(state, state.fields[0], optic, np.cos(angles), np.sin(angles))
    rays = trace_rays(optic, rim)
    largest_mm = np.max(np.hypot(np.asarray(rays.x), np.asarray(rays.y)))
    assert largest_mm == pytest.approx(0.014410906, rel=0.01)


# ------------------------------------------------------------------------- export


def oap(reflected_mm, theta_deg, turn_deg, z, collimates=False) -> PlacedMirror:
    settings = fold_mirrors.off_axis_settings(reflected_mm, theta_deg, collimates)
    return fold_mirrors.make_mirror(z, **settings, diameter_mm=25.4, turn_deg=turn_deg)


def oap_bench(*mirrors: PlacedMirror, image_z: float) -> OpticalState:
    state = OpticalModel(empty=True).state
    state.elements.extend(mirrors)
    state.source_z = 30.0
    state.image_z = image_z
    state.fields = [
        BeamField(diameter_mm=10.0, angle_deg=angle, wavelength_nm=550.0) for angle in (0.0, 0.5)
    ]
    return state


@pytest.mark.parametrize("medium", ["air", "WATER"])
@pytest.mark.parametrize("turn_deg", [0.0, 90.0, 180.0, 270.0])
def test_optiland_traces_the_written_file_as_the_bench(tmp_path, turn_deg, medium):
    state = oap_bench(oap(50.8, 90.0, turn_deg, z=50.8), image_z=101.6)
    set_gap_medium(state, -1, medium)
    path = tmp_path / "oap.zmx"
    save_zmx(state, path)
    with warnings.catch_warnings():
        # Optiland's reader warns of "gimbal lock" turning a 90 degree tilt about y into its
        # own angles; the system it makes is right.
        warnings.simplefilter("ignore", UserWarning)
        optic = load_zemax_file(str(path))
    for field_y, angle_deg in ((0.0, 0.0), (1.0, 0.5)):
        optic.trace(0.0, field_y, 0.55, RINGS, "hexapolar")
        image = optic.image_surface
        # Optiland gives the hits in global axes: the spread is measured in 3D.
        points = np.column_stack([np.asarray(getattr(image, name)) for name in "xyz"])
        expected_um = bench_spot_um(state, angle_deg)
        assert rms_radius_um(points) == pytest.approx(expected_um, rel=1e-9, abs=1e-9)


@pytest.mark.parametrize(
    "mirrors",
    [
        [(50.8, 90.0, 270.0, False)],
        [(80.0, 60.0, 0.0, False)],
        [(50.8, 90.0, 270.0, False), (101.6, 90.0, 270.0, True)],  # a Z, afocal
        [(50.8, 90.0, 90.0, False), (50.8, 90.0, 90.0, True), (60.0, 30.0, 180.0, False)],
    ],
)
@pytest.mark.parametrize("medium", ["air", "WATER"])
def test_round_trip(tmp_path, mirrors, medium):
    placed, z = [], 50.8
    for reflected_mm, theta_deg, turn_deg, collimates in mirrors:
        placed.append(oap(reflected_mm, theta_deg, turn_deg, z, collimates))
        z += reflected_mm + 40.0
    state = oap_bench(*placed, image_z=z)
    set_gap_medium(state, -1, medium)
    path = tmp_path / "oaps.zmx"
    save_zmx(state, path)
    back = load_zmx(path, CATALOG).state
    assert len(back.elements) == len(placed)
    shift = back.elements[0].z - placed[0].z
    for read, written in zip(back.elements, placed):
        assert isinstance(read, PlacedMirror)
        assert read.z - shift == pytest.approx(written.z)
        assert (read.off_axis_deg, read.turn_deg, read.collimates) == pytest.approx(
            (written.off_axis_deg, written.turn_deg, written.collimates)
        )
        assert read.radius_mm == pytest.approx(written.radius_mm)
        assert read.diameter_mm == pytest.approx(written.diameter_mm)
        assert read.medium_after == written.medium_after == medium
    assert back.source_medium == medium
    assert back.image_z - shift == pytest.approx(state.image_z)
    assert bench_spot_um(back, 0.5) == pytest.approx(bench_spot_um(state, 0.5), rel=1e-9)


@pytest.mark.parametrize("turn_deg", [0.0, 90.0, 180.0, 270.0])
@pytest.mark.parametrize("mirrors_in_front", [0, 1, 2])
def test_a_collimating_oap_behind_an_odd_number_of_mirrors_has_its_axis_reversed(
    tmp_path, turn_deg, mirrors_in_front
):
    # Light from the focus meets the paraboloid twice, from opposite sides of the surface.
    # Behind an odd number of mirrors Zemax took the point behind the ray and stopped every ray
    # (#367); with the parent's axes turned half a turn about x (the curvature's sign changed)
    # it meets the face. Zemax's probes in evaluation, 2026-12-21.
    placed = [oap(50.8, 90.0, 90.0, z=50.8 + 150.0 * n) for n in range(mirrors_in_front)]
    placed.append(oap(50.8, 90.0, turn_deg, z=400.0, collimates=True))
    state = oap_bench(*placed, image_z=500.0)
    path = tmp_path / "oap.zmx"
    save_zmx(state, path)
    text = path.read_text(encoding="utf-8")
    curvatures = [float(line.split()[1]) for line in text.splitlines() if line.startswith("  CURV")]
    reversed_axis = mirrors_in_front % 2 == 1
    assert [value for value in curvatures if value][-1] == pytest.approx(
        (1.0 if reversed_axis else -1.0) / 50.8  # 1 / (2 f_parent), f_parent = 25.4 mm
    )
    assert "COMM at the face" not in text


@pytest.mark.parametrize("part", ["MPD129-G01", "MPD269-G01"])
def test_an_imported_oap_is_the_same_after_a_project_file(tmp_path, part):
    """#518: it was read as an ellipse at 45.00000000000001 degrees, and a project file, which
    makes it anew, gave another mirror."""
    state = load_zmx(DATA / f"thorlabs_{part}.zmx", CATALOG).state
    (mirror,) = state.elements
    assert mirror.shape == MirrorShape.ROUND
    assert mirror.incidence_deg == 0.5 * mirror.off_axis_deg == 45.0
    save_project(state, tmp_path / "oap.raycrafter")
    assert load_project(tmp_path / "oap.raycrafter").elements == [mirror]


def test_a_turn_that_is_not_a_right_angle_is_refused(tmp_path):
    state = oap_bench(oap(50.8, 90.0, 45.0, z=50.8), image_z=101.6)
    with pytest.raises(ValueError, match="0, 90, 180 or 270"):
        save_zmx(state, tmp_path / "oap.zmx")


@pytest.mark.parametrize("tilts", [(10.0, 20.0, 30.0), (0.0, 90.0, 0.0), (30.0, -90.0, 0.0)])
def test_break_tilts_undo_break_rotation(tilts):
    """A break's tilts from its turn of the axes (Zemax's order 0); at 90 degrees about y all
    of the turn about x and z goes about x."""
    rotation = zmx_off_axis_mirror.break_rotation(*tilts)
    assert zmx_off_axis_mirror.break_tilts(rotation) == pytest.approx(tilts)


def test_an_oap_as_the_stop_stays_the_stop(tmp_path):
    """Written as a flat stop where the light meets the mirror (Zemax's pupil there, not in
    the parent's vertex plane), and read back onto the mirror."""
    model = OpticalModel(empty=True)
    model.insert_elements([oap(50.8, 90.0, 270.0, z=50.8)])
    state = model.state
    state.source_gap_locked = False
    state.source_z, state.image_z = 30.0, 101.6
    state.fields = [BeamField(diameter_mm=20.0, angle_deg=a, wavelength_nm=550.0) for a in (0, 1)]
    model.set_stop(0)
    state.fields_fill_stop = True
    path = tmp_path / "stop.zmx"
    save_zmx(state, path)
    (mirror,) = load_zmx(path, CATALOG).state.elements
    assert isinstance(mirror, PlacedMirror) and mirror.is_off_axis and mirror.is_stop


@pytest.mark.parametrize("part, zemax_spot_um", [("MPD129-G01", 144.804), ("MPD269-G01", 287.605)])
@pytest.mark.parametrize("source_gap_mm", [0.0, 20.0])
def test_an_imported_oap_stop_keeps_its_pivot_through_a_round_trip(
    tmp_path, part, zemax_spot_um, source_gap_mm
):
    """Thorlabs' beams pivot in Zemax's pupil, the parent's vertex plane (#406). The stop is
    written on the mirror surface, as in Thorlabs' file, so read back they pivot there and
    give Zemax's 1 degree spot (it was 145.960 um for MPD129 with the stop at the source
    plane). The source plane in front of the mirror does not move the stop there."""
    state = load_zmx(DATA / f"thorlabs_{part}.zmx", CATALOG).state
    (mirror,) = state.elements
    pivot_z = state.fields[0].pivot_z_mm
    assert pivot_z == pytest.approx(zmx_off_axis_mirror.vertex_plane_z(mirror))
    state.source_z -= source_gap_mm
    assert not any("pivot" in part for part in left_out_of_zmx(state))
    path = tmp_path / "again.zmx"
    save_zmx(state, path)
    surfaces = _parsed_zmx(path)[0]
    (stop,) = [surface for surface in surfaces if surface["stop"]]
    assert (stop["type"], stop["coni"]) == ("STANDARD", -1.0)  # on the mirror surface itself
    back = load_zmx(path, CATALOG).state
    (read,) = back.elements
    assert read.is_stop and not back.fields_fill_stop
    assert back.fields[0].pivot_z_mm - read.z == pytest.approx(pivot_z - mirror.z)
    assert bench_spot_um(back, 1.0) == pytest.approx(bench_spot_um(state, 1.0), rel=1e-9)
    assert bench_spot_um(back, 1.0) == pytest.approx(zemax_spot_um, rel=1e-4)


@pytest.mark.parametrize("change", ["mirror moved", "fold mirror in front"])
def test_a_pivot_off_the_mirrors_pupil_is_kept_by_a_virtual_stop(tmp_path, change):
    """Moved away from its pivot, the mirror's own pupil is no longer where the beams pivot;
    behind a fold mirror, a stop on it would be behind a tilt (which the importer refuses).
    Either way the file gets a flat virtual stop at the pivot as surface 1, with the distance
    back to the source plane behind it (#433): read back, the beams pivot there and give the
    same spot."""
    state = load_zmx(DATA / "thorlabs_MPD129-G01.zmx", CATALOG).state
    if change == "mirror moved":
        state.elements[0].z += 5.0
        state.source_z += 5.0
        state.image_z += 5.0
    else:
        state.source_z -= 30.0
        fold = fold_mirrors.make_mirror(
            state.source_z + 10.0, incidence_deg=45.0, turn_deg=90.0, diameter_mm=40.0
        )
        state.elements.insert(0, fold)
    pivot_z = state.fields[0].pivot_z_mm
    assert zmx_off_axis_mirror.stop_on_the_face(state) is None
    assert not any("where the beams pivot" in part for part in left_out_of_zmx(state))
    path = tmp_path / "changed.zmx"
    save_zmx(state, path)
    surfaces = _parsed_zmx(path)[0]
    assert surfaces[1]["stop"] and (surfaces[1]["type"], surfaces[1]["curv"]) == ("STANDARD", 0.0)
    assert surfaces[1]["disz"] == pytest.approx(state.source_z - pivot_z)
    back = load_zmx(path, CATALOG).state
    mirror = next(e for e in state.elements if e.is_off_axis)
    read = next(e for e in back.elements if e.is_off_axis)
    assert back.fields[0].pivot_z_mm - read.z == pytest.approx(pivot_z - mirror.z)
    assert back.first_surface_z() - back.source_z == pytest.approx(
        state.first_surface_z() - state.source_z
    )
    assert bench_spot_um(back, 1.0) == pytest.approx(bench_spot_um(state, 1.0), rel=1e-9)


def test_beams_pivoting_in_different_places_lose_their_pivots(tmp_path):
    """A file has one stop: beams that pivot in two places keep neither, and Save ZMX says so."""
    state = load_zmx(DATA / "thorlabs_MPD129-G01.zmx", CATALOG).state
    state.fields.append(replace(state.fields[0], angle_deg=1.0))
    state.fields[1].pivot_z_mm += 3.0
    assert any("where the beams pivot" in part for part in left_out_of_zmx(state))
    path = tmp_path / "two_pivots.zmx"
    save_zmx(state, path)
    back = load_zmx(path, CATALOG).state
    assert back.fields[0].pivot_z_mm in (None, back.source_z)


# ------------------------------------------------------------- an OAP stop the fields fill


def filled_oap_bench(collimates: bool, turn_deg: float = 270.0) -> OpticalState:
    """An OAP (RFL 50.8 mm, 90 degrees, 25.4 mm across) that is the stop the fields fill:
    collimated beams at 0 and 1 degree on a focusing one, or a point on the focus (and one
    0.5 mm beside it) of a collimating one."""
    model = OpticalModel(empty=True)
    model.insert_elements([oap(50.8, 90.0, turn_deg, z=50.8, collimates=collimates)])
    state = model.state
    state.source_gap_locked = False
    if collimates:
        state.source_z, state.image_z = 0.0, 150.8
        state.fields = [
            ObjectPoint(height_y_mm=height, numerical_aperture=0.1, wavelength_nm=550.0)
            for height in (0.0, 0.5)
        ]
    else:
        state.source_z, state.image_z = 30.0, 101.6
        state.fields = [
            BeamField(diameter_mm=10.0, angle_deg=angle, wavelength_nm=550.0)
            for angle in (0.0, 1.0)
        ]
    model.set_stop(0)
    state.fields_fill_stop = True
    return state


@pytest.mark.parametrize("collimates", [False, True])
def test_a_filled_oap_stop_in_water_comes_back(tmp_path, collimates):
    """The flat stop written in front of the mirror carries the water on to it, and becomes
    nothing of its own on the bench (#201)."""
    state = filled_oap_bench(collimates)
    set_gap_medium(state, -1, "WATER")
    path = tmp_path / "wet.zmx"
    save_zmx(state, path)
    back = load_zmx(path, CATALOG).state
    (mirror,) = back.elements
    assert mirror.is_off_axis and mirror.is_stop and back.fields_fill_stop
    assert (back.source_medium, mirror.medium_after) == ("WATER", "WATER")
    for before, after in zip(state.fields, back.fields):
        ours, theirs = traced(state, before), traced(back, after)
        np.testing.assert_array_equal(np.asarray(theirs.i) > 0, np.asarray(ours.i) > 0)
        np.testing.assert_allclose(np.asarray(theirs.y), np.asarray(ours.y), atol=1e-9)


def traced(state: OpticalState, light, optic=None, rings: int = RINGS):
    """The rays of a field (hexapolar, 12 rings unless said) traced through the bench."""
    optic = build_optic(state) if optic is None else optic
    pupil_x, pupil_y = pupil_points("hexapolar", rings)
    return trace_rays(optic, launch_rays(state, light, optic, pupil_x, pupil_y))


def image_points(rays) -> np.ndarray:
    passed = np.asarray(rays.i) > 0
    return np.column_stack([np.asarray(rays.x)[passed], np.asarray(rays.y)[passed]])


def test_the_disc_a_collimating_oap_stop_is_holds_its_rim_seen_from_the_focus():
    """Independent of the cached search: the rim's points projected from the focus onto the
    plane across the path at P. A focusing OAP's disc is the mirror's own circle."""
    mirror = oap(50.8, 90.0, 270.0, z=50.8, collimates=True)
    rim = off_axis_parabola.rim_local(mirror, 20000)
    seen = rim[:, :2] * (50.8 / (50.8 + rim[:, 2]))[:, None]
    reach_mm = float(np.max(np.hypot(seen[:, 0], seen[:, 1])))
    assert off_axis_parabola.stop_radius_mm(mirror) == pytest.approx(reach_mm, abs=1e-6)
    # At 90 degrees the farthest point is the rim's nearest to the focus, 12.7 mm off P's line
    # less r^2 / (4 f_p) (the rim is a plane parallel to the tangent plane, that far behind it).
    assert reach_mm == pytest.approx((12.7 - 12.7**2 / 101.6) * 50.8 / 38.1, abs=1e-6)
    focusing = oap(50.8, 90.0, 270.0, z=50.8)
    assert off_axis_parabola.stop_radius_mm(focusing) == focusing.half_width_mm


def test_a_focusing_oap_stop_is_filled_to_its_rim():
    """The fields fill the disc of the mirror's radius across the path at P; on the axis that is
    the rim exactly, so every ray passes. (Aimed on the unfolded face, as before #406, a third
    of the rim's rays were blocked by the mirror's own outline.)"""
    state = filled_oap_bench(collimates=False)
    rays = traced(state, state.fields[0])
    assert np.all(np.asarray(rays.i) > 0)
    optic = build_optic(state)
    pupil_x, pupil_y = pupil_points("hexapolar", RINGS)
    launched = launch_rays(state, state.fields[0], optic, pupil_x, pupil_y)
    # Collimated along the axis: where they start is where they cross the plane at P.
    reach = np.hypot(np.asarray(launched.x), np.asarray(launched.y))
    assert reach.max() == pytest.approx(12.7, abs=1e-5)


def test_a_collimating_oap_stop_lights_the_whole_face():
    """From a point on the focus, the fields fill the disc that holds the rim seen from there,
    and the mirror's outline trims it: every part of the face is lit, out to the rim."""
    state = filled_oap_bench(collimates=True)
    (mirror,) = state.elements
    optic = build_optic(state)
    rays = traced(state, state.fields[0], optic, rings=60)  # rings 0.25 mm apart at P
    surface = optic.surfaces.surfaces[1]  # the mirror
    passed = np.asarray(rays.i) > 0
    assert 0.6 < passed.mean() < 1.0  # the disc is wider than the face
    on_face = np.column_stack([np.asarray(getattr(surface, name)) for name in "xyz"])[passed]
    local = on_face - np.array([0.0, 0.0, float(surface.geometry.cs.z)])
    # Recorded on the face's mirror image (``mirror_optiland``): mirrored back onto the face.
    frame = off_axis_parabola.parent_frame(mirror)
    across = frame.to_parent(off_axis_parabola.unfolded(mirror, local))[:, :2] - frame.hit_point[:2]
    radius = np.hypot(across[:, 0], across[:, 1])
    direction = np.arctan2(across[:, 1], across[:, 0])
    for sector in range(8):
        inside = (direction >= -np.pi + sector * np.pi / 4) & (
            direction < -np.pi + (sector + 1) * np.pi / 4
        )
        assert radius[inside].max() > mirror.half_width_mm - 0.25
    assert radius.max() <= mirror.half_width_mm * (1.0 + 1e-6)


@pytest.mark.parametrize("turn_deg", [0.0, 90.0, 180.0, 270.0])
@pytest.mark.parametrize("collimates", [False, True])
def test_an_oap_stop_the_fields_fill_survives_a_round_trip(tmp_path, collimates, turn_deg):
    """Written as a flat stop at P whose semi-diameter is the disc the fields fill, with real
    aiming: read back, the fields fill the same stop, and the same rays pass and land in the
    same places, whichever way the mirror turns. Before the importer read that disc, a
    collimating OAP's came back unfilled, with the NA of a paraxial aim at the decentred
    mirror: all rays passed at turn 90, 423 of 469 at 0 and 180, where the bench passes 335
    and 334 (#406)."""
    state = filled_oap_bench(collimates, turn_deg)
    path = tmp_path / "filled.zmx"
    save_zmx(state, path)
    text = path.read_text()
    assert "RAIM 0 2" in text and "FLOA" in text
    (stop,) = [surface for surface in _parsed_zmx(path)[0] if surface["stop"]]
    radius = off_axis_parabola.stop_radius_mm(state.elements[0])
    assert (stop["curv"], stop["diam"]) == pytest.approx((0.0, radius))
    back = load_zmx(path, CATALOG).state
    assert back.elements[0].is_stop and back.fields_fill_stop
    assert back.stop_fill_fraction == pytest.approx(1.0)
    if collimates:  # the cone from the focus that just fills the disc, if no longer filled
        assert back.fields[0].numerical_aperture == pytest.approx(
            radius / np.hypot(radius, 50.8), abs=1e-9
        )
    for written, read in zip(state.fields, back.fields):
        expected, got = traced(state, written), traced(back, read)
        assert np.array_equal(np.asarray(expected.i) > 0, np.asarray(got.i) > 0)
        assert image_points(got) == pytest.approx(image_points(expected), abs=1e-7)


@pytest.mark.parametrize("collimates", [False, True])
def test_a_smaller_oap_stop_disc_is_read_as_part_filled(tmp_path, collimates):
    """A file whose stop disc at P is smaller than RayCrafter's disc for the mirror (Save ZMX
    writes the whole disc) is read as the fields filling that part of it, as Zemax's real
    aiming fills the disc."""
    state = filled_oap_bench(collimates, 90.0)
    path = tmp_path / "smaller.zmx"
    save_zmx(state, path)
    radius = off_axis_parabola.stop_radius_mm(state.elements[0])
    path.write_text(path.read_text().replace(f"DIAM {radius!r} ", f"DIAM {0.8 * radius!r} ", 1))
    back = load_zmx(path, CATALOG).state
    assert back.fields_fill_stop and back.stop_fill_fraction == pytest.approx(0.8)


@pytest.mark.parametrize("collimates", [False, True])
def test_part_of_an_oap_stop_the_fields_fill_survives_a_round_trip(tmp_path, collimates):
    """#557: the stop disc is written with the radius the fields fill (Zemax fills the stop's
    semi-diameter), so a fraction of 0.6 comes back 0.6, not 1."""
    state = filled_oap_bench(collimates, 90.0)
    state.stop_fill_fraction = 0.6
    path = tmp_path / "part_filled.zmx"
    save_zmx(state, path)
    (stop,) = [surface for surface in _parsed_zmx(path)[0] if surface["stop"]]
    radius = off_axis_parabola.stop_radius_mm(state.elements[0])
    assert stop["diam"] == pytest.approx(0.6 * radius)
    back = load_zmx(path, CATALOG).state
    assert back.fields_fill_stop and back.stop_fill_fraction == pytest.approx(0.6)


@pytest.mark.parametrize("turn_deg", [0.0, 90.0, 270.0])
@pytest.mark.parametrize("collimates", [False, True])
def test_a_drag_keeps_the_pattern_of_a_filled_oap_stop(collimates, turn_deg):
    """While dragged, a spot that only the OAP's own rim cuts inside its filled disc keeps
    its pattern, without the fit's probing (6x the drag's cost on dev's, #406 review), and
    is within 1 % of the settled spot."""
    state = filled_oap_bench(collimates, turn_deg)
    settled = trace_fast(state).spots
    dragged = trace_fast(state, exact_lit_pupil=False).spots
    for exact, quick in zip(settled, dragged):
        assert quick.measured_by == PATTERN
        assert quick.rms_radius == pytest.approx(exact.rms_radius, rel=0.01, abs=1e-9)


def test_only_a_filled_oap_stop_skips_the_fit():
    """The rays the rim cuts are told apart in the trace the optic holds; with the fields not
    filling the stop, the fit is not skipped."""
    state = filled_oap_bench(True)
    optic = build_optic(state)
    pattern = spot_pupil(SPOT_RINGS)
    pupil_x, pupil_y = pattern.x, pattern.y
    for light in state.fields:
        drawn = np.flatnonzero(pattern.drawn)[None, :]
        rays = trace_rays(optic, launch_rays(state, light, optic, pupil_x, pupil_y))
        assert not transmitted(rays)[drawn].all()
        assert pupil_fit.cut_only_inside_oap_stop(state, optic, drawn) == [True]
        state.fields_fill_stop = False
        assert pupil_fit.cut_only_inside_oap_stop(state, optic, drawn) == [False]
        state.fields_fill_stop = True


def test_optiland_traces_a_filled_focusing_oap_stop_as_the_bench(tmp_path):
    """Optiland's own reader: with nothing in front of the stop, its paraxial aiming at the
    flat stop at P fills the same disc, and the mirror's aperture trims the same rays (bar
    rays exactly on the rim, which Optiland's aperture blocks or passes by rounding, where
    RayCrafter's outline lets them through, #390), which land where the bench's do."""
    state = filled_oap_bench(collimates=False)
    path = tmp_path / "filled.zmx"
    save_zmx(state, path)
    pupil_x, pupil_y = pupil_points("hexapolar", RINGS)
    on_rim = np.hypot(pupil_x, pupil_y) > 1.0 - 1e-9
    traced_fields = []
    with warnings.catch_warnings():
        # Optiland warns that its first-order results ignore the decentre, as Zemax's do.
        warnings.simplefilter("ignore")
        optic = load_zemax_file(str(path))
        for field_y, light in zip((0.0, 1.0), state.fields):
            optic.trace(0.0, field_y, 0.55, RINGS, "hexapolar")
            image = optic.image_surface
            points = np.column_stack([np.asarray(getattr(image, name)) for name in "xyz"])
            traced_fields.append((light, np.asarray(image.intensity) > 0, points.copy()))
    for light, passed, points in traced_fields:
        rays = traced(state, light)
        bench_passed = np.asarray(rays.i) > 0
        assert not np.any((passed != bench_passed) & ~on_rim)
        both = passed & bench_passed
        assert both.sum() > 0.9 * len(pupil_x)
        # Optiland gives the hits in global axes: the spread is measured in 3D. RayCrafter's
        # rays are aimed at the stop to a tolerance (``stop_aiming.AIM_TOLERANCE``).
        bench = np.column_stack([np.asarray(rays.x), np.asarray(rays.y)])[both]
        assert rms_radius_um(points[both]) == pytest.approx(
            rms_radius_um(bench), rel=1e-6, abs=1e-9
        )


def points_before_oap_and_lens(collimates: bool) -> OpticalState:
    """Object points (on the axis and 0.5 mm off it) in front of an OAP (RFL 50.8 mm, 90
    degrees), on its focus if it collimates, else 100 mm from it; a 50 mm paraxial lens 70 mm
    behind it. No stop: the points' rays are aimed at the mirror, the first element that
    focuses (``OpticalState.first_lens_z``)."""
    mirror_z = 50.8 if collimates else 100.0
    model = OpticalModel(empty=True)
    model.insert_elements([oap(50.8, 90.0, 270.0, z=mirror_z, collimates=collimates)])
    model.insert_elements([make_paraxial_lens(50.0, z=mirror_z + 70.0)])
    state = model.state
    state.source_z, state.image_z, state.source_gap_locked = 0.0, mirror_z + 130.0, False
    state.fields = [
        ObjectPoint(height_y_mm=height, numerical_aperture=0.1, wavelength_nm=550.0)
        for height in (0.0, 0.5)
    ]
    return state


@pytest.mark.parametrize("collimates", [False, True])
@pytest.mark.parametrize("stop_index", [None, 0, 1])
def test_object_points_in_front_of_an_oap_come_back_with_the_same_rays(
    tmp_path, collimates, stop_index
):
    """The file's stop is a flat surface where the path meets the mirror, with ray aiming off:
    Zemax's paraxial pupil, nothing being in front of it, where the bench aims the points. Until
    #547 the stop was written on the lens behind the mirror, and read back as a stop the fields
    fill: the off-axis point's rays landed up to 0.11 mm away (2.9 mm in the 0.1.6 review)."""
    state = points_before_oap_and_lens(collimates)
    if stop_index is not None:  # a stop the fields do not fill changes none of the points' rays
        set_stop(state, stop_index)
        state.fields_fill_stop = False
    path = tmp_path / "points.zmx"
    save_zmx(state, path)
    loaded = load_zmx(path, CATALOG)
    back = loaded.state
    assert loaded.notes == []
    assert not back.fields_fill_stop
    for written, read in zip(state.fields, back.fields, strict=True):
        expected, got = traced(state, written), traced(back, read)
        assert np.array_equal(np.asarray(got.i) > 0, np.asarray(expected.i) > 0)
        assert image_points(got) == pytest.approx(image_points(expected), abs=1e-9)


def test_optiland_traces_object_points_in_front_of_a_focusing_oap_as_the_bench(tmp_path):
    """Optiland's own reader of the file of ``points_before_oap_and_lens``: its paraxial
    aiming at the stop where the path meets the mirror gives the bench's rays (#547)."""
    state = points_before_oap_and_lens(collimates=False)
    path = tmp_path / "points.zmx"
    save_zmx(state, path)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # first-order results ignore the decentre
        optic = load_zemax_file(str(path))
        for field_y, light in zip((0.0, 1.0), state.fields, strict=True):
            optic.trace(0.0, field_y, 0.55, RINGS, "hexapolar")
            image = optic.image_surface
            assert np.all(np.asarray(image.intensity) > 0)
            # Optiland gives the hits in global axes: the spread is measured in 3D.
            points = np.column_stack([np.asarray(getattr(image, name)) for name in "xyz"])
            bench = image_points(traced(state, light))
            assert len(bench) == len(points)
            assert rms_radius_um(points) == pytest.approx(rms_radius_um(bench), rel=1e-9)


# ------------------------------------------------------- scanners behind an OAP (#367)


def _parsed_zmx(path: Path) -> tuple[list[dict], dict[int, dict[tuple[int, int], float]]]:
    """The surfaces of a written file (type, PARM values, curvature, conic, thickness, mirror,
    aperture decentre, stop, semi-diameter) and its configurations' PARM values ({config: {(surface, parm): v}})."""
    surfaces: list[dict] = []
    configurations: dict[int, dict[tuple[int, int], float]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        words = line.split()
        if not words:
            continue
        if words[0] == "SURF":
            surfaces.append({"type": "STANDARD", "parm": {}, "curv": 0.0, "coni": 0.0})
            surfaces[-1].update({"disz": 0.0, "mirror": False, "obdc": (0.0, 0.0)})
            surfaces[-1].update({"stop": False, "diam": 0.0})
        elif surfaces and words[0] == "STOP":
            surfaces[-1]["stop"] = True
        elif words[0] == "PRAM":
            configuration = configurations.setdefault(int(words[2]), {})
            configuration[(int(words[1]), int(words[5]))] = float(words[3])
        elif surfaces and words[0] in (
            "TYPE",
            "PARM",
            "CURV",
            "CONI",
            "DISZ",
            "GLAS",
            "OBDC",
            "DIAM",
        ):
            surface = surfaces[-1]
            if words[0] == "TYPE":
                surface["type"] = words[1]
            elif words[0] == "PARM":
                surface["parm"][int(words[1])] = float(words[2])
            elif words[0] == "DISZ":
                infinite = words[1].upper().startswith("INF")
                surface["disz"] = math.inf if infinite else float(words[1])
            elif words[0] == "GLAS":
                surface["mirror"] = words[1] == "MIRROR"
            elif words[0] == "OBDC":
                surface["obdc"] = (float(words[1]), float(words[2]))
            else:
                surface[words[0].lower()] = float(words[1])
    return surfaces, configurations


def _rotation(axis: int, angle_deg: float) -> np.ndarray:
    """A right-handed turn about x (0), y (1) or z (2)."""
    cosine, sine = math.cos(math.radians(angle_deg)), math.sin(math.radians(angle_deg))
    first, second = [(1, 2), (2, 0), (0, 1)][axis]
    matrix = np.eye(3)
    matrix[first, first] = matrix[second, second] = cosine
    matrix[first, second], matrix[second, first] = -sine, sine
    return matrix


def trace_written_file(
    path: Path, configuration: int, points: np.ndarray, directions: np.ndarray
) -> tuple[dict[int, np.ndarray], np.ndarray]:
    """An independent sequential trace of a written file, as Zemax reads it: coordinate breaks
    of order 0 (decentre, then turns about x, y and z), standard conic surfaces (the crossing
    nearer the aperture's decentre), mirrors reflecting. Rays (rows) start in surface 1's axes.
    Returns where the rays meet each surface, by number (global axes), and their directions
    behind the last."""
    surfaces, configurations = _parsed_zmx(path)
    for (number, parm), value in configurations.get(configuration, {}).items():
        surfaces[number]["parm"][parm] = value
    origin, axes = np.zeros(3), np.eye(3)
    points, directions = np.array(points, dtype=float), np.array(directions, dtype=float)
    hits = {}
    for number, surface in enumerate(surfaces[1:], start=1):
        if surface["type"] == "COORDBRK":
            parm = surface["parm"]
            assert parm.get(6, 0.0) == 0.0
            origin = origin + axes @ np.array([parm.get(1, 0.0), parm.get(2, 0.0), 0.0])
            for axis in range(3):
                axes = axes @ _rotation(axis, parm.get(3 + axis, 0.0))
        else:
            local, heading = (points - origin) @ axes, directions @ axes
            curvature, conic = surface["curv"], surface["coni"]
            if curvature == 0.0:
                distance = -local[:, 2] / heading[:, 2]
                normal = np.tile([0.0, 0.0, 1.0], (len(local), 1))
            else:
                # c (x^2 + y^2 + (1 + k) z^2) - 2 z = 0 along the ray: a quadratic in distance.
                scale = np.array([1.0, 1.0, 1.0 + conic])
                a = curvature * np.sum(scale * heading * heading, axis=1)
                b = 2.0 * curvature * np.sum(scale * local * heading, axis=1) - 2.0 * heading[:, 2]
                c = curvature * np.sum(scale * local * local, axis=1) - 2.0 * local[:, 2]
                root = np.sqrt(np.maximum(b * b - 4.0 * a * c, 0.0))
                q = -0.5 * (b + np.copysign(root, b))
                linear = np.abs(a) < 1e-12
                with np.errstate(divide="ignore", invalid="ignore"):
                    roots = [np.where(linear, -c / b, q / a), np.where(linear, np.inf, c / q)]
                centre = np.array(surface["obdc"])
                reach = [
                    np.hypot(*(local[:, :2] + root[:, None] * heading[:, :2] - centre).T)
                    for root in roots
                ]
                distance = np.where(reach[0] <= reach[1], roots[0], roots[1])
                on_face = local + distance[:, None] * heading
                normal = scale * on_face * 2.0 * curvature - np.array([0.0, 0.0, 2.0])
                normal /= np.linalg.norm(normal, axis=1)[:, None]
            local = local + distance[:, None] * heading
            if surface["mirror"]:
                heading = heading - 2.0 * np.sum(heading * normal, axis=1)[:, None] * normal
            points, directions = origin + local @ axes.T, heading @ axes.T
            hits[number] = points
        if math.isfinite(surface["disz"]):
            origin = origin + axes @ np.array([0.0, 0.0, surface["disz"]])
    return hits, directions


@pytest.mark.parametrize("arrangement", ["Z", "U"])
def test_a_scanner_right_behind_an_oap_is_written(tmp_path, arrangement):
    """A relay of two OAPs on their axes between two plain scanning mirrors (the paper's Fig.
    4a, built as ``hand_built`` does): its second scanner is in the gap right behind OAP 2. The
    written file, traced independently configuration by configuration, walks the chief ray on
    the second scanner as the bench does and spreads each beam's directions as the bench does.
    The chief rays leave in the bench's directions: the file's axes are the bench's turned
    (and perhaps mirrored) once for all, so the angle between the chief rays of every two
    configurations is the bench's. Read back, it is the same bench."""
    # On the axes the beam walks. RFL 50.8 and 101.6 mm, 1 in. across (MPD129-P01, MPD149-P01).
    state = hand_built(ON_AXES, arrangement, parts=("MPD129-P01", "MPD149-P01"), max_angle_deg=8.0)
    del state.elements[-1]  # the back aperture: not part of this relay
    path = tmp_path / "oap_relay.zmx"
    save_zmx(state, path)

    rim = np.linspace(0.0, 2.0 * np.pi, 9)[:-1]
    pupil_x, pupil_y = np.concatenate([[0.0], np.cos(rim)]), np.concatenate([[0.0], np.sin(rim)])
    optic = build_optic(state)
    rays = [launch_rays(state, light, optic, pupil_x, pupil_y) for light in state.fields]
    second = state.surface_range(3)[0]
    surfaces, _configurations = _parsed_zmx(path)
    written_second = [number for number, surface in enumerate(surfaces) if surface["mirror"]][-1]
    radius = 0.5 * state.fields[0].diameter_mm
    starts = np.column_stack([radius * pupil_x, radius * pupil_y, np.zeros(len(pupil_x))])
    along = np.tile([0.0, 0.0, 1.0], (len(pupil_x), 1))
    at_rest = [light.scan_angles_deg for light in state.fields].index((0.0, 0.0))

    bench, written = [], []
    for number, launched in enumerate(rays, start=1):
        trace_rays(optic, launched)
        at = np.array([np.asarray(getattr(optic.surfaces, name))[second][0] for name in "xyz"])
        heading = np.column_stack([np.asarray(getattr(optic.surfaces, n))[-1] for n in "LMN"])
        bench.append((at, heading))
        hits, directions = trace_written_file(path, number, starts, along)
        written.append((hits[written_second][0], directions))
    for (at, heading), (hit, direction) in zip(bench, written):
        assert np.linalg.norm(hit - written[at_rest][0]) == pytest.approx(
            np.linalg.norm(at - bench[at_rest][0]), abs=1e-9
        )
        np.testing.assert_allclose(direction @ direction[0], heading @ heading[0], atol=1e-12)
    assert max(np.linalg.norm(at - bench[at_rest][0]) for at, _ in bench) > 0.5  # it walks
    bench_chiefs = np.array([heading[0] for _, heading in bench])
    written_chiefs = np.array([direction[0] for _, direction in written])
    np.testing.assert_allclose(
        written_chiefs @ written_chiefs.T, bench_chiefs @ bench_chiefs.T, atol=1e-12
    )
    assert np.min(bench_chiefs @ bench_chiefs.T) < math.cos(math.radians(10.0))  # it scans

    back = load_zmx(path, CATALOG).state
    assert [(type(e), e.turn_deg) for e in back.elements] == [
        (type(e), e.turn_deg) for e in state.elements
    ]
    assert [light.scan_angles_deg for light in back.fields] == [
        light.scan_angles_deg for light in state.fields
    ]
