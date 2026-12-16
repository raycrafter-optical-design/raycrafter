"""Off-axis parabolas in ZMX files (#376): Thorlabs' own files, export and round trip.

Thorlabs' MPD129-G01 and MPD269-G01 (``tests/data/zemax``, evaluation#196) are imported and
traced to Zemax's 1-degree RMS spot radii. Written files are traced by Optiland's own reader
(real reflection off the decentred paraboloid, negative thicknesses) to the bench's spots, and
read back to the same bench.
"""

from __future__ import annotations

import math
import warnings
from pathlib import Path

import numpy as np
import pytest
from optiland.fileio import load_zemax_file

from raycrafter.core import fold_mirrors, zmx_off_axis_mirror
from raycrafter.core.fields import swung_to_angle
from raycrafter.core.model import OpticalModel
from raycrafter.core.optic_builder import build_optic
from raycrafter.core.ray_launch import launch_rays, pupil_points, trace_rays
from raycrafter.core.state import BeamField, OpticalState, PlacedMirror
from raycrafter.core.zmx_errors import ZmxImportError
from raycrafter.core.zmx_export import save_zmx
from raycrafter.core.zmx_import import load_zmx
from raycrafter.core.zmx_left_out import left_out_of_zmx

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


def test_a_break_behind_that_misses_the_reflected_light_is_refused(tmp_path):
    text = (DATA / "thorlabs_MPD129-G01.zmx").read_bytes().decode("utf-16")
    assert "PARM 3 -90" in text
    path = tmp_path / "turned.zmx"
    path.write_text(text.replace("PARM 3 -90", "PARM 3 -80"))
    with pytest.raises(ZmxImportError, match="does not turn the axes onto the reflected light"):
        load_zmx(path, CATALOG)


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


@pytest.mark.parametrize("turn_deg", [0.0, 90.0, 180.0, 270.0])
def test_optiland_traces_the_written_file_as_the_bench(tmp_path, turn_deg):
    state = oap_bench(oap(50.8, 90.0, turn_deg, z=50.8), image_z=101.6)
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
def test_round_trip(tmp_path, mirrors):
    placed, z = [], 50.8
    for reflected_mm, theta_deg, turn_deg, collimates in mirrors:
        placed.append(oap(reflected_mm, theta_deg, turn_deg, z, collimates))
        z += reflected_mm + 40.0
    state = oap_bench(*placed, image_z=z)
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
    assert back.image_z - shift == pytest.approx(state.image_z)
    assert bench_spot_um(back, 0.5) == pytest.approx(bench_spot_um(state, 0.5), rel=1e-9)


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


def test_the_export_says_the_pivot_of_an_imported_oap_is_left_out(tmp_path):
    """Thorlabs' beams pivot in Zemax's pupil, the parent's vertex plane (144.804 um at 1
    degree); a file written from that bench has its stop at the source plane, so read back
    they pivot there (145.960 um). Save ZMX says so."""
    state = load_zmx(DATA / "thorlabs_MPD129-G01.zmx", CATALOG).state
    assert any("where the beams pivot" in part for part in left_out_of_zmx(state))
    path = tmp_path / "again.zmx"
    save_zmx(state, path)
    back = load_zmx(path, CATALOG).state
    assert bench_spot_um(back, 1.0) == pytest.approx(145.960, rel=1e-4)
    assert not any("where the beams pivot" in part for part in left_out_of_zmx(back))
