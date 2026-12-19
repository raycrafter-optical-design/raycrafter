"""A flat mirror at normal incidence (#421): it sends the light straight back.

Allowed anywhere on the bench (``incidence_deg`` exactly 0), round, centred and not scanning.
It is the flat secondary of a Schmidt-Cassegrain. Traced unfolded it is a flat surface that
blocks what misses its rim; the folded path reverses; a ZMX file holds it as one bare flat
``MIRROR`` surface (no coordinate breaks) and reads it back.
"""

import json
from pathlib import Path

import numpy as np
import pytest

from raycrafter.core import OpticalModel, analysis, fold_mirrors, fold_path, scanners
from raycrafter.core.field_launch import (
    pupil_points,
)
from raycrafter.core.optic_builder import build_optic
from raycrafter.core.project_file import project_from_dict, project_to_dict
from raycrafter.core.ray_launch import (
    launch_rays,
    trace_rays,
)
from raycrafter.core.state import (
    BeamField,
    MirrorScan,
    MirrorShape,
    PlacedMirror,
    state_from_dict,
    state_to_dict,
)
from raycrafter.core.zmx_export import save_zmx
from raycrafter.core.zmx_fold_angles import incidence_and_turn
from raycrafter.core.zmx_import import ZmxImportError, load_zmx
from tests.test_unit.test_fold_mirrors import MIRROR_Z, bench, traced

CATALOG = OpticalModel(empty=True).catalog


def flat_mirror(**settings) -> PlacedMirror:
    return fold_mirrors.make_mirror(MIRROR_Z, incidence_deg=0.0, diameter_mm=200.0, **settings)


# ------------------------------------------------------------------------------ the rules


def test_zero_is_accepted_round_and_centred():
    mirror = fold_mirrors.make_mirror(50.0, incidence_deg=0.0)  # shape and offset default
    assert mirror.incidence_deg == 0.0
    assert mirror.shape == MirrorShape.ROUND and mirror.offset_mm == 0.0
    assert mirror.is_normal_incidence and not mirror.is_curved
    assert mirror.name == "Flat mirror"


def test_a_tilted_mirror_keeps_its_name():
    assert fold_mirrors.make_mirror(50.0).name == "Fold mirror"
    assert fold_mirrors.make_mirror(50.0).is_normal_incidence is False


@pytest.mark.parametrize("incidence_deg", [2.0, 4.99, 85.5, -3.0, float("nan")])
def test_other_angles_are_refused_with_both_ranges_named(incidence_deg):
    with pytest.raises(ValueError, match=r"0 .*5 to 85"):
        fold_mirrors.make_mirror(50.0, incidence_deg=incidence_deg)


@pytest.mark.parametrize(
    ("settings", "match"),
    [
        ({"shape": "ellipse"}, "round"),
        ({"shape": "rectangle"}, "round"),
        ({"offset_mm": 2.0}, "centred"),
        ({"scan": MirrorScan()}, "scanning"),
    ],
)
def test_zero_with_an_ellipse_an_offset_or_a_scan_is_refused(settings, match):
    with pytest.raises(ValueError, match=match):
        fold_mirrors.make_mirror(50.0, incidence_deg=0.0, **settings)


def test_a_tilted_mirror_set_to_zero_becomes_round_and_centred():
    state = bench(fold_mirrors.make_mirror(MIRROR_Z, offset_mm=3.0))
    fold_mirrors.set_mirror(state, 1, incidence_deg=0.0)
    mirror = state.elements[1]
    assert mirror.shape == MirrorShape.ROUND and mirror.offset_mm == 0.0
    fold_mirrors.set_mirror(state, 1, incidence_deg=30.0)  # tilted again: still round
    assert state.elements[1].incidence_deg == 30.0


def test_a_scanning_mirror_cannot_be_set_to_zero_nor_a_flat_one_made_to_scan():
    state = bench(fold_mirrors.make_mirror(MIRROR_Z, diameter_mm=100.0, shape="round"))
    scanners.set_scan(state, 1, MirrorScan())
    with pytest.raises(ValueError, match="scanning"):
        fold_mirrors.set_mirror(state, 1, incidence_deg=0.0)
    assert state.elements[1].incidence_deg == 45.0
    plain = bench(flat_mirror())
    with pytest.raises(ValueError, match="normal incidence cannot scan"):
        scanners.set_scan(plain, 1, MirrorScan())


def test_it_is_still_a_flat_fold_mirror_never_the_stop():
    from raycrafter.core.state import is_fold_mirror

    assert is_fold_mirror(flat_mirror())
    with pytest.raises(ValueError):
        from raycrafter.core import stop

        stop.set_stop(bench(flat_mirror()), 1)


# ------------------------------------------------------------------------------ the trace


def test_it_changes_no_ray_that_it_does_not_clip_and_the_turn_is_irrelevant():
    beam = BeamField(diameter_mm=20.0, angle_deg=3.0)
    plain = traced(bench(beam=beam))
    for turn_deg in (0.0, 37.0, 90.0, 270.0):
        folded = traced(bench(flat_mirror(turn_deg=turn_deg), beam=beam))
        assert np.all(folded.i > 0)
        for name in ("x", "y", "z", "L", "M", "N", "opd"):
            np.testing.assert_allclose(getattr(folded, name), getattr(plain, name), atol=1e-9)


def test_focus_distance_is_unchanged():
    plain = analysis.trace_fast(bench()).summary
    with_mirror = analysis.trace_fast(bench(flat_mirror())).summary
    assert with_mirror.back_focal_length == pytest.approx(plain.back_focal_length, abs=1e-9)
    assert with_mirror.effective_focal_length == pytest.approx(
        plain.effective_focal_length, abs=1e-9
    )


@pytest.mark.parametrize("diameter_mm", [4.0, 6.0, 8.0])
def test_a_small_mirror_blocks_the_rays_outside_its_diameter(diameter_mm):
    state = bench(fold_mirrors.make_mirror(MIRROR_Z, incidence_deg=0.0, diameter_mm=diameter_mm))
    optic = build_optic(state)
    pupil_x, pupil_y = pupil_points("hexapolar", 12)
    rays = launch_rays(state, state.fields[0], optic, pupil_x, pupil_y)
    trace_rays(optic, rays)
    # The mirror is the surface before the image: where each ray met its plane, by hand
    radius_at_mirror_mm = np.hypot(np.ravel(optic.surfaces.x[-2]), np.ravel(optic.surfaces.y[-2]))
    inside = radius_at_mirror_mm <= diameter_mm / 2
    assert 0 < inside.sum() < inside.size  # this beam is cut by each of these sizes
    np.testing.assert_array_equal(np.ravel(rays.i) > 0, inside)


# --------------------------------------------------------------------------- the path


def test_a_point_behind_the_mirror_is_back_on_the_incoming_side():
    state = bench(flat_mirror())
    legs = fold_path.legs(state)
    before = fold_path.to_space(legs, 0.0, 0.0, MIRROR_Z - 30.0)
    after = fold_path.to_space(legs, 0.0, 0.0, MIRROR_Z + 30.0)
    assert after == pytest.approx((0.0, 0.0, MIRROR_Z - 30.0), abs=1e-9)  # the same place
    assert before == pytest.approx((0.0, 0.0, MIRROR_Z - 30.0), abs=1e-9)
    beyond = fold_path.to_space(legs, 0.0, 0.0, MIRROR_Z + 80.0)
    assert beyond[2] == pytest.approx(MIRROR_Z - 80.0, abs=1e-9)
    # Off axis, the image is turned over (x, y reversed or kept as for the mirror image)
    assert abs(fold_path.to_space(legs, 1.0, 0.0, MIRROR_Z + 10.0)[0]) == pytest.approx(1.0)


# --------------------------------------------------------------------------- files


def test_state_and_project_round_trip():
    state = bench(flat_mirror(label="Secondary"))
    assert state_from_dict(json.loads(json.dumps(state_to_dict(state)))) == state
    assert project_from_dict(json.loads(json.dumps(project_to_dict(state)))) == state


def zmx_surfaces(path: Path) -> list[list[str]]:
    blocks: list[list[str]] = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if line.startswith("SURF "):
            blocks.append([line])
        elif blocks:
            blocks[-1].append(line)
    return blocks


def test_zmx_writes_a_bare_mirror_and_reads_it_back(tmp_path):
    state = bench(fold_mirrors.make_mirror(MIRROR_Z, incidence_deg=0.0, diameter_mm=40.0))
    state.image_z = 260.0  # 60 mm back from the mirror along the path
    path = tmp_path / "flat.zmx"
    save_zmx(state, str(path))
    blocks = zmx_surfaces(path)
    assert not any("TYPE COORDBRK" in block for block in blocks)
    mirrors = [block for block in blocks if "GLAS MIRROR 0 0 1.5 40 0 0 0 0 0 0" in block]
    assert len(mirrors) == 1
    (mirror,) = mirrors
    assert 'CURV 0.0 0 0 0 0 ""' in mirror and "CLAP 0 20.0 0" in mirror
    # Thickness after any mirror is reversed: the 60 mm back to the image is written as -60
    assert "DISZ -60.0" in mirror

    imported = load_zmx(str(path), CATALOG).state
    (back,) = [element for element in imported.elements if isinstance(element, PlacedMirror)]
    assert back.incidence_deg == 0.0 and back.shape == MirrorShape.ROUND
    assert back.diameter_mm == pytest.approx(40.0)
    assert back.z == pytest.approx(MIRROR_Z, abs=1e-6)
    assert imported.image_z == pytest.approx(state.image_z, abs=1e-6)
    focus = analysis.trace_fast(imported).summary.back_focal_length
    assert focus == pytest.approx(analysis.trace_fast(state).summary.back_focal_length, abs=1e-6)


def written_text(tmp_path: Path, diameter_mm: float = 40.0) -> str:
    state = bench(fold_mirrors.make_mirror(MIRROR_Z, incidence_deg=0.0, diameter_mm=diameter_mm))
    state.image_z = 260.0
    path = tmp_path / "flat.zmx"
    save_zmx(state, str(path))
    return path.read_text(encoding="utf-8", errors="replace")


def test_zmx_breaks_with_no_tilt_round_a_mirror_are_a_flat_mirror(tmp_path):
    """Zemax users also write break(0), mirror, break(0): it reads as the same mirror."""
    text = written_text(tmp_path)
    null_break = "SURF 9\n  TYPE COORDBRK\n  PARM 1 0\n  PARM 2 0\n  PARM 3 0\n  PARM 4 0\n"
    null_break += "  PARM 5 0\n  PARM 6 0\n  DISZ {}\n"
    head, mirror_and_after = text.split("SURF 4\n")
    mirror_lines, rest = mirror_and_after.split("SURF 5\n")
    mirror_lines = mirror_lines.replace("DISZ -60.0", "DISZ 0")
    text = (
        head
        + null_break.format("0")
        + "SURF 4\n"
        + mirror_lines
        + null_break.format("-60.0")
        + "SURF 5\n"
        + rest
    )
    path = tmp_path / "with_breaks.zmx"
    path.write_text(text, encoding="utf-8")
    (mirror,) = [
        element
        for element in load_zmx(str(path), CATALOG).state.elements
        if isinstance(element, PlacedMirror)
    ]
    assert mirror.incidence_deg == 0.0 and mirror.diameter_mm == pytest.approx(40.0)


def test_zmx_mirror_without_an_aperture_is_sized_from_the_rays(tmp_path):
    text = "\n".join(
        line for line in written_text(tmp_path).splitlines() if not line.startswith("  CLAP 0 20")
    )
    path = tmp_path / "unsized.zmx"
    path.write_text(text, encoding="utf-8")
    loaded = load_zmx(str(path), CATALOG)
    (mirror,) = [element for element in loaded.state.elements if isinstance(element, PlacedMirror)]
    assert mirror.incidence_deg == 0.0 and mirror.shape == MirrorShape.ROUND
    assert mirror.diameter_mm >= 2.0 * 2.0  # at least the beam's reach there (about 10 mm)


def test_incidence_and_turn_gives_a_flat_mirror_at_zero():
    assert incidence_and_turn(0.0, 0.0, 0, 3) == (0.0, 90.0)
    assert incidence_and_turn(0.0, 0.0, 1, 3) == (0.0, 90.0)
    with pytest.raises(ZmxImportError, match="0 or 5 to 85"):
        incidence_and_turn(2.0, 0.0, 0, 3)
