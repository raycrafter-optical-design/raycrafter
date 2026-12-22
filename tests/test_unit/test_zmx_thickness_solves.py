"""Marginal ray height solves (MAZH) of a ZMX file are applied on import, as Zemax does (#491)."""

from pathlib import Path

import numpy as np
import pytest

from raycrafter.core.model import OpticalModel
from raycrafter.core.optic_builder import build_optic
from raycrafter.core.ray_launch import launch_rays, trace_rays
from raycrafter.core.zmx_import import load_zmx
from raycrafter.core.zmx_thickness_solves import solve_thicknesses

DATA = Path(__file__).parent.parent / "data" / "zemax"
PATENT_LENS = DATA / "US08964096-2_patent_lens.zmx"

HEADER = """VERS 140730 64 26155
MODE SEQ
UNIT MM X W X CM MR CPMM
ENPD 10
GCAT SCHOTT
RAIM 0 0 1 1 0 0 0 0 0
FTYP 0 0 1 1 0 0 0
XFLN 0
YFLN 0
WAVM 1 0.55 1
PWAV 1
"""


def surface(number: int, thickness: str, *lines: str, kind: str = "STANDARD") -> str:
    """One surface of a file; ``lines`` are its other lines."""
    body = [f"SURF {number}", f"  TYPE {kind}", "  CURV 0.0 0 0 0 0", f"  DISZ {thickness}"]
    return "\n".join(body + [f"  {line}" for line in lines]) + "\n"


def ideal_lens(number: int, thickness: str, focal_length_mm: float, *lines: str) -> str:
    return surface(
        number, thickness, f"PARM 1 {focal_length_mm}", "DIAM 12 0 0 0 1", *lines, kind="PARAXIAL"
    )


def one_lens(thickness: str, *lines: str) -> str:
    """A 100 mm ideal lens at the stop, in a 10 mm beam, and the image ``thickness`` behind."""
    return (
        HEADER
        + surface(0, "INFINITY")
        + ideal_lens(1, thickness, 100.0, "STOP", *lines)
        + surface(2, "0")
    )


def load(tmp_path, text: str):
    path = tmp_path / "solved.zmx"
    path.write_text(text)
    return load_zmx(str(path), OpticalModel().catalog)


def image_distance_mm(state) -> float:
    return state.image_z - state.last_back_z()


def solve_notes(notes: list[str]) -> list[str]:
    return [note for note in notes if "solve" in note]


# OpticStudio's own thickness with the file's aiming (off), and with real aiming (evaluation,
# designs/from_zemax/US08964096-2). The file stores 37.184511 mm.
@pytest.mark.parametrize("aiming, thickness_mm", [("0", 37.184420), ("2", 37.185307)])
def test_a_real_ray_solve_gives_zemaxs_thickness(aiming, thickness_mm, tmp_path):
    text = PATENT_LENS.read_bytes().decode("utf-16").replace("RAIM 0 0", f"RAIM 0 {aiming}")
    loaded = load(tmp_path, text)

    assert image_distance_mm(loaded.state) == pytest.approx(thickness_mm, abs=1e-6)
    assert not solve_notes(loaded.notes)  # it moves by less than a micrometre


def test_the_solved_image_gives_zemaxs_chief_rays():
    state = load_zmx(str(PATENT_LENS), OpticalModel().catalog).state
    optic = build_optic(state)
    # OpticStudio's chief rays at 16 and 23 degrees (mm); 1.9e-5 and 2.6e-5 mm higher at the
    # stored thickness.
    for light, chief_mm in zip(state.fields[1:3], (14.528980, 21.271456)):
        rays = trace_rays(optic, launch_rays(state, light, optic, np.zeros(1), np.zeros(1)))
        assert float(np.asarray(rays.y)[0]) == pytest.approx(chief_mm, abs=2e-6)


@pytest.mark.parametrize("solve, thickness_mm", [("MAZH 0 0", 100.0), ("MAZH 1 0", 80.0)])
def test_a_paraxial_solve_puts_the_marginal_ray_at_its_height(solve, thickness_mm, tmp_path):
    # The ray leaves the lens 5 mm high and falls 0.05 mm per mm.
    loaded = load(tmp_path, one_lens("90", solve))

    assert image_distance_mm(loaded.state) == pytest.approx(thickness_mm, abs=1e-9)
    (note,) = solve_notes(loaded.notes)
    assert f"{thickness_mm:g} mm, not the 90 mm" in note


def test_a_solve_within_the_system_moves_the_ones_behind_it(tmp_path):
    text = (
        HEADER
        + surface(0, "INFINITY")
        + ideal_lens(1, "30", 50.0, "STOP", "MAZH 1 0")  # 5 mm high, falling 0.1 per mm
        + ideal_lens(2, "20", 50.0, "MAZH 0 0")  # light heading for a point 10 mm behind
        + surface(3, "0")
    )
    state = load(tmp_path, text).state

    first, second = state.lenses
    assert second.z - first.z == pytest.approx(40.0, abs=1e-9)
    assert image_distance_mm(state) == pytest.approx(1.0 / (1 / 10 + 1 / 50), abs=1e-9)


def test_a_solve_behind_a_fold_mirror_keeps_the_files_signs(tmp_path):
    text = (
        HEADER
        + surface(0, "INFINITY")
        + ideal_lens(1, "40", 100.0, "STOP")
        + surface(2, "0", "PARM 3 45", kind="COORDBRK")
        + surface(3, "0", "GLAS MIRROR 0 0 1.5 40", "DIAM 12 0 0 0 1")
        + surface(4, "-50", "PARM 3 45", "MAZH 0 0", kind="COORDBRK")
        + surface(5, "0")
    )
    loaded = load(tmp_path, text)

    lens = loaded.state.lenses[0]
    assert loaded.state.image_z - lens.z == pytest.approx(100.0, abs=1e-9)
    assert "-60 mm, not the -50 mm" in solve_notes(loaded.notes)[0]


@pytest.mark.parametrize(
    "lines, why",
    [
        (["MAZH 6 0"], "only in front of the surface"),
        (["MAZH zero 0"], "cannot be read"),
        (["MAZH 0 0", "PZUP 0 1 0 0"], "also picked up"),
    ],
)
def test_a_solve_that_cannot_be_applied_keeps_the_thickness_with_a_note(lines, why, tmp_path):
    loaded = load(tmp_path, one_lens("90", *lines))

    assert image_distance_mm(loaded.state) == pytest.approx(90.0, abs=1e-12)
    (note,) = solve_notes(loaded.notes)
    assert why in note
    assert "the thickness in the file was used" in note


def test_a_thickness_that_picks_up_a_solved_one_follows_it(tmp_path):
    text = (
        HEADER
        + surface(0, "INFINITY")
        + ideal_lens(1, "30", 50.0, "STOP", "MAZH 1 0")  # solved to 40 mm
        + ideal_lens(2, "35", 50.0, "PZUP 1 1 5 0")
        + surface(3, "0")
    )
    assert image_distance_mm(load(tmp_path, text).state) == pytest.approx(45.0, abs=1e-9)


def test_other_solves_are_named_and_not_applied(tmp_path):
    text = one_lens("90", "CHZH 0 0").replace(
        "CURV 0.0 0 0 0 0\n  DISZ 90", "CURV 0.0 8 0.01 0 0\n  DISZ 90"
    )
    loaded = load(tmp_path, text)

    assert image_distance_mm(loaded.state) == pytest.approx(90.0, abs=1e-12)
    (note,) = [note for note in loaded.notes if "Zemax solves some values" in note]
    assert "the thickness after surface 1" in note
    assert "the curvature of surface 1" in note


@pytest.mark.parametrize("name", ["thorlabs_MPD129-G01.zmx", "thorlabs_MPD269-G01.zmx"])
def test_a_vendors_off_axis_parabola_is_solved_to_its_own_focus(name):
    # MAZH 0 0 on the mirror itself: the paraxial focus of its parent, as the file stores.
    assert not solve_notes(load_zmx(str(DATA / name), OpticalModel().catalog).notes)


def test_a_file_with_no_solve_is_not_traced_or_changed():
    def never(text):
        raise AssertionError("read for nothing")

    text = one_lens("90")
    assert solve_thicknesses(text, never) == (text, [])
