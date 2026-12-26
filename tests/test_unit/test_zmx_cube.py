"""Beam splitter cubes that turn the light, written to a ZMX file and read back (#592).

Each written file is traced by ``tests/zmx_in_space.py``, in plain numpy and by Zemax's rules, and
must give the rays, optical paths and stopped rays of RayCrafter's own trace, in space.
"""

from __future__ import annotations

import dataclasses
import itertools
import math

import numpy as np
import pytest

from raycrafter.core.arm_clashes import clash_warnings, clashes
from raycrafter.core.model import OpticalModel
from raycrafter.core.state import PlacedMirror, is_beam_splitter_cube
from raycrafter.core.zmx_export import save_zmx
from raycrafter.core.zmx_left_out import left_out_of_zmx
from raycrafter.core.zmx_unfold import ZmxImportError
from tests.cube_in_space import cube_bench
from tests.return_pass_benches import tools_for_empty_bench
from tests.zmx_in_space import (
    TracedRays,
    places_in_space,
    read_surfaces,
    traced_through_bench,
    traced_through_file,
)

SIDES_DEG = (0.0, 90.0, 180.0, 270.0)
WAYS = ((False, True), (True, False), (True, True), (False, False))  # going in, coming back
TOLERANCE_MM = 1e-9
# Leaning in x and y (slopes), and where the beam comes to its focus (mm from the source plane)
BEAMS = {
    "collimated": (0.0, 0.0, math.inf),
    "off axis": (-0.02, 0.03, math.inf),
    "converging": (0.0, 0.0, 150.0),
    "diverging off axis": (0.03, 0.02, -300.0),
}


def beam_rays(beam: str, radius_mm: float, count: int = 300) -> tuple[np.ndarray, np.ndarray]:
    """The chief ray, four marginal rays and others all over a beam, at z = 0, and directions."""
    slope_x, slope_y, focus_mm = BEAMS[beam]
    random = np.random.default_rng(592)
    radius, angle = radius_mm * np.sqrt(random.random(count)), 2.0 * np.pi * random.random(count)
    radius[:5], angle[:5] = [0.0] + [radius_mm] * 4, np.pi / 2.0 * np.array([0, 0, 1, 2, 3])
    points = np.column_stack([radius * np.cos(angle), radius * np.sin(angle), np.zeros(count)])
    slopes = np.array([slope_x, slope_y, 1.0]) - points / focus_mm
    return points, slopes / np.linalg.norm(slopes, axis=1)[:, None]


def written(state, tmp_path) -> str:
    """The text of the design's file."""
    path = tmp_path / "design.zmx"
    save_zmx(state, str(path))
    return path.read_text()


def largest_difference(first: TracedRays, second: TracedRays) -> float:
    """Of the rays that arrive, in mm or in a direction cosine; which arrive must be the same."""
    assert np.array_equal(first.arrived, second.arrived)
    use = first.arrived
    return max(
        np.abs(first.points - second.points)[use].max(),
        np.abs(first.directions - second.directions)[use].max(),
        np.abs(first.path_mm - second.path_mm)[use].max(),
    )


def check_file_traces_as_the_bench(state, tmp_path, radius_mm: float) -> int:
    """Every beam through the file, through the bench, and through the file read back. Returns how
    many rays were stopped."""
    text = written(state, tmp_path)
    model = OpticalModel()
    model.load_zmx(tmp_path / "design.zmx")
    read_back = model.state
    moved_mm = read_back.elements[0].z - state.elements[0].z
    stopped = 0
    for name in BEAMS:
        points, directions = beam_rays(name, radius_mm)
        points[:, 2] = state.source_z
        in_file = traced_through_file(text, points, directions, state.source_z)
        on_bench = traced_through_bench(state, points, directions, state.source_z)
        assert in_file.arrived[0], name
        assert largest_difference(in_file, on_bench) < TOLERANCE_MM, name
        again = traced_through_bench(read_back, points, directions, state.source_z + moved_mm)
        again.points[:, 2] -= moved_mm
        assert largest_difference(again, on_bench) < TOLERANCE_MM, name
        stopped += int(np.sum(~on_bench.arrived))
    return stopped


@pytest.mark.parametrize("glass", ["N-BK7", "N-SF1", "SILICA"])
@pytest.mark.parametrize("side_deg", SIDES_DEG)
def test_a_cube_alone_turns_the_light_to_each_side(side_deg, glass, tmp_path):
    tools = tools_for_empty_bench()
    tools.add_beam_splitter_cube(
        front_z_mm=30.0, size_mm=12.7, material=glass, side_deg=side_deg, turns=True
    )
    tools.set_image_z(70.0)
    # A beam wider than the cube: some rays miss its faces, some leave by the wrong one
    stopped = check_file_traces_as_the_bench(tools.model.state, tmp_path, 8.0)
    assert 50 < stopped < 1000


@pytest.mark.parametrize("side_deg", SIDES_DEG)
@pytest.mark.parametrize(("turns", "turns_back"), WAYS)
def test_a_return_pass_turned_on_either_way(side_deg, turns, turns_back, tmp_path):
    for (tilt_deg, turn_deg), glass in zip(((0.0, 90.0), (0.5, 30.0)), ("N-BK7", "N-SF1")):
        tools = cube_bench(side_deg, turns, turns_back, tilt_deg, turn_deg, glass)
        check_file_traces_as_the_bench(tools.model.state, tmp_path, 4.0)


@pytest.mark.parametrize("side_deg, turns", list(itertools.product(SIDES_DEG, (False, True))))
def test_the_cube_of_a_return_pass_is_written_twice_in_one_place(side_deg, turns, tmp_path):
    state = cube_bench(side_deg, turns, not turns).model.state
    surfaces = read_surfaces(written(state, tmp_path))
    places = places_in_space(surfaces, state.source_z)
    square = [
        vertex
        for surface, (vertex, _axes) in zip(surfaces[1:], places)
        if surface.aperture == ("SQAP", 10.0, 10.0)
    ]
    first_in, first_out, back_in, back_out = square
    assert back_in == pytest.approx(first_out, abs=TOLERANCE_MM)
    middle = 0.5 * (state.elements[1].z + state.elements[1].back_z)
    for vertex in square:
        assert np.linalg.norm(vertex - [0.0, 0.0, middle]) == pytest.approx(10.0)
    assert np.linalg.norm(back_out - first_in) == pytest.approx(10.0 * math.sqrt(2.0))
    side = [math.cos(math.radians(side_deg)), math.sin(math.radians(side_deg)), 0.0]
    leaves_at = first_out if turns else back_out
    assert leaves_at - [0.0, 0.0, middle] == pytest.approx(10.0 * np.array(side), abs=TOLERANCE_MM)


@pytest.mark.parametrize("side_deg, turns", list(itertools.product(SIDES_DEG, (False, True))))
def test_folds_in_front_of_the_cube_in_its_arms_and_behind(side_deg, turns, tmp_path):
    tools = tools_for_empty_bench()
    tools.add_mirror(incidence_deg=45.0, turn_deg=0.0, diameter_mm=40.0)
    tools.add_beam_splitter_cube(size_mm=20.0, side_deg=side_deg, turns=turns, turns_back=not turns)
    tools.add_mirror(incidence_deg=30.0, turn_deg=270.0, diameter_mm=40.0)
    tools.add_lens("AC254-100-A")
    tools.add_mirror(incidence_deg=0.0, tilt_deg=0.3, turn_deg=20.0)
    for gap in range(4):
        tools.set_gap(gap, 35.0)
    tools.send_light_back(4, 1)
    tools.add_mirror(incidence_deg=45.0, turn_deg=180.0, diameter_mm=40.0)
    tools.add_lens("AC254-050-A")
    tools.set_gap(7, 35.0)
    tools.set_gap(8, 40.0)
    tools.set_image_z(tools.model.state.elements[-1].back_z + 30.0)
    assert check_file_traces_as_the_bench(tools.model.state, tmp_path, 9.0) > 0


def test_two_cubes_that_touch_and_a_medium_round_them(tmp_path):
    tools = tools_for_empty_bench()
    tools.add_window(diameter_mm=40.0, thickness_mm=3.0)
    tools.add_beam_splitter_cube(size_mm=15.0, side_deg=0.0, turns=True)
    tools.add_beam_splitter_cube(size_mm=15.0, side_deg=270.0, turns=True)
    tools.set_gap(0, 10.0)
    tools.set_gap(1, 0.0)
    for gap in (0, 2):  # its own numbers: water would be written as a fit, good to 1e-6
        tools.set_gap_medium(gap, refractive_index=1.36, abbe_number=52.0)
    tools.set_image_z(tools.model.state.elements[-1].back_z + 30.0)
    assert check_file_traces_as_the_bench(tools.model.state, tmp_path, 7.0) > 0


def test_what_comes_back_and_what_is_said(tmp_path):
    state = cube_bench(270.0, False, True, glass_name="N-SF1").model.state
    said = " ".join(left_out_of_zmx(state))
    assert "how beam splitter cubes share the light" in said
    assert "comes back as a square plate" in said  # the pass straight through
    written(state, tmp_path)
    model = OpticalModel()
    notes = model.load_zmx(tmp_path / "design.zmx")
    (note,) = [each for each in notes if "beam splitter cube" in each]
    assert "turns all of the light" in note and "N-SF1" in note
    # Of its two blocks of glass only the pass straight through is an "Imported lens"
    assert any(each.startswith("1 lens(es) are not in the catalogue") for each in notes)
    (cube,) = [each for each in model.state.elements if is_beam_splitter_cube(each)]
    assert cube.cube.turns and cube.cube.turned_share == 1.0
    assert cube.cube.turn_deg == 270.0 and cube.thickness == 20.0
    mirrors = [each for each in model.state.elements if isinstance(each, PlacedMirror)]
    assert len(mirrors) == 1  # the one that sends the light back
    # The parts met twice are now two elements each, in one place: no clash of two arms
    assert clash_warnings(model.state) == []

    # Unlike parts in one place are two, and so is a lens met the wrong way round
    lens, again = model.state.elements[2], model.state.elements[4]
    glass_index = lens.surfaces[0]
    lens.surfaces[0] = dataclasses.replace(glass_index, material_after="N-SF11")
    assert clashes(model.state) == [(2, 4)]
    lens.surfaces[0] = glass_index
    assert clashes(model.state) == []
    again.flipped = not again.flipped
    assert clashes(model.state) == [(2, 4)]

    straight = cube_bench(turns=False, turns_back=False).model.state
    assert "written as a mirror" not in " ".join(left_out_of_zmx(straight))
    turned = tools_for_empty_bench()
    turned.add_beam_splitter_cube(turns=True)
    said = " ".join(left_out_of_zmx(turned.model.state))
    assert "written as a mirror" in said and "square plate" not in said


def test_the_side_a_beam_leans_to_is_kept_where_a_cube_turns_the_light(tmp_path):
    """A cube is one-sided as a fold mirror is (#518): the sign of an angle says which way."""
    tools = tools_for_empty_bench()
    tools.add_beam_splitter_cube(front_z_mm=30.0, side_deg=90.0, turns=True)
    tools.set_field(0, diameter_mm=4.0, angle_deg=-2.0)
    text = written(tools.model.state, tmp_path)
    (line,) = [each for each in text.splitlines() if each.startswith("YFLN ")]
    assert float(line.split()[1]) == pytest.approx(-2.0)
    assert not any("which side of the axis" in each for each in left_out_of_zmx(tools.model.state))


def stop_lines(text: str) -> list[str]:
    """The lines of the file's stop surface."""
    (block,) = [each for each in text.split("SURF ")[1:] if "\n  STOP" in each]
    return block.splitlines()


def test_a_cube_that_is_the_stop_is_filled_as_far_as_its_sides(tmp_path):
    """Zemax fills a floating stop's semi-diameter (evaluation ``floating_stop_diam5_clap12p7``):
    the square's corner there would be a beam 1.4 times too wide."""
    tools = tools_for_empty_bench()
    tools.add_beam_splitter_cube(size_mm=20.0, turns=True)
    tools.add_lens("AC254-100-A")
    tools.set_gap(0, 20.0)
    tools.set_stop(0)
    tools.set_fields_fill_stop(True)
    for fraction in (1.0, 0.6):
        tools.set_stop_fill_fraction(fraction)
        lines = stop_lines(written(tools.model.state, tmp_path))
        (semi_diameter,) = [each for each in lines if each.startswith("  DIAM ")]
        assert float(semi_diameter.split()[1]) == pytest.approx(10.0 * fraction)
        assert "  SQAP 10.0 10.0 0" in lines
        model = OpticalModel()
        model.load_zmx(tmp_path / "design.zmx")
        assert model.state.fields_fill_stop
        assert model.state.stop_fill_fraction == pytest.approx(fraction)


@pytest.mark.parametrize("gap_mm", [0.0, 20.0])
def test_a_tilted_plate_in_front_with_the_source_on_it(gap_mm, tmp_path):
    """Its front face crosses the axis in front of or behind where it stands untilted, so the
    beams pivot at the source plane, on a surface of its own, and not on the plate."""
    tools = tools_for_empty_bench()
    tools.add_window(diameter_mm=40.0, thickness_mm=3.0)
    tools.add_beam_splitter_cube(size_mm=20.0, side_deg=0.0, turns=True)
    tools.set_gap(0, 30.0)
    tools.set_plate_tilt(0, tilt_deg=45.0)
    tools.lock_source_gap(False)
    tools.set_source_gap(gap_mm)
    tools.set_image_z(tools.model.state.elements[-1].back_z + 40.0)
    state = tools.model.state
    text = written(state, tmp_path)
    assert "  TYPE STANDARD" in stop_lines(text) and "  CURV 0.0" in stop_lines(text)
    assert read_surfaces(text)[2].kind == "COORDBRK"  # the stop is surface 1, the plate behind
    for name in BEAMS:
        points, directions = beam_rays(name, 4.0)
        points[:, 2] = state.source_z
        in_file = traced_through_file(text, points, directions, state.source_z)
        on_bench = traced_through_bench(state, points, directions, state.source_z)
        assert largest_difference(in_file, on_bench) < TOLERANCE_MM, name


@pytest.mark.parametrize(
    ("old", "new"),
    [
        ("  SQAP 10.0 14.142135623730951 0", "  SQAP 9.0 14.142135623730951 0"),  # a small mirror
        ("  SQAP 10.0 10.0 0", "  SQAP 10.0 9.0 0"),  # not square
        ("  DISZ -10.0\n", "  DISZ -12.0\n"),  # the mirror is not in the middle
        ("  PARM 3 -45.0", "  PARM 3 -44.0"),  # not at 45 degrees
        ("  GLAS N-BK7", "  GLAS N-LAK22"),  # not the glass of a cube RayCrafter offers
        ("  COMM Beam splitter cube diagonal", "  COMM Hypotenuse"),  # a prism: the same surfaces
    ],
)
def test_any_other_mirror_in_glass_is_still_refused(old, new, tmp_path):
    path = tmp_path / "prism.zmx"
    tools = tools_for_empty_bench()
    tools.add_mirror(incidence_deg=0.0)
    tools.add_beam_splitter_cube(size_mm=20.0, turns=True)
    tools.set_gap(0, 30.0)
    save_zmx(tools.model.state, str(path))
    text = path.read_text()
    assert old in text
    path.write_text(text.replace(old, new))
    with pytest.raises(ZmxImportError, match="is inside glass"):
        OpticalModel().load_zmx(path)
