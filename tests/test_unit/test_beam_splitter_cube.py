"""Beam splitter cubes (#592, step 1): their geometry against an independent trace in space, the
fold, what each edit does with one, files, tolerances, drawing and exports."""

from __future__ import annotations

import copy
import itertools
import json
import math
import random

import numpy as np
import pytest

from raycrafter import Bench
from raycrafter.core import (
    beam_splitter_cube,
    fold_path,
    lens_coating,
    optic_builder,
    placement,
    return_pass,
    return_pass_edits,
    step_export,
    tolerance_analyses,
    tolerances,
)
from raycrafter.core.analysis import trace_ray_bundles
from raycrafter.core.arm_clashes import clash_warnings
from raycrafter.core.element_drawing import lens_outline
from raycrafter.core.folded_drawing import folded_drawing
from raycrafter.core.model import OpticalModel
from raycrafter.core.perturbation import ElementErrors, perturbed
from raycrafter.core.project_file import ProjectFileError
from raycrafter.core.scene import build_scene, rays_in_space
from raycrafter.core.section_view import folded_refusal, x_section_view
from raycrafter.core.state import state_from_dict, state_to_dict
from raycrafter.core.transmission import compute_transmission
from raycrafter.core.zmx_left_out import left_out_of_zmx
from raycrafter.report import report_linked
from tests.cube_in_space import (
    cube_bench,
    launched_rays,
    through_the_box,
    traced_by_raycrafter,
    traced_in_space,
)
from tests.return_pass_benches import (
    check_exact,
    random_edit,
    snapshot,
    tools_for_empty_bench,
    try_edit,
)

SIDES_DEG = (0.0, 90.0, 180.0, 270.0)
WAYS = ((False, True), (True, False), (True, True), (False, False))  # going in, coming back
TOLERANCE_MM = 1e-9


def case_that_must_work(side_deg: float = 90.0):
    """Beam, cube straight through, a lens, a mirror in its focus, back, out of the cube's side, and
    a lens and image there: the bench of the issue."""
    tools = tools_for_empty_bench()
    tools.add_beam_splitter_cube(front_z_mm=30.0, side_deg=side_deg)
    tools.add_lens("AC254-100-A")
    tools.set_gap(0, 30.0)
    tools.add_mirror(incidence_deg=0.0)
    tools.set_gap(1, 97.0)
    tools.send_light_back(2)
    tools.add_lens("AC254-050-A")
    tools.set_gap(4, 25.0)
    tools.autofocus()
    return tools


def cubes_of(state) -> list:
    return [element for element in state.elements if getattr(element, "cube", None)]


# ------------------------------------------------------------- against a trace in space


@pytest.mark.parametrize("side_deg", SIDES_DEG)
@pytest.mark.parametrize(("turns", "turns_back"), WAYS)
def test_rays_and_paths_are_those_of_the_cube_in_space(side_deg, turns, turns_back):
    beams = {"skew": (0.0, math.inf), "converging": (0.0, 150.0), "leaning": (-0.05, 200.0)}
    for (tilt_deg, turn_deg), glass in itertools.product(
        ((0.0, 90.0), (0.5, 30.0)), ("N-BK7", "N-SF1")
    ):
        state = cube_bench(side_deg, turns, turns_back, tilt_deg, turn_deg, glass).model.state
        for name, beam in beams.items():
            points, directions = launched_rays(*beam)
            place, heading, path = traced_by_raycrafter(state, points, directions)
            true_place, true_heading, true_path = traced_in_space(
                state, points, directions, side_deg, turns, turns_back, tilt_deg, turn_deg
            )
            assert np.abs(place - true_place).max() < TOLERANCE_MM, name
            assert np.abs(heading - true_heading).max() < TOLERANCE_MM, name
            assert np.abs(path - true_path).max() < TOLERANCE_MM, name


@pytest.mark.parametrize("side_deg, turns", list(itertools.product(SIDES_DEG, (False, True))))
def test_light_that_leaves_by_another_face_or_misses_the_diagonal_is_stopped(side_deg, turns):
    tools = tools_for_empty_bench()
    tools.add_beam_splitter_cube(front_z_mm=30.0, size_mm=10.0, side_deg=side_deg, turns=turns)
    tools.set_image_z(60.0)
    tools.set_field(0, diameter_mm=13.0, angle_deg=9.0, angle_x_deg=-7.0, vergence_dioptres=6.0)
    state = tools.model.state
    legs = fold_path.legs(state)
    paths = rays_in_space(state, legs, trace_ray_bundles(state, 6)[0])
    points = np.stack([paths.x, paths.y, paths.z], axis=-1)
    index = float(
        np.ravel(optic_builder.glass("N-BK7").n(0.001 * state.fields[0].wavelength_nm))[0]
    )
    side = np.round([math.cos(math.radians(side_deg)), math.sin(math.radians(side_deg)), 0.0])
    passed = stopped = 0
    for start, front, *_, end in points.transpose(1, 0, 2):
        direction = (front - start) / np.linalg.norm(front - start)
        out = through_the_box(start, direction, np.array([0, 0, 35.0]), 5.0, index, side, turns)
        assert (out is None) == bool(np.isnan(end).any())
        if out is None:
            stopped += 1
            continue
        passed += 1
        place, heading = out
        way = side if turns else np.array([0.0, 0.0, 1.0])
        distance = 25.0 - (place - [0.0, 0.0, 35.0]) @ way  # the image, from the cube's middle
        assert end == pytest.approx(place + distance / (heading @ way) * heading, abs=TOLERANCE_MM)
    assert passed > 10 and stopped > 10


@pytest.mark.parametrize("glass", ["N-BK7", "N-SF1"])
@pytest.mark.parametrize("turns", [False, True])
def test_a_converging_beam_focuses_further_on_by_t_of_one_minus_one_over_n(glass, turns):
    bench = Bench(empty=True)
    bench.add_paraxial_lens(focal_length_mm=100.0, front_z_mm=10.0)
    bench.set_field(0, diameter_mm=0.01, wavelength_nm=587.56)  # paraxial
    bench.autofocus()
    before_mm = bench.image_z_mm
    bench.add_beam_splitter_cube(front_z_mm=30.0, size_mm=20.0, material=glass, turns=turns)
    bench.autofocus()
    index = {"N-BK7": 1.51680, "N-SF1": 1.71736}[glass]
    assert bench.image_z_mm - before_mm == pytest.approx(20.0 * (1.0 - 1.0 / index), abs=2e-4)


def test_the_traced_glass_is_one_block_whichever_way_the_light_goes():
    points, directions = launched_rays(0.02, 150.0)
    paths = []
    for turns in (False, True):
        tools = tools_for_empty_bench()
        tools.add_lens("AC254-100-A")
        tools.add_beam_splitter_cube(turns=turns)
        tools.set_gap(0, 20.0)
        paths.append(traced_by_raycrafter(tools.model.state, points, directions)[2])
    assert np.array_equal(*paths)


# --------------------------------------------------------------------- where it is in space


@pytest.mark.parametrize(
    ("side_deg", "direction"),
    [(0.0, (1, 0, 0)), (90.0, (0, 1, 0)), (180.0, (-1, 0, 0)), (270.0, (0, -1, 0))],
)
def test_the_way_back_leaves_by_the_side_chosen(side_deg, direction):
    state = case_that_must_work(side_deg).model.state
    legs = fold_path.legs(state)
    assert len(legs) == 3
    assert np.allclose(legs[-1].frame[:, 2], direction)
    behind = state.elements[-1]
    centre = np.array([0.0, 0.0, state.elements[0].z + 12.7])
    place = np.array(fold_path.to_space(legs, 0.0, 0.0, behind.z))
    # Beside the cube: its side is 12.7 mm from its middle, and the gap is 25 mm from there
    assert np.allclose(place, centre + 37.7 * np.array(direction))


def test_a_cube_that_turns_the_light_going_in_folds_the_path_at_its_middle():
    tools = tools_for_empty_bench()
    tools.add_beam_splitter_cube(front_z_mm=50.0, size_mm=20.0, turns=True)
    assert tools.get_design()["folded"]
    assert tools.get_position_in_space(60.0) == {"x_mm": 0, "y_mm": 0, "z_mm": 60, "leg": 1}
    assert tools.get_position_in_space(100.0)["y_mm"] == pytest.approx(40.0)
    assert fold_path.image_is_turned_over(tools.model.state)
    assert "cubes that turn the light" in fold_path.image_orientation_text(tools.model.state)
    tools.set_beam_splitter_cube(0, turns=False)
    assert not tools.get_design()["folded"]


@pytest.mark.parametrize("side_deg", SIDES_DEG)
def test_drawn_rays_bend_on_the_diagonal_and_leave_by_the_side(side_deg):
    state = case_that_must_work(side_deg).model.state
    legs = fold_path.legs(state)
    paths = trace_ray_bundles(state, 2)[0]
    drawn = rays_in_space(state, legs, paths)
    assert drawn.z.shape[0] == paths.z.shape[0] + 1
    middle = np.array([0.0, 0.0, state.elements[0].z + 12.7])
    side = np.array([math.cos(math.radians(side_deg)), math.sin(math.radians(side_deg)), 0.0])
    row = state.surface_range(4)[0] + 1  # between the faces of the cube met again
    points = np.stack([drawn.x, drawn.y, drawn.z], axis=-1) - middle
    assert np.abs(points[row] @ (side + [0.0, 0.0, 1.0])).max() < TOLERANCE_MM
    assert np.allclose(points[row - 1][:, 2], 12.7)  # in by the far face
    assert np.allclose(points[row + 1] @ side, 12.7)  # out by the side


# ------------------------------------------------------------------- the return pass


def test_the_way_back_ends_at_the_cube():
    tools = tools_for_empty_bench()
    tools.add_lens("AC254-150-A")
    tools.add_beam_splitter_cube()
    tools.add_lens("AC254-100-A")
    tools.add_mirror(incidence_deg=0.0)
    state = tools.model.state
    reachable, reason = return_pass.how_far_back(state, 3)
    assert reachable == [2, 1] and "another way than it came" in reason
    with pytest.raises(ValueError, match="another way than it came"):
        tools.send_light_back(3, 0)
    tools.send_light_back(3)
    assert tools.get_design()["return_passes"][0]["first_pass_indices"] == [1, 2]
    check_exact(tools.model.state)


def test_a_cube_that_does_the_same_on_both_passes_lets_the_light_go_on_back():
    tools = tools_for_empty_bench()
    tools.add_lens("AC254-150-A")
    tools.add_beam_splitter_cube(turns=True, turns_back=True)
    tools.add_mirror(incidence_deg=0.0)
    tools.send_light_back(2, 0)
    state = tools.model.state
    check_exact(state)
    legs = fold_path.legs(state)
    assert np.allclose(legs[-1].frame[:, 2], [0.0, 0.0, -1.0])  # back to where it came from


def test_what_is_behind_stays_with_the_cube_and_not_with_what_is_in_front():
    tools = case_that_must_work()
    tools.insert_lens("LA1509-A", 5.0)
    state = tools.model.state
    lens_in_front, cube, _lens, _mirror, _lens_again, _cube_again, behind = state.elements
    behind_z, image_z = behind.z, state.image_z
    tools.move_element(0, 12.0)
    assert lens_in_front.z == 12.0
    assert (state.elements[-1].z, state.image_z) == (behind_z, image_z)
    tools.move_element(1, cube.z + 4.0)  # the cube comes 4 mm nearer the mirror
    assert state.elements[-1].z == pytest.approx(behind_z - 4.0)
    assert state.elements[-1].z - state.elements[-2].back_z == pytest.approx(25.0)
    assert set(return_pass.moves_with(state, [1])) == {1, 5, 6}
    assert return_pass.moves_with(state, [0]) == [0]
    check_exact(state)


def test_moves_of_a_gap_as_the_optimiser_asks_them():
    tools = case_that_must_work()
    tools.insert_lens("LA1509-A", 5.0)
    state = tools.model.state
    for gap in (0, 1):
        said = return_pass.last_element_moves_by(state, gap)
        before = state.elements[-1].z
        tools.set_gap(gap, state.elements[gap + 1].z - state.elements[gap].back_z + 1.0)
        assert state.elements[-1].z - before == pytest.approx(said)
    assert return_pass.shortest_gap_mm(state, 0) == 0.0


def test_a_cube_put_in_the_way_of_the_light_coming_back_becomes_the_end_of_it():
    tools = tools_for_empty_bench()
    tools.insert_lens("AC254-100-A", 80.0)
    tools.add_mirror(incidence_deg=0.0)
    tools.set_gap(0, 90.0)
    tools.send_light_back(1)
    tools.add_lens("AC254-050-A")
    tools.set_gap(2, 100.0)
    state = tools.model.state
    behind_z, image_z = state.elements[-1].z, state.image_z
    new = beam_splitter_cube.make_cube(z=30.0)
    preview = return_pass_edits.preview_placement(state, [copy.deepcopy(new)], 30.0, np.inf)
    assert [each.cube.turns for each in preview.met_again] == [True]
    tools.add_beam_splitter_cube(front_z_mm=30.0)
    assert [bool(element.cube) for element in cubes_of(state)] == [True, True]
    check_exact(state)
    assert (state.elements[-1].z, state.image_z) == (behind_z, image_z)  # as far along the light


def test_a_cube_with_no_room_beside_it_pushes_on_what_is_behind():
    tools = tools_for_empty_bench()
    tools.insert_lens("AC254-100-A", 80.0)
    tools.add_mirror(incidence_deg=0.0)
    tools.send_light_back(1)
    tools.add_lens("AC254-050-A")
    tools.set_gap(2, 20.0)
    tools.add_beam_splitter_cube(front_z_mm=30.0)
    state = tools.model.state
    assert state.elements[-1].z >= state.elements[-2].back_z
    check_exact(state)


def test_a_cube_in_front_of_one_the_way_back_was_told_to_stop_behind_changes_nothing():
    tools = tools_for_empty_bench()
    tools.add_beam_splitter_cube(front_z_mm=60.0)
    tools.add_lens("AC254-100-A")
    tools.add_mirror(incidence_deg=0.0)
    tools.send_light_back(2, 1)  # only through the lens
    tools.add_beam_splitter_cube(front_z_mm=10.0)
    assert [bool(cube.cube) for cube in cubes_of(tools.model.state)] == [True, True]
    check_exact(tools.model.state)


def test_nothing_met_twice_goes_in_front_of_the_cube():
    tools = case_that_must_work()
    state = tools.model.state
    lens = state.elements[1].element_id
    with pytest.raises(ValueError, match="cannot change places with Beam splitter cube"):
        tools.move_element_to(1, 2.0)
    tools.move_element(1, 2.0)  # a drag stops at the cube
    assert state.elements[1].element_id == lens
    assert state.elements[1].z - state.elements[0].back_z < 0.1
    check_exact(state)


def test_deleting_the_cube_leaves_the_rest_of_the_way_back():
    tools = case_that_must_work()
    tools.delete_element(4)  # asked of it on the way back
    state = tools.model.state
    assert not cubes_of(state) and len(state.elements) == 4
    check_exact(state)


def test_settings_asked_of_the_cube_on_the_way_back_are_as_seen_there():
    tools = case_that_must_work()
    state = tools.model.state
    tools.set_beam_splitter_cube(4, side_deg=0.0)
    for index in (0, 4):  # both name the side the light coming back leaves by
        assert tools.get_design()["elements"][index]["beam_splitter_cube"]["side_deg"] == 0.0
    assert np.allclose(fold_path.legs(state)[-1].frame[:, 2], [1.0, 0.0, 0.0])
    tools.set_beam_splitter_cube(4, turns=False)
    assert (state.elements[0].cube.turns, state.elements[0].cube.turns_back) == (False, False)
    tools.set_beam_splitter_cube(4, turns_back=True)
    assert (state.elements[0].cube.turns, state.elements[0].cube.turns_back) == (True, False)
    tools.set_beam_splitter_cube(4, turns=True, side_deg=90.0)
    assert state.elements[4].cube.turn_deg == 90.0 and state.elements[0].cube.turn_deg == 270.0
    check_exact(state)


def test_a_bigger_cube_keeps_its_middle_and_what_is_behind_its_distance():
    tools = case_that_must_work()
    state = tools.model.state
    middle = state.elements[0].z + 12.7
    tools.set_beam_splitter_cube(0, size_mm=30.0, material="N-SF1")
    assert state.elements[0].z == pytest.approx(middle - 15.0)
    assert state.elements[-1].z - state.elements[-2].back_z == pytest.approx(25.0)
    assert state.elements[0].name == "Beam splitter cube N-SF1 30 mm"
    check_exact(state)


def random_cube_edit(rng: random.Random, state) -> tuple[str, dict]:
    """An edit of the return pass's own random ones, or one of a cube."""
    cubes = [i for i, element in enumerate(state.elements) if getattr(element, "cube", None)]
    kind = rng.randrange(8)
    if kind == 0:
        z = rng.uniform(5.0, state.image_z)
        ways = {"turns": rng.random() < 0.3, "turns_back": rng.random() < 0.7}
        return "add_beam_splitter_cube", {
            "front_z_mm": z,
            "size_mm": rng.choice([10.0, 20.0]),
            **ways,
        }
    if kind < 3 and cubes:
        settings = {
            "size_mm": rng.choice([None, 12.0, 25.4]),
            "side_deg": rng.choice([None, *SIDES_DEG]),
            "turns": rng.choice([None, False, True]),
            "turns_back": rng.choice([None, False, True]),
        }
        return "set_beam_splitter_cube", {"element": rng.choice(cubes), **settings}
    if kind == 3 and cubes:
        index = rng.choice(cubes)
        z = state.elements[index].z + rng.uniform(-60.0, 60.0)
        return "move_element", {"element": index, "front_z_mm": max(z, 0.0)}
    return random_edit(rng, state)


@pytest.mark.parametrize("seed", range(16))
def test_random_edits_with_a_cube_keep_the_way_back_exact_and_undo(seed):
    rng = random.Random(seed)
    tools = case_that_must_work(rng.choice(SIDES_DEG))
    tools.insert_lens("LA1509-A", 5.0)
    model = tools.model
    model.clear_undo_history()
    made = 0
    for _ in range(25):
        if not model.state.return_passes:
            break
        before = copy.deepcopy(model.state)
        edit = random_cube_edit(rng, before)
        refusal = try_edit(tools, edit)
        if refusal is not None:
            assert snapshot(model.state) == snapshot(before), (edit, refusal)
            continue
        made += 1
        check_exact(model.state)
        after = snapshot(model.state)
        model.record_undo_step()
        if model.history.can_undo:
            model.undo()
            assert model.state == before, edit
            model.redo()
            assert snapshot(model.state) == after, edit
        model.clear_undo_history()
    assert made > 0


# ------------------------------------------------------------------- what is refused


def test_what_a_cube_refuses():
    tools = tools_for_empty_bench()
    tools.add_beam_splitter_cube()
    for refused, words in (
        (lambda: tools.set_plate_tilt(0, 5.0), "cannot be tilted"),
        (lambda: tools.flip_lens(0), "cannot be turned round"),
        (lambda: tools.set_window(0, thickness_mm=5.0), "own settings"),
        (lambda: tools.set_lens_rotation(0, 90.0), "choose the side"),
        (lambda: tools.set_beam_splitter_cube(0, side_deg=45.0), "one of its four sides"),
        (lambda: tools.set_beam_splitter_cube(0, side_deg=math.nan), "one of its four sides"),
        (lambda: tools.set_beam_splitter_cube(0, size_mm=0.0), "greater than 0"),
        (lambda: tools.set_beam_splitter_cube(0, material="DIAMOND"), "N-SF1"),
    ):
        before = snapshot(tools.model.state)
        with pytest.raises(ValueError, match=words):
            refused()
        assert snapshot(tools.model.state) == before
    tools.add_lens("LA1509-A")
    with pytest.raises(ValueError, match="not a beam splitter cube"):
        tools.set_beam_splitter_cube(1, turns=True)
    tools.make_assembly(0, 1)
    with pytest.raises(ValueError, match="cannot be turned round"):
        tools.flip_assembly(0)


# --------------------------------------------------------------------- tolerances


def test_a_cube_has_no_errors_but_its_gap():
    tools = case_that_must_work()
    state = tools.model.state
    own = tolerances.lens_tolerances(state, 0)
    assert own.gap_mm > 0.0
    assert own.decentre_mm == own.tilt_deg == own.wedge_deg == own.centre_thickness_mm == 0.0
    assert "perfectly" in own.basis["tilt_deg"]
    with pytest.raises(ValueError, match="only the gap behind it"):
        tools.set_element_tolerances(0, tilt_deg=0.1)
    with pytest.raises(ValueError, match="only the gap"):
        perturbed(state, {0: ElementErrors(tilt_x_deg=0.1)})
    terms = tolerance_analyses.error_terms(state, [])
    assert {term.error for term in terms if term.element_index == 0} == {"gap_mm"}


def test_errors_of_the_gaps_move_what_is_behind_the_cube_with_it():
    tools = case_that_must_work()
    tools.insert_lens("LA1509-A", 5.0)
    state = tools.model.state
    build = perturbed(state, {0: ElementErrors(gap_mm=0.5), 1: ElementErrors(gap_mm=0.25)})
    moved = [new.z - old.z for new, old in zip(build.elements, state.elements)]
    # The gap in front of the cube shifts all of it once; the one behind the cube is met twice
    assert moved == pytest.approx([0.0, 0.5, 0.75, 0.75, 0.75, 1.0, 1.0])
    legs = fold_path.legs(build)
    beside = fold_path.to_space(legs, 0.0, 0.0, build.elements[-1].z)
    assert beside[1] == pytest.approx(37.7)  # still 25 mm from the cube's side


def test_an_error_of_a_lens_met_twice_is_that_of_the_same_lens_in_space():
    state = case_that_must_work().model.state
    build = perturbed(state, {1: ElementErrors(decentre_y_mm=0.1, tilt_x_deg=0.2)})
    first, again = (build.misalignments[state.elements[i].element_id] for i in (1, 3))
    assert again.decentre_y_mm == first.decentre_y_mm and again.tilt_x_deg == -first.tilt_x_deg


# ------------------------------------------------------------------------- files


def test_a_project_file_keeps_the_cube(tmp_path):
    tools = case_that_must_work(180.0)
    path = tmp_path / "cube.raycrafter"
    tools.model.save_project(path)
    model = OpticalModel()
    model.load_project(path)
    assert model.state.elements == tools.model.state.elements  # ids apart, which are new
    assert model.state.return_passes[0].element_count == 2
    check_exact(model.state)
    data = json.loads(path.read_text())
    entry = data["design"]["elements"][0] if "design" in data else data["elements"][0]
    assert entry["type"] == "beam_splitter_cube" and entry["turns_back"] is True
    entry["turn_deg"] = 30.0
    path.write_text(json.dumps(data))
    with pytest.raises(ProjectFileError, match="one of its four sides"):
        model.load_project(path)


def test_the_state_goes_to_another_process_and_back():
    state = case_that_must_work().model.state
    again = state_from_dict(json.loads(json.dumps(state_to_dict(state))))
    assert again == state and again.elements[0].cube == state.elements[0].cube


def test_zmx_refuses_a_cube_that_turns_the_light(tmp_path):
    path = tmp_path / "cube.zmx"
    tools = case_that_must_work()
    with pytest.raises(ValueError, match="cannot write to a ZMX file yet"):
        tools.model.save_zmx(path)
    assert not path.exists()
    tools.set_beam_splitter_cube(0, turns_back=False)
    assert any(
        "diagonal of beam splitter cubes" in each for each in left_out_of_zmx(tools.model.state)
    )
    tools.model.save_zmx(path)
    model = OpticalModel()
    model.load_zmx(path)
    assert model.state.elements[0].rectangle_mm == pytest.approx((25.4, 25.4))
    assert model.state.elements[0].thickness == pytest.approx(25.4)


@pytest.mark.skipif(not step_export.step_available(), reason="needs the CAD library")
@pytest.mark.parametrize("side_deg", SIDES_DEG)
def test_step_file_has_the_two_prisms_in_their_place(tmp_path, side_deg):
    from OCP.Bnd import Bnd_Box
    from OCP.BRepBndLib import BRepBndLib
    from OCP.BRepGProp import BRepGProp
    from OCP.GProp import GProp_GProps

    from raycrafter.core import step_kernel

    state = case_that_must_work(side_deg).model.state
    legs = fold_path.legs(state)
    prisms = step_export._cube_prisms(step_kernel, legs, 0, state.elements[0], "cube")
    volumes, box = [], Bnd_Box()
    for _name, solid in prisms:
        properties = GProp_GProps()
        BRepGProp.VolumeProperties_s(solid, properties)
        volumes.append(properties.Mass())
        BRepBndLib.AddOptimal_s(solid, box, False, False)
    assert volumes == pytest.approx([25.4**3 / 2.0] * 2)
    low, high = box.CornerMin(), box.CornerMax()
    corners = [low.X(), low.Y(), low.Z(), high.X(), high.Y(), high.Z()]
    z = state.elements[0].z
    wanted = [-12.7, -12.7, z, 12.7, 12.7, z + 25.4]
    assert corners == pytest.approx(wanted, abs=1e-5)
    assert step_export.export_step(state, tmp_path / "cube.step").solid_count >= 6


# ------------------------------------------------------------------- drawing and losses


def test_the_diagonal_is_drawn_where_the_light_meets_it():
    cube = beam_splitter_cube.make_cube(size_mm=20.0, side_deg=90.0, turns=True, z=50.0)
    line_z, line_y = lens_outline(cube).lines[-1]
    assert list(line_z) == [50.0, 70.0] and list(line_y) == [-10.0, 10.0]
    down = beam_splitter_cube.make_cube(size_mm=20.0, side_deg=270.0, turns=True, z=50.0)
    assert list(lens_outline(down).lines[-1][1]) == [10.0, -10.0]
    across = beam_splitter_cube.make_cube(size_mm=20.0, side_deg=0.0, turns=True, z=50.0)
    assert len(lens_outline(across).faint_lines) == 1
    corners = beam_splitter_cube.diagonal_corners_mm(cube)
    fold = fold_path.Fold(0, 60.0, 45.0, 90.0)
    assert np.allclose(fold_path.mirror_face_point_z(fold, *corners.T[:2]), corners[:, 2])


@pytest.mark.parametrize(
    ("side_deg", "section"), [(90.0, "y"), (270.0, "y"), (0.0, "x"), (180.0, "x")]
)
def test_the_folded_view_draws_the_section_the_light_leaves_in(side_deg, section):
    state = case_that_must_work(side_deg).model.state
    other = "x" if section == "y" else "y"
    assert folded_refusal(state, section) == "" and folded_refusal(state, other)
    drawn = x_section_view(state) if section == "x" else state
    paths = trace_ray_bundles(drawn, 1)
    drawing = folded_drawing(drawn, paths)
    assert [each.index for each in drawing.elements] == [0, 1, 2, 5]  # each part once
    up = 1.0 if side_deg in (0.0, 90.0) else -1.0
    axis_z, axis_y = drawing.axis
    assert axis_z[-1] == pytest.approx(30.0 + 12.7) and up * axis_y[-1] > 50.0


def test_the_3d_scene_has_the_cube_once_with_its_diagonal():
    scene = build_scene(case_that_must_work().model.state)
    cubes = [item for item in scene.objects if item.name.startswith("Beam splitter cube")]
    assert len(cubes) == 1
    assert any(
        len(line) == 5 and np.ptp(line[:, 2]) == pytest.approx(25.4) for line in cubes[0].lines
    )


def test_the_light_budget_has_the_share_of_a_half_and_half_cube_twice():
    result = compute_transmission(case_that_must_work().model.state)
    assert result.polarisation is not None
    assert result.polarisation.share == pytest.approx(0.25)  # half straight on, then half turned


def test_a_new_cube_fits_where_a_window_would():
    tools = tools_for_empty_bench()
    tools.add_lens("AC254-100-A")
    cube = beam_splitter_cube.make_cube(z=0.0)
    assert placement.free_front_z(tools.model.state, [cube], 200.0) == pytest.approx(200.0)


# ------------------------------------------------------------------- the two arms, and words


def two_arms(main_part: str, side_part: str, gap_mm: float, size_mm: float = 25.4):
    """A lens in each arm of a cube, both ``gap_mm`` from it."""
    tools = tools_for_empty_bench()
    tools.add_beam_splitter_cube(size_mm=size_mm)
    tools.add_lens(main_part)
    tools.add_mirror(incidence_deg=0.0)
    tools.set_gap(0, gap_mm)
    tools.set_gap(1, 80.0)
    tools.send_light_back(2)
    tools.add_lens(side_part)
    tools.set_gap(4, gap_mm)
    return tools


def test_lenses_of_the_two_arms_in_one_anothers_way_are_warned_about():
    # 2" lenses reach 25.4 mm across, more than the 12.7 + 5 mm from the cube's middle to each
    tools = two_arms("AC508-100-A", "AC508-075-A", 5.0)
    (warning,) = clash_warnings(tools.model.state)
    assert "AC508-075-A (element 5) overlaps AC508-100-A (element 1)" in warning
    assert warning in tools.get_summary()["warnings"]
    tools.set_gap(4, 14.0)  # 26.7 mm from the middle: past the other lens's rim
    assert clash_warnings(tools.model.state) == []


@pytest.mark.parametrize(
    "parts, gap_mm, size_mm, clash",
    [
        (("AC254-100-A", "AC254-050-A"), 0.0, 25.4, False),  # as wide as the cube: they touch
        (("AC254-100-A", "AC254-050-A"), 1.0, 12.7, True),
        (("AC254-100-A", "AC508-075-A"), 5.0, 25.4, False),  # the narrow one is below the wide
    ],
)
def test_which_lenses_of_the_two_arms_clash(parts, gap_mm, size_mm, clash):
    assert bool(clash_warnings(two_arms(*parts, gap_mm, size_mm).model.state)) == clash


def test_a_bench_without_a_cube_is_never_looked_at_for_clashes():
    tools = tools_for_empty_bench()
    tools.add_lens("AC508-100-A")
    tools.add_mirror(incidence_deg=45.0)
    tools.add_lens("AC508-075-A")
    assert clash_warnings(tools.model.state) == []


def test_the_report_calls_it_a_cube_and_says_what_it_does_on_each_pass():
    state = case_that_must_work().model.state
    going_in, coming_back = (report_linked.row_values(state.elements[i], 555.0) for i in (0, 4))
    assert going_in["kind"] == coming_back["kind"] == "beam splitter cube"
    assert going_in["notes"] == "light straight on, 50% turned"
    assert coming_back["notes"] == "light turned to +y, 50% turned"


def test_a_cubes_coating_is_one_of_its_settings():
    tools = tools_for_empty_bench()
    tools.add_beam_splitter_cube()
    problem = lens_coating.coating_problem(tools.model.state.elements[0], tools.model.catalog)
    assert problem is not None and "its coating is set with its size" in problem
    assert "is a window" not in problem
