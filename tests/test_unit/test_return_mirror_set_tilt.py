"""The tilt a design gives the mirror that sends the light back (#588): ``PlacedMirror.tilt_deg``.

The physics is checked against a trace of the lenses and the tilted mirror as they stand in space,
written for the purpose (``tests/tilted_mirror_in_space.py``).
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from raycrafter.api import Bench
from raycrafter.core import analysis, fold_mirrors, fold_path
from raycrafter.core.element_drawing import mirror_outline_mm
from raycrafter.core.folded_drawing import folded_drawing
from raycrafter.core.image_simulation import (
    ONE_SIDED_REASON,
    _one_sided_loss,
    _one_sided_shift_mm,
    compute_image_simulation,
)
from raycrafter.core.optic_builder import build_optic
from raycrafter.core.perturbation import ElementErrors, perturbed
from raycrafter.core.project_file import load_project, project_to_dict, save_project
from raycrafter.core.return_pass import difference, layout
from raycrafter.core.scene import rays_in_space
from raycrafter.core.seidel import TILTED_MIRROR_NOTE
from raycrafter.core.zmx_errors import read_zmx_text
from raycrafter.core.zmx_return_tilt import break_tilts_deg, tilt_and_turn
from tests.return_pass_benches import double_pass_bench
from tests.tilted_mirror_in_space import (
    lens_with_the_mirror_in_its_focus,
    telescope_of_the_guide,
    traced_as_zemax,
    traced_in_space,
    traced_unfolded,
)

SKEW = 37.0
MADE = {1: lens_with_the_mirror_in_its_focus, 2: telescope_of_the_guide}  # by the mirror's index
TILTS = [(tilt, turn) for tilt in (0.5, 2.0, 5.0) for turn in (90.0, SKEW)]


# ------------------------------------------------------------------------------ the light


@pytest.mark.parametrize("mirror", MADE)
@pytest.mark.parametrize(("tilt_deg", "turn_deg"), TILTS)
def test_the_light_goes_where_it_goes_in_space(mirror, tilt_deg, turn_deg):
    tools = MADE[mirror]()
    tools.set_mirror(mirror, tilt_deg=tilt_deg, turn_deg=turn_deg)
    state = tools.model.state
    landed, directions, paths = traced_unfolded(state)
    in_space = traced_in_space(state, mirror, mirror, tilt_deg, turn_deg)
    assert np.isfinite(landed).all()
    np.testing.assert_allclose(landed, in_space[0], atol=1e-10)
    np.testing.assert_allclose(directions, in_space[1], atol=1e-12)
    np.testing.assert_allclose(paths, in_space[2], atol=1e-9)


def test_no_tilt_builds_the_same_system():
    tools = telescope_of_the_guide()
    before = traced_unfolded(tools.model.state)
    tools.set_mirror(2, tilt_deg=1.0)
    assert not np.array_equal(traced_unfolded(tools.model.state)[0], before[0])
    tools.set_mirror(2, tilt_deg=0.0)
    for is_now, was in zip(traced_unfolded(tools.model.state), before, strict=True):
        np.testing.assert_array_equal(is_now, was)


def test_the_lenses_and_the_axis_stay_where_they_are():
    tools = telescope_of_the_guide()
    state = tools.model.state
    before = [element.z for element in state.elements], state.image_z
    space = fold_path.legs(state)[-1].frame.copy()
    tools.set_mirror(2, tilt_deg=2.0)
    assert ([element.z for element in state.elements], state.image_z) == before
    np.testing.assert_array_equal(fold_path.legs(state)[-1].frame, space)
    assert difference(state) is None


def test_a_build_error_adds_to_the_tilt():
    tools = lens_with_the_mirror_in_its_focus()
    tools.set_mirror(1, tilt_deg=1.0, turn_deg=90.0)
    state = tools.model.state
    # Tilt x by the right-hand rule turns the light to +y, as the tilt's own direction
    build = perturbed(state, {1: ElementErrors(tilt_x_deg=0.25)})
    expected = traced_in_space(state, 1, 1, 1.25, 90.0)
    np.testing.assert_allclose(traced_unfolded(build)[0], expected[0], atol=1e-10)


def test_the_face_blocks_what_misses_it_where_it_is():
    """Along the tilt the face is seen foreshortened by cos(5 deg), 0.4 %; across it, not."""
    from optiland.rays import RealRays

    tools = lens_with_the_mirror_in_its_focus()
    tools.set_mirror(1, tilt_deg=5.0, turn_deg=90.0, diameter_mm=20.0)
    state = tools.model.state
    optic = build_optic(state)
    mirror = state.surface_range(1)[0]
    surface = optic.surfaces.surfaces[mirror]
    edge_mm = 10.0 * math.cos(math.radians(5.0))
    x = np.array([0.0, 0.0, 0.0, 0.0, 9.999, 10.001])
    y = np.array([edge_mm - 1e-3, edge_mm + 1e-3, 1e-3 - edge_mm, -1e-3 - edge_mm, 0.0, 0.0])
    ones = np.ones(6)
    start_z = float(surface.geometry.cs.z) - 5.0
    rays = RealRays(x, y, start_z * ones, 0 * x, 0 * x, ones, ones, 0.85 * ones)
    surface.trace(rays)
    np.testing.assert_array_equal(np.asarray(rays.i) > 0, [True, False, True, False, True, False])


def test_light_that_misses_the_lens_on_the_way_back_is_blocked():
    tools = lens_with_the_mirror_in_its_focus()
    before = analysis.trace_ray_bundles(tools.model.state, 3)[0]
    assert np.isfinite(before.y[-1]).all()
    tools.set_mirror(1, tilt_deg=5.0)  # 2 t f = 17.4 mm, past the lens's 12.7
    paths = analysis.trace_ray_bundles(tools.model.state, 3)[0]
    assert not np.isfinite(paths.y[-1]).any()


def test_rays_drawn_folded_leave_the_real_face_and_meet_the_lens_there():
    tools = telescope_of_the_guide()
    tools.set_mirror(2, tilt_deg=2.0, turn_deg=90.0)
    state = tools.model.state
    paths = analysis.trace_ray_bundles(state, 3)[0]
    space = rays_in_space(state, fold_path.legs(state), paths)
    row, mirror_z = state.surface_range(2)[0], state.elements[2].z
    on_face = (space.z[row] - mirror_z) - space.y[row] * math.tan(math.radians(2.0))
    np.testing.assert_allclose(on_face, 0.0, atol=1e-9)
    assert np.ptp(space.y[row]) > 1.0
    # The turned light, in space: down the axis, and up by twice the tilt more than it came in with
    went_in = np.diff(space.y[row - 1 : row + 1], axis=0) / np.diff(
        space.z[row - 1 : row + 1], axis=0
    )
    came_out = np.diff(space.y[row : row + 2], axis=0) / np.diff(space.z[row : row + 2], axis=0)
    turned = np.degrees(np.arctan(-came_out) - np.arctan(went_in))
    np.testing.assert_allclose(turned, 4.0, atol=1e-6)
    drawn = folded_drawing(state, [paths])
    mirror = next(each for each in drawn.elements if each.index == 2)
    z, y = mirror.lines[0]
    tilt = math.radians(2.0)
    np.testing.assert_allclose(mirror.back, (math.cos(tilt), -math.sin(tilt)))  # square to the face
    np.testing.assert_allclose(z - mirror_z, y * math.tan(math.radians(2.0)), atol=1e-9)


def test_a_picture_is_refused_when_the_light_leaves_the_middle():
    tools = lens_with_the_mirror_in_its_focus()
    angles = np.array([0.0, 0.01])
    assert _one_sided_shift_mm(tools.model.state, angles, 850.0) == 0.0
    tools.set_mirror(1, tilt_deg=1.0)
    assert _one_sided_shift_mm(tools.model.state, angles, 850.0) > 1.0


def test_a_picture_is_refused_when_the_lenses_cut_the_light_on_one_side_only():
    """With the mirror in a focus and a lens behind, the light still focuses in one place, so only
    the light lost at the rims of the way back tells that the picture is not the same all round."""
    tools = lens_with_the_mirror_in_its_focus()
    tools.set_field(0, diameter_mm=14.0)
    tools.add_lens("AC254-150-A")
    tools.set_gap(2, 30.0)
    tools.autofocus()
    width_deg = 2.0
    assert not compute_image_simulation(
        tools.model.state, width=width_deg, pixels=50
    ).unavailable_reason
    tools.set_mirror(1, tilt_deg=1.2)
    state = tools.model.state
    angles = np.array([0.0, 0.7, 1.4])
    assert _one_sided_shift_mm(state, angles, 850.0) < 0.05  # 1 % of the picture's image
    assert _one_sided_loss(state, angles, 850.0) > 0.1
    refused = compute_image_simulation(state, width=width_deg, pixels=50)
    assert refused.unavailable_reason == ONE_SIDED_REASON


def test_the_seidel_terms_say_that_they_leave_the_tilt_out():
    tools = telescope_of_the_guide()
    square = tools.get_seidel()
    tools.set_mirror(2, tilt_deg=2.0)
    tilted = tools.get_seidel()
    assert tilted["sums"] == square["sums"]
    assert square["field_notes"] == []
    assert tilted["field_notes"] == [TILTED_MIRROR_NOTE]


# ------------------------------------------------------------------------------ the setting


def test_only_a_flat_mirror_at_normal_incidence_has_a_tilt():
    with pytest.raises(ValueError, match="Only a flat mirror at incidence 0"):
        fold_mirrors.make_mirror(0.0, incidence_deg=45.0, tilt_deg=1.0)
    with pytest.raises(ValueError, match="Only a flat mirror at incidence 0"):
        fold_mirrors.make_mirror(0.0, radius_mm=100.0, tilt_deg=1.0)
    for wrong in (-0.1, 5.1, math.nan):
        with pytest.raises(ValueError, match="from 0 to 5 degrees"):
            fold_mirrors.make_mirror(0.0, incidence_deg=0.0, tilt_deg=wrong)


@pytest.mark.parametrize("becomes", [{"incidence_deg": 45.0}, {"radius_mm": 200.0}])
def test_a_mirror_made_another_kind_forgets_its_tilt(becomes):
    tools = double_pass_bench()
    tools.set_mirror(3, tilt_deg=1.0)
    tools.release_return_pass()
    assert tools.model.state.elements[3].tilt_deg == 1.0  # released as it stands
    tools.set_mirror(3, **becomes)
    assert tools.model.state.elements[3].tilt_deg == 0.0


def test_a_tilted_mirror_may_send_the_light_back():
    tools = double_pass_bench()
    tools.set_mirror(3, tilt_deg=1.0)
    landed = traced_unfolded(tools.model.state)[0]
    tools.release_return_pass()
    for index in (5, 4):
        tools.delete_element(index)
    tools.send_light_back(3, 1)
    assert layout(tools.model.state).mirror == 3
    assert tools.model.state.elements[3].tilt_deg == 1.0
    assert np.abs(landed).max() > 0.1


def test_the_refusal_of_a_fold_says_that_it_can_be_tilted():
    with pytest.raises(ValueError, match="tilted by up to 5 degrees"):
        double_pass_bench().set_mirror(3, incidence_deg=2.0 + 5.0)


def test_the_scripts_and_agents_set_it():
    bench = Bench(empty=True)
    bench.add_lens("AC254-100-A")
    mirror = bench.add_mirror(incidence_deg=0.0)
    bench.send_light_back(mirror.index)
    changed = bench.set_mirror(mirror.index, tilt_deg=2.0, turn_deg=0.0)
    assert (changed.tilt_deg, changed.incidence_deg, changed.turn_deg) == (2.0, 0.0, 0.0)
    tools = double_pass_bench()
    assert tools.set_mirror(3, tilt_deg=1.5)["elements"][3]["tilt_deg"] == 1.5


def test_a_tilted_mirror_with_a_hole_is_drawn_leaning():
    mirror = fold_mirrors.make_mirror(10.0, incidence_deg=0.0, tilt_deg=5.0)
    z, y = mirror_outline_mm(mirror, hole_radius_mm=3.0)
    shown = np.isfinite(y)
    np.testing.assert_allclose(z[shown] - 10.0, y[shown] * math.tan(math.radians(5.0)))


# ------------------------------------------------------------------------------ files


def test_a_project_keeps_it_and_other_files_do_not_change(tmp_path):
    tools = double_pass_bench()
    assert "tilt_deg" not in project_to_dict(tools.model.state)["elements"][3]
    tools.set_mirror(3, tilt_deg=1.5, turn_deg=SKEW)
    save_project(tools.model.state, tmp_path / "bench.raycrafter")
    mirror = load_project(tmp_path / "bench.raycrafter").elements[3]
    assert (mirror.tilt_deg, mirror.turn_deg) == (1.5, SKEW)


@pytest.mark.parametrize("mirrors_passed", [0, 1])
@pytest.mark.parametrize("turn_deg", [0.0, SKEW, 90.0, 180.0, 233.0, 270.0])
def test_the_breaks_angles_are_read_back(mirrors_passed, turn_deg):
    mirror = fold_mirrors.make_mirror(0.0, incidence_deg=0.0, tilt_deg=3.0, turn_deg=turn_deg)
    about_x, about_y = (math.radians(each) for each in break_tilts_deg(mirror, mirrors_passed))
    normal = (
        math.sin(about_y),
        -math.sin(about_x) * math.cos(about_y),
        math.cos(about_x) * math.cos(about_y),
    )
    assert tilt_and_turn(normal, mirrors_passed) == pytest.approx((3.0, turn_deg), abs=1e-8)


@pytest.mark.parametrize("mirror", MADE)
@pytest.mark.parametrize(("tilt_deg", "turn_deg"), TILTS)
def test_a_zmx_file_traces_the_same_in_zemaxs_rules_and_comes_back(
    tmp_path, mirror, tilt_deg, turn_deg
):
    tools = MADE[mirror]()
    tools.set_mirror(mirror, tilt_deg=tilt_deg, turn_deg=turn_deg)
    state = tools.model.state
    expected = traced_in_space(state, mirror, mirror, tilt_deg, turn_deg)
    path = tmp_path / "tilted.zmx"
    left_out = tools.model.save_zmx(str(path))
    assert not any("tilt" in each for each in left_out)
    landed, paths = traced_as_zemax(read_zmx_text(path), state.elements[0].z)
    np.testing.assert_allclose(landed, expected[0], atol=1e-9)
    np.testing.assert_allclose(np.diff(paths), np.diff(expected[2]), atol=1e-9)

    tools.load_zmx(str(path), discard_unsaved=True)
    read = tools.model.state
    assert read.elements[mirror].tilt_deg == pytest.approx(tilt_deg, abs=1e-8)
    assert read.elements[mirror].turn_deg == pytest.approx(turn_deg, abs=1e-6)
    shift_mm = read.elements[0].z - state.elements[0].z
    assert read.image_z - shift_mm == pytest.approx(state.image_z, abs=1e-9)
    assert shift_mm == pytest.approx(0.0, abs=1e-9)
    np.testing.assert_allclose(traced_unfolded(read)[0], expected[0], atol=1e-7)


def test_the_file_of_a_mirror_square_to_the_axis_has_no_breaks(tmp_path):
    tools = telescope_of_the_guide()
    tools.model.save_zmx(str(tmp_path / "square.zmx"))
    assert "COORDBRK" not in read_zmx_text(tmp_path / "square.zmx")
