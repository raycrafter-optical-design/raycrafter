"""How a cage cube is drawn (#450): its cut on the bench and the drawer's picture of it, and
the drawer's quarter turns, which reach only orientations the light can pass."""

import numpy as np
import pytest

from raycrafter.core import cage_cube_drawing as drawing
from raycrafter.core import cage_cubes
from raycrafter.core.cage_cubes import DICHROIC_PASSES, INSERTS, MIRROR, NOTHING
from raycrafter.optomech import FACES, load_part, part_numbers


def usable_orientations():
    """Every (part, insert, entry face, roll) the drawer can reach."""
    for part_number in part_numbers():
        for insert in INSERTS:
            for face in cage_cubes.usable_entry_faces(part_number, insert):
                for roll in range(len(cage_cubes.ROLLS)):
                    yield part_number, insert, face, roll


ORIENTATIONS = list(usable_orientations())


def test_every_part_can_be_placed_some_way():
    assert {part for part, *_ in ORIENTATIONS} == set(part_numbers())


@pytest.mark.parametrize("part, insert, face, roll", ORIENTATIONS[::7])
def test_the_cut_has_metal_either_side_of_the_axis(part, insert, face, roll):
    cut = drawing.cut_on_bench_mm(part, face, roll, insert, entry_z_mm=0.0)
    assert cut.rings and cut.edges
    points = np.concatenate(cut.rings)
    assert points[:, 1].max() > 5.0 and points[:, 1].min() < -5.0  # walls above and below
    # It runs from the entry face to the exit face, as long as the light's path through it.
    channel = cage_cubes.channel_of(part, face, *cage_cubes.holder_and_turn(insert))
    assert points[:, 0].min() >= -0.1  # the mesh stands a hair proud of its faces
    assert points[:, 0].max() <= channel.length_mm + 0.1


def test_the_cut_moves_with_the_cube():
    near = drawing.cut_on_bench_mm("DFM1/M", "-x", 1, MIRROR, entry_z_mm=0.0)
    far = drawing.cut_on_bench_mm("DFM1/M", "-x", 1, MIRROR, entry_z_mm=50.0)
    np.testing.assert_allclose(far.rings[0][:, 0], near.rings[0][:, 0] + 50.0)
    np.testing.assert_allclose(far.rings[0][:, 1], near.rings[0][:, 1])


def test_the_mirror_lies_across_the_axis_at_45_degrees_in_the_side_view():
    line = drawing.optic_in_view_mm("DFM1/M", "-x", 1)  # turned so that the light goes up
    assert line is not None
    (z0, y0), (z1, y1) = line
    assert abs(z1 - z0) == pytest.approx(abs(y1 - y0), rel=1e-6)  # 45 degrees
    width_mm, length_mm, _ = load_part("DFM1/M").optic_mm
    assert np.hypot(z1 - z0, y1 - y0) == pytest.approx(length_mm, rel=1e-6)


def test_the_light_leaves_where_the_fold_sends_it():
    path = drawing.light_path_mm("DFM1/M", "-x", 1, MIRROR)
    leaving = path[2] - path[1]
    assert leaving[1] > 0 and abs(leaving[0]) < 1e-9 and abs(leaving[2]) < 1e-9  # up
    straight = drawing.light_path_mm("C4W", "-x", 0, NOTHING)
    assert straight[2][2] > 0 and abs(straight[2][1]) < 1e-9  # on along the axis


@pytest.mark.parametrize("insert", [MIRROR, DICHROIC_PASSES])
def test_the_picture_keeps_only_what_is_behind_the_side_views_plane(insert):
    faces = drawing.picture_faces("DFM1/M", "-x", 1, insert)
    assert any(face.is_cut for face in faces)
    assert any(face.is_edge for face in faces)
    assert any(not (face.is_cut or face.is_edge) for face in faces)
    low, high = drawing.picture_bounds_mm("DFM1/M", "-x", 1)
    assert np.all(high > low)


@pytest.mark.parametrize("part, insert, face, roll", ORIENTATIONS[::5])
@pytest.mark.parametrize("about", ["beam", "vertical"])
def test_a_quarter_turn_reaches_only_orientations_the_light_can_pass(
    part, insert, face, roll, about
):
    new_face, new_roll = cage_cubes.turned(part, insert, face, roll, about)
    assert not cage_cubes.orientation_problem(part, new_face, insert)
    assert new_roll in range(4)


def test_turning_about_the_beam_four_times_comes_back():
    orientation = ("-x", 1)
    for _turn in range(4):
        orientation = cage_cubes.turned("DFM1/M", MIRROR, *orientation, "beam")
    assert orientation == ("-x", 1)


def test_a_fold_cube_on_its_side_turns_to_its_other_open_face():
    # Rolled so that the fold turns the light up, no quarter turn about the vertical brings
    # another open face to the light: the next face that takes it is chosen instead.
    assert cage_cubes.usable_entry_faces("DFM1/M", MIRROR) == ["-x", "-z"]
    assert cage_cubes.turned("DFM1/M", MIRROR, "-x", 1, "vertical") == ("-z", 1)


def test_an_empty_c4w_turns_freely():
    seen = set()
    orientation = ("-x", 0)
    for _turn in range(4):
        orientation = cage_cubes.turned("C4W", NOTHING, *orientation, "vertical")
        seen.add(orientation[0])
    assert len(seen) == 4


def test_every_rotation_is_named_by_one_face_and_roll():
    for face in FACES:
        for roll in range(4):
            assert cage_cubes.orientation_of(cage_cubes.bench_rotation(face, roll)) == (
                face,
                roll,
            )
    with pytest.raises(ValueError, match="quarter turns"):
        cage_cubes.orientation_of(np.diag([1.0, 1.0, -1.0]))


def test_the_summary_says_what_it_holds_and_where_the_light_goes():
    def summary(**inputs):
        return cage_cubes.summary(cage_cubes.KIND.checked_inputs(inputs))

    assert summary(part="DFM1/M", insert=MIRROR) == "mirror, turns the light up"
    assert summary(part="DFM1/M", insert=MIRROR, roll="270") == "mirror, turns the light down"
    assert summary(part="C4W", insert=NOTHING) == "empty"
    assert summary(part="DFM2", insert=DICHROIC_PASSES, dichroic_thickness_mm=2.0) == (
        "2 mm dichroic, light passes"
    )
