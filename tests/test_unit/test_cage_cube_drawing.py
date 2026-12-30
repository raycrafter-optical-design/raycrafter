"""How a cage cube is drawn (#450): its cut on the bench and in the report, the drawer's picture
of it, its body in the 3D views, and the drawer's quarter turns, which reach only orientations
the light can pass."""

import numpy as np
import pytest

from raycrafter import palette
from raycrafter.core import cage_cube_drawing as drawing
from raycrafter.core import cage_cubes
from raycrafter.core.cage_cubes import DICHROIC_PASSES, INSERTS, KIND_NAME, MIRROR, NOTHING
from raycrafter.core.folded_drawing import folded_drawing
from raycrafter.core.model import OpticalModel
from raycrafter.core.scene import MOUNT, build_scene
from raycrafter.core.search_report import (
    FOUND,
    Measure,
    ReportedDesign,
    SearchReport,
    drawing_of,
    drawn_straight,
    is_bent,
)
from raycrafter.core.svg_export import save_svg
from raycrafter.optomech import FACES, load_part, part_numbers
from raycrafter.report import ray_diagram_figures, report_linked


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


def test_a_face_the_step_file_leaves_out_shows_the_metals_inside_not_the_paper():
    # The DFM1/M's STEP file has no face along its mirror seat's slot; through that gap only
    # back faces lie behind the cut. They are painted (first), so no paper shows through.
    from matplotlib.path import Path

    faces = drawing.picture_faces("DFM1/M", "-x", 1, MIRROR)
    painted = [face.corners for face in faces if not (face.is_edge or face.is_cut)]
    for point in [(-6.0, 3.0), (-8.0, 1.0), (-4.0, 6.0)]:  # on the slot, page millimetres
        assert any(Path(corners).contains_point(point) for corners in painted)
    first = next(face for face in faces if not face.is_edge)
    assert not first.is_cut


@pytest.mark.parametrize("part", [name for name in part_numbers() if name != "C4W"])
def test_every_dfm_picture_has_no_gap_where_the_step_file_leaves_a_face_out(part):
    # Painted faces, rasterised: what is enclosed by paint but unpainted is a gap. Before the
    # back faces were painted there were 3 to 18 such gaps in a view; the one that remains
    # is a bore seen straight through the cube.
    from PIL import Image, ImageDraw
    from scipy import ndimage

    scale = 4  # pixels per mm
    for face in FACES:
        for roll in range(4):
            if cage_cubes.orientation_problem(part, face, MIRROR):
                continue
            image = Image.new("L", (400, 400), 0)
            canvas = ImageDraw.Draw(image)
            for picture_face in drawing.picture_faces(part, face, roll, MIRROR):
                if not picture_face.is_edge:
                    points = [(200 + scale * x, 200 - scale * y) for x, y in picture_face.corners]
                    canvas.polygon(points, fill=255)
            painted = np.array(image) > 0
            gaps = ndimage.binary_fill_holes(painted) & ~painted
            labels, count = ndimage.label(gaps)
            sizes = ndimage.sum(gaps, labels, range(1, count + 1)) if count else []
            assert sum(size > 10 for size in sizes) <= 1, (face, roll)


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

    assert summary(part="DFM1/M", insert=MIRROR) == "mirror, turns the light to +y"
    assert summary(part="DFM1/M", insert=MIRROR, roll="270") == "mirror, turns the light to -y"
    assert summary(part="C4W", insert=NOTHING) == "empty"
    assert summary(part="DFM2", insert=DICHROIC_PASSES, dichroic_thickness_mm=2.0) == (
        "2 mm dichroic, light passes"
    )


# ------------------------------------------------------------------ the report and 3D views


def bench_with_a_fold_cube() -> OpticalModel:
    model = OpticalModel(empty=True)
    model.add_lens("AC254-100-A")
    model.add_instrument(KIND_NAME, {"part": "DFM1/M", "insert": MIRROR}, front_z=108.0)
    return model


def test_the_3d_scene_holds_the_whole_cube_once_where_its_light_turns():
    model = bench_with_a_fold_cube()
    (cube,) = [item for item in build_scene(model.state).objects if item.kind == MOUNT]
    assert cube.name == "DFM1/M"
    vertices = cube.meshes[0].vertices
    centre = 0.5 * (vertices.min(axis=0) + vertices.max(axis=0))
    # The light enters along z and the cube's centre, where its mirror is, is 25.4 mm in.
    assert centre[2] == pytest.approx(108.0 + 25.4, abs=0.5)
    assert abs(centre[0]) < 0.5 and abs(centre[1]) < 0.5
    assert 10 < len(cube.lines) < 1000  # chained edges, not thousands of segments


def test_the_report_has_one_row_and_one_cut_for_a_cube():
    model = bench_with_a_fold_cube()
    table = report_linked.parts_table_html(model.state)
    assert table.count('class="part-row"') == 2  # the lens and the cube
    assert "mirror, turns the light to +y" in table
    figure = ray_diagram_figures.draw_ray_diagram(model.state, model.trace_fast())
    engraving = [line for line in figure.axes[0].lines if line.get_zorder() == 2.65]
    assert len(engraving) > 10  # wavy lines across the cut metal, clipped to it
    assert all(line.get_clip_path() is not None for line in engraving)


def test_the_cut_leaves_out_slivers_and_stubs():
    cut = drawing.cut_on_bench_mm("DFM1/M", "-x", 1, MIRROR, entry_z_mm=0.0)
    assert all(drawing._area_mm2(ring) >= drawing.MIN_RING_AREA_MM2 for ring in cut.rings)
    assert all(drawing._length_mm(edge) >= drawing.MIN_EDGE_MM for edge in cut.edges)


def test_the_bench_svg_draws_the_cut(tmp_path):
    model = bench_with_a_fold_cube()
    written = save_svg(model.state, tmp_path / "bench.svg").read_text()
    assert written.count(f'fill="{palette.TOOL_BRASS}"') >= 4  # the cut's pieces, either side


def test_the_folded_view_draws_the_real_cube_once():
    model = bench_with_a_fold_cube()
    drawing_of_bench = folded_drawing(model.state, model.trace_fast().paths)
    cubes = [element for element in drawing_of_bench.elements if element.kind == "cube"]
    assert [bool(cube.bodies) for cube in cubes] == [True, False]  # front section only
    # Not unfolded: the cut is the real cube's, as wide across as it is long.
    points = np.concatenate([np.column_stack(body) for body in cubes[0].bodies])
    span = points.max(axis=0) - points.min(axis=0)
    assert span[0] == pytest.approx(span[1], rel=0.05)


def test_a_search_draws_the_path_straight_and_a_saved_bent_drawing_again():
    bench = bench_with_a_fold_cube().state
    bent, straight = drawing_of(bench), drawing_of(bench, straight=True)
    assert is_bent(bent) and not is_bent(straight)
    np.testing.assert_allclose(straight.axis[1], 0.0, atol=1e-12)
    assert straight.axis[0][-1] == pytest.approx(max(bench.image_z, bench.last_back_z()))
    assert [bool(each.bodies) for each in straight.elements if each.kind == "cube"] == [True, False]
    design = ReportedDesign("a", FOUND, (), 90.0, None, None, drawing=bent)
    report = SearchReport("asked", Measure("Light", "", "", 0.0, 100.0), (design,))
    (again,) = drawn_straight(report, {"a": bench}.__getitem__).designs
    np.testing.assert_allclose(again.drawing.axis, straight.axis)
    assert again.value == design.value


def test_a_triangle_across_the_side_views_plane_is_clipped_not_dropped():
    # A long wall triangle with one vertex in front of the plane (x = -1) and two behind it.
    across = np.array([[[-1.0, 0.0, 0.0], [3.0, 0.0, 0.0], [3.0, 4.0, 0.0]]])
    behind = np.array(
        [[[1.0, 0.0, 0.0], [2.0, 0.0, 0.0], [1.0, 1.0, 0.0]]]
    )  # wholly behind, area 0.5
    in_front = behind - np.array([5.0, 0.0, 0.0])
    clipped = drawing.triangles_behind_cut(np.concatenate([across, behind, in_front]))
    assert np.all(clipped[:, :, 0] >= 0.0)

    def area(triangles):
        sides = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
        return 0.5 * np.linalg.norm(sides, axis=1).sum()

    # The across triangle (area 8) loses its corner in front of the plane: a similar triangle
    # a quarter as wide, so 1/16 of the area. The wholly-behind one (0.5) stays; the one in
    # front goes.
    assert area(clipped) == pytest.approx(8 * (1 - 1 / 16) + 0.5)
    # Winding is kept: normals still point the same way as the original's (+z).
    normals = np.cross(clipped[:, 1] - clipped[:, 0], clipped[:, 2] - clipped[:, 0])
    assert np.all(normals[:, 2] > 0)


def test_the_footprint_follows_the_cubes_outside_with_its_rounded_corners():
    cut = drawing.cut_on_bench_mm("DFM1/M", "-x", 1, MIRROR, entry_z_mm=10.0)
    footprint = cut.footprint()
    assert np.allclose(footprint[0], footprint[-1])  # closed
    sides = np.ptp(footprint, axis=0)
    assert sides[0] == pytest.approx(50.8, abs=0.2)  # DFM1/M is 2 inches across
    assert sides[1] == pytest.approx(50.8, abs=0.2)
    assert footprint[:, 0].min() == pytest.approx(10.0, abs=0.1)  # starts at the entry face
    # The corners are rounded: no outline point is at the bounding square's corner.
    low, high = footprint.min(axis=0), footprint.max(axis=0)
    for corner in ([low[0], low[1]], [high[0], low[1]], [high[0], high[1]], [low[0], high[1]]):
        assert np.linalg.norm(footprint - corner, axis=1).min() > 1.0
    # Every point of the metal is inside the outline (convex, counter-clockwise).
    edges = np.diff(footprint, axis=0)
    for ring in cut.rings:
        offsets = ring[:, None, :] - footprint[None, :-1, :]
        crosses = edges[None, :, 0] * offsets[:, :, 1] - edges[None, :, 1] * offsets[:, :, 0]
        assert crosses.min() > -1e-6
