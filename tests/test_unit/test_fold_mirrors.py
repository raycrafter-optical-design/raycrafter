"""Fold mirrors: traced unfolded, clipping at their outline, and the rules for editing them."""

import dataclasses
import json
import math

import numpy as np
import pytest

from raycrafter.core import OpticalModel, analysis, fold_mirrors, scanners
from raycrafter.core.field_launch import (
    pupil_points,
)
from raycrafter.core.optic_builder import build_optic
from raycrafter.core.project_file import ProjectFileError, project_from_dict, project_to_dict
from raycrafter.core.ray_launch import (
    launch_rays,
    trace_rays,
)
from raycrafter.core.state import (
    BeamField,
    MirrorShape,
    OpticalState,
    PlacedLens,
    PlacedMirror,
    state_from_dict,
    state_to_dict,
)
from raycrafter.core.user_parts import load_part, part_from_elements, save_part
from raycrafter.core.zmx_export import save_zmx

LENS_Z = 100.0
MIRROR_Z = 200.0


def bench(*mirrors: PlacedMirror, beam: BeamField | None = None) -> OpticalState:
    """An ACT508-200-A with a beam, and mirrors behind it."""
    model = OpticalModel()
    model.state.elements = []
    model.add_lens("ACT508-200-A")
    state = model.state
    state.elements[0].z = LENS_Z
    state.source_z = LENS_Z
    state.elements += list(mirrors)
    state.image_z = 310.0
    state.fields = [beam if beam is not None else BeamField(diameter_mm=20.0)]
    state.selected_field_index = 0
    return state


def big_mirror(**settings) -> PlacedMirror:
    return fold_mirrors.make_mirror(MIRROR_Z, diameter_mm=200.0, **settings)


def traced(state: OpticalState, points: int = 12):
    optic = build_optic(state)
    pupil_x, pupil_y = pupil_points("hexapolar", points)
    return trace_rays(optic, launch_rays(state, state.fields[0], optic, pupil_x, pupil_y))


# ------------------------------------------------------------- it changes no optics


@pytest.mark.parametrize("turn_deg", [0.0, 37.0, 90.0, 180.0, 270.0])
@pytest.mark.parametrize("incidence_deg", [20.0, 45.0, 70.0])
def test_a_mirror_that_clips_nothing_changes_no_ray(turn_deg, incidence_deg):
    beam = BeamField(diameter_mm=20.0, angle_deg=3.0)
    plain = traced(bench(beam=beam))
    folded = traced(bench(big_mirror(incidence_deg=incidence_deg, turn_deg=turn_deg), beam=beam))
    assert np.all(folded.i > 0) and np.all(plain.i > 0)
    for name in ("x", "y", "z", "L", "M", "N", "opd"):
        np.testing.assert_allclose(getattr(folded, name), getattr(plain, name), atol=1e-9)


def test_focal_lengths_unchanged_by_two_mirrors_out_of_plane():
    second = fold_mirrors.make_mirror(260.0, diameter_mm=200.0, turn_deg=0.0)
    plain = analysis.trace_fast(bench()).summary
    folded = analysis.trace_fast(bench(big_mirror(), second)).summary
    assert folded.effective_focal_length == pytest.approx(plain.effective_focal_length, abs=1e-9)
    assert folded.back_focal_length == pytest.approx(plain.back_focal_length, abs=1e-9)
    assert plain.effective_focal_length == pytest.approx(200.0, rel=0.01)


def test_a_mirror_in_front_of_the_lens():
    """The first surface of the system is then tilted, and the bench's z is anchored on it."""
    mirror = fold_mirrors.make_mirror(50.0, diameter_mm=200.0)
    state = bench()
    state.elements.insert(0, mirror)
    plain, folded = analysis.trace_fast(bench()), analysis.trace_fast(state)
    for name in ("x", "y", "z"):
        np.testing.assert_allclose(
            getattr(folded.paths[0], name)[-1],
            getattr(plain.paths[0], name)[-1],
            atol=1e-9,
        )


# --------------------------------------------------------------------- clipping


def expected_passes(mirror: PlacedMirror, x, y, z, direction) -> np.ndarray:
    """Worked out by hand: each ray's line against the plane of the face, in its own axes."""
    i, turn = math.radians(mirror.incidence_deg), math.radians(mirror.turn_deg)
    t = np.array([math.cos(turn), math.sin(turn), 0.0])
    normal = math.sin(i) * t - math.cos(i) * np.array([0.0, 0.0, 1.0])
    across = np.cross([0.0, 0.0, 1.0], t)
    along = np.cross(normal, across)
    start = np.stack([x, y, z - mirror.z])
    distance = -(normal @ start) / (normal @ direction)
    hit = start + distance * direction
    # An offset face's centre is offset_mm back along the tilt (towards -along).
    u, v = across @ hit, along @ hit + mirror.offset_mm
    if mirror.shape == MirrorShape.RECTANGLE:
        return (abs(u) <= mirror.width_mm / 2) & (abs(v) <= mirror.length_mm / 2)
    if mirror.shape == MirrorShape.ELLIPSE_FREE:
        return (u / (mirror.width_mm / 2)) ** 2 + (v / (mirror.length_mm / 2)) ** 2 <= 1
    stretch = math.sqrt(2.0) if mirror.shape == MirrorShape.ELLIPSE else 1.0
    return (u / (mirror.diameter_mm / 2)) ** 2 + (v / (mirror.diameter_mm * stretch / 2)) ** 2 <= 1


# The shapes set by diameter, width and length; a polygon has corners instead (test_mirror_polygon)
SIZED_SHAPES = [shape for shape in MirrorShape if shape != MirrorShape.POLYGON]


@pytest.mark.parametrize("shape", SIZED_SHAPES)
@pytest.mark.parametrize("turn_deg", [0.0, 37.0, 90.0, 180.0, 270.0])
@pytest.mark.parametrize("incidence_deg", [30.0, 45.0, 60.0])
@pytest.mark.parametrize("angle_deg", [-4.0, 0.0, 4.0])
def test_clipping_matches_hand_calculation(shape, turn_deg, incidence_deg, angle_deg):
    mirror = fold_mirrors.make_mirror(
        MIRROR_Z,
        shape=shape,
        incidence_deg=incidence_deg,
        turn_deg=turn_deg,
        diameter_mm=9.7,
        width_mm=7.3,
        length_mm=11.9,
    )
    beam = BeamField(diameter_mm=30.0, angle_deg=angle_deg)
    state = bench(mirror, beam=beam)
    folded = traced(state)
    # The same rays after the lens, with no mirror: straight lines that end on the image plane.
    plain = traced(bench(beam=beam))
    direction = np.stack([plain.L, plain.M, plain.N])
    image_z = np.full(plain.x.shape, state.image_z)
    expected = expected_passes(mirror, plain.x, plain.y, image_z, direction)
    assert 0 < expected.sum() < expected.size
    np.testing.assert_array_equal(np.asarray(folded.i) > 0, expected)


@pytest.mark.parametrize("shape", SIZED_SHAPES)
@pytest.mark.parametrize("turn_deg", [0.0, 90.0, 217.0])
@pytest.mark.parametrize("offset_mm", [-2.5, 3.0])
def test_an_offset_face_clips_as_worked_out_by_hand(shape, turn_deg, offset_mm):
    """A face off centre (#369, a Newtonian's diagonal): its centre offset_mm back along the
    tilt, towards the light coming in and away from where it turns the light."""
    mirror = fold_mirrors.make_mirror(
        MIRROR_Z,
        shape=shape,
        turn_deg=turn_deg,
        diameter_mm=9.7,
        width_mm=7.3,
        length_mm=11.9,
        offset_mm=offset_mm,
    )
    beam = BeamField(diameter_mm=30.0, angle_deg=2.0)
    state = bench(mirror, beam=beam)
    folded = traced(state, points=20)
    plain = traced(bench(beam=beam), points=20)
    direction = np.stack([plain.L, plain.M, plain.N])
    image_z = np.full(plain.x.shape, state.image_z)
    expected = expected_passes(mirror, plain.x, plain.y, image_z, direction)
    centred = expected_passes(
        dataclasses.replace(mirror, offset_mm=0.0),
        plain.x,
        plain.y,
        image_z,
        direction,
    )
    assert np.any(expected != centred)  # the offset matters to these rays
    np.testing.assert_array_equal(np.asarray(folded.i) > 0, expected)
    # The drawn outline is the face that clips: its centre is offset back along the tilt.
    centre = fold_mirrors.rim_points(mirror)[:-1].mean(axis=0)
    along = fold_mirrors.face_axes(mirror)[:, 1]
    np.testing.assert_allclose(centre, [0.0, 0.0, MIRROR_Z] - offset_mm * along, atol=1e-9)


@pytest.mark.parametrize(
    ("settings", "message"),
    [
        ({"offset_mm": 20.0}, "less than half its length"),
        ({"offset_mm": 1.0, "radius_mm": 100.0}, "centred on the axis"),
        ({"offset_mm": math.nan}, "finite"),
    ],
)
def test_offsets_that_are_not_allowed_are_refused(settings, message):
    with pytest.raises(ValueError, match=message):
        fold_mirrors.make_mirror(MIRROR_Z, diameter_mm=10.0, **settings)


def test_an_offset_mirror_cannot_scan_nor_be_written_to_zmx(tmp_path):
    state = bench(big_mirror(offset_mm=5.0))
    with pytest.raises(ValueError, match="cannot scan"):
        scanners.check_may_scan(state, 1)
    with pytest.raises(ValueError, match="offset mirror"):
        save_zmx(state, str(tmp_path / "offset.zmx"))
    assert not (tmp_path / "offset.zmx").exists()


def test_making_an_offset_mirror_curved_centres_it():
    state = bench(big_mirror(offset_mm=5.0))
    fold_mirrors.set_mirror(state, 1, radius_mm=400.0)
    assert state.elements[1].offset_mm == 0.0


def test_an_elliptical_mirror_at_45_degrees_is_round_along_the_beam():
    state = bench()
    mirror = fold_mirrors.make_mirror(50.0, diameter_mm=12.0)
    state.elements.insert(0, mirror)
    state.fields = [BeamField(diameter_mm=30.0)]
    rays = traced(state, points=40)
    plain = traced(bench(beam=BeamField(diameter_mm=30.0)), points=40)
    # A collimated beam on the axis: at the lens, what gets through is within 6 mm of it.
    px, py = pupil_points("hexapolar", 40)
    radius = 15.0 * np.hypot(px, py)
    sure = np.abs(radius - 6.0) > 1e-6
    np.testing.assert_array_equal((np.asarray(rays.i) > 0)[sure], (radius < 6.0)[sure])
    assert np.all(plain.i > 0)


def test_a_blocked_ray_is_drawn_to_the_face_and_no_further():
    mirror = fold_mirrors.make_mirror(MIRROR_Z, diameter_mm=2.0)
    paths = analysis.trace_fast(bench(mirror)).paths[0]
    last_point = [np.flatnonzero(np.isfinite(paths.z[:, ray]))[-1] for ray in (0, -1)]
    for ray, row in zip((0, -1), last_point):
        assert row < paths.z.shape[0] - 1  # it does not reach the image plane
        # Turn 90, incidence 45: the face's plane is y = z - MIRROR_Z, and the 2 mm ellipse
        # reaches 1 mm to each side of MIRROR_Z; these rays, about 5 mm off the axis, meet the
        # plane beyond that, so each stops level with the edge it passes.
        assert abs(paths.y[row, ray]) > 4.0
        edge = MIRROR_Z + math.copysign(1.0, paths.y[row, ray])
        assert paths.z[row, ray] == pytest.approx(edge, abs=1e-6)


def test_a_ray_blocked_just_outside_the_edge_is_drawn_to_the_face():
    # A slit 2 mm wide across the tilt (x): rays off to the side in x meet the plane of the face
    # well within its 60 mm length along the tilt.
    mirror = fold_mirrors.make_mirror(MIRROR_Z, shape="rectangle", width_mm=2.0, length_mm=60.0)
    for paths in analysis.trace_ray_bundles(bench(mirror), 2):
        blocked = np.isnan(paths.z[-1]) & np.isfinite(paths.z[4])
        assert blocked.any()
        np.testing.assert_allclose(paths.y[4][blocked], paths.z[4][blocked] - MIRROR_Z, atol=1e-6)


# ---------------------------------------------------------------------- the face


def test_rim_points_lie_on_the_face():
    for turn_deg in (0.0, 90.0, 215.0):
        mirror = fold_mirrors.make_mirror(
            MIRROR_Z, incidence_deg=30.0, turn_deg=turn_deg, shape="rectangle", width_mm=10.0
        )
        turn = math.radians(turn_deg)
        normal = np.array([0.5 * math.cos(turn), 0.5 * math.sin(turn), -math.sqrt(0.75)])
        rim = fold_mirrors.rim_points(mirror) - [0.0, 0.0, MIRROR_Z]
        np.testing.assert_allclose(rim @ normal, 0.0, atol=1e-12)
        half_diagonal = math.hypot(mirror.width_mm / 2, mirror.length_mm / 2)
        np.testing.assert_allclose(np.linalg.norm(rim, axis=1), half_diagonal)


# ------------------------------------------------------------------ rules and files


@pytest.mark.parametrize(
    "settings",
    [
        {"incidence_deg": 2.0},  # 0 is allowed (#421), 0 to 5 is not
        {"incidence_deg": 90.0},
        {"incidence_deg": float("nan")},
        {"turn_deg": float("inf")},
        {"diameter_mm": 0.0},
        {"width_mm": -1.0},
        {"length_mm": float("nan")},
        {"shape": "triangle"},
        {"colour": "red"},
    ],
)
def test_bad_settings_are_refused_and_change_nothing(settings):
    with pytest.raises(ValueError):
        fold_mirrors.make_mirror(10.0, **settings)
    state = bench(big_mirror())
    before = state_to_dict(state)
    with pytest.raises(ValueError):
        fold_mirrors.set_mirror(state, 1, label="new", **settings)
    assert state_to_dict(state) == before


def test_set_mirror_needs_a_mirror():
    with pytest.raises(ValueError, match="not a mirror"):
        fold_mirrors.set_mirror(bench(), 0, turn_deg=0.0)


def mirror_model() -> OpticalModel:
    model = OpticalModel()
    model.state.elements = []
    model.add_lens("ACT508-200-A")
    model.add_lens("ACT508-200-A")
    return model


def test_a_mirror_takes_neither_role():
    model = mirror_model()
    model.add_mirror()
    with pytest.raises(ValueError, match="stop"):
        model.set_stop(2)
    with pytest.raises(ValueError, match="back aperture"):
        model.set_back_aperture(2)


def test_a_mirror_goes_into_a_locked_gap_and_out_again():
    model = mirror_model()
    state = model.state
    state.elements[1].z = state.elements[0].back_z + 80.0
    state.image_z = state.elements[1].back_z + 200.0
    model.make_assembly(0, 1, "pair")
    middle = state.elements[0].back_z + 40.0
    lens_z = [lens.z for lens in state.lenses]
    model.insert_elements([model.make_mirror(middle)])
    assert [type(element) for element in state.elements] == [PlacedLens, PlacedMirror, PlacedLens]
    assert len({element.assembly_id for element in state.elements}) == 1
    assert state.elements[0].locked_to_next and state.elements[1].locked_to_next
    model.move_element(1, middle + 10.0)
    assert state.elements[1].z == pytest.approx(middle + 10.0)
    assert [lens.z for lens in state.lenses] == pytest.approx([z + 10.0 for z in lens_z])
    with pytest.raises(ValueError, match="turned round"):
        model.flip_assembly(0)
    model.delete_element(1)
    assert [lens.z for lens in state.lenses] == pytest.approx([z + 10.0 for z in lens_z])
    assert state.elements[0].locked_to_next


def test_a_lens_dragged_past_a_mirror_leaves_it_where_it_is():
    model = mirror_model()
    state = model.state
    state.image_z = 1000.0
    state.elements[1].z = 300.0
    model.insert_elements([model.make_mirror(400.0)])
    model.move_element(1, 500.0)
    assert [type(element) for element in state.elements] == [PlacedLens, PlacedMirror, PlacedLens]
    assert state.elements[1].z == 400.0 and state.elements[2].z == 500.0


def test_state_and_project_round_trip():
    state = bench(
        big_mirror(shape="rectangle", width_mm=35.0, length_mm=48.0, turn_deg=180.0, label="M1"),
        big_mirror(offset_mm=3.5),
    )
    assert state_from_dict(json.loads(json.dumps(state_to_dict(state)))) == state
    assert project_from_dict(json.loads(json.dumps(project_to_dict(state)))) == state


def test_a_file_without_the_offset_key_has_a_centred_mirror():
    data = project_to_dict(bench(big_mirror()))
    mirror_data = data["design"]["elements"][1] if "design" in data else data["elements"][1]
    del mirror_data["offset_mm"]
    assert project_from_dict(data).elements[1].offset_mm == 0.0


def test_a_bad_mirror_in_a_project_file_is_refused():
    data = project_to_dict(bench(big_mirror()))
    data["elements"][1]["incidence_deg"] = 95.0
    with pytest.raises(ProjectFileError, match="incidence"):
        project_from_dict(data)
    # A fold mirror as the stop is not refused but loses the role (#385, test_curved_mirror)
    data = project_to_dict(bench(big_mirror()))
    data["elements"][1]["is_stop"] = True
    assert not project_from_dict(data).elements[1].is_stop


def test_mirror_settings_make_another_like_it_without_its_name():
    original = fold_mirrors.make_mirror(
        10.0, shape="rectangle", width_mm=20.0, length_mm=40.0, turn_deg=270.0,
        incidence_deg=30.0, label="M1",
    )  # fmt: skip
    settings = fold_mirrors.mirror_settings(original)
    assert "label" not in settings
    copy = fold_mirrors.make_mirror(99.0, **settings)
    assert copy.label == "" and copy.z == 99.0
    assert fold_mirrors.mirror_settings(copy) == settings


# ------------------------------------------------------------ found in review (#150)


@pytest.mark.parametrize(("incidence_deg", "angle_deg"), [(85.0, 6.0), (80.0, 12.0), (60.0, 35.0)])
def test_rays_that_would_meet_the_back_of_the_mirror_are_blocked(incidence_deg, angle_deg):
    """Turned up, a mirror faces light travelling down: rays rising past its plane miss it."""
    mirror = fold_mirrors.make_mirror(
        50.0, shape="round", diameter_mm=900.0, incidence_deg=incidence_deg
    )

    def passing(angle):
        state = bench(beam=BeamField(diameter_mm=1.0, angle_deg=angle))
        state.source_z = 50.0
        state.elements.insert(0, mirror)
        state.elements[1].semi_aperture = 400.0
        optic = build_optic(state)
        x, y = pupil_points("hexapolar", 2)
        rays = launch_rays(state, state.fields[0], optic, x, y)
        directions = np.stack([rays.L, rays.M, rays.N])
        optic.surfaces.surfaces[1].trace(rays)  # the mirror alone
        return directions, np.asarray(rays.i) > 0

    i = math.radians(incidence_deg)
    normal = np.array([0.0, math.sin(i), -math.cos(i)])
    for angle in (angle_deg, 0.0, -angle_deg):
        directions, through = passing(angle)
        np.testing.assert_array_equal(through, normal @ directions < 0.0)
    assert not passing(angle_deg)[1].any() and passing(0.0)[1].all()


@pytest.mark.parametrize(("incidence_deg", "angle_deg"), [(45.0, 0.0), (85.0, 0.0), (85.0, 5.0)])
@pytest.mark.parametrize("z", [50.0, 200.0])
def test_a_blocked_ray_is_not_drawn_beyond_the_mirror(incidence_deg, angle_deg, z):
    mirror = fold_mirrors.make_mirror(
        z, shape="round", diameter_mm=1.0, incidence_deg=incidence_deg
    )
    state = bench(beam=BeamField(diameter_mm=20.0, angle_deg=angle_deg))
    state.elements = sorted([*state.elements, mirror], key=lambda element: element.z)
    reach = 0.5 * math.sin(math.radians(incidence_deg))  # of a 1 mm face along the path
    surface = state.surface_range(state.elements.index(mirror))[0]
    paths = analysis.trace_fast(state).paths[0]
    ended_there = np.isnan(paths.z[surface + 1]) & np.isfinite(paths.z[surface])
    assert ended_there.any()
    drawn = paths.z[surface][ended_there]
    assert np.all(np.abs(drawn - z) <= reach + 1e-9)


def test_a_group_dragged_up_to_another_mirror_stays_one_run():
    model = mirror_model()
    state = model.state
    state.image_z = 1000.0
    for z in (200.0, 250.0, 400.0):
        model.insert_elements([model.make_mirror(z)])
    first = [index for index, element in enumerate(state.elements) if element.z == 200.0][0]
    model.make_assembly(first, first + 1, "periscope")
    for wanted in (395.0, 360.0, 420.0, 150.0, 460.0, 395.0):
        here = [n for n, element in enumerate(state.elements) if element.assembly_id][0]
        model.move_element(here, wanted)
        members = [n for n, element in enumerate(state.elements) if element.assembly_id]
        assert members[1] - members[0] == 1
        assert state.elements[members[0]].locked_to_next
        assert [e.z for e in state.elements] == sorted(e.z for e in state.elements)
        project_from_dict(json.loads(json.dumps(project_to_dict(state))))


def test_settings_that_are_not_numbers_or_names():
    assert fold_mirrors.make_mirror(0.0, turn_deg=-1e-20).turn_deg == 0.0
    assert fold_mirrors.make_mirror(0.0, label=None).label == ""
    for value in (None, [1.0], "wide"):
        with pytest.raises(ValueError, match="must be a number"):
            fold_mirrors.make_mirror(0.0, diameter_mm=value)
    with pytest.raises(IndexError):
        fold_mirrors.set_mirror(bench(big_mirror()), -1, turn_deg=0.0)


def test_a_user_part_keeps_its_mirror(tmp_path):
    part = part_from_elements("folded", bench(big_mirror(turn_deg=180.0)).elements)
    loaded = load_part(save_part(part, tmp_path))
    assert loaded.elements == part.elements
    assert json.loads(loaded.file_path.read_text())["format_version"] >= 5  # 5: mirrors
