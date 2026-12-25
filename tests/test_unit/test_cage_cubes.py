"""Cage cubes on the bench (#450): a live instrument whose sections clip the light as the
cube's bores do, holding a fold mirror, a dichroic or nothing."""

import copy
import dataclasses
import math
import warnings

import numpy as np
import pytest
from optiland.fileio import load_zemax_file

from raycrafter.api import Bench
from raycrafter.core import cage_cubes, instruments
from raycrafter.core.cage_cubes import (
    DICHROIC_PASSES,
    DICHROIC_REFLECTS,
    KIND_NAME,
    MIRROR,
    NOTHING,
)
from raycrafter.core.field_launch import transmitted
from raycrafter.core.materials import AIR
from raycrafter.core.model import OpticalModel
from raycrafter.core.optic_builder import build_optic
from raycrafter.core.project_file import ProjectFileError, load_project, save_project
from raycrafter.core.ray_launch import join_rays, launch_fields_reporting, trace_rays
from raycrafter.core.state import (
    PlacedAperture,
    PlacedCubeSection,
    PlacedLens,
    PlacedMirror,
    state_from_dict,
    state_to_dict,
)
from raycrafter.core.tolerance_analyses import error_terms
from raycrafter.core.windows import DICHROIC_COATING, coating_of
from raycrafter.core.zmx_import_media import SOURCE_PLANE_NUDGE_MM
from raycrafter.core.zmx_left_out import left_out_of_zmx
from raycrafter.optomech import EMPTY, FACES, OPTIC, load_part, part_numbers


def bench_with_cube(beam_diameter_mm: float = 10.0, **inputs) -> OpticalModel:
    """An empty bench with a collimated beam of this diameter and one cube at z = 10 mm."""
    model = OpticalModel(empty=True)
    model.state.fields[0] = dataclasses.replace(model.state.fields[0], diameter_mm=beam_diameter_mm)
    model.add_instrument(KIND_NAME, inputs, front_z=10.0)
    return model


def rays_through(model: OpticalModel) -> int:
    """How many of the on-axis beam's pattern rays reach the image."""
    return model.trace_fast().spots[0].pattern_rays_through


# ------------------------------------------------------------------ orientation


@pytest.mark.parametrize("face", list(FACES))
@pytest.mark.parametrize("roll", range(4))
def test_the_cube_is_turned_so_the_light_goes_in_through_its_entry_face(face, roll):
    rotation = cage_cubes.bench_rotation(face, roll)
    np.testing.assert_allclose(rotation @ rotation.T, np.eye(3), atol=1e-12)
    assert np.linalg.det(rotation) == pytest.approx(1.0)  # turned, never mirrored
    inward = -np.array(FACES[face], dtype=float)
    np.testing.assert_allclose(rotation @ inward, [0.0, 0.0, 1.0], atol=1e-12)


def test_each_roll_turns_the_cube_a_further_quarter_about_the_axis():
    top = np.array([0.0, 1.0, 0.0])  # the cube's top, across the light entering at -x
    directions = [cage_cubes.bench_rotation("-x", roll) @ top for roll in range(4)]
    expected = [[0, 1, 0], [-1, 0, 0], [0, -1, 0], [1, 0, 0]]
    np.testing.assert_allclose(directions, expected, atol=1e-12)


def test_only_orientations_through_open_bores_are_offered():
    # A DFM1 turns the light from its -x face to its -z face, and back: its optic faces them.
    assert cage_cubes.usable_entry_faces("DFM1/M", MIRROR) == ["-x", "-z"]
    assert cage_cubes.usable_entry_faces("DFM1L/M", MIRROR) == ["+x", "-z"]
    assert cage_cubes.usable_entry_faces("DFM1/M", DICHROIC_PASSES) == ["+x", "-x", "+z", "-z"]
    # Empty, a C4W has its top and bottom open too; a DFM passes the light straight on, as with
    # a dichroic that passes it.
    assert cage_cubes.usable_entry_faces("C4W", NOTHING) == list(FACES)
    assert cage_cubes.usable_entry_faces("DFM1/M", NOTHING) == ["+x", "-x", "+z", "-z"]
    assert "cannot be turned" in cage_cubes.orientation_problem("DFM1/M", "+x", MIRROR)
    assert not cage_cubes.orientation_problem("DFM1/M", "-x", NOTHING)
    with pytest.raises(ValueError, match="cannot be turned"):
        bench_with_cube(part="DFM1/M", insert=MIRROR, entry_face="+x")


# ------------------------------------------------------------------ what is built


def test_a_mirror_cube_is_two_sections_either_side_of_a_fold_at_its_centre():
    model = bench_with_cube(part="DFM1/M", insert=MIRROR, entry_face="-x", roll="90")
    front, mirror, back = model.state.elements
    assert isinstance(front, PlacedCubeSection) and isinstance(back, PlacedCubeSection)
    assert isinstance(mirror, PlacedMirror)
    assert front.z == pytest.approx(10.0)
    assert mirror.z == pytest.approx(10.0 + 25.4)  # the DFM1 is 50.8 mm across
    assert back.back_z == pytest.approx(10.0 + 50.8)
    assert mirror.incidence_deg == 45.0
    assert mirror.turn_deg == pytest.approx(90.0)  # turned up, in the side view's plane
    assert (mirror.width_mm, mirror.length_mm) == (25.0, 36.0)  # its rectangular optic
    assert model.state.assembly_names[front.assembly_id] == "DFM1/M"


def test_the_roll_turns_the_fold():
    turns = []
    for roll in ("0", "90", "180", "270"):
        model = bench_with_cube(part="DFM1/M", insert=MIRROR, entry_face="-x", roll=roll)
        turns.append(model.state.elements[1].turn_deg)
    assert turns == pytest.approx([0.0, 90.0, 180.0, 270.0])


def test_a_passing_dichroic_is_a_plate_tilted_by_45_degrees_about_the_centre():
    model = bench_with_cube(
        part="DFM1/M", insert=DICHROIC_PASSES, entry_face="-z", dichroic_thickness_mm=2.0
    )
    front, plate, back = model.state.elements
    assert isinstance(plate, PlacedLens) and plate.window is not None
    assert plate.thickness == pytest.approx(2.0)
    assert 0.5 * (plate.z + plate.back_z) == pytest.approx(10.0 + 25.4)
    assert math.hypot(plate.tilt_x_deg, plate.tilt_y_deg) == pytest.approx(45.0)
    assert front.back_z == pytest.approx(plate.z) and back.z == pytest.approx(plate.back_z)


def test_a_reflecting_dichroic_is_a_fold_named_so():
    model = bench_with_cube(part="DFM2", insert=DICHROIC_REFLECTS, entry_face="+x")
    assert model.state.elements[1].name == "Dichroic"


def test_an_empty_c4w_is_two_sections_meeting_at_its_centre():
    model = bench_with_cube(part="C4W", insert=NOTHING, entry_face="-x")
    front, back = model.state.elements
    assert front.back_z == pytest.approx(back.z) == pytest.approx(10.0 + 25.4)


@pytest.mark.parametrize("part", [name for name in part_numbers() if name != "C4W"])
def test_an_empty_dfm_passes_the_light_as_a_passing_dichroic_does_without_the_window(part):
    face = cage_cubes.usable_entry_faces(part, NOTHING)[0]
    empty = cage_cubes.channel_of(part, face, EMPTY, False)
    passing = cage_cubes.channel_of(part, face, OPTIC, False)
    assert empty is not None and passing is not None
    assert empty.length_mm == passing.length_mm
    assert empty.narrowest_radius_mm() == passing.narrowest_radius_mm()
    model = bench_with_cube(part=part, insert=NOTHING, entry_face=face)
    front, back = model.state.elements  # two sections, and no optic between them
    assert front.back_z == pytest.approx(back.z)


@pytest.mark.parametrize("part", part_numbers())
def test_every_part_has_few_opening_planes_on_each_path(part):
    # Each opening plane is a surface to trace on every drag: a cube adds a handful.
    for insert in (MIRROR, DICHROIC_PASSES):
        for face in cage_cubes.usable_entry_faces(part, insert):
            holder, turned = cage_cubes.holder_and_turn(insert)
            planes = cage_cubes.channel_planes(part, face, holder, turned)
            # Since the bores limit the light (Rob, 261220): at most 6 on any path (#478).
            assert 2 <= len(planes) <= 6


# ------------------------------------------------------------------ clipping


def test_the_bore_clips_a_beam_wider_than_it_and_passes_a_narrower_one():
    # The C4W's empty bore is 26.28 mm across (``test_optomech``).
    narrower = bench_with_cube(26.0, part="C4W", insert=NOTHING, entry_face="-x")
    wider = bench_with_cube(27.0, part="C4W", insert=NOTHING, entry_face="-x")
    assert rays_through(narrower) == rays_through(narrower_without_cube(26.0))
    assert rays_through(wider) < rays_through(narrower_without_cube(27.0))


@pytest.mark.parametrize("part", part_numbers())
def test_nothing_clips_narrower_than_the_bore(part):
    # The bore limits the light, not the holder or the optic (Rob, 261220).
    bore_radius_mm = load_part(part).bore_mm / 2.0
    for insert in (MIRROR, DICHROIC_PASSES):
        for face in cage_cubes.usable_entry_faces(part, insert):
            holder, turned = cage_cubes.holder_and_turn(insert)
            for _depth, radii in cage_cubes.channel_planes(part, face, holder, turned):
                assert radii.min() >= bore_radius_mm - 1e-9


@pytest.mark.parametrize("part", part_numbers())
@pytest.mark.parametrize("insert", [MIRROR, DICHROIC_PASSES])
def test_a_beam_just_inside_the_bore_passes_whatever_the_cube_holds(part, insert):
    faces = cage_cubes.usable_entry_faces(part, insert)
    if not faces:
        pytest.skip(f"a {part} takes no {insert}")
    # A passing dichroic shifts the beam sideways by about a third of its thickness (1 mm):
    # half a millimetre of room on each side keeps it inside the bore behind the plate.
    beam_mm = load_part(part).bore_mm - 1.0
    model = bench_with_cube(beam_mm, part=part, insert=insert, entry_face=faces[0])
    assert rays_through(model) == rays_through(narrower_without_cube(beam_mm))


def test_the_fewest_planes_are_kept_where_ports_break_the_bore():
    # A bore of radius 10, whole at its two ends, with an open sector between them that moves
    # round the axis from plane to plane, between two wider ports: the bore's two whole ends
    # bound every plane between them, so the ports and those two ends are all that is kept.
    angles = 12
    candidates = [(0.0, np.full(angles, 12.0)), (1.0, np.full(angles, 10.0))]
    for number in range(6):
        radii = np.full(angles, 10.0)
        radii[number] = 20.0  # the open sector
        candidates.append((2.0 + number, radii))
    candidates += [(8.0, np.full(angles, 10.0)), (9.0, np.full(angles, 12.0))]
    assert cage_cubes._needed_planes(candidates) == [0, 1, 8, 9]


def test_a_passing_dichroic_is_coated():
    model = bench_with_cube(part="DFM1/M", insert=DICHROIC_PASSES)
    (plate,) = [element for element in model.state.elements if isinstance(element, PlacedLens)]
    coating = coating_of(plate.window)
    assert coating is DICHROIC_COATING
    assert coating.coating_reflectance(1064.0) == pytest.approx(0.005)


def narrower_without_cube(beam_diameter_mm: float) -> OpticalModel:
    """The same beam on a bench with only a window, so that the image is reached."""
    model = OpticalModel(empty=True)
    model.state.fields[0] = dataclasses.replace(model.state.fields[0], diameter_mm=beam_diameter_mm)
    return model


def focus_behind_lens(cube_inputs: dict | None, mirror_z_mm: float | None = None) -> float:
    """Where an AC254-100-A at z = 100 mm focuses, with a cube 8 mm behind it, or a bare fold
    mirror at ``mirror_z_mm``."""
    bench = Bench()
    bench.add_lens("AC254-100-A", 100.0)
    if cube_inputs is not None:
        bench.add_instrument(KIND_NAME, 108.0, **cube_inputs)
    if mirror_z_mm is not None:
        bench.add_mirror(z_mm=mirror_z_mm)
    return bench.autofocus()


def test_the_light_runs_through_a_cube_as_far_as_the_cube_is_long():
    # Each section starts with a plain surface at its front, so that its opening planes sit
    # where they are in the cube: they used to start at its front, shortening the light's path.
    with_cube = focus_behind_lens(
        {"part": "DFM1/M", "insert": MIRROR, "entry_face": "-x", "roll": "90"}
    )
    with_bare_mirror = focus_behind_lens(None, mirror_z_mm=108.0 + 25.4)
    assert with_cube == pytest.approx(with_bare_mirror, abs=1e-6)


def test_a_passing_dichroic_moves_the_focus_as_a_45_degree_plate_does():
    thickness_mm, n_bk7 = 1.0, 1.5168  # n at 587.6 nm
    incidence = math.radians(45.0)
    # A tilted plate lengthens the path to focus by t (1 - cos i / sqrt(n^2 - sin^2 i)).
    expected_shift_mm = thickness_mm * (
        1.0 - math.cos(incidence) / math.sqrt(n_bk7**2 - math.sin(incidence) ** 2)
    )
    with_dichroic = focus_behind_lens(
        {
            "part": "DFM1/M",
            "insert": DICHROIC_PASSES,
            "entry_face": "-x",
            "roll": "90",
            "dichroic_thickness_mm": thickness_mm,
        }
    )
    without = focus_behind_lens(None)
    assert with_dichroic - without == pytest.approx(expected_shift_mm, abs=0.02)


@pytest.mark.parametrize("roll", ["90", "270"])
def test_rays_through_a_passing_dichroic_are_drawn_only_forwards(roll):
    # The plate at 45 degrees crosses the planes of the openings, which are traced in turn.
    model = bench_with_cube(beam_diameter_mm=18.0, insert=DICHROIC_PASSES, roll=roll)
    paths = model.trace_fast().paths[0]
    assert np.isfinite(paths.z).all()
    assert (np.diff(paths.z, axis=0) >= 0).all()


def test_a_medium_behind_a_cube_begins_at_its_back_face():
    # The gap behind the cube is the user's to fill; the cube itself stays air inside.
    model = bench_with_cube(part="C4W", insert=NOTHING)
    back = len(model.state.elements) - 1
    model.set_gap_medium(back, "WATER")
    optic = build_optic(model.state)
    positions = optic.surfaces.positions.ravel()
    indices = [surface.material_post.n(0.5876) for surface in optic.surfaces.surfaces]
    # Optiland's positions start at the first surface, the cube's front.
    back_z = model.state.elements[back].back_z - model.state.elements[0].z
    for position, index in zip(positions[1:-1], indices[1:-1], strict=True):
        if position < back_z - 1e-9:
            assert float(np.ravel(index)[0]) == pytest.approx(1.0)  # inside the cube: air
    assert float(np.ravel(indices[-2])[0]) > 1.3  # from its back face on: water
    assert (
        model.state.elements[back].surface_count
        == len(cage_cubes.section_planes(model.state.elements[back])) + 2
    )


def test_the_opening_lets_through_what_is_inside_its_outline():
    model = bench_with_cube(part="DFM1/M", insert=MIRROR, entry_face="-x")
    section = model.state.elements[0]
    (_depth, opening), *_rest = cage_cubes.section_apertures(section)
    narrowest = float(opening.radii_mm.min())
    angles = np.linspace(0.0, 2.0 * math.pi, 50)
    inside, outside = 0.99 * narrowest, 1.01 * float(opening.radii_mm.max())
    assert opening.contains(inside * np.cos(angles), inside * np.sin(angles)).all()
    assert not opening.contains(outside * np.cos(angles), outside * np.sin(angles)).any()


def test_a_large_cube_passes_a_beam_a_small_one_clips():
    small = bench_with_cube(20.0, part="DFM05R1", insert=MIRROR, entry_face="+x")
    large = bench_with_cube(20.0, part="DFM2", insert=MIRROR, entry_face="+x")
    assert rays_through(large) == rays_through(narrower_without_cube(20.0))
    assert rays_through(small) < rays_through(large) / 2


def test_a_section_is_neither_the_stop_nor_the_back_aperture():
    model = bench_with_cube(part="C4W", insert=NOTHING, entry_face="-x")
    model.state.instruments.clear()  # so that the edit guard does not answer first
    with pytest.raises(ValueError, match="cage cube cannot be the aperture stop"):
        model.set_stop(0)
    with pytest.raises(ValueError, match="cage cube cannot be the back aperture"):
        model.set_back_aperture(0)


# ------------------------------------------------------------------ one thing to the user


def test_its_elements_change_only_through_its_inputs():
    # Moving one moves the whole cube, as for any assembly; deleting one of its elements
    # deletes the cube (test_scripts_and_agents_delete_and_name_it_as_one_part).
    model = bench_with_cube(part="DFM1/M", insert=MIRROR, entry_face="-x")
    before = copy.deepcopy(model.state)
    for edit in (
        lambda: model.insert_element(model.make_aperture(30.0, 5.0)),
        lambda: model.set_gap(0, 5.0),
    ):
        with pytest.raises(ValueError):
            edit()
        assert model.state == before


def test_changing_the_part_renames_it_unless_the_user_named_it():
    model = bench_with_cube(part="DFM1/M", insert=MIRROR, entry_face="-x")
    assembly_id = model.state.elements[0].assembly_id
    model.set_instrument_inputs(0, {"part": "DFM2", "entry_face": "+x"})
    assert model.state.assembly_names[assembly_id] == "DFM2"
    assert model.state.elements[-1].back_z == pytest.approx(10.0 + 88.9)
    model.rename_assembly(0, "Laser combiner")
    model.set_instrument_inputs(0, {"part": "DFM1L/M"})
    assert model.state.assembly_names[assembly_id] == "Laser combiner"


def test_it_is_placed_from_the_drawer_not_the_instruments_menu():
    assert not instruments.KINDS[KIND_NAME].in_instruments_menu


def test_it_is_one_part_that_cannot_be_detached():
    model = bench_with_cube(part="DFM1/M", insert=MIRROR)
    assert instruments.single_part_indices(model.state, 1) == [0, 1, 2]
    with pytest.raises(ValueError, match="one part: it cannot be detached"):
        model.detach_instrument(1)
    assert model.state.instruments  # still a cube
    assert instruments.describe_part(model.state, 0) == "DFM1/M · mirror, turns the light to +y"


def test_scripts_and_agents_delete_and_name_it_as_one_part():
    model = bench_with_cube(part="DFM1/M", insert=MIRROR)
    model.set_label(1, "Fold to camera")
    assert instruments.instrument_name(model.state, model.state.elements[0].assembly_id) == (
        "Fold to camera"
    )
    assert all(not element.label for element in model.state.elements)
    model.set_label(2, "  ")  # blank: its part number again
    assert instruments.describe_part(model.state, 0).startswith("DFM1/M ·")
    model.delete_element(1)  # its mirror: the whole cube goes
    assert model.state.elements == [] and not model.state.instruments


def test_refusals_never_suggest_detaching_a_cube():
    model = bench_with_cube(part="DFM1/M", insert=MIRROR)
    with pytest.raises(ValueError) as refusal:
        model.set_gap(0, 3.0)
    assert "Detach" not in str(refusal.value) and "one part" in str(refusal.value)


def test_tolerancing_leaves_the_gaps_inside_a_cube_alone():
    model = bench_with_cube(part="DFM1/M", insert=DICHROIC_PASSES)
    plate = next(
        index
        for index, element in enumerate(model.state.elements)
        if isinstance(element, PlacedLens)
    )
    terms = error_terms(model.state, [])
    assert any(term.element_index == plate for term in terms)  # its tilt and decentre
    assert not any(term.element_index == plate and term.error == "gap_mm" for term in terms)


def test_removing_it_takes_every_section_away():
    model = bench_with_cube(part="DFM1/M", insert=DICHROIC_PASSES, entry_face="+x")
    model.remove_instrument(1)
    assert model.state.elements == [] and model.state.instruments == {}


# ------------------------------------------------------------------ files


def test_a_project_file_keeps_the_cube(tmp_path):
    model = bench_with_cube(part="DFM32R1/M", insert=DICHROIC_PASSES, entry_face="-z")
    path = tmp_path / "cube.raycrafter"
    save_project(model.state, str(path))
    loaded = OpticalModel(empty=True)
    loaded.state = load_project(str(path))
    assert loaded.state.elements == model.state.elements
    assert loaded.state.instruments == model.state.instruments
    assert rays_through(loaded) == rays_through(model)


def test_the_state_copied_between_processes_keeps_the_cube():
    model = bench_with_cube(part="C4W", insert=NOTHING, entry_face="+y")
    copied = state_from_dict(state_to_dict(model.state))
    assert copied.elements == model.state.elements


def test_a_file_naming_a_part_this_raycrafter_lacks_is_refused(tmp_path):
    model = bench_with_cube(part="DFM1/M", insert=MIRROR, entry_face="-x")
    path = tmp_path / "cube.raycrafter"
    save_project(model.state, str(path))
    path.write_text(path.read_text().replace('"DFM1/M"', '"DFM9/M"'))
    with pytest.raises(ProjectFileError, match="no cage cube 'DFM9/M'"):
        load_project(str(path))


@pytest.mark.parametrize("part", part_numbers())
def test_round_openings_let_through_all_the_light_the_cube_does_on_the_axis(part):
    """#471: a ZMX file has the largest circle inside each opening. Along the axis the cube's
    openings together leave no more than the narrowest of those circles, whatever its outlines."""
    for insert in cage_cubes.INSERTS:
        for face in cage_cubes.usable_entry_faces(part, insert):
            state = bench_with_cube(part=part, insert=insert, entry_face=face).state
            sections = [e for e in state.elements if isinstance(e, PlacedCubeSection)]
            planes = [
                radii for section in sections for _z, radii in cage_cubes.section_planes(section)
            ]
            common_mm = np.min(planes, axis=0)  # the radius free all the way, at each angle
            apertures = [
                element
                for element in cage_cubes.with_round_openings(state).elements
                if isinstance(element, PlacedAperture)
            ]
            assert len(apertures) == len(planes)
            narrowest_mm = min(aperture.diameter_mm for aperture in apertures) / 2.0
            assert common_mm == pytest.approx(narrowest_mm, abs=0.02)


@pytest.mark.parametrize(
    ("insert", "face"), [(DICHROIC_PASSES, "-z"), (MIRROR, "-x"), (NOTHING, "-z")]
)
def test_a_zmx_file_clips_the_light_as_the_cube_does(tmp_path, insert, face):
    """#471: a beam wider than the bore loses the same light in the file read back. The DFM1's
    bore is 22.92 mm, so of an even 30 mm beam (22.92 / 30)^2 gets through."""
    model = bench_with_cube(beam_diameter_mm=30.0, part="DFM1/M", insert=insert, entry_face=face)
    model.add_lens("AC508-100-A")
    assert any("cage cubes' openings" in note for note in left_out_of_zmx(model.state))
    path = tmp_path / "cube.zmx"
    model.save_zmx(str(path))

    read_back = OpticalModel()
    read_back.load_zmx(str(path))

    def passed(state) -> float:
        x, y = np.meshgrid(np.linspace(-1.0, 1.0, 201), np.linspace(-1.0, 1.0, 201))
        inside = np.hypot(x, y) <= 1.0
        optic = build_optic(state)
        launched, unaimable = launch_fields_reporting(
            state, [state.selected_field], optic, x[inside], y[inside]
        )
        assert not unaimable
        return float(np.mean(transmitted(trace_rays(optic, join_rays(launched)))))

    if insert != DICHROIC_PASSES:  # the tilted plate shifts the light, so a little less leaves
        assert passed(model.state) == pytest.approx((22.92 / 30.0) ** 2, abs=0.005)
    assert passed(read_back.state) == pytest.approx(passed(model.state), abs=0.001)


@pytest.mark.parametrize("insert", [NOTHING, MIRROR, DICHROIC_PASSES])
def test_water_round_a_cube_ends_at_its_faces_in_a_zmx_file(tmp_path, insert):
    """#471: inside the cube is air, so the water in front of it ends at its entry face, not at its
    first opening, and the water behind begins at its exit face. A converging, tilted beam then
    lands in the same places when the file is read back."""
    model = OpticalModel(empty=True)
    model.state.fields[0] = dataclasses.replace(
        model.state.fields[0], diameter_mm=12.0, angle_deg=4.0
    )
    model.add_lens("AC508-100-A")
    model.set_image_z(300.0)
    face = "-x" if insert == MIRROR else "-z"
    model.add_instrument(
        KIND_NAME,
        {"part": "DFM1/M", "insert": insert, "entry_face": face},
        front_z=model.state.elements[0].back_z + 5.0,
    )
    model.set_gap_medium(0, "water")
    model.set_gap_medium(len(model.state.elements) - 1, "water")
    path = tmp_path / "cube.zmx"
    model.save_zmx(str(path))
    read_back = OpticalModel()
    read_back.load_zmx(str(path))

    def landing(state) -> np.ndarray:
        x, y = np.meshgrid(np.linspace(-0.7, 0.7, 7), np.linspace(-0.7, 0.7, 7))
        optic = build_optic(state)
        launched, unaimable = launch_fields_reporting(
            state, [state.selected_field], optic, x.ravel(), y.ravel()
        )
        assert not unaimable
        rays = trace_rays(optic, join_rays(launched))
        assert transmitted(rays).all()
        return np.array([rays.x, rays.y])

    assert landing(read_back.state) == pytest.approx(landing(model.state), abs=1e-8)


def source_in_front_of_a_cube(medium: str) -> OpticalModel:
    """A 5 mm beam at 2 degrees, starting in ``medium``, through a DFM1/M cube at z = 10 mm and
    an AC254-100-A behind it, with the image 95 mm behind the lens (#545, #549)."""
    model = OpticalModel(empty=True)
    model.state.fields[0] = dataclasses.replace(
        model.state.fields[0], diameter_mm=5.0, angle_deg=2.0
    )
    model.add_instrument(
        KIND_NAME, {"part": "DFM1/M", "insert": NOTHING, "entry_face": "-z"}, front_z=10.0
    )
    model.add_lens("AC254-100-A")
    model.set_gap_medium(-1, medium)
    model.set_image_z(model.state.elements[-1].back_z + 95.0)
    return model


def image_height_mm(state) -> float:
    """Where the selected field's centre ray meets the image plane (y, mm)."""
    optic = build_optic(state)
    launched, unaimable = launch_fields_reporting(
        state, [state.selected_field], optic, np.zeros(1), np.zeros(1)
    )
    assert not unaimable
    return float(trace_rays(optic, join_rays(launched)).y[0])


@pytest.mark.parametrize("medium", ["water", "N-BK7"])
def test_a_source_in_a_medium_in_front_of_a_cube_keeps_it_in_a_zmx_file(tmp_path, medium):
    """#545: the medium the beams start in ends at the cube's entry face. It was read back in air,
    so a beam at 2 degrees in water came back as 2 degrees in air: its image 1.16 mm off (1.80 mm
    in N-BK7)."""
    model = source_in_front_of_a_cube(medium)
    path = tmp_path / "cube.zmx"
    model.save_zmx(str(path))
    read_back = OpticalModel()
    notes = read_back.load_zmx(str(path))

    assert read_back.state.source_medium == model.state.source_medium
    assert not any("put it in air" in note for note in notes)
    assert image_height_mm(read_back.state) == pytest.approx(image_height_mm(model.state), abs=1e-6)


@pytest.mark.parametrize("medium", ["water", "N-BK7"])
def test_a_source_in_a_medium_in_front_of_a_cube_and_a_filled_stop_keeps_it_in_a_zmx_file(
    tmp_path, medium
):
    """#548: with the stop behind the lens, filled by the fields, the file's source plane was the
    lens, with the cube in front of it: the beams came back in air and the cube's openings were
    left out (a 2 degree beam's image 1.28 mm lower in water, 1.98 mm in N-BK7)."""
    model = OpticalModel(empty=True)
    model.state.fields[0] = dataclasses.replace(
        model.state.fields[0], diameter_mm=5.0, angle_deg=2.0
    )
    model.add_instrument(
        KIND_NAME, {"part": "DFM1/M", "insert": NOTHING, "entry_face": "-z"}, front_z=10.0
    )
    model.add_lens("AC254-100-A")
    model.set_gap_medium(-1, medium)
    model.add_aperture(8.0)
    model.set_stop(len(model.state.elements) - 1)
    model.set_fields_fill_stop(True)
    model.set_image_z(model.state.elements[-1].back_z + 95.0)
    path = tmp_path / "cube.zmx"
    model.save_zmx(str(path))
    read_back = OpticalModel()
    notes = read_back.load_zmx(str(path))

    state = read_back.state
    assert state.source_medium == model.state.source_medium
    assert not any("put it in air" in note or "left out" in note for note in notes)
    assert state.fields_fill_stop
    assert state.elements[0].z - state.source_z == pytest.approx(10.0)
    # The cube's seven openings, the lens and the stop.
    assert [type(element).__name__ for element in state.elements] == [
        *["PlacedAperture"] * 7,
        "PlacedLens",
        "PlacedAperture",
    ]

    def landing_mm(state) -> np.ndarray:
        optic = build_optic(state)
        launched, unaimable = launch_fields_reporting(
            state,
            [state.selected_field],
            optic,
            np.array([0.0, 0.0, 0.7]),
            np.array([0.0, 0.7, 0.0]),
        )
        assert not unaimable
        rays = trace_rays(optic, join_rays(launched))
        return np.array([rays.x, rays.y])

    assert landing_mm(state) == pytest.approx(landing_mm(model.state), abs=1e-6)


@pytest.mark.parametrize("medium", ["water", "N-BK7"])
def test_a_source_plane_on_a_cubes_entry_face_is_written_in_its_medium(tmp_path, medium):
    """#549: on the bench the cube is behind a source plane on its entry face, so the beams start
    in the medium and are bent at the face, then clipped by the openings behind it. The file had
    the object in air and the stop on the lens: a 2 degree beam in water imaged at 3.42 mm, not
    4.62 mm, and the import put the source plane at the lens, leaving the cube out."""
    model = source_in_front_of_a_cube(medium)
    model.set_source_z(10.0)
    assert model.state.medium_at_source() == model.state.source_medium
    path = tmp_path / "cube.zmx"
    model.save_zmx(str(path))

    # The file holds the bench: Optiland's own reading of it images the beam where RayCrafter
    # does (to 1e-4 mm in water, which is written as the model glass nearest to it).
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        optic = load_zemax_file(str(path))
    assert optic.surfaces.stop_index == 1  # a surface of its own at the source plane
    assert optic.surfaces.surfaces[1].thickness == pytest.approx(0.0)
    beam = model.state.selected_field
    chief_ray = optic.trace_generic(0.0, 1.0, 0.0, 0.0, beam.wavelength_um)
    assert float(chief_ray.y[0]) == pytest.approx(image_height_mm(model.state), abs=1e-4)

    # #552: RayCrafter reads it back in the medium, the source plane a hair in front of the entry
    # face, which ends the medium behind it. It was read back in air: 3.46 mm, not 4.62 mm.
    read_back = OpticalModel()
    notes = read_back.load_zmx(str(path))
    state = read_back.state
    assert state.source_medium == model.state.source_medium
    assert not any("put it in air" in note for note in notes)
    entry_face, *openings = [e for e in state.elements if isinstance(e, PlacedAperture)]
    assert entry_face.z - state.source_z == pytest.approx(SOURCE_PLANE_NUDGE_MM, abs=1e-9)
    assert entry_face.medium_after == AIR and not state.is_in_front_of_source(entry_face)
    assert len(openings) == 6
    assert image_height_mm(state) == pytest.approx(image_height_mm(model.state), abs=1e-6)


@pytest.mark.parametrize("medium", ["water", "N-BK7"])
def test_a_source_plane_on_a_cubes_entry_face_with_a_filled_stop_loads_back(tmp_path, medium):
    """#552: with the stop behind the lens, filled by the fields, and the source plane on the
    cube's entry face, the file marked no source plane (#548 marks one only for a gap): the
    import put it at the lens, in air, and left the cube's openings out (1.28 mm off in water)."""
    model = source_in_front_of_a_cube(medium)
    model.add_aperture(8.0)
    model.set_stop(len(model.state.elements) - 1)
    model.set_fields_fill_stop(True)
    model.set_source_z(10.0)
    path = tmp_path / "cube.zmx"
    model.save_zmx(str(path))
    read_back = OpticalModel()
    notes = read_back.load_zmx(str(path))

    state = read_back.state
    assert state.source_medium == model.state.source_medium
    assert not any("put it in air" in note or "left out" in note for note in notes)
    assert state.fields_fill_stop
    assert state.elements[0].z - state.source_z == pytest.approx(SOURCE_PLANE_NUDGE_MM, abs=1e-9)
    # The entry face, the cube's six other openings, the lens and the stop.
    assert [type(element).__name__ for element in state.elements] == [
        *["PlacedAperture"] * 7,
        "PlacedLens",
        "PlacedAperture",
    ]
    assert image_height_mm(state) == pytest.approx(image_height_mm(model.state), abs=1e-6)


def test_a_cube_mirror_rolled_half_a_turn_turns_the_light_by_less_than_360_degrees():
    """A tiny negative angle must not come out as 360°, which a file round trip makes 0°
    (review before main)."""
    model = OpticalModel()
    model.add_lens("AC254-100-A")
    model.add_instrument(
        "cage_cube", {"part": "DFM1/M", "insert": "mirror", "entry_face": "-z", "roll": "180"}
    )
    turns_deg = [
        element.turn_deg for element in model.state.elements if hasattr(element, "turn_deg")
    ]
    assert turns_deg and all(0.0 <= turn < 360.0 for turn in turns_deg)
