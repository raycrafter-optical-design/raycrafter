"""Mounts: placing them, following lenses, saving them, and their bores clipping light."""

import json
import math

import numpy as np
import pytest

from raycrafter.core import key_planes, mount_files, mounts
from raycrafter.core.analysis import StopClipper, trace_fast, transmitted_beam_diameter
from raycrafter.core.model import OpticalModel
from raycrafter.core.mount_state import Bore, MatingFrame, Mount, wall_sections
from raycrafter.core.plot_geometry import stop_warnings
from raycrafter.core.project_file import ProjectFileError, project_from_dict, project_to_dict
from raycrafter.core.state import state_from_dict, state_to_dict

TUBE = mount_files.GENERIC_MOUNTS["Tube for 25.4 mm optics"]


def ring_mount(diameter_mm, length_mm=10.0, offset_mm=0.0):
    """A mount with one narrow bore, which clips the default 10 mm beam if under 10 mm."""
    return Mount("ring", 20.0, 40.0, [Bore(offset_mm, length_mm, diameter_mm)])


@pytest.fixture
def model():
    """The default bench: an ACT508-200-A at 100 mm in a 10 mm beam."""
    return OpticalModel()


# ------------------------------------------------------------------ placing and following


def test_a_mount_is_added_moved_changed_and_removed(model):
    index = model.add_mount(TUBE, 40.0)
    assert mounts.front_z(model.state, index) == 40.0
    model.move_mount(index, 60.0)
    assert model.state.mounts[index].z_mm == 60.0
    model.change_mount(index, name="mine", length_mm=30.0)
    assert model.state.mounts[index].name == "mine"
    assert TUBE.name != "mine" and TUBE.z_mm == 0.0  # the one placed was a copy
    model.remove_mount(index)
    assert model.state.mounts == []


@pytest.mark.parametrize(
    "changes, reason",
    [
        ({"name": " "}, "name"),
        ({"length_mm": 0.0}, "length"),
        ({"bores": []}, "at least one bore"),
        ({"bores": [Bore(0.0, 5.0, 40.0)]}, "does not fit"),
        ({"bores": [Bore(20.0, 10.0, 5.0)]}, "past the back"),
        ({"bores": [Bore(-1.0, 5.0, 5.0)]}, "in front"),
        ({"step_file": "part.step"}, "mating frame"),
        ({"step_file": "part.step", "frame": MatingFrame((0, 0, 0), "up")}, "axis"),
        ({"z_mm": 3.0}, "Move a mount"),
    ],
)
def test_a_mount_that_could_not_exist_is_refused_and_nothing_changes(model, changes, reason):
    model.add_mount(TUBE, 40.0)
    before = state_to_dict(model.state)
    with pytest.raises(ValueError, match=reason):
        model.change_mount(0, **changes)
    assert state_to_dict(model.state) == before


def test_a_mount_that_follows_a_lens_keeps_its_distance(model):
    model.add_mount(TUBE, 90.0)
    model.follow_lens(0, 0)
    assert mounts.followed_element(model.state, 0) == 0
    assert mounts.front_z(model.state, 0) == 90.0  # following moves nothing

    model.move_element(0, 150.0)
    assert mounts.front_z(model.state, 0) == pytest.approx(140.0)

    model.move_mount(0, 145.0)  # it goes on following, at the new distance
    model.move_element(0, 120.0)
    assert mounts.front_z(model.state, 0) == pytest.approx(115.0)

    model.follow_lens(0, None)
    model.move_element(0, 150.0)
    assert mounts.front_z(model.state, 0) == pytest.approx(115.0)


def test_only_a_lens_can_be_followed(model):
    model.add_mount(TUBE, 40.0)
    model.add_aperture(5.0)
    with pytest.raises(ValueError, match="only follow a lens"):
        model.follow_lens(0, 1)
    with pytest.raises(ValueError, match="no element"):
        model.follow_lens(0, 7)


def test_deleting_the_followed_lens_leaves_the_mount_where_it_was(model):
    model.add_mount(TUBE, 90.0)
    model.follow_lens(0, 0)
    model.move_element(0, 150.0)
    model.delete_element(0)
    mount = model.state.mounts[0]
    assert mount.anchor_id is None and mounts.front_z(model.state, 0) == pytest.approx(140.0)


def test_a_replacement_lens_is_followed_instead(model):
    model.add_mount(TUBE, 90.0)
    model.follow_lens(0, 0)
    model.replace_lens(0, model.make_lens("AC254-100-A"))
    assert mounts.followed_element(model.state, 0) == 0
    lens = model.state.elements[0]
    assert mounts.front_z(model.state, 0) == pytest.approx(lens.z - 10.0)


def test_a_plossl_pair_keeps_one_follower(model):
    model.add_mount(TUBE, 90.0)
    model.follow_lens(0, 0)
    model.make_plossl(0)
    followed = [lens for lens in model.state.lenses if lens.anchor_id is not None]
    assert followed == [model.state.lenses[0]]


def test_undo_takes_a_mount_away_again(model):
    model.record_undo_step()
    model.add_mount(TUBE, 40.0)
    model.record_undo_step()
    model.undo()
    assert model.state.mounts == []


# ------------------------------------------------------------------ files


def full_mount_model(model, tmp_path):
    model.add_mount(
        Mount(
            "cube",
            30.0,
            30.0,
            [Bore(0.0, 5.0, 25.4), Bore(5.0, 0.0, 20.0)],
            shape="square",
            step_file=str(tmp_path / "cube.step"),
            frame=MatingFrame((1.0, 2.0, 3.0), "-x", 90.0),
        ),
        60.0,
    )
    model.follow_lens(0, 0)
    return model


def test_mounts_survive_a_project_file_and_the_window_link(model, tmp_path):
    full_mount_model(model, tmp_path)
    for rebuilt in [
        project_from_dict(json.loads(json.dumps(project_to_dict(model.state)))),
        state_from_dict(json.loads(json.dumps(state_to_dict(model.state)))),
    ]:
        assert rebuilt.mounts == model.state.mounts
        assert rebuilt.elements[0].anchor_id == model.state.elements[0].anchor_id


def test_a_project_from_before_mounts_opens(model):
    data = project_to_dict(model.state)
    data["format_version"] = 9
    del data["mounts"]
    del data["elements"][0]["anchor"]
    assert project_from_dict(data).mounts == []


def test_a_bad_mount_in_a_project_is_named(model):
    model.add_mount(TUBE, 40.0)
    data = project_to_dict(model.state)
    data["mounts"][0]["bores"][0]["diameter_mm"] = -1
    with pytest.raises(ProjectFileError, match="mount 0"):
        project_from_dict(data)


def test_a_saved_mount_can_be_placed_again(model, tmp_path):
    model.mounts_folder = tmp_path / "mounts"
    full_mount_model(model, tmp_path)
    saved_path = model.save_mount_definition(0)
    assert saved_path.name == "cube.raycrafter-mount"

    again = model.available_mounts()["cube"]
    assert again.bores == model.state.mounts[0].bores and again.frame == model.state.mounts[0].frame
    assert again.anchor_id is None and again.z_mm == 0.0  # a definition has no position
    with pytest.raises(mount_files.MountFileError, match="already saved"):
        model.save_mount_definition(0)
    model.save_mount_definition(0, overwrite=True)

    (tmp_path / "mounts" / "broken.raycrafter-mount").write_text("{")
    found, problems = mount_files.saved_definitions(model.mounts_folder)
    assert [mount.name for mount in found] == ["cube"] and "broken" in problems[0]


def test_a_user_part_forgets_which_mounts_followed_it(model, tmp_path):
    model.parts_folder = tmp_path
    model.add_lens("AC254-050-A")
    model.add_mount(TUBE, 90.0)
    model.follow_lens(0, 0)
    model.make_assembly(0, 1)
    model.save_assembly_as_part(0, "pair")
    assert all(element.anchor_id is None for element in model.user_parts()[0].elements)


def test_the_generic_mounts_are_valid():
    for mount in mount_files.GENERIC_MOUNTS.values():
        mounts.check_mount(mount)


def test_wall_sections_take_the_narrowest_bore():
    mount = Mount("m", 20.0, 40.0, [Bore(0.0, 15.0, 30.0), Bore(5.0, 5.0, 20.0)])
    sections = wall_sections(mount)
    assert [(each.start_mm, each.end_mm, each.inner_diameter_mm) for each in sections] == [
        (0.0, 5.0, 30.0),
        (5.0, 10.0, 20.0),
        (10.0, 20.0, 30.0),  # the last 5 mm, with no bore, take the widest and join on
    ]


# ------------------------------------------------------------------ bores and light (#118)


def test_a_bore_narrower_than_the_beam_clips_it_to_its_diameter(model):
    assert transmitted_beam_diameter(model.state) == pytest.approx(10.0, abs=0.1)

    model.add_mount(ring_mount(6.0), 40.0)  # in front of the lens

    assert transmitted_beam_diameter(model.state) == pytest.approx(6.0, abs=0.05)
    # The collimated rays are stopped at the bore: none that arrives was further out than 3 mm.
    paths = trace_fast(model.state).paths[0]
    arrived = np.isfinite(paths.y[-1])
    assert arrived.any() and not arrived.all()
    assert np.abs(paths.y[0][arrived]).max() <= 3.0


def test_a_wide_bore_changes_no_ray(model):
    before = trace_fast(model.state)
    model.add_mount(TUBE, 40.0)
    after = trace_fast(model.state)
    assert after.spot.rms_radius == pytest.approx(before.spot.rms_radius, rel=1e-9)
    assert after.summary.effective_focal_length == pytest.approx(
        before.summary.effective_focal_length
    )
    assert after.summary.back_focal_length == pytest.approx(before.summary.back_focal_length)


def test_each_end_of_a_bore_adds_a_surface_where_it_is_in_air(model):
    model.add_mount(ring_mount(30.0, length_mm=10.0), 40.0)
    state = model.state
    assert [ring.z for ring in state.bore_surfaces()] == [40.0, 50.0]
    assert state.surface_range(0) == (3, 5)  # the two ends come before the lens's surfaces
    assert state.first_surface_z() == 40.0

    model.move_mount(0, 200.0)
    assert state.surface_range(0) == (1, 3)

    model.move_mount(0, state.image_z + 5.0)  # behind the image plane: nothing
    assert state.bore_surfaces() == []


def test_no_surface_is_added_inside_glass_but_the_lens_face_is_narrowed(model):
    lens = model.state.elements[0]  # 16.6 mm thick, from z = 100
    model.add_mount(ring_mount(6.0, length_mm=0.0), lens.z + 2.0)
    assert model.state.bore_surfaces() == []
    assert model.state.clear_semi_apertures(lens) == (3.0, lens.semi_aperture)
    assert transmitted_beam_diameter(model.state) == pytest.approx(6.0, abs=0.1)

    model.move_mount(0, lens.back_z - 2.0)
    assert model.state.clear_semi_apertures(lens) == (lens.semi_aperture, 3.0)


def test_a_bore_narrows_a_paraxial_lens(model):
    model.delete_element(0)
    model.insert_element(model.make_paraxial_lens(100.0, z=100.0))
    model.add_mount(ring_mount(4.0, length_mm=0.0), 100.0)
    assert transmitted_beam_diameter(model.state) == pytest.approx(4.0, abs=0.05)


def test_an_off_axis_beam_through_a_tube_loses_the_light_its_ends_block(model):
    """A beam at an angle through a long bore: a ray is stopped if either end is too narrow."""
    model.delete_element(0)
    model.state.fields[0].angle_deg = math.degrees(math.atan(0.05))
    model.add_mount(Mount("tube", 100.0, 30.0, [Bore(0.0, 100.0, 14.0)]), 50.0)
    paths = trace_fast(model.state).paths[0]
    for ray in range(paths.y.shape[1]):
        start_y, slope = paths.y[0, ray], 0.05
        inside = all(abs(start_y + slope * z) <= 7.0 for z in (50.0, 150.0))
        assert np.isfinite(paths.y[-1, ray]) == inside


def test_bores_count_in_the_other_analyses(model):
    """Autofocus, the gap optimiser, apertures and focal points read surface numbers."""
    model.add_lens("AC254-050-A")
    model.add_aperture()  # open: it has no surface of its own
    model.add_mount(ring_mount(30.0), 40.0)
    model.add_mount(ring_mount(30.0), 140.0)
    model.add_mount(ring_mount(30.0), model.state.elements[-1].back_z + 5.0)
    trace = trace_fast(model.state)
    assert trace.spot.has_light and trace.aperture_open_diameters_mm[2] > 0
    assert key_planes.foci(model.state)
    without = OpticalModel()
    without.state.elements = model.state.elements
    without.state.image_z = model.state.image_z
    assert model.autofocus() == pytest.approx(without.autofocus())
    assert model.state.image_z == pytest.approx(without.state.image_z)


def test_the_gap_optimiser_moves_a_following_mounts_bores(model):
    model.add_lens("AC254-050-A")
    model.add_mount(ring_mount(30.0), model.state.elements[1].z - 12.0)
    model.follow_lens(0, 1)
    result = model.optimise_gap(0, "collimate")
    assert math.isfinite(result.gap_after_mm)


@pytest.mark.parametrize("offset_into_lens_mm", [-40.0, 2.0], ids=["in air", "within a lens"])
def test_a_mount_that_clips_before_the_stop_is_named_not_the_lens_behind_it(
    model, offset_into_lens_mm
):
    model.add_lens("AC254-050-A")
    model.set_stop(1)
    model.set_fields_fill_stop(True)
    assert model.stop_clipped_by() is None

    model.add_mount(ring_mount(4.0, length_mm=0.0), model.state.elements[0].z + offset_into_lens_mm)

    assert model.stop_clipped_by() == StopClipper(mount_index=0)
    values = model.trace_fast().stop_values
    warnings = stop_warnings(model.state, values, model.stop_clipped_by())
    assert warnings == ["ring (mount 0) clips the light before the stop does"]


def test_a_mount_behind_the_stop_is_not_reported(model):
    model.set_stop(0)
    model.set_fields_fill_stop(True)
    model.add_mount(ring_mount(4.0), 200.0)
    assert model.stop_clipped_by() is None
