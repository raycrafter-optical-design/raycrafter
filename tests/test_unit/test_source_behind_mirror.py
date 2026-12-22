"""The source plane is never behind a mirror or scanner on the path (#486).

Rob's relay: a CRS 8 kHz scanner at z = 6.4 mm and a scan lens at z = 47.7 mm with the source gap
locked at 0 mm put the source plane on the lens, behind the scanner.
"""

from __future__ import annotations

import json

import pytest

from raycrafter.core import focusing, fold_mirrors, placement, scanner_parts
from raycrafter.core.apertures import make_aperture
from raycrafter.core.project_file import project_to_dict, read_project
from raycrafter.core.state import AXIS_START_Z, BeamField, OpticalState
from raycrafter.lenscatalog.scanners import find_scanner


def locked_lens_bench() -> OpticalState:
    """A paraxial lens first on the bench, with the source gap locked at 0 (the default)."""
    state = OpticalState()
    placement.insert_elements(state, [placement.make_paraxial_lens(50.0, z=47.7, diameter_mm=20.0)])
    assert state.source_gap_locked and state.source_z == pytest.approx(47.7)
    return state


def test_a_scanner_in_front_of_a_locked_first_lens_releases_the_lock_and_the_source_goes_forward():
    state = locked_lens_bench()
    scanner_parts.insert_scanner(state, find_scanner("CRS 8 kHz"), 6.4)
    assert placement.source_plane_problem(state) is None
    assert not state.source_gap_locked
    assert state.source_z == AXIS_START_Z < state.elements[0].z


def test_a_fold_mirror_in_front_of_a_locked_first_lens_does_the_same():
    state = locked_lens_bench()
    placement.insert_elements(state, [fold_mirrors.make_mirror(10.0, diameter_mm=20.0)])
    assert placement.source_plane_problem(state) is None
    assert not state.source_gap_locked
    assert state.source_z < state.elements[0].z


def test_a_mirror_in_front_leaves_a_lock_that_has_room_alone():
    state = locked_lens_bench()
    # A 30 mm gap, locked: the source is at 17.7, in front of a mirror at 20.
    state.source_gap_locked = False
    placement.set_source_gap(state, 30.0)
    state.source_gap_locked = True
    lens_z = state.elements[0].z
    placement.insert_elements(state, [fold_mirrors.make_mirror(lens_z - 20.0, diameter_mm=20.0)])
    assert state.source_gap_locked  # the source is still in front of the mirror: lock kept
    assert placement.source_plane_problem(state) is None


def test_an_unlocked_source_behind_a_new_mirror_is_refused():
    state = locked_lens_bench()
    state.source_gap_locked = False  # the source stays on the lens, at z = 47.7
    with pytest.raises(ValueError, match="mirror cannot go in front of the source"):
        placement.insert_elements(state, [fold_mirrors.make_mirror(10.0, diameter_mm=20.0)])
    assert len(state.elements) == 1


def test_a_lens_added_behind_a_mirror_with_the_lock_does_not_pull_the_source_behind_it():
    state = OpticalState()  # empty bench, the default lock: collimated beams at one angle
    placement.append_element(state, fold_mirrors.make_mirror(40.0, diameter_mm=20.0))
    placement.append_element(state, placement.make_paraxial_lens(50.0, diameter_mm=20.0))
    assert placement.source_plane_problem(state) is None
    assert state.source_z <= state.elements[0].z
    assert not state.source_gap_locked


def test_a_lens_inserted_behind_a_mirror_does_not_pull_the_source_behind_it():
    state = OpticalState()
    placement.insert_elements(state, [fold_mirrors.make_mirror(40.0, diameter_mm=20.0)])
    placement.insert_elements(state, [placement.make_paraxial_lens(50.0, z=90.0, diameter_mm=20.0)])
    assert placement.source_plane_problem(state) is None
    assert state.source_z <= state.elements[0].z


def test_the_source_plane_problem_names_a_mirror_in_front_of_it():
    state = locked_lens_bench()
    placement.insert_elements(state, [fold_mirrors.make_mirror(10.0, diameter_mm=20.0)])
    state.source_z = 30.0
    assert "mirror" in placement.source_plane_problem(state)
    assert placement.highest_source_z(state) == pytest.approx(state.elements[0].z)
    with pytest.raises(ValueError, match="first lens or mirror"):
        placement.set_source_z(state, 30.0)


def test_apertures_may_still_stand_in_front_of_the_source_plane():
    state = locked_lens_bench()
    iris = placement.insert_elements(state, [make_aperture(20.0, 10.0)])
    assert iris == [0] and placement.source_plane_problem(state) is None


def test_autofocus_does_not_put_the_source_on_a_first_lens_behind_a_fold_mirror():
    state = OpticalState(source_gap_locked=False, fields=[BeamField()])
    placement.insert_elements(state, [fold_mirrors.make_mirror(20.0, diameter_mm=20.0)])
    placement.insert_elements(state, [placement.make_paraxial_lens(50.0, z=60.0, diameter_mm=20.0)])
    assert not focusing.source_may_go_to_first_lens(state)
    plain = OpticalState(source_gap_locked=False, fields=[BeamField()])
    placement.insert_elements(plain, [placement.make_paraxial_lens(50.0, z=60.0, diameter_mm=20.0)])
    assert focusing.source_may_go_to_first_lens(plain)


def test_a_file_saved_with_the_source_behind_a_mirror_opens_with_it_in_front(tmp_path):
    state = locked_lens_bench()
    placement.insert_elements(state, [fold_mirrors.make_mirror(10.0, diameter_mm=20.0)])
    data = project_to_dict(state)
    data["source_z_mm"] = 47.7  # as Rob's relay was saved
    data["source_gap_locked"] = True
    path = tmp_path / "behind.raycrafter"
    path.write_text(json.dumps(data))
    project = read_project(path)
    assert placement.source_plane_problem(project.state) is None
    assert project.state.source_z == AXIS_START_Z
    assert not project.state.source_gap_locked
    assert any("source plane" in note for note in project.notes)
