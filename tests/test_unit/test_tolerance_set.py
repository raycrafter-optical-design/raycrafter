"""A design's tolerance set: defaults, editing, project files and copies (#252)."""

import json

import pytest

from raycrafter import Bench
from raycrafter.core.project_file import (
    ProjectFileError,
    load_project,
    project_to_dict,
    save_project,
)
from raycrafter.core.state import state_from_dict, state_to_dict
from raycrafter.core.tolerance_set import DEFAULT_DECENTRE_MM, DEFAULT_TILT_DEG, ToleranceSet
from raycrafter.core.tolerances import (
    lens_tolerances,
    set_element_tolerances,
    set_tolerances,
    tolerance_set_summary,
)


def two_lens_state():
    """A Thorlabs doublet and an ideal lens, then an aperture."""
    bench = Bench(empty=True)
    bench.add_lens("AC254-100-A")
    bench.add_paraxial_lens(50.0)
    bench.add_aperture(front_z_mm=300.0, diameter_mm=5.0)
    return bench.state()


def test_each_lens_takes_the_mounting_defaults_and_its_vendors_spec():
    state = two_lens_state()
    doublet = lens_tolerances(state, 0)
    assert doublet.decentre_mm == DEFAULT_DECENTRE_MM and doublet.tilt_deg == DEFAULT_TILT_DEG
    assert doublet.focal_length_percent == 1.0 and doublet.centre_thickness_mm == 0.2
    assert doublet.wedge_deg == pytest.approx(3.0 / 60.0)
    assert "Thorlabs" in doublet.basis["focal_length_percent"]
    assert "doublet" in doublet.basis["centre_thickness_mm"]
    ideal = lens_tolerances(state, 1)
    assert ideal.centre_thickness_mm == 0.0 and ideal.wedge_deg == 0.0
    assert "assumed" in ideal.basis["focal_length_percent"]
    with pytest.raises(ValueError, match="not a lens"):
        lens_tolerances(state, 2)


def test_a_singlets_basis_says_nothing_of_doublets():
    bench = Bench(empty=True)
    bench.add_lens("LA1509-A")
    singlet = lens_tolerances(bench.state(), 0)
    assert singlet.centre_thickness_mm == 0.1
    assert all("doublet" not in text for text in singlet.basis.values())
    assert singlet.basis["centre_thickness_mm"] == "Thorlabs spec: singlet centre thickness ±0.1 mm"


def test_a_lens_may_have_its_own_tolerances_and_lose_them_again():
    state = two_lens_state()
    set_element_tolerances(state, 0, decentre_mm=0.02, wedge_deg=0.1)
    own = lens_tolerances(state, 0)
    assert own.decentre_mm == 0.02 and own.wedge_deg == 0.1 and own.tilt_deg == DEFAULT_TILT_DEG
    assert own.basis["decentre_mm"] == "set for this lens"
    set_element_tolerances(state, 0, reset=True, tilt_deg=0.2)
    again = lens_tolerances(state, 0)
    assert again.decentre_mm == DEFAULT_DECENTRE_MM and again.tilt_deg == 0.2
    with pytest.raises(ValueError, match="at least 0"):
        set_element_tolerances(state, 0, decentre_mm=-1.0)
    with pytest.raises(ValueError, match="Unknown"):
        set_element_tolerances(state, 0, roundness=1.0)


def test_the_set_checks_what_it_is_given():
    state = two_lens_state()
    set_tolerances(state, gap_mm=0.1, compensator_gaps=[0], monte_carlo_builds=20, seed=7)
    summary = tolerance_set_summary(state)
    assert summary["gap_mm"] == 0.1 and summary["compensator_gaps"] == [0]
    assert summary["monte_carlo_builds"] == 20 and summary["seed"] == 7
    assert [lens["element"] for lens in summary["lenses"]] == [0, 1]
    for bad in (
        {"compensator_gaps": [2]},  # behind the last element: the image plane's
        {"monte_carlo_builds": 0},
        {"included_tolerances": ["roundness"]},
        {"strehl_drop": 1.5},
    ):
        with pytest.raises(ValueError):
            set_tolerances(state, **bad)
    assert tolerance_set_summary(state)["compensator_gaps"] == [0]  # nothing changed


def test_a_project_file_keeps_the_tolerance_set(tmp_path):
    state = two_lens_state()
    set_tolerances(state, decentre_mm=0.03, compensator_gaps=[0], auto_pick_gap=False)
    set_element_tolerances(state, 1, focal_length_percent=0.5)
    path = tmp_path / "toleranced.raycrafter"
    save_project(state, path)
    loaded = load_project(path)
    assert tolerance_set_summary(loaded) == tolerance_set_summary(state)
    data = json.loads(path.read_text())
    assert data["tolerances"]["elements"][0]["element"] == 1
    assert data["tolerances"]["compensator_gaps"] == [0]


def test_an_older_file_takes_the_default_tolerances(tmp_path):
    data = project_to_dict(two_lens_state())
    data["format_version"] = 26
    del data["tolerances"]
    path = tmp_path / "old.raycrafter"
    path.write_text(json.dumps(data))
    assert load_project(path).tolerances == ToleranceSet()


def test_a_bad_tolerance_in_a_file_is_refused(tmp_path):
    data = project_to_dict(two_lens_state())
    data["tolerances"]["decentre_mm"] = -1
    path = tmp_path / "bad.raycrafter"
    path.write_text(json.dumps(data))
    with pytest.raises(ProjectFileError, match="decentre_mm"):
        load_project(path)


def test_copies_between_processes_keep_the_tolerance_set():
    state = two_lens_state()
    set_element_tolerances(state, 0, tilt_deg=0.3)
    copied = state_from_dict(json.loads(json.dumps(state_to_dict(state))))
    assert copied.tolerances == state.tolerances


def test_tolerances_change_no_optics_of_an_imported_design(tmp_path):
    bench = Bench(empty=True)
    bench.add_lens("AC254-100-A")
    path = tmp_path / "one.zmx"
    bench.save_zmx(path)
    imported = Bench.from_zmx(path).state()
    set_tolerances(imported, decentre_mm=0.5)
    assert imported.modified_since_import() is False
