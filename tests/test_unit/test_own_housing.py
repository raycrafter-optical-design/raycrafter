"""A detector of the user's own with a housing (#593): on the bench, in a file, and in the light
collection search's form and scene."""

from __future__ import annotations

import copy
import json
from dataclasses import replace

import numpy as np
import pytest

from raycrafter import Bench
from raycrafter.core import collection_adapter
from raycrafter.core.collection_scene import (
    ceiling,
    detector_array,
    scene_from_plain,
    scene_to_plain,
)
from raycrafter.core.detector import changed_detector, set_detector
from raycrafter.core.detector_parts import (
    check_housing,
    clears_housing,
    housing_from_plain,
    own_detector,
    own_plain,
    part_of,
)
from raycrafter.core.model import OpticalModel
from raycrafter.core.project_file import project_from_dict, project_to_dict
from raycrafter.core.state import (
    Detector,
    DetectorHousing,
    HousingOpening,
    OpticalState,
    detector_from_dict,
)

NAMED = changed_detector(Detector(), part_number="PMT5101/M")


def narrowed(diameter_mm: float = 4.0) -> Detector:
    """The PMT with its last opening made this wide."""
    own = own_detector(NAMED)
    first, second, last = own.housing.openings
    openings = (first, second, replace(last, diameter_mm=diameter_mm))
    return replace(own, housing=replace(own.housing, openings=openings))


def test_ones_own_clips_as_the_makers_until_a_size_is_changed():
    own, state = own_detector(NAMED), OpticalState(image_z=100.0)
    assert own.part_number is None and part_of(own).openings == part_of(NAMED).openings
    x = np.linspace(-2.4, 2.4, 9)
    slopes = np.array([np.full(9, 0.5), np.zeros(9), np.full(9, np.sqrt(0.75))])

    def passed(detector):
        state.detector = detector
        return clears_housing(state, x, np.zeros(9), slopes)

    np.testing.assert_array_equal(passed(own), passed(NAMED))
    assert passed(narrowed()).sum() < passed(NAMED).sum()


def test_its_name_and_housing_are_kept_apart_from_a_makers():
    state = OpticalState(detector=narrowed())
    assert state.detector.name == "Custom detector"
    set_detector(state, label=" My PMT ", diameter_mm=4.5)
    assert state.detector.size_text == "My PMT, Ø4.5 mm"
    with pytest.raises(ValueError, match="its own housing"):
        changed_detector(NAMED, label="mine")
    named = set_detector(state, part_number="PDA45")
    assert named.housing is None and named.label == ""


@pytest.mark.parametrize(
    ("openings", "why"),
    [
        ([(0.0, 9.0, 5.0)], "behind the active area"),
        ([(0.0, 2.0, 50.0)], "no wider than the front"),
        ([(0.0, 2.0, 5.0), (1.0, 3.0, 4.0)], "at or behind 2 mm"),
        ([(0.0, float("nan"), 5.0)], "must be a number"),
    ],
)
def test_a_housing_that_cannot_be_is_refused(openings, why):
    housing = DetectorHousing(8.0, 40.0, tuple(HousingOpening(*each) for each in openings))
    with pytest.raises(ValueError, match=why):
        check_housing(housing)
    with pytest.raises(ValueError, match="needs active_depth_mm"):
        housing_from_plain({"openings": []})


def test_a_project_and_a_worker_keep_it():
    state = OpticalState(detector=replace(narrowed(), label="My PMT"))
    plain = json.loads(json.dumps(project_to_dict(state)))
    assert project_from_dict(plain).detector == state.detector
    assert detector_from_dict(json.loads(json.dumps(own_plain(narrowed())))) == narrowed()


def test_a_script_gives_one():
    bench = Bench()
    housing = {
        "active_depth_mm": 5.0,
        "front_width_mm": 20.0,
        "openings": [{"from_mm": 0.0, "to_mm": 4.0, "diameter_mm": 8.0}],
    }
    found = bench.set_detector(diameter_mm=3.0, housing=housing, name="My diode")
    assert found.name == "My diode" and found.housing == housing and found.housing_front_mm == 5.0


def test_the_search_is_given_ones_own_and_takes_it_as_the_makers():
    form = collection_adapter.joined_form()
    values = form.starting_values()
    named = collection_adapter.scene_of(values)
    own = collection_adapter.scene_of({**values, "detector": "own"})  # nothing changed yet
    for ours, theirs in zip(
        detector_array(own.detector, (520.0,)),
        detector_array(named.detector, (520.0,)),
        strict=True,
    ):
        np.testing.assert_array_equal(ours, theirs)
    changed = {**values, "detector": "own", "own": json.loads(json.dumps(own_plain(narrowed(2.0))))}
    scene = collection_adapter.scene_of(changed)
    assert scene_from_plain(json.loads(json.dumps(scene_to_plain(scene)))) == scene
    assert len({scene, own, named}) == 3  # the search keeps scenes in a set
    assert form.problem(changed) == ("", "") and "own detector" in form.asked(changed)
    assert ceiling(collection_adapter.scene_of(changed)) < ceiling(
        collection_adapter.scene_of({**changed, "own": own_plain(NAMED)})
    )


def test_undo_and_a_copy_keep_it():
    model = OpticalModel()
    model.state.detector = replace(narrowed(), label="My PMT")
    model.record_undo_step()
    before, copied = model.state.detector, copy.deepcopy(model.state)
    model.set_detector(diameter_mm=2.0)
    model.record_undo_step()
    assert model.state.detector.housing == before.housing
    assert copied.detector == before != model.state.detector
    assert model.undo() and model.state.detector == before
    assert model.redo() and model.state.detector.diameter_mm == 2.0
