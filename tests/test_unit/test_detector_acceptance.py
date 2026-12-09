"""A detector that takes light only up to an acceptance NA, as a fibre's face at the image does:
its rules, the light on it and the light delivered, against values worked out by hand."""

import json
import math

import pytest

from raycrafter.api import Bench
from raycrafter.core.beam_profile import set_beam_profile
from raycrafter.core.collection import OUTSIDE_DETECTOR_NA, compute_collection
from raycrafter.core.detector import changed_detector, set_detector
from raycrafter.core.light_guide import set_light_guide
from raycrafter.core.model import OpticalModel
from raycrafter.core.project_file import project_from_dict, project_to_dict
from raycrafter.core.project_upgrades import UPGRADES
from raycrafter.core.state import Detector, ObjectPoint
from tests.test_unit.test_collection import relay


def test_an_na_of_zero_is_none_and_one_out_of_range_is_refused():
    detector = changed_detector(Detector(), acceptance_na=0.22)
    assert detector.acceptance_na == 0.22 and detector.size_text == "⌀ 10 mm, NA 0.22"
    assert changed_detector(detector, diameter_mm=5.0).acceptance_na == 0.22  # kept
    assert changed_detector(detector, acceptance_na=0.0).acceptance_na is None
    for bad in (-0.1, 2.5):
        with pytest.raises(ValueError, match="acceptance NA"):
            changed_detector(detector, acceptance_na=bad)


def test_the_light_on_it_is_the_share_within_its_na():
    """The 4f relay images the axial point with magnification -1, so each ray leaves the image
    at the angle it left the object. Rays fill the pupil plane evenly (tan(theta) up to that of
    NA 0.1): within NA 0.05 is (tan(asin 0.05) / tan(asin 0.1))^2 of them."""
    state = relay()
    state.fields = [ObjectPoint(numerical_aperture=0.1)]
    model = OpticalModel()
    model.state = state
    set_detector(state, diameter_mm=5.0)
    assert model.compute_detector()[0].fraction == pytest.approx(1.0, abs=0.005)
    set_detector(state, acceptance_na=0.05)
    expected = (math.tan(math.asin(0.05)) / math.tan(math.asin(0.1))) ** 2
    assert model.compute_detector()[0].fraction == pytest.approx(expected, abs=0.01)


def test_light_delivered_to_a_fibre_counts_only_what_it_accepts():
    """A light guide (NA 0.3, even radiance) through the relay: the objective collects sin up
    to that of tan 0.2; a fibre at the image with NA 0.1 takes (0.1 / sin(atan 0.2))^2 of it."""
    state = relay()
    set_light_guide(state, diameter_mm=0.2, numerical_aperture=0.3)
    set_beam_profile(state, "uniform")
    set_detector(state, diameter_mm=5.0, acceptance_na=0.1)
    result = compute_collection(state)
    expected = (0.1 / math.sin(math.atan(0.2))) ** 2
    assert result.delivered == pytest.approx(expected, abs=0.01)
    losses = result.wavelengths[0].losses
    assert losses[OUTSIDE_DETECTOR_NA] == pytest.approx(1.0 - expected, abs=0.01)
    set_detector(state, acceptance_na=0.0)
    assert compute_collection(state).delivered == pytest.approx(1.0)


def test_a_project_keeps_the_na_and_older_files_have_none():
    state = relay()
    set_detector(state, diameter_mm=0.2, acceptance_na=0.39)
    data = json.loads(json.dumps(project_to_dict(state)))
    assert data["detector"]["acceptance_na"] == 0.39
    assert project_from_dict(data).detector.acceptance_na == 0.39
    old = {"detector": {"shape": "round", "diameter_mm": 1.0, "width_mm": 1.0, "height_mm": 1.0}}
    assert UPGRADES[33](old)["detector"]["acceptance_na"] is None
    assert UPGRADES[33]({"detector": None})["detector"] is None


def test_a_script_and_an_agent_set_it():
    bench = Bench()
    info = bench.set_detector(diameter_mm=0.2, acceptance_na=0.22)
    assert info.acceptance_na == 0.22
    assert bench._call("get_design")["detector"]["acceptance_na"] == 0.22
    assert bench.set_detector(acceptance_na=0).acceptance_na is None
