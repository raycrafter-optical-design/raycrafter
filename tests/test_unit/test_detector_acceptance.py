"""A detector that takes light only up to an acceptance NA, as a fibre's face at the image does:
its rules, the light on it and the light delivered, against values worked out by hand."""

import json
import math

import numpy as np
import pytest

from raycrafter.api import Bench
from raycrafter.core.beam_profile import set_beam_profile
from raycrafter.core.collection import OUTSIDE_DETECTOR_NA, compute_collection
from raycrafter.core.detector import accepted, changed_detector, set_detector, within_acceptance
from raycrafter.core.light_guide import set_light_guide
from raycrafter.core.model import OpticalModel
from raycrafter.core.phantom_footprint import _delivered
from raycrafter.core.project_file import ProjectFileError, project_from_dict, project_to_dict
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


def test_a_project_keeps_the_na():
    state = relay()
    set_detector(state, diameter_mm=0.2, acceptance_na=0.39)
    data = json.loads(json.dumps(project_to_dict(state)))
    assert data["detector"]["acceptance_na"] == 0.39
    assert project_from_dict(data).detector.acceptance_na == 0.39


def test_a_script_and_an_agent_set_it():
    bench = Bench()
    info = bench.set_detector(diameter_mm=0.2, acceptance_na=0.22)
    assert info.acceptance_na == 0.22
    assert bench._call("get_design")["detector"]["acceptance_na"] == 0.22
    assert bench.set_detector(acceptance_na=0).acceptance_na is None


# ---------------------------------------------------------------- the half-angle (#27)


def test_a_half_angle_takes_a_ray_at_21_degrees_and_not_one_at_23():
    detector = changed_detector(Detector(), acceptance_half_angle_deg=22.0)
    assert detector.size_text == "⌀ 10 mm, ±22°"
    angles = np.radians([0.0, 21.0, 23.0, 90.0, 120.0])  # to the normal (+z)
    on_axis = np.zeros(angles.size)
    taken = accepted(detector, on_axis, on_axis, np.cos(angles), 1.0)
    assert taken.tolist() == [True, True, False, False, False]
    # The angle is geometric: the medium's index makes no difference.
    assert accepted(detector, on_axis, on_axis, np.cos(angles), 1.33).tolist() == taken.tolist()
    # Off the active area it still fails, whatever the angle.
    assert not accepted(detector, np.array([6.0]), np.array([0.0]), np.array([1.0]), 1.0)[0]


def test_no_half_angle_changes_nothing_and_bad_ones_are_refused():
    assert Detector().acceptance_half_angle_deg is None
    assert within_acceptance(Detector(), np.array([-1.0, 0.0, 0.3]), 1.0).all()
    kept = changed_detector(Detector(acceptance_half_angle_deg=11.0), diameter_mm=5.0)
    assert kept.acceptance_half_angle_deg == 11.0
    assert changed_detector(kept, acceptance_half_angle_deg=0.0).acceptance_half_angle_deg is None
    assert changed_detector(Detector(), acceptance_half_angle_deg=90.0).acceptance_half_angle_deg
    for bad in (-1.0, 90.5, float("nan")):
        with pytest.raises(ValueError, match="half-angle"):
            changed_detector(Detector(), acceptance_half_angle_deg=bad)


def test_the_light_on_it_is_the_share_within_its_half_angle():
    """As the NA test: the relay keeps each ray's angle, the pupil is filled evenly in tan(theta)
    up to that of NA 0.1, so within 3 degrees is (tan 3 deg / tan(asin 0.1))^2 of the light."""
    state = relay()
    state.fields = [ObjectPoint(numerical_aperture=0.1)]
    model = OpticalModel()
    model.state = state
    set_detector(state, diameter_mm=5.0)
    unlimited = model.compute_detector()[0].fraction
    assert unlimited == pytest.approx(1.0, abs=0.005)
    set_detector(state, acceptance_half_angle_deg=3.0)
    expected = (math.tan(math.radians(3.0)) / math.tan(math.asin(0.1))) ** 2
    assert model.compute_detector()[0].fraction == pytest.approx(expected, abs=0.01)
    set_detector(state, acceptance_half_angle_deg=0.0)
    assert model.compute_detector()[0].fraction == unlimited


def test_light_delivered_counts_only_what_the_half_angle_accepts():
    """As the fibre test, with the half-angle: the light guide's rays leave the objective up to
    atan(0.2) in sine terms, evenly in sin; a 3 degree limit takes (sin 3 deg / sin(atan 0.2))^2."""
    state = relay()
    set_light_guide(state, diameter_mm=0.2, numerical_aperture=0.3)
    set_beam_profile(state, "uniform")
    set_detector(state, diameter_mm=5.0, acceptance_half_angle_deg=3.0)
    result = compute_collection(state)
    expected = (math.sin(math.radians(3.0)) / math.sin(math.atan(0.2))) ** 2
    assert result.delivered == pytest.approx(expected, abs=0.01)
    assert result.wavelengths[0].losses[OUTSIDE_DETECTOR_NA] == pytest.approx(
        1.0 - expected, abs=0.01
    )
    set_detector(state, acceptance_half_angle_deg=0.0)
    assert compute_collection(state).delivered == pytest.approx(1.0)


def test_the_phantom_footprint_count_uses_the_half_angle():
    state = relay()
    set_detector(state, diameter_mm=5.0, acceptance_half_angle_deg=22.0)
    direction_z = np.cos(np.radians([21.0, 23.0]))
    delivered = _delivered(state, np.zeros(2), np.zeros(2), direction_z, 520.0)
    assert delivered.tolist() == [True, False]


def test_a_project_keeps_the_half_angle_and_an_older_file_loads_with_none():
    state = relay()
    set_detector(state, diameter_mm=0.2, acceptance_half_angle_deg=22.0)
    data = json.loads(json.dumps(project_to_dict(state)))
    assert data["detector"]["acceptance_half_angle_deg"] == 22.0
    assert project_from_dict(data).detector.acceptance_half_angle_deg == 22.0
    del data["detector"]["acceptance_half_angle_deg"]  # written before the key existed
    assert project_from_dict(data).detector.acceptance_half_angle_deg is None
    data["detector"]["acceptance_half_angle_deg"] = 120.0
    with pytest.raises(ProjectFileError, match="half-angle"):
        project_from_dict(data)


def test_a_script_sets_the_half_angle():
    bench = Bench()
    info = bench.set_detector(diameter_mm=0.2, acceptance_half_angle_deg=22)
    assert info.acceptance_half_angle_deg == 22.0
    assert bench._call("get_design")["detector"]["acceptance_half_angle_deg"] == 22.0
    assert bench.set_detector(acceptance_half_angle_deg=0).acceptance_half_angle_deg is None
