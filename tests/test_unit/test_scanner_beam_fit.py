"""Placing a catalogue scanner makes the beams as wide as it is rated for (Rob, 261220)."""

import dataclasses

import pytest

from raycrafter.core.model import OpticalModel
from raycrafter.core.state import BeamField


def beam_widths_mm(model: OpticalModel) -> set[float]:
    return {light.diameter_mm for light in model.state.fields if isinstance(light, BeamField)}


def model_with_beams_mm(diameter_mm: float) -> OpticalModel:
    model = OpticalModel()
    while model.state.elements:
        model.delete_element(0)
    state = model.state
    state.fields = [dataclasses.replace(light, diameter_mm=diameter_mm) for light in state.fields]
    return model


@pytest.mark.parametrize("start_mm", [40.0, 2.0])
def test_a_placed_scanner_sets_the_beam_to_its_rated_width(start_mm):
    model = model_with_beams_mm(start_mm)  # a fat beam is narrowed, a thin one widened
    model.insert_scanner("GVS002", 20.0)
    assert beam_widths_mm(model) == {5.7}  # what it passes at the default +/-5 deg


def test_the_width_may_be_changed_afterwards_and_stays():
    model = model_with_beams_mm(40.0)
    model.insert_scanner("GVS002", 20.0)
    model.set_all_fields("diameter_mm", 4.0)
    model.insert_elements([model.make_paraxial_lens(50.0, z=150.0)])  # not a scanner
    assert beam_widths_mm(model) == {4.0}


def test_two_scanners_in_front_of_any_lens_take_the_smaller_rating():
    model = model_with_beams_mm(40.0)
    model.insert_scanner("QS10X-AG", 20.0)
    model.insert_scanner("GVS001", 60.0)
    assert beam_widths_mm(model) == {6.6}  # the GVS001's; the QS10X-AG passes 13.5 mm


def test_a_scanner_behind_a_lens_leaves_the_beam_alone():
    model = model_with_beams_mm(40.0)
    model.insert_elements([model.make_paraxial_lens(50.0, z=20.0)])
    model.insert_scanner("GVS002", 60.0)
    assert beam_widths_mm(model) == {40.0}
