"""The fingerprint that says whether a result still belongs to a design (#593)."""

import copy
import json
from dataclasses import replace

import pytest

from raycrafter import Bench
from raycrafter.core import assemblies, gaps
from raycrafter.core.design_fingerprint import design_fingerprint
from raycrafter.core.design_request import RELAY, DesignRequest
from raycrafter.core.fold_mirrors import make_mirror
from raycrafter.core.gap_search import apply_optimised_gaps, optimise_gaps
from raycrafter.core.placement import make_lens, make_paraxial_lens
from raycrafter.core.state import (
    ColourRule,
    Detector,
    ObjectPoint,
    OpticalState,
    PlacedAperture,
    state_from_dict,
    state_to_dict,
)
from raycrafter.lenscatalog import thorlabs
from tests.return_pass_benches import double_pass_bench


def relay() -> OpticalState:
    """An object point, a doublet, a fold, an iris and an ideal lens."""
    entries = thorlabs.load_lenses()
    entries = entries.values() if isinstance(entries, dict) else entries
    doublet = next(each for each in entries if each.part_number == "AC254-050-A")
    iris = PlacedAperture(z=150.0, diameter_mm=20.0, is_stop=True)
    return OpticalState(
        elements=[
            make_lens(doublet, 45.0),
            make_mirror(100.0),
            iris,
            make_paraxial_lens(100.0, 170.0, 50.0),
        ],
        fields=[ObjectPoint(numerical_aperture=0.05), ObjectPoint(1.0, numerical_aperture=0.05)],
        image_z=280.0,
        source_z=0.0,
    )


def _element(number, **changes):
    def change(state):
        state.elements[number] = replace(state.elements[number], **changes)

    return change


def _field(**changes):
    def change(state):
        state.fields[1] = replace(state.fields[1], **changes)

    return change


def _state(**changes):
    def change(state):
        for name, value in changes.items():
            assert hasattr(state, name)
            setattr(state, name, value)

    return change


def _other_glass(state):
    state.elements[0].surfaces[0] = replace(state.elements[0].surfaces[0], radius=30.0)


MATTERS = {
    "another focal length": _element(3, paraxial_focal_length_mm=101.0),
    "a lens turned round": _element(0, flipped=True),
    "a curvature": _other_glass,
    "a lens tilted": _element(0, tilt_x_deg=1.0),
    "a lens gone": lambda state: state.elements.pop(0),
    "the mirror's size": _element(1, width_mm=20.0),
    "the mirror's angle": _element(1, incidence_deg=30.0),
    "the iris": _element(2, diameter_mm=10.0),
    "the stop": _element(2, is_stop=False),
    "the medium": _element(0, medium_after="water"),
    "a field's height": _field(height_y_mm=1.5),
    "a field's NA": _field(numerical_aperture=0.06),
    "a wavelength": _field(wavelength_nm=600.0),
    "a field gone": lambda state: state.fields.pop(),
    "the image plane": _state(image_z=281.0),
    "the image surface": _state(image_tangential_radius_mm=-50.0),
    "the source plane": _state(source_z=-1.0),
    "a gap": lambda state: gaps.set_gap(state, 0, 60.0),
}

DOES_NOT_MATTER = {
    "a name": _element(0, label="collector"),
    "the back aperture": _element(3, is_back_aperture=True),
    "a field's colour": _field(colour="#ff0000"),
    "the colour rule": _state(colour_rule=ColourRule.ANGLE),
    "the field that is selected": _state(selected_field_index=1),
    "the rays drawn": _state(rays_per_field=5),
    "the detector": _state(detector=Detector()),
    "an assembly": lambda state: assemblies.make_assembly(state, 2, 3),
    "a gap locked": lambda state: gaps.set_gap_locked(state, 0, True),
    "nothing at all": lambda state: None,
    "a lens moved away and back": lambda state: (
        gaps.set_gap(state, 0, 60.123),
        gaps.set_gap(state, 0, gaps.air_gaps(relay())[0].width_mm),
    ),
}


@pytest.mark.parametrize("name", MATTERS)
def test_what_changes_the_light_changes_the_fingerprint(name):
    state = relay()
    before = design_fingerprint(state)
    MATTERS[name](state)
    assert design_fingerprint(state) != before


@pytest.mark.parametrize("name", DOES_NOT_MATTER)
def test_what_changes_no_light_does_not(name):
    state = relay()
    before = design_fingerprint(state)
    DOES_NOT_MATTER[name](state)
    assert design_fingerprint(state) == before


def test_it_is_the_same_after_a_trip_through_json():
    """As a design goes to the worker process, and to a script from the window."""
    for state in (relay(), double_pass_bench().model.state):
        sent = state_from_dict(json.loads(json.dumps(state_to_dict(state))))
        assert design_fingerprint(sent) == design_fingerprint(state)


def test_the_rule_of_a_return_pass_counts():
    """The gaps of the way back follow the first pass's only while the rule is there."""
    state = double_pass_bench().model.state
    before = design_fingerprint(state)
    state.return_passes = []
    assert design_fingerprint(state) != before


def test_a_result_is_refused_after_a_change_that_leaves_every_gap_as_it_was():
    """Only the gaps were compared at first: a result for another wavelength was then set."""
    state = OpticalState(
        elements=[make_paraxial_lens(50.0, 40.0, 50.0), make_paraxial_lens(100.0, 120.0, 50.0)],
        fields=[ObjectPoint(numerical_aperture=0.05)],
        image_z=300.0,
        source_z=0.0,
    )
    request = DesignRequest(RELAY, (0, 1), 2.0)
    result = optimise_gaps(state, request)
    assert result.improved
    changed = copy.deepcopy(state)
    changed.elements[1] = make_paraxial_lens(120.0, changed.elements[1].z, 50.0)
    as_it_was = copy.deepcopy(changed)
    with pytest.raises(ValueError, match="has changed since"):
        apply_optimised_gaps(changed, request, result.changes, result.design)
    assert changed == as_it_was
    state.elements[0].label = "first"
    apply_optimised_gaps(state, request, result.changes, result.design)
    assert gaps.air_gaps(state)[0].width_mm == pytest.approx(result.changes[0].after_mm)


def test_a_script_does_not_set_gaps_in_a_design_that_changed_during_the_search():
    bench = Bench(empty=True)
    for focal_length_mm in (50.0, 150.0):
        bench.add_paraxial_lens(focal_length_mm)
    first_gap_mm = bench.elements[0].gap_after_mm

    def change(fraction: float, _text: str) -> None:
        if fraction == 1.0:
            bench.add_paraxial_lens(75.0)

    with pytest.raises(ValueError, match="has changed since"):
        bench.optimise_gaps("expand", [0], 3.0, progress=change)
    assert bench.elements[0].gap_after_mm == first_gap_mm
