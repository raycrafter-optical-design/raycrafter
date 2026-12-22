"""A telescope's fields: on the axis and at the edge of what is seen (#459)."""

from __future__ import annotations

import math

import pytest

from raycrafter.core import eyepieces, instruments, telescope_fields
from raycrafter.core.model import OpticalModel
from raycrafter.core.state import BeamField

PLOSSL_25 = {"eyepiece": "plossl", "eyepiece_focal_length_mm": 25.0}


def telescope(kind_name: str, inputs: dict | None = None) -> OpticalModel:
    """A new design (three wavelengths on the axis) with this telescope on it."""
    model = OpticalModel()
    model.add_instrument(kind_name, inputs)
    return model


def instrument_index(model: OpticalModel) -> int:
    """The index of the instrument's first element."""
    state = model.state
    return next(
        index
        for index in range(len(state.elements))
        if instruments.instrument_id(state, index) is not None
    )


def angles_deg(model: OpticalModel) -> list[float]:
    return [light.angle_deg for light in model.state.fields]


@pytest.mark.parametrize("kind_name", ["newtonian", "refractor", "sct", "hubble"])
@pytest.mark.parametrize("inputs", [None, PLOSSL_25])
def test_a_telescope_opens_with_the_axis_and_its_edge_at_every_wavelength(kind_name, inputs):
    wavelengths_nm = [light.wavelength_nm for light in OpticalModel().state.fields]
    model = telescope(kind_name, inputs)
    kind = instruments.kind_of(kind_name)
    edge_deg = telescope_fields.edge_field_deg(kind, kind.checked_inputs(inputs or {}))
    assert edge_deg > 0
    expected = [(0.0, wavelength) for wavelength in wavelengths_nm] + [
        (edge_deg, wavelength) for wavelength in wavelengths_nm
    ]
    assert [(light.angle_deg, light.wavelength_nm) for light in model.state.fields] == expected
    assert model.state.fields_fill_stop  # both fill the telescope's aperture
    # The edge beam is not clipped by the telescope or its eyepiece.
    results = instruments.instrument_results(model.state, instrument_index(model))
    assert not [result for result in results if result.warning and "clip" in result.text()]


def test_the_edge_of_a_refractor_s_focal_plane_is_the_barrel_s_field_stop():
    model = telescope("refractor")
    scope = refractor_optics(model)
    barrel_stop_mm = eyepieces.BARREL_FIELD_STOPS_MM["1.25 inch"]
    expected = math.degrees(math.atan(0.5 * barrel_stop_mm / scope.focal_length_mm))
    assert max(angles_deg(model)) == pytest.approx(expected)


def test_the_edge_through_an_eyepiece_is_half_its_true_field():
    model = telescope("refractor", PLOSSL_25)
    results = instruments.instrument_results(model.state, instrument_index(model))
    true_field_deg = next(result.value for result in results if result.name == "true_field_deg")
    # Half the true field is the angle of half the field stop, not half the angle.
    scope = refractor_optics(model)
    half_stop_mm = scope.focal_length_mm * math.tan(math.radians(true_field_deg / 2))
    assert max(angles_deg(model)) == pytest.approx(
        math.degrees(math.atan(half_stop_mm / scope.focal_length_mm))
    )


def test_the_edge_goes_no_further_than_the_field_the_telescope_lights():
    """The default Newtonian lights 12.7 mm; a 25 mm Plössl's field stop is wider."""
    model = telescope("newtonian", PLOSSL_25)
    inputs = instruments.instrument_of(model.state, instrument_index(model)).inputs
    scope = instruments.kind_of("newtonian").telescope_optics(inputs)
    assert eyepieces.visible_field_stop_mm(inputs) > scope.lit_field_mm
    expected = math.degrees(math.atan(0.5 * scope.lit_field_mm / scope.focal_length_mm))
    assert max(angles_deg(model)) == pytest.approx(expected)


def test_an_sct_that_lights_no_field_has_the_axis_alone():
    model = telescope("sct", {"field_mm": 0.0})
    assert set(angles_deg(model)) == {0.0}


def test_a_new_eyepiece_moves_the_edge_and_replaces_the_user_s_fields():
    model = telescope("refractor", PLOSSL_25)
    index = instrument_index(model)
    model.add_field()  # a field of the user's, which the rebuild replaces (Rob, 2026-12-19)
    model.record_undo_step()
    model.set_instrument_inputs(index, {"eyepiece_focal_length_mm": 10.0})
    model.record_undo_step()
    inputs = instruments.instrument_of(model.state, index).inputs
    edge_deg = telescope_fields.edge_field_deg(instruments.kind_of("refractor"), inputs)
    assert sorted(set(angles_deg(model))) == [0.0, edge_deg]
    assert len(model.state.fields) == 6
    model.undo()  # one undo step brings back the fields as they were
    assert len(model.state.fields) == 7


def test_the_selected_wavelength_stays_selected_on_the_axis():
    model = OpticalModel()
    model.select_field(0)
    model.add_instrument("refractor")
    assert model.state.selected_field_index == 0
    model = OpticalModel()
    model.select_field(len(model.state.fields) - 1)
    model.add_instrument("refractor")
    selected = model.state.selected_field
    assert selected.angle_deg == 0.0
    assert selected.wavelength_nm == OpticalModel().state.fields[-1].wavelength_nm


def test_an_instrument_that_is_no_telescope_leaves_the_fields_alone():
    model = OpticalModel()
    model.add_field()
    model.set_field_value(len(model.state.fields) - 1, "angle_deg", 1.0)
    before = list(model.state.fields)
    model.add_instrument("relay_4f")
    assert model.state.fields == before


def test_object_points_are_left_alone():
    model = OpticalModel()
    model.set_finite_object(True)
    before = list(model.state.fields)
    model.add_instrument("refractor")
    assert model.state.fields == before
    assert not any(isinstance(light, BeamField) for light in model.state.fields)


def refractor_optics(model: OpticalModel):
    inputs = instruments.instrument_of(model.state, instrument_index(model)).inputs
    return instruments.kind_of("refractor").telescope_optics(inputs)
