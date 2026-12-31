"""The line at the top of a tolerance report that says which light it is about."""

from types import SimpleNamespace

from raycrafter.core.beam_profile import BeamProfile
from raycrafter.core.model import OpticalModel
from raycrafter.lenscatalog.vendors import load_catalog
from raycrafter.report.tolerance_light import light_words


def _result(*wavelengths_nm):
    return SimpleNamespace(grid=SimpleNamespace(wavelengths_nm=list(wavelengths_nm)))


def test_the_beam_its_fill_and_the_wavelengths_are_said():
    model = OpticalModel(load_catalog(), empty=True)
    model.insert_scanner("CRS 8 kHz", 50.0)
    model.set_field_values(0, {"diameter_mm": 4.29})
    model.state.beam_profile = BeamProfile.GAUSSIAN
    words = light_words(_result(900.0), model.state)
    assert "Gaussian beam 4.29 mm wide at 1/e\u00b2" in words
    assert "78 % of the width of CRS 8 kHz" in words and words.endswith("900 nm")
    model.state.beam_profile = BeamProfile.UNIFORM
    assert "evenly lit beam 4.29 mm wide" in light_words(_result(900.0), model.state)


def test_without_the_design_the_wavelengths_are_said():
    assert light_words(_result(800.0, 1040.0), None) == "800, 1040 nm"


def test_a_gaussian_beam_with_a_wider_edge_is_said_at_its_own_width():
    """With no scanner the diameter is the edge's, as in the designs that the searches find."""
    model = OpticalModel(load_catalog(), empty=True)
    model.set_field_values(0, {"diameter_mm": 6.0})
    model.state.beam_profile = BeamProfile.GAUSSIAN
    model.set_gaussian_fill_factor(4.0 / 6.0)
    assert "Gaussian beam 4 mm wide at 1/e\u00b2" in light_words(_result(920.0), model.state)
