"""The two-photon spot (#595) in scripts, for agents and in the report."""

import pytest

from raycrafter import Bench
from raycrafter.control.tools import DesignTools
from raycrafter.core.model import OpticalModel
from raycrafter.report.figures import draw_named_plot
from raycrafter.report.report_cards import two_photon_cards


def ideal_model(wavelength_nm: float = 920.0) -> OpticalModel:
    model = OpticalModel(empty=True)
    model.insert_element(model.make_paraxial_lens(10.0))
    model.set_field_value(0, "diameter_mm", 8.0)
    model.set_field_wavelengths([wavelength_nm])
    model.autofocus()
    return model


def test_a_bench_an_agent_and_the_model_give_the_same_spot():
    model = ideal_model()
    spot = model.compute_two_photon_spot()
    answer = DesignTools(model).get_two_photon_spot(across_scan=True)
    assert answer["width_um"] == pytest.approx(spot.width_um, abs=1e-4)
    assert answer["filled_width_um"] == [None] * 3  # an ideal lens states no NA
    assert answer["note"] == "" and "ideal lens" in answer["included"]
    assert answer["scan"]["width_um"]["z"][0] == pytest.approx(spot.width_um[2], rel=1e-3)
    assert answer["scan"]["signal"][0] == 1.0

    bench = Bench()
    bench.autofocus()
    assert "700 nm" in bench.two_photon_spot().unavailable_reason
    assert "700 nm" in bench.two_photon_scan().unavailable_reason


def test_without_a_spot_an_agent_gets_the_reason_and_no_numbers():
    answer = DesignTools(ideal_model(550.0)).get_two_photon_spot(across_scan=True)
    assert answer["width_um"] == [None] * 3
    assert "700 nm" in answer["note"] and "700 nm" in answer["scan"]["note"]


def test_the_report_has_the_spot_only_for_long_wavelengths():
    (card,) = two_photon_cards(ideal_model())  # one beam: no scan
    assert "Two-photon spot" in card and "FWHM" in card and "in x, y and z" in card
    assert two_photon_cards(ideal_model(550.0)) == []


def test_the_picture_stands_upright_with_its_widths_written_beside_it():
    figure = draw_named_plot(ideal_model().state, "two_photon")
    face_on, side_on = figure.axes
    assert side_on.get_position().height > 1.5 * side_on.get_position().width
    assert face_on.get_position().y1 == pytest.approx(side_on.get_position().y1)
    assert side_on.yaxis_inverted() and not face_on.yaxis_inverted()  # the light from above
    assert any(text.get_text().startswith("FWHM") for text in figure.texts)


@pytest.mark.parametrize("kind, panels", [("two_photon", 2), ("two_photon_scan", 3)])
def test_the_plots_can_be_asked_for_by_name(kind, panels):
    assert len(draw_named_plot(ideal_model().state, kind).axes) == panels
    assert len(draw_named_plot(ideal_model(550.0).state, kind).axes) == 1  # the reason alone
