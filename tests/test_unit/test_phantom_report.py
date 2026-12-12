"""The report's tissue phantom card, tiles and plots (``report.phantom_report``, #334 #336), on
the phantom relay example."""

import math
from dataclasses import replace

import numpy as np
import pytest

from raycrafter.core import examples
from raycrafter.core.model import OpticalModel
from raycrafter.core.scattered_collection import OBA, OFA
from raycrafter.report import phantom_report
from raycrafter.report.html_report import build_report_html
from raycrafter.report.ray_diagram_figures import fitted_z_range


@pytest.fixture(scope="module")
def relay_light():
    state = examples.phantom_relay()
    return state, phantom_report.phantom_result(state)


def test_ballistic_and_scattered_shares_add_to_one(relay_light):
    _state, result = relay_light
    kinds = result.depths[0].by_kind
    assert kinds["ballistic"].share_of_oba + kinds["scattered"].share_of_oba == pytest.approx(1.0)
    assert result.depths[0].escape["ballistic_of_oba"] == pytest.approx(
        kinds["ballistic"].share_of_oba
    )


def test_the_kinds_survival_weighted_by_share_is_the_all_collected_line(relay_light):
    _state, result = relay_light
    depth = result.depths[0]
    kinds = depth.by_kind
    for position, place in enumerate(depth.places):
        if place.place == OFA:
            continue
        combined = sum(kind.share_of_oba * kind.survival[position] for kind in kinds.values())
        assert combined == pytest.approx(
            place.fraction_of_oba, abs=1e-9
        )  # both pool the replicates


def test_no_share_of_the_collected_light_before_the_objective_back(relay_light):
    _state, result = relay_light
    places = {place.place: place for place in result.depths[0].places}
    assert math.isnan(places[OFA].fraction_of_oba)
    assert places[OBA].fraction_of_oba == pytest.approx(1.0)
    assert all(
        place.fraction_of_oba <= 1.0 + 1e-9
        for place in result.depths[0].places
        if math.isfinite(place.fraction_of_oba)
    )
    assert "%" in phantom_report.phantom_card(result)["body"]


def test_the_ballistic_share_has_a_standard_error(relay_light):
    _state, result = relay_light
    error = result.depths[0].escape["ballistic_of_oba_standard_error"]
    assert 0.0 < error < result.depths[0].escape["ballistic_of_oba"]


def test_a_best_focus_is_inside_the_planes_tried(relay_light):
    _state, result = relay_light
    for kind in result.depths[0].by_kind.values():
        if math.isfinite(kind.best_defocus_mm):
            assert kind.defocus_mm[0] < kind.best_defocus_mm < kind.defocus_mm[-1]


def test_the_report_has_the_phantom_cards(relay_light):
    state, _result = relay_light
    model = OpticalModel()
    model.state = state
    page = build_report_html(model)
    for key in (
        "phantom",
        "phantom-loss",
        "phantom-angle",
        "phantom-focus",
        "phantom-radius",
        "phantom-detector",
    ):
        assert f'data-card="{key}"' in page
    assert "Scattered light on the image plane" in page  # the relay has no detector


def test_a_phantom_the_design_cannot_follow_says_so():
    state = examples.phantom_relay()
    state = replace(state, elements=[])  # no lens: nothing to collect the light
    result = phantom_report.phantom_result(state)
    assert not phantom_report.usable(result)
    card = phantom_report.unavailable_card(result)
    assert "cannot be followed" in card["body"]


def test_no_phantom_no_phantom_light():
    assert phantom_report.phantom_result(examples.basic_microscope()) is None


@pytest.mark.parametrize("name", ["basic_microscope", "galilean_beam_expander"])
def test_the_fitted_range_starts_no_earlier_than_the_design_without_a_phantom(name):
    state = getattr(examples, name)()
    z_range = (min(state.source_z, 0.0) - 50.0, state.image_z + 50.0)
    start, end = fitted_z_range(state, z_range)
    first = min([state.source_z] + [element.z for element in state.elements])
    assert z_range[0] <= start < first
    assert end <= z_range[1]


def test_the_fitted_range_takes_in_the_phantoms_box(relay_light):
    state, _result = relay_light
    start, _end = fitted_z_range(state, (state.source_z, state.image_z))
    assert start < state.source_z - state.tissue_phantom.box_mm[2]
    assert np.isfinite(start)


def test_the_focus_card_says_what_it_measures_and_no_longer_the_emitters_size(relay_light):
    _state, result = relay_light
    cards = {card["key"]: card for card in phantom_report.comparison_cards(result)}
    subtitle = cards["phantom-focus"]["subtitle_html"]
    assert "ideal image of each photon" in subtitle and "includes the" not in subtitle
    assert "best focus: ballistic at" in subtitle
    assert (
        "of the photons the objective collects, from its back aperture on"
        in (cards["phantom-loss"]["subtitle_html"])
    )


def test_the_angle_histograms_are_shares_of_each_kind_on_shared_bins(relay_light):
    _state, result = relay_light
    kinds = result.depths[0].by_kind
    assert np.array_equal(kinds["ballistic"].angle_edges_deg, kinds["scattered"].angle_edges_deg)
    for kind in kinds.values():
        assert 0.9 < kind.angle_share.sum() <= 1.0 + 1e-9  # the 99th percentile edge cuts few
    assert kinds["ballistic"].angle_share.argmax() < kinds["scattered"].angle_share.size


def test_the_density_card_draws_the_photons_on_the_detector_and_gives_the_ballistic_share():
    from raycrafter.core.detector import set_detector

    state = examples.phantom_relay()
    set_detector(state, diameter_mm=6.0)
    result = phantom_report.phantom_result(state)
    cards = {card["key"]: card for card in phantom_report.comparison_cards(result, state)}
    card = cards["phantom-detector"]
    assert card["title"] == "Scattered light on the detector"
    assert "of emitted photons reach the detector" in card["subtitle_html"]
    assert "ballistic" in card["subtitle_html"] and "<svg" in card["body"]
    share = phantom_report.ballistic_share_at(result)
    assert 0.0 < share < 1.0
    # Without the design the other cards are there and this one is not
    assert "phantom-detector" not in {c["key"] for c in phantom_report.comparison_cards(result)}
    model = OpticalModel()
    model.state = state
    page = build_report_html(model)
    assert 'data-card="phantom-detector"' in page and 'data-card="detector"' not in page


def test_the_card_has_the_specification_and_where_the_light_goes(relay_light):
    _state, result = relay_light
    body = phantom_report.phantom_card(result)["body"]
    for text in (
        "Absorption length",
        "Emitter",
        "Leave the tissue top, of emitted",
        "Enter the objective (OFA), of emitted",
        "Ballistic, of the light reaching the image plane",
    ):
        assert text in body
    assert "OFA), of emitted / of collected" not in body  # no share of the collected light there
