"""The top of the design report: key numbers and indicators that state their thresholds (stage 3)."""

import re
from types import SimpleNamespace

import numpy as np
import pytest

from raycrafter import Bench
from raycrafter.core import OpticalModel
from raycrafter.report import build_report_html, report_header
from raycrafter.report.report_header import BEYOND, NEAR, UNASSESSED, WITHIN


def report_of_example(name: str) -> str:
    bench = Bench()
    bench.new_design(discard_unsaved=True, example=name)
    model = OpticalModel(catalog=bench._catalog, add_default_lens=False)
    model.state = bench._state()
    return build_report_html(model)


def sweep(strehl, angles=(0.0, 2.0), unavailable=""):
    return SimpleNamespace(
        strehl=np.array([strehl]), angles_deg=np.array(angles), unavailable_reason=unavailable
    )


def test_grading_uses_the_thresholds_in_the_right_direction():
    assert report_header.grade(0.5, (1.0, 3.0), False) == WITHIN
    assert report_header.grade(2.0, (1.0, 3.0), False) == NEAR
    assert report_header.grade(5.0, (1.0, 3.0), False) == BEYOND
    assert report_header.grade(0.85, (0.8, 0.5), True) == WITHIN
    assert report_header.grade(0.6, (0.8, 0.5), True) == NEAR
    assert report_header.grade(0.3, (0.8, 0.5), True) == BEYOND


def test_the_strehl_indicator_names_the_number_the_angle_and_the_rule():
    below = report_header.strehl_indicator(sweep([0.95, 0.62]))
    assert below.status == NEAR
    assert "0.62" in below.sentence and "2°" in below.sentence
    assert "below the 0.8 usually called diffraction-limited" in below.sentence
    assert report_header.strehl_indicator(sweep([0.95, 0.9])).status == WITHIN


def test_a_strehl_too_aberrated_to_compute_counts_as_the_worst_and_says_so():
    result = report_header.strehl_indicator(sweep([0.95, np.nan]))
    assert result.status == BEYOND and "too large" in result.sentence


def test_an_unavailable_sweep_is_grey_with_its_reason():
    result = report_header.strehl_indicator(sweep([], (), "No wavefront for a black box"))
    assert result.status == UNASSESSED and "No wavefront for a black box" in result.sentence


def test_no_indicator_is_phrased_as_advice():
    page = build_report_html(OpticalModel())
    sentences = " ".join(re.findall(r'<span class="why">(.*?)</span>', page)).lower()
    for advice in ("should", "consider", "try ", "recommend", "you ", "increase", "reduce"):
        assert advice not in sentences, advice


@pytest.fixture
def good_page():
    model = OpticalModel()
    model.autofocus()
    return build_report_html(model)


def test_a_real_lens_gets_the_six_indicators_each_linking_to_a_card(good_page):
    links = re.findall(
        r'<li class="indicator" data-status="(\w+)"><a href="#card-(\w+)"', good_page
    )
    assert len(links) == 6
    for _status, key in links:
        assert f'id="card-{key}"' in good_page, key
    assert good_page.count('class="kpi"') >= 3


def test_ideal_lenses_are_grey_where_there_is_nothing_to_compare():
    state_page = report_of_example("Basic microscope")
    statuses = {
        key: status
        for status, key in re.findall(r'data-status="(\w+)"><a href="#card-(\w+)"', state_page)
    }
    assert statuses.get("spot") == UNASSESSED and statuses.get("through_focus") == UNASSESSED
    assert statuses.get("transmission") == UNASSESSED
    assert "no aberrations, glass or coatings" in state_page
    assert "Worst Strehl" not in state_page  # no big number where it means nothing


def test_the_header_chips_stay_as_the_specification_under_a_fold(good_page):
    assert '<details class="spec"><summary>Specification</summary>' in good_page
    assert (
        "Image plane"
        in good_page.split("<summary>Specification</summary>")[1].split("</details>")[0]
    )


def test_an_analysis_that_means_nothing_shrinks_to_one_line_with_its_reason():
    bench = Bench(empty=True)  # a beam expander: the output is collimated
    bench.add_paraxial_lens(100.0, 100.0)
    bench.add_paraxial_lens(50.0, 250.0)
    bench.set_field(0, diameter_mm=10.0)
    bench.set_image_z(300.0)
    model = OpticalModel(add_default_lens=False)
    model.state = bench.state()
    page = build_report_html(model)
    assert page.count('class="card span-6 unavailable-card"') >= 2
    assert '<p class="unavailable">No focus: the output is collimated</p>' in page
    assert re.search(r'data-status="unassessed"><a href="#card-through_focus"', page)


def fake_spot(rms_um, airy_um=10.0, depth_mm=1.0):
    wavelength_um = 0.5
    return SimpleNamespace(
        has_light=True,
        rms_radius=rms_um / 1000.0,
        numerical_aperture=0.61 * wavelength_um / airy_um,
        wavelength_um=wavelength_um,
        depth_of_focus_mm=depth_mm,
    )


def test_the_spot_indicator_compares_the_rms_radius_with_the_airy_radius():
    near = report_header.spot_indicator(fake_spot(20.0), "", True)
    assert near.status == NEAR and "2 × the Airy radius (10 µm)" in near.sentence
    assert report_header.spot_indicator(fake_spot(5.0), "", True).status == WITHIN
    assert (
        report_header.spot_indicator(fake_spot(50.0), " (at the evaluation plane)", True).status
        == BEYOND
    )
    assert report_header.spot_indicator(fake_spot(5.0), "", False).status == UNASSESSED


def test_the_focus_indicator_compares_the_offset_with_the_depth_of_focus():
    found = SimpleNamespace(best_offset=-2.0, unavailable_reason="")
    result = report_header.focus_indicator(found, fake_spot(5.0, depth_mm=1.0), True)
    assert result.status == NEAR and "2 × the depth of focus (1 mm" in result.sentence
    none = SimpleNamespace(
        best_offset=float("nan"), unavailable_reason="No focus: the output is collimated"
    )
    assert report_header.focus_indicator(none, fake_spot(5.0), True).status == UNASSESSED


def test_the_stop_indicator_quotes_the_first_warning_and_counts_the_rest():
    def facts(warnings, has_stop=True):
        return SimpleNamespace(stop_warnings=warnings, has_stop=has_stop)

    clipped = report_header.stop_indicator(facts(["Field 1 is clipped by the stop.", "Another."]))
    assert (
        clipped.status == NEAR
        and "Field 1 is clipped by the stop (and 1 more)." == clipped.sentence
    )
    assert report_header.stop_indicator(facts([])).status == WITHIN
    assert report_header.stop_indicator(facts([], has_stop=False)).status == UNASSESSED


def test_the_transmission_indicator_states_its_thresholds():
    low = SimpleNamespace(total=0.6, wavelength_nm=920.0, unavailable_reason="")
    result = report_header.transmission_indicator(low)
    assert (
        result.status == BEYOND and "60.0%" in result.sentence and "90% or more" in result.sentence
    )


def test_the_field_of_view_tile_is_the_angle_over_one_image_field_size_when_x_and_y_agree():
    equal = SimpleNamespace(
        max_angle_deg=11.0, field_of_view_x_mm=28.3401, field_of_view_y_mm=28.3399
    )
    assert report_header.field_of_view_tile(equal) == ("±11°", "28.3 mm image field")
    unequal = SimpleNamespace(max_angle_deg=2.5, field_of_view_x_mm=3.4921, field_of_view_y_mm=1.0)
    assert report_header.field_of_view_tile(unequal) == ("±2.5°", "x 3.49 × y 1 mm image field")
    blocked = SimpleNamespace(
        max_angle_deg=2.0, field_of_view_x_mm=float("nan"), field_of_view_y_mm=float("nan")
    )
    assert report_header.field_of_view_tile(blocked)[1] == "chief ray blocked"
