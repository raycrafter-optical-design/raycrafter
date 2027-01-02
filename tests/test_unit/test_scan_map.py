"""The map of the Strehl ratio and RMS wavefront error over a scan (``core.scan_map``, #645)."""

import json
import re
from dataclasses import replace
from functools import cache

import numpy as np
import pytest

from raycrafter import palette
from raycrafter.control.tools import DesignTools
from raycrafter.core import scan_map, scanners
from raycrafter.core.examples import galvo_pair_scan_tube_catalogue, two_photon_cousa
from raycrafter.core.model import OpticalModel
from raycrafter.core.scan_map import (
    NO_MAP_REASON,
    RMS_WAVEFRONT,
    STREHL,
    ScanMapResult,
    cell_text,
    compute_scan_map,
)
from raycrafter.core.wavefront_results import compute_wavefront_vs_field
from raycrafter.report.comparison import ComparedDesign, build_comparison_html
from raycrafter.report.figures import draw_named_plot
from raycrafter.report.report_cards import scan_map_card

from .test_field_names import engine_turned, without_second_scanner


@cache
def cousa_map() -> ScanMapResult:
    return compute_scan_map(two_photon_cousa())


def made_up_map(**changes) -> ScanMapResult:
    """A 3 by 3 map, every cell with a Strehl ratio of 0.5, but for the arrays given."""
    shape = (3, 3)
    values = dict(
        strehl=np.full(shape, 0.5),
        strehl_bound=np.full(shape, np.nan),
        rms_waves=np.full(shape, 0.1),
        lit=np.ones(shape, dtype=bool),
        vignetted=np.zeros(shape, dtype=bool),
    )
    angles = np.array([-5.0, 0.0, 5.0])
    return ScanMapResult(0, 920.0, "x", "y", angles, angles, **{**values, **changes})


def with_cell(value, fill=np.nan) -> np.ndarray:
    """A 3 by 3 array with ``value`` in the first cell."""
    array = np.full((3, 3), fill)
    array[0, 0] = value
    return array


def test_each_cell_is_what_a_field_at_its_angles_gives():
    """Against the curve's own first point, for a field put there: swept from 0, so the slow
    scanner takes the cell's angle and the fast one is at rest."""
    state, result = two_photon_cousa(), cousa_map()
    assert (result.across_name, result.up_name) == ("x", "y")
    np.testing.assert_allclose(result.across_deg, [-7.5, -3.75, 0.0, 3.75, 7.5])
    middle = 2
    for row, angle_up in enumerate(result.up_deg):
        state.fields[0] = scanners.with_slow_angle(state, state.fields[0], float(angle_up))
        state.selected_field_index = 0
        curve = compute_wavefront_vs_field(state, max_angle_deg=7.5, points=3)
        np.testing.assert_allclose(result.strehl[row, middle:], curve.strehl[0], rtol=1e-6)
        np.testing.assert_allclose(result.rms_waves[row, middle:], curve.rms_waves[0], rtol=1e-6)
        assert (result.vignetted[row, middle:] == curve.vignetted[0]).all()


def test_a_collimated_scan_matches_its_curve_too():
    state = galvo_pair_scan_tube_catalogue()
    state.selected_field_index = 1  # y at 0
    result = compute_scan_map(state)
    curve = compute_wavefront_vs_field(state, points=3)
    assert result.collimated and curve.collimated
    np.testing.assert_allclose(result.strehl[2, 2:], curve.strehl[0], rtol=1e-6)
    np.testing.assert_allclose(result.rms_waves[2, 2:], curve.rms_waves[0], rtol=1e-6)


def test_there_is_a_map_only_where_two_scanners_move_the_beam_in_different_directions():
    pair = galvo_pair_scan_tube_catalogue
    assert scan_map.map_scanners(pair()) == (0, 1)
    assert scan_map.map_scanners(engine_turned(90.0, 135.0)) is not None  # an odd angle
    for state in (without_second_scanner(pair()), engine_turned(0.0, 180.0)):
        assert scan_map.map_scanners(state) is None
        assert compute_scan_map(state).unavailable_reason == NO_MAP_REASON
        assert scan_map_card(model_of(state)) == ""


def test_the_scanner_that_moves_the_beam_in_x_is_across_whichever_comes_first():
    state = engine_turned(90.0, 0.0)
    assert scan_map.map_scanners(state) == (1, 0)


@pytest.mark.parametrize("points", [1, 4, 23])
def test_the_grid_has_a_middle_and_an_end(points):
    with pytest.raises(ValueError, match="odd number"):
        compute_scan_map(galvo_pair_scan_tube_catalogue(), points)


def model_of(state) -> OpticalModel:
    model = OpticalModel(empty=True)
    model.state = state
    return model


def test_cells_with_no_number_say_why():
    dark = made_up_map(lit=with_cell(False, True).astype(bool), strehl=with_cell(np.nan, 0.5))
    assert cell_text(dark, STREHL, 0, 0) == cell_text(dark, RMS_WAVEFRONT, 0, 0) == "no light"
    for bound, strehl, text in ((0.001, 0.0, "≈ 0"), (0.03, np.nan, "< 0.03"), (1.0, np.nan, "–")):
        result = made_up_map(strehl_bound=with_cell(bound), strehl=with_cell(strehl, 0.5))
        assert cell_text(result, STREHL, 0, 0) == text
    assert cell_text(made_up_map(strehl=with_cell(np.nan, 0.5)), STREHL, 0, 0) == "–"


def test_a_value_is_not_rounded_up_to_the_diffraction_limit():
    result = made_up_map(strehl=with_cell(0.7996, 0.8))
    assert [cell_text(result, STREHL, 0, column) for column in (0, 1)] == ["0.79", "0.80"]
    marked = scan_map.is_marked(result, STREHL)
    assert not marked[0, 0] and marked[0, 1]


def contrast(one: str, other: str) -> float:
    light, dark = sorted((palette.relative_luminance(one), palette.relative_luminance(other)))[::-1]
    return (light + 0.05) / (dark + 0.05)


@pytest.mark.parametrize("view", scan_map.VIEWS)
def test_the_values_can_be_read_on_every_colour(view):
    for value in np.linspace(0.0, 1.0, 201):
        colour = scan_map.cell_colour(float(value), view, 1.0)
        assert contrast(colour, scan_map.ink_on(colour)) >= 4.5
    assert scan_map.cell_colour(float("nan"), view, 1.0) is None
    assert contrast(palette.PAPER, scan_map.ink_on(None)) >= 4.5


def test_the_strehl_colours_always_run_from_0_to_1_and_light_is_good_in_both_views():
    result = made_up_map()
    assert scan_map.top_of_scale(result, STREHL) == 1.0
    best = scan_map.cell_colour(1.0, STREHL, 1.0)
    assert best == scan_map.cell_colour(0.0, RMS_WAVEFRONT, 0.2)


def test_the_tool_gives_the_map_and_says_why_there_is_none():
    answer = DesignTools(model_of(galvo_pair_scan_tube_catalogue())).get_scan_map(points=3)
    assert answer["across"] == {"name": "x", "angles_deg": [-5.0, 0.0, 5.0]}
    assert np.shape(answer["strehl"]) == (3, 3)
    assert {value for row in answer["light"] for value in row} <= {"all", "cut", "none"}
    json.dumps(answer)
    assert DesignTools(OpticalModel()).get_scan_map()["note"] == NO_MAP_REASON


def test_the_report_holds_every_cells_numbers_as_data():
    """#647 is to add to what a hover says, so the values are not baked into a picture."""
    card = scan_map_card(model_of(galvo_pair_scan_tube_catalogue()))
    data = json.loads(re.search(r'application/json">(.*?)</script>', card, re.S).group(1))
    assert [len(view["cells"]) for view in data["views"]] == [25, 25] == [len(data["cells"])] * 2
    assert data["cells"][0]["head"] == "x=-5.00°, y=-5.00°"
    assert data["views"][0]["cells"][12]["framed"]


def test_the_figure_and_the_comparison_page():
    figure = draw_named_plot(two_photon_cousa(), "scan_map")
    written = [text.get_text() for text in figure.axes[0].texts]
    assert written[12] == cell_text(cousa_map(), STREHL, 2, 2)
    designs = [
        ComparedDesign("A", "", two_photon_cousa()),
        ComparedDesign("B", "", without_second_scanner(two_photon_cousa())),
    ]
    page = build_comparison_html(designs)
    assert "Quality over the scan" in page and NO_MAP_REASON in page


def test_a_sweeps_figure_says_which_line_it_follows():
    state = galvo_pair_scan_tube_catalogue()
    state.selected_field_index = 0
    notes = [text.get_text() for text in draw_named_plot(state, "wavefront_vs_field").texts]
    assert "x swept, y at -5.00°" in notes


def test_with_several_beams_the_title_says_which():
    state = galvo_pair_scan_tube_catalogue()
    state.fields += [replace(light, diameter_mm=1.0) for light in state.fields]
    result = compute_scan_map(state, 3)
    assert scan_map.title_text(result, STREHL).startswith("Strehl ratio, 555 nm, 5.7 mm beam")
