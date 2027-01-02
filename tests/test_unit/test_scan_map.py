"""The map of the Strehl ratio and RMS wavefront error over a scan (``core.scan_map``, #645)."""

import copy
import json
import re
from dataclasses import replace
from functools import cache

import numpy as np
import pytest

from raycrafter import palette
from raycrafter.control.tools import DesignTools
from raycrafter.core import scan_map, scanners, wavefront_results
from raycrafter.core.error_sources import error_sources, source_lines
from raycrafter.core.examples import (
    galvo_pair_scan_tube_catalogue,
    parabolic_scan_engine_catalogue,
    relay_4f_galvos_catalogue,
    two_photon_cousa,
)
from raycrafter.core.field_names import scan_line
from raycrafter.core.model import OpticalModel
from raycrafter.core.pupil_wave import PupilWave
from raycrafter.core.scan_map import (
    NO_MAP_REASON,
    RMS_WAVEFRONT,
    STREHL,
    ScanMapResult,
    cell_text,
    compute_scan_map,
    compute_scan_map_both_ways,
)
from raycrafter.core.state import BeamProfile, MirrorScan, OpticalState, PlacedMirror
from raycrafter.core.wavefront_results import compute_psf, compute_wavefront_vs_field
from raycrafter.core.zernike import compute_zernike, zernike_terms, zernike_values
from raycrafter.report import comparison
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


def lopsided_relay(max_angle_deg: float = 2.0) -> OpticalState:
    """Off-axis parabolas turned out of the scanners' planes: no two corners of the scan alike."""
    state = parabolic_scan_engine_catalogue()
    for element in state.elements:
        if getattr(element, "off_axis_deg", 0.0):
            element.turn_deg = (element.turn_deg + 40.0) % 360.0
    for mirror in scanners.scanning_mirrors(state):
        mirror.scan = replace(mirror.scan, max_angle_deg=max_angle_deg)
    scanners.sync_fields(state)
    return state


def test_each_cell_is_what_a_field_at_its_angles_gives():
    """Every cell, both signs of both angles, against the PSF of a design with that one field.
    The second mirror moves the beam to -y at a positive angle."""
    state = lopsided_relay()
    state.ignore_field_curvature = False  # as the PSF is: on the plane
    result = compute_scan_map(state)
    assert (result.across_name, result.up_name) == ("x", "y")
    for turned in (result.rms_waves[::-1], result.rms_waves[:, ::-1]):
        assert np.abs(result.rms_waves / turned - 1.0).max() > 0.1  # lopsided: a swap would show
    beam = state.selected_field
    for row, angle_y in enumerate(result.up_deg):
        for column, angle_x in enumerate(result.across_deg):
            alone = copy.copy(state)
            alone.fields = [replace(beam, scan_angles_deg=(float(angle_x), -float(angle_y)))]
            alone.selected_field_index = 0
            psf = compute_psf(alone)
            assert result.strehl[row, column] == pytest.approx(psf.strehl, abs=2e-3)
            assert result.rms_waves[row, column] == pytest.approx(psf.rms_wavefront_waves, rel=5e-3)


def test_each_cell_is_the_curves_point_at_its_angles():
    """Against the curve's own first point, for a field put there: swept from 0, so the slow
    scanner takes the cell's angle, which moves the beam to -y, and the fast one is at rest."""
    state, result = two_photon_cousa(), cousa_map()
    assert (result.across_name, result.up_name) == ("x", "y")
    np.testing.assert_allclose(result.across_deg, [-7.5, -3.75, 0.0, 3.75, 7.5])
    middle = 2
    for row, angle_up in enumerate(result.up_deg):
        state.fields[0] = scanners.with_slow_angle(state, state.fields[0], -float(angle_up))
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
    one, alike = without_second_scanner(pair()), engine_turned(0.0, 180.0)
    for state in (one, alike):
        assert scan_map.map_scanners(state) is None
        assert scan_map_card(model_of(state)) == ""
    assert compute_scan_map(one).unavailable_reason == NO_MAP_REASON
    assert scan_map.one_way_reason(one) == scan_map.one_way_reason(pair()) == ""


@pytest.mark.parametrize(
    ("turned", "way"),
    [((0.0, 180.0), "in x"), ((90.0, 270.0), "in y"), ((45.0, 45.0), "in the same")],
)
def test_scanners_that_scan_the_same_way_are_named(turned, way):
    state = engine_turned(*turned)
    first, second = (each.name for each in scanners.scanning_mirrors(state))
    reason = compute_scan_map(state).unavailable_reason
    assert reason == scan_map.one_way_reason(state)
    assert f"both scan {way}" in reason and "90\N{DEGREE SIGN}" in reason
    assert first in reason and second in reason
    # One that does not turn is no scanner for this
    mirror = scanners.scanning_mirrors(state)[1]
    mirror.scan = replace(mirror.scan, max_angle_deg=0.0)
    assert scan_map.one_way_reason(state) == ""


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
    """Of both maps: as the bench is judged, and with field curvature counted (#647)."""
    card = scan_map_card(model_of(galvo_pair_scan_tube_catalogue()))
    data = json.loads(re.search(r'application/json">(.*?)</script>', card, re.S).group(1))
    assert data["box"] == {"text": "Ignore field curvature and tilt", "ticked": True}
    assert len(data["maps"]) == 2
    for each in data["maps"]:
        assert (
            [len(view["cells"]) for view in each["views"]] == [81, 81] == [len(each["cells"])] * 2
        )
        assert each["cells"][0]["head"] == "x=-5.00°, y=-5.00°"
        assert each["views"][0]["cells"][40]["framed"]  # the middle
    own, flat = (each["cells"][0]["lines"] for each in data["maps"])
    assert own[2].endswith("waves astigmatism") and flat[2].endswith("waves defocus")
    assert card.count('class="scan-map-notes" hidden') == 1


def test_the_two_maps_are_those_of_the_bench_judged_each_way():
    for starts in (None, True, False):  # None: a bench with scanners leaves curvature out
        state = two_photon_cousa()
        state.ignore_field_curvature = starts
        shown, other = compute_scan_map_both_ways(state)
        assert other is not None and state.ignore_field_curvature is starts
        assert (shown.at_own_foci, other.at_own_foci) == (starts is not False, starts is False)
        for each in (shown, other):
            state.ignore_field_curvature = each.at_own_foci
            np.testing.assert_array_equal(each.strehl, compute_scan_map(state, 9).strehl)


def test_what_the_error_is_made_of_adds_up_to_it():
    """Of light cut off a little, as here at every angle, too."""
    for result in compute_scan_map_both_ways(two_photon_cousa()):
        assert result is not None and result.vignetted.all()
        summed = [np.sqrt(sum(size**2 for size in each.values())) for each in result.sources]
        np.testing.assert_allclose(summed, result.rms_waves.ravel(), rtol=1e-9)


def test_for_a_whole_pupil_it_is_the_zernike_terms():
    state = relay_4f_galvos_catalogue()
    state.ignore_field_curvature = False
    state.beam_profile = BeamProfile.UNIFORM
    result = compute_scan_map(state, 3, with_sources=True)
    assert not result.vignetted.any()
    corner = [light.scan_angles_deg for light in state.fields].index(
        tuple(mirror.scan.max_angle_deg for mirror in scanners.scanning_mirrors(state))
    )
    state.selected_field_index = corner
    found = compute_zernike(state)
    assert not found.unavailable_reason
    terms = found.coefficients_waves
    across, up = (
        np.flatnonzero(np.isclose(np.abs(angles), angles[-1]))
        for angles in (result.across_deg, result.up_deg)
    )
    defocus = [result.sources[row * 3 + column]["defocus"] for row in up for column in across]
    astigmatism = [
        result.sources[row * 3 + column]["astigmatism"] for row in up for column in across
    ]
    assert np.isclose(defocus, abs(terms[3]), rtol=0.01).any()
    assert np.isclose(astigmatism, np.hypot(terms[4], terms[5]), rtol=0.01).any()


@pytest.mark.parametrize("light", ["whole", "gaussian", "half"])
def test_known_aberrations_are_found_again(light):
    """A made-up wave, its terms made independent here one after another (Gram-Schmidt)."""
    across = np.linspace(-1.0, 1.0, 81)
    x, y = (each.ravel() for each in np.meshgrid(across, across))
    lit = (np.hypot(x, y) <= 1.0) & ((light != "half") | (x < 0.2))
    x, y = x[lit], y[lit]
    weight = np.exp(-2.0 * (x**2 + y**2)) if light == "gaussian" else np.ones_like(x)
    weight = weight / weight.sum()
    error = np.zeros_like(x)
    done: list[np.ndarray] = []
    wanted = {6: 0.7, 7: 0.3, 8: -0.4, 11: 0.2}
    for term in zernike_terms():
        shape = zernike_values(term, x, y)
        for before in done:
            shape = shape - np.sum(weight * shape * before) * before
        shape = shape / np.sqrt(np.sum(weight * shape**2))
        done.append(shape)
        error += wanted.get(term.noll_index, 0.0) * shape
    wave = PupilWave(
        1000.0,
        phase_mm=(error + 0.3 * x + 2.0) * 1e-3,
        cosine_l=0.1 * x,
        cosine_m=0.1 * y,
        pupil_x=x,
        pupil_y=y,
        amplitude=weight,
        row=np.round((y + 1.0) * 40).astype(int),
        column=np.round((x + 1.0) * 40).astype(int),
    )
    kinds = error_sources(wave)
    assert kinds["astigmatism"] == pytest.approx(0.7, rel=1e-6)
    assert kinds["coma"] == pytest.approx(0.5, rel=1e-6)
    assert kinds["spherical aberration"] == pytest.approx(0.2, rel=1e-6)
    assert kinds["defocus"] == pytest.approx(0.0, abs=1e-6)


def test_the_lines_of_a_hover_are_the_largest_few():
    sources = {"defocus": 0.5, "astigmatism": 0.7, "coma": 0.2, "trefoil": 0.1, "pentafoil": 0.06}
    assert source_lines(sources) == [
        "0.70 waves astigmatism",
        "0.50 waves defocus",
        "0.20 waves coma",
    ]
    assert source_lines({"coma": 0.004}) == ["No aberration over 0.01 waves"]
    assert source_lines({}) == []


def test_the_figure_and_the_comparison_page():
    figure = draw_named_plot(two_photon_cousa(), "scan_map")
    written = [text.get_text() for text in figure.axes[0].texts]
    assert len(written) == 81
    assert written[40] == cell_text(cousa_map(), STREHL, 2, 2)  # the middle of both grids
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
    assert "x swept, y at 5.00°" in notes


def test_with_several_beams_the_title_says_which():
    state = galvo_pair_scan_tube_catalogue()
    state.fields += [replace(light, diameter_mm=1.0) for light in state.fields]
    result = compute_scan_map(state, 3)
    assert scan_map.title_text(result, STREHL).startswith("Strehl ratio, 555 nm, 5.7 mm beam")


def test_the_map_is_of_the_evaluation_plane_while_it_is_separate():
    """Given the design itself, as the window and the comparison page give it (#645's review)."""
    model = model_of(two_photon_cousa())
    model.state.ignore_field_curvature = False  # else the plane makes no difference
    model.state.selected_field_index = [
        light.scan_angles_deg for light in model.state.fields
    ].index((0.0, 0.0))
    model.set_evaluation_plane(model.state.image_z - 0.01)
    result = compute_scan_map(model.state)
    curve = model.compute_wavefront_vs_field(points=3)
    np.testing.assert_allclose(result.strehl[2, 2:], curve.strehl[0], rtol=1e-6)
    assert result.strehl[2, 2] < 0.1 < cousa_map().strehl[2, 2]
    assert result.evaluation_plane.startswith("at the evaluation plane")
    said = [text.get_text() for text in draw_named_plot(model.state, "scan_map").texts]
    assert said.count(result.evaluation_plane) == 1
    (compared,) = comparison._row_figures([model.state], "scan_map")
    assert [text.get_text() for text in compared.texts].count(result.evaluation_plane) == 1
    assert compared.axes[0].texts[12].get_text() == cell_text(result, STREHL, 2, 2)


def test_with_the_plane_in_front_of_the_second_scanner_there_is_no_map():
    model = model_of(parabolic_scan_engine_catalogue())
    model.set_evaluation_plane(scanners.scanning_mirrors(model.state)[1].z - 20.0)
    reason = compute_scan_map(model.state).unavailable_reason
    assert reason == NO_MAP_REASON + ", both in front of the evaluation plane"


@pytest.mark.parametrize("own_focus", [False, True])
def test_steep_cells_are_traced_a_few_at_a_time_with_the_same_numbers(monkeypatch, own_focus):
    state = lopsided_relay(14.0 if own_focus else 5.0)  # steep at their own foci too
    state.ignore_field_curvature = own_focus
    traced = []
    original = wavefront_results.trace_wavefronts

    def counted(state, lights, samples, **options):
        traced.append((samples, len(lights)))
        return original(state, lights, samples, **options)

    monkeypatch.setattr(wavefront_results, "trace_wavefronts", counted)
    if own_focus:  # far fewer are
        monkeypatch.setattr(wavefront_results, "FINE_FIELDS_AT_ONCE", 1)
    batched = compute_scan_map(state)
    assert len(traced) > 1
    assert all(count <= wavefront_results.FINE_FIELDS_AT_ONCE for _samples, count in traced)
    traced.clear()
    monkeypatch.setattr(wavefront_results, "FINE_FIELDS_AT_ONCE", 1000)
    together = compute_scan_map(state)
    assert len(traced) == 1
    for name in ("strehl", "strehl_bound", "rms_waves", "lit", "vignetted"):
        np.testing.assert_array_equal(getattr(batched, name), getattr(together, name))


def test_fields_that_share_a_map():
    """Those of one beam and wavelength, with any third scanner at the same angle."""
    state = galvo_pair_scan_tube_catalogue()
    count = len(state.fields)
    state.fields += [replace(light, diameter_mm=1.0) for light in state.fields]
    for selected, first in ((0, 0), (count - 1, 0), (count, count), (2 * count - 1, count)):
        state.selected_field_index = selected
        assert scan_map.same_map_field_index(state) == first
    state = galvo_pair_scan_tube_catalogue()
    last = scanners.scanning_mirrors(state)[1]
    third = PlacedMirror(z=last.z + 15.0, turn_deg=90.0, scan=MirrorScan(4.0, 3), label="Third")
    state.elements.append(third)
    state.elements.sort(key=lambda element: element.z)
    scanners.sync_fields(state)
    for index, light in enumerate(state.fields):
        state.selected_field_index = index
        same = state.fields[scan_map.same_map_field_index(state)]
        assert same.scan_angles_deg[2] == light.scan_angles_deg[2]
    assert len({light.scan_angles_deg[2] for light in state.fields}) == 3


def test_the_comparison_page_says_which_design_follows_which_line():
    states = [two_photon_cousa(), two_photon_cousa()]
    states[1].selected_field_index = 0
    assert (
        states[0].selected_field.scan_angles_deg[1] != states[1].selected_field.scan_angles_deg[1]
    )
    lines = [scan_line(state, state.selected_field_index) for state in states]
    plots = [("field_curvature", "Field curvature")]
    (row,) = comparison._plot_rows(["A", "B"], states, plots)
    assert f"<span>A: {lines[0]}</span>" in row and f"<span>B: {lines[1]}</span>" in row
    (alike,) = comparison._plot_rows(["A", "B"], [states[1]] * 2, plots)
    assert f"<span>{lines[1]}</span>" in alike and f": {lines[1]}" not in alike
