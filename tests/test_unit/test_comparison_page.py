"""What the comparison page shows of a search's designs: its figures, the rows of a design made to
collect light, the row of ray diagrams and the dashed parts of the overlaid curve."""

from __future__ import annotations

import numpy as np
import pytest
from matplotlib.figure import Figure

from raycrafter.core.availability import collects_light
from raycrafter.core.field_sweep import compute_rms_vs_field
from raycrafter.core.model import OpticalModel
from raycrafter.report import comparison, comparison_charts, comparison_metrics, comparison_rays
from raycrafter.report.chart_specs import rms_vs_field_chart
from raycrafter.report.charts import DASHED
from raycrafter.report.comparison import ComparedDesign, _take_footnotes, build_comparison_html
from raycrafter.report.comparison_metrics import SearchFigures

WORST = comparison_metrics.STREHL
PRACTICE = comparison_metrics.PRACTICE


def singlet(z_mm: float = 100.0, image_mm: float = 200.0) -> OpticalModel:
    model = OpticalModel(empty=True)
    model.add_lens("LA1509", "Thorlabs")
    model.set_image_z(model.state.elements[0].back_z + image_mm)
    return model


def table(*figures) -> str:
    metrics = []
    for each in figures:
        found = {WORST: 0.9}
        if each is not None:
            comparison_metrics.add_search_figures(found, each)
        metrics.append(found)
    return comparison_metrics.summary_table_html([f"d{n}" for n in range(len(figures))], metrics)


def test_the_figure_in_practice_stands_under_the_worst_strehl_ratio_with_its_range_and_best():
    html = table(
        SearchFigures(practice=0.861, low=0.852, high=0.874, length_mm=91.0, telecentric_deg=0.31),
        SearchFigures(practice=0.64, low=0.6, high=0.7, length_mm=76.0, telecentric_deg=1.0),
    )
    order = [WORST, PRACTICE, "Length", "Telecentric to within"]
    assert [html.index(name) for name in order] == sorted(html.index(name) for name in order)
    row = html.split(PRACTICE)[1].split("</tr>")[0]
    assert "9 builds in 10 reach 0.85" in row and "0.86" in row
    assert row.count("best-mark") == 1
    assert "best-mark" not in html.split("<th>Length")[1].split("</tr>")[0]
    assert "0.3°" in html


def test_figures_that_read_alike_are_both_the_best():
    html = table(
        SearchFigures(practice=0.861), SearchFigures(practice=0.857), SearchFigures(practice=0.5)
    )
    assert html.split(PRACTICE)[1].split("</tr>")[0].count("best-mark") == 2


def test_designs_without_figures_have_a_dash_and_none_at_all_no_row():
    half = table(SearchFigures(practice=0.8), None)
    assert half.split(PRACTICE)[1].split("</tr>")[0].count('class="none"') == 1
    bare = table(None, None)
    assert PRACTICE not in bare and "Length" not in bare and "Telecentric" not in bare


def guide_design() -> OpticalModel:
    model = OpticalModel(empty=True)
    model.add_lens("ACL2520U", "Thorlabs")
    model.set_light_guide(diameter_mm=3.0, numerical_aperture=0.5)
    model.set_detector(diameter_mm=10.0)
    return model


def at_980_nm() -> OpticalModel:
    """A bench with one beam of a wavelength that the SL50-2P2's black box is known at."""
    model = OpticalModel(empty=True)
    model.set_field_wavelengths([980.0])
    return model


def test_a_design_made_to_collect_light_has_it_first_and_no_spot_radius():
    state = guide_design().state
    assert collects_light(state)
    values = comparison_metrics.design_metrics(state)
    assert comparison_metrics.LIGHT_COLLECTED in values
    assert not any(name.startswith("RMS") for name in values)
    html = comparison_metrics.summary_table_html(["a"], [values])
    assert "Light collected" in html
    for imaging in ("Effective focal length", "f-number", "Strehl"):
        assert imaging not in html
    assert "the spot is for" not in html
    assert not collects_light(singlet().state)


def test_the_light_that_a_search_ranks_by_is_the_one_with_a_best():
    """The bench counts the whole glass, the list what is sure in a mount: two orders."""
    metrics = [{comparison_metrics.LIGHT_COLLECTED: share} for share in (76.0, 78.5)]
    alone = comparison_metrics.summary_table_html(["a", "b"], metrics)
    assert alone.count("best-mark") == 1 and "in a mount" not in alone
    for each, light in zip(metrics, (75.6, 74.4), strict=True):
        comparison_metrics.add_search_figures(each, SearchFigures(light_percent=light))
    html = comparison_metrics.summary_table_html(["a", "b"], metrics)
    ranked = html.split("<th>Light on the detector, in a mount")[1].split("</tr>")[0]
    assert '<b>76 %</b><span class="best-mark"' in ranked and html.count("best-mark") == 1
    assert "counts light through the whole of each lens" in html


def test_one_line_says_that_the_figure_in_practice_covers_every_colour():
    model = singlet()
    model.set_field_wavelengths([550.0])
    state = model.state
    figures = SearchFigures(practice=0.8, colour_count=3)
    page = build_comparison_html([ComparedDesign("a", "", state, figures)])
    assert "for the worst of all colours" in page
    page = build_comparison_html([ComparedDesign("a", "", state)])
    assert "for the worst of all colours" not in page and PRACTICE not in page


def test_the_ray_diagrams_are_drawn_to_one_scale_and_long_ones_one_under_the_other():
    short, long = singlet(image_mm=100.0).state, singlet(image_mm=200.0).state
    figures, _note, stacked = comparison_rays.ray_diagram_row([short, long], "y", 2.9, 12.5)
    assert not stacked
    spans = [np.diff(figure.axes[0].get_xlim())[0] for figure in figures]
    assert spans[0] == pytest.approx(spans[1])
    assert figures[0].get_figwidth() == pytest.approx(2.9)
    lens_z = short.elements[0].z
    assert 0.0 < lens_z - figures[0].axes[0].get_xlim()[0] < 20.0  # no empty length before it

    very_long = singlet(image_mm=1500.0).state
    figures, _note, stacked = comparison_rays.ray_diagram_row([very_long], "y", 2.9, 12.5)
    assert stacked and figures[0].get_figwidth() == pytest.approx(12.5)


def test_a_bought_lens_has_no_name_across_it_in_the_comparison():
    model = at_980_nm()
    model.add_lens("Thorlabs SL50-2P2", "Whitebox")
    figures, _note, _stacked = comparison_rays.ray_diagram_row([model.state], "y", 2.9, 12.5)
    assert "SL50-2P2" not in [text.get_text() for text in figures[0].axes[0].texts]


def test_the_curve_is_dashed_where_the_beam_is_cut_or_the_black_box_is_extrapolated():
    model = at_980_nm()
    model.add_lens("Thorlabs SL50-2P2", "Whitebox")
    model.set_source_gap_locked(False)
    model.set_source_gap(36.0)  # about as far as a scan mirror
    model.set_field_values(0, {"angle_deg": 13.0, "diameter_mm": 4.0})
    result = compute_rms_vs_field(model.state)
    doubtful, notes = comparison_charts.doubtful_places("SL50", model.state, result)
    angles = result.angles_deg
    assert not doubtful[angles < 11.4].any() and doubtful[angles > 11.6].all()
    assert any("11.5" in note and "maker's own file" in note for note in notes)
    assert np.all((result.through <= 1.0) & (result.vignetted == (result.through < 1.0)))

    chart = comparison_charts.split_dashed(rms_vs_field_chart(result), doubtful)
    solid, dashed = chart.series
    assert solid.label == dashed.label and dashed.style == DASHED
    assert np.isnan(solid.y[doubtful]).all() and np.isfinite(dashed.y[doubtful]).all()


def test_the_field_curvatures_all_start_at_0_however_the_designs_are_focused():
    states = [singlet(image_mm=image_mm).state for image_mm in (200.0, 203.0)]
    for state in states:
        state.fields[0].angle_deg = 5.0
    row = comparison._row_figures(states, "field_curvature")

    lines = [figure.axes[0].lines for figure in row]
    curves = [
        [line.get_xdata() for line in each if line.get_label() in ("tangential", "sagittal")]
        for each in lines
    ]
    for tangential, sagittal in curves:
        assert (tangential[0] + sagittal[0]) / 2.0 == pytest.approx(0.0, abs=1e-9)
        assert abs(tangential[-1]) > 0.1
    assert curves[0][0] == pytest.approx(curves[1][0]) and curves[0][1] == pytest.approx(
        curves[1][1]
    )
    assert "own focus on the axis" in comparison._field_curvature_key(row)


def test_a_footnote_names_its_designs_unless_it_is_about_all_that_are_drawn():
    def figure(note: str) -> Figure:
        drawing = Figure()
        drawing.text(0.01, 0.01, note)
        return drawing

    names = ["A", "B", "C"]
    row = [figure("Framed"), figure(""), figure("Framed")]
    assert _take_footnotes(row, names, [True] * 3) == "<span>A, C: Framed</span>"
    assert not any(drawing.texts for drawing in row)
    # B has no plot: its note is not one more for a note that C, which has one, does not share
    row = [figure("Framed"), figure("Framed"), figure("")]
    assert _take_footnotes(row, names, [True, False, True]) == "<span>A: Framed</span>"
    row = [figure("Framed"), figure(""), figure("Framed")]
    assert _take_footnotes(row, names, [True, False, True]) == "<span>Framed</span>"
