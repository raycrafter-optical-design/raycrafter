"""The comparison page's summary table, overlays and frame (stage 7 of the report redesign)."""

import re

import pytest

from raycrafter.core import OpticalModel
from raycrafter.report import comparison_charts, comparison_metrics
from raycrafter.report.charts import DASHED, Chart, Series
from raycrafter.report.comparison import ComparedDesign, build_comparison_html
from raycrafter.report.comparison_metrics import (
    HIGHER,
    LOWER,
    TRANSMISSION,
    MetricRow,
    best_columns,
    delta_text,
)

SPOT = MetricRow("spot", "µm", LOWER, 2)
STREHL = MetricRow("strehl", "", HIGHER, 3)
FOCAL = MetricRow("efl", "mm", None, 2)


def test_the_best_of_a_row_is_the_smallest_spot_or_the_largest_strehl():
    assert best_columns(SPOT, [2.0, 1.5, 3.0]) == {1}
    assert best_columns(STREHL, [0.8, 0.9, 0.9]) == {1, 2}
    assert best_columns(SPOT, [None, 2.0, 1.0]) == {2}


def test_nothing_is_marked_best_where_no_direction_is_better_or_all_are_alike():
    assert best_columns(FOCAL, [50.0, 60.0]) == set()
    assert best_columns(SPOT, [1.0, 1.0]) == set()
    assert best_columns(SPOT, [None, 1.0]) == set()  # one value: nothing to compare


def test_the_difference_from_the_first_design_has_a_sign_and_a_percentage():
    assert delta_text(SPOT, 3.0, 2.0) == "+1.00 (+50.0%)"
    assert delta_text(STREHL, 0.9, 1.0) == "-0.100 (-10.0%)"
    assert delta_text(SPOT, 1.0, 0.0) == "+1.00"


def test_the_metrics_of_a_design_are_the_cores_numbers(focused_model):
    values = comparison_metrics.design_metrics(focused_model.state)
    assert values["Effective focal length"] == pytest.approx(200.0, rel=0.02)
    assert 0.0 < values["Worst Strehl ratio over the field"] <= 1.0
    assert values["RMS spot radius (worst field)"] > 0.0
    assert 0.0 < values[comparison_metrics.TRANSMISSION] <= 100.0
    assert comparison_metrics.design_metrics(OpticalModel(empty=True).state) == {}


def two_designs(focused_model):
    other = OpticalModel()
    other.autofocus()
    other.state.image_z += 1.0  # defocused: a worse spot
    return [
        ComparedDesign("Focused", "", focused_model.state),
        ComparedDesign("Defocused", "", other.state),
    ]


def test_the_summary_marks_the_better_spot_and_gives_the_delta(focused_model):
    page = build_comparison_html(two_designs(focused_model))
    summary = re.search(r'<table class="data summary">.*?</table>', page, re.S).group(0)
    spot_row = re.search(r"<tr><th>RMS spot radius.*?</tr>", summary, re.S).group(0)
    first, second = re.findall(r"<td[^>]*>.*?</td>", spot_row, re.S)
    assert "best-mark" in first and "best-mark" not in second
    assert 'class="delta"' in second and 'class="delta"' not in first
    assert "Effective focal length" in summary and 'class="best-mark"' not in re.search(
        r"<tr><th>Effective focal length.*?</tr>", summary, re.S
    ).group(0)
    note = re.search(r'<p class="summary-note">.*?</p>', page, re.S).group(0)
    assert "selected field" not in note  # the spot's row is of the worst field


def test_overlays_put_every_design_on_one_axes_in_its_own_colour_with_sagittal_dashed():
    chart_a = Chart(
        "f",
        "m",
        (0, 1),
        (0, 1),
        [
            Series("tangential", [0, 1], [1, 0], "#000"),
            Series("sagittal", [0, 1], [1, 0.5], "#000"),
        ],
    )
    chart_b = Chart(
        "f",
        "m",
        (0, 2),
        (0, 1),
        [
            Series("tangential", [0, 2], [1, 0], "#000"),
            Series("sagittal", [0, 2], [1, 0.2], "#000"),
        ],
    )
    merged = comparison_charts.merge(
        [("A", chart_a), ("B", chart_b), ("C", None)], ("tangential", "sagittal"), "x"
    )
    assert [each.label for each in merged.series] == [
        "A: tangential",
        "A: sagittal",
        "B: tangential",
        "B: sagittal",
    ]
    assert (
        merged.series[0].colour != merged.series[2].colour
        and merged.series[0].colour == merged.series[1].colour
    )
    assert [each.style for each in merged.series] == ["solid", DASHED, "solid", DASHED]
    assert merged.x_range == (0, 2)
    assert comparison_charts.merge([("A", None)], None, "x") is None


def test_the_page_has_a_summary_overlays_and_the_side_by_side_table(focused_model):
    page = build_comparison_html(two_designs(focused_model))
    assert re.findall(r'<a href="#(sec-[a-z]+)">', page) == [
        "sec-summary",
        "sec-overlay",
        "sec-plots",
    ]
    assert page.count('<div class="chart"><script') == 2  # through-focus, RMS against field
    assert 'id="print-button"' in page and "position: sticky" in page
    assert "overflow: auto" not in page  # the table scrolls with the page, not in a box of its own


def test_the_objective_is_left_out_of_the_transmission_as_in_the_design_report(focused_model):
    """#527: one design had one transmission in its report and another in the comparison."""
    model = focused_model
    model.insert_element(model.make_lens("AC254-100-A", model.state.elements[0].back_z + 50.0))
    counted = comparison_metrics.design_metrics(model.state)
    model.set_back_aperture(1)
    values = comparison_metrics.design_metrics(model.state)

    assert values[TRANSMISSION] == pytest.approx(100.0 * model.compute_transmission({1}).total)
    assert values[TRANSMISSION] > counted[TRANSMISSION]
    table = comparison_metrics.summary_table_html(["marked", "not marked"], [values, counted])
    assert table.count("objective not counted") == 1  # only at the design it is true of


def test_a_strehl_ratio_only_known_to_be_about_0_is_shown_so_and_never_best():
    """#551 review: a worst Strehl ratio of 0 is one too aberrated to work out, known only to be
    below 0.01; it reads so, with no difference from it, and a computed 0.004 is not 'best' over
    it (nor it over 0.004)."""
    strehl = comparison_metrics.STREHL
    table = comparison_metrics.summary_table_html(
        ["bounded", "computed"], [{strehl: 0.0}, {strehl: 0.004}]
    )
    assert "≈ 0 (&lt; 0.01)" in table and "0.000" not in table
    assert "best-mark" not in table and "delta" not in table
