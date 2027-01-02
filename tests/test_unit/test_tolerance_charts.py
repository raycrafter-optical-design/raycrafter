"""The tolerance report's interactive plots and its sections (stage 6 of the report redesign)."""

import re
from dataclasses import replace

import numpy as np
import pytest

from raycrafter.core.tolerance_analyses import run_tolerance_analysis
from raycrafter.core.tolerances import set_tolerances
from raycrafter.report import tolerance_charts
from raycrafter.report.tolerance_report import build_tolerance_report
from tests.test_unit.test_tolerance_analyses import doublet_pair_state


@pytest.fixture(scope="module")
def run():
    state = doublet_pair_state()
    set_tolerances(
        state, included_tolerances=["decentre_mm", "tilt_deg"], monte_carlo_builds=10, seed=3
    )
    return state, run_tolerance_analysis(state)


def test_the_yield_chart_is_the_cores_share_of_builds_at_least_each_value(run):
    _state, result = run
    chart = tolerance_charts.yield_chart(result)
    series = chart.series[0]
    ordered = np.sort(result.monte_carlo.worst_strehl)
    # Each corner is written twice, so every build's value is a point of the step.
    assert set(np.round(series.x, 9)) == set(np.round(ordered, 9))
    assert series.y[0] == 100.0 and min(series.y) == pytest.approx(100.0 / ordered.size)
    assert any(reference.label == "the design" for reference in chart.references)


def test_without_a_monte_carlo_there_is_no_yield_chart(run):
    state, _result = run
    assert tolerance_charts.yield_chart(run_tolerance_analysis(state, monte_carlo=False)) is None


def test_the_ranked_rows_point_at_the_holder_tables_x_errors(run):
    _state, result = run
    page = tolerance_charts.ranked_html(result)
    assert 'data-error="tilt_x_deg"' in page and "_y_" not in page
    assert page.count('<li class="rank"') == len(result.ranked()[:12])


def test_the_reports_top_names_the_mount_and_not_for_ones_own_values(run):
    """#259: the numbers used must be told apart from another report's of the same design."""
    state, result = run
    assert "lenses held to ±150 µm, ±10′ tilt (Thorlabs parts)" in build_tolerance_report(
        result, "P", state
    )
    for mount in (None, "absent"):  # one's own; a report from before there were mounts
        settings = {k: v for k, v in result.tolerance_set.items() if k != "mount"}
        if mount is None:
            settings["mount"] = None
        page = build_tolerance_report(replace(result, tolerance_set=settings), "P", state)
        assert "lenses held to ±150 µm, ±10′ tilt. These are alignment errors" in page


def test_the_tolerance_report_has_its_sections_and_every_card_is_in_one(run):
    state, result = run
    page = build_tolerance_report(result, "Pair", state)
    assert re.findall(r'<a href="#(sec-[a-z]+)">', page) == [
        "sec-verdict",
        "sec-errors",
        "sec-builds",
        "sec-method",
    ]
    assert 'data-part="other"' not in page
    assert page.count("<h1") == 1 and "<title>Tolerance report: Pair</title>" in page
    assert page.count('id="card-tol_holder"') == 1 and "status-mark" in page
