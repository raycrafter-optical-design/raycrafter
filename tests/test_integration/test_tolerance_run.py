"""The whole tolerance analysis with its Monte Carlo, the report and its worker (#252).

Slower than the unit tests (``tests/test_unit/test_tolerance_analyses.py``), as it simulates
builds.
"""

import json

import numpy as np
import pytest

from raycrafter.core.state import state_to_dict
from raycrafter.core.tolerance_advice import MUST, advise, result_and_advice
from raycrafter.core.tolerance_analyses import run_tolerance_analysis
from raycrafter.core.tolerances import set_element_tolerances, set_tolerances
from raycrafter.report.tolerance_process import ToleranceProcess
from raycrafter.report.tolerance_report import build_tolerance_report
from tests.test_unit.test_tolerance_analyses import doublet_pair_state

BUILDS = 30


@pytest.fixture(scope="module")
def shimmed_run():
    """The doublet pair with a tilt of the second lens that its holder must not reach, and
    its gap shimmed."""
    state = doublet_pair_state()
    set_tolerances(
        state,
        included_tolerances=["tilt_deg", "focal_length_percent"],
        compensator_gaps=[0],
        monte_carlo_builds=BUILDS,
        seed=3,
    )
    set_element_tolerances(state, 1, tilt_deg=1.0)
    return state, run_tolerance_analysis(state)


def test_the_monte_carlo_simulates_the_builds_asked_for(shimmed_run):
    _state, result = shimmed_run
    monte_carlo = result.monte_carlo
    assert monte_carlo.builds == BUILDS and monte_carlo.seed == 3
    assert monte_carlo.gap_changes_mm.shape == (BUILDS, 1)
    assert monte_carlo.refocus_only_worst_strehl is not None
    # The shim is set for the best mean over the fields, so the worst field may lose a little,
    # but never much.
    assert np.all(monte_carlo.worst_strehl >= monte_carlo.refocus_only_worst_strehl - 0.005)
    p10, p50, p90 = monte_carlo.percentiles(monte_carlo.worst_strehl)
    assert p10 <= p50 <= p90 <= result.nominal_compensated.worst_strehl + 1e-3


def test_the_same_seed_gives_the_same_builds(shimmed_run):
    state, result = shimmed_run
    set_tolerances(state, monte_carlo_builds=5)
    again = run_tolerance_analysis(state)
    np.testing.assert_allclose(again.monte_carlo.worst_strehl, result.monte_carlo.worst_strehl[:5])
    set_tolerances(state, monte_carlo_builds=BUILDS)


def test_the_advice_says_what_must_be_held_tighter(shimmed_run):
    _state, result = shimmed_run
    advice = advise(result)
    must = advice.of_status(MUST)
    assert [(holder.element_index, holder.error) for holder in must] == [(1, "tilt_x_deg")]
    assert must[0].both_axes and must[0].limit < 1.0
    assert advice.from_monte_carlo and len(advice.shims) == 1
    shim = advice.shims[0]
    assert shim.range_90_mm[0] <= shim.range_90_mm[1] and shim.largest_95_mm >= shim.largest_90_mm
    data = result_and_advice(result)
    json.dumps(data)  # plain numbers
    assert data["advice"]["holders"][0]["status"] in ("must", "care", "relaxed")
    assert len(data["monte_carlo"]["per_build"]["worst_strehl"]) == BUILDS


def test_the_report_says_what_to_do(shimmed_run):
    _state, result = shimmed_run
    page = build_tolerance_report(result, "Doublet pair")
    assert page.startswith("<!DOCTYPE html>") and "Doublet pair" in page
    for key in (
        "tol_verdict",
        "tol_yield",
        "tol_ranked",
        "tol_holder",
        "tol_focal",
        "tol_shim",
        "tol_other",
        "tol_method",
    ):
        assert f'data-key="{key}"' in page
    assert 'class="status must"' in page and "Make the gap" in page
    assert page.count("<svg") >= 4


def test_without_a_monte_carlo_the_report_estimates_the_build():
    state = doublet_pair_state()
    set_tolerances(state, included_tolerances=["tilt_deg"])
    result = run_tolerance_analysis(state, monte_carlo=False)
    advice = advise(result)
    assert not advice.from_monte_carlo and advice.median_strehl <= advice.design_strehl
    page = build_tolerance_report(result)
    assert "(estimated)" in page and 'data-key="tol_yield"' not in page


def test_the_worker_runs_an_analysis_and_reports_progress():
    state = doublet_pair_state()
    set_tolerances(state, included_tolerances=["decentre_mm"], monte_carlo_builds=4)
    process = ToleranceProcess()
    seen = []
    try:
        page, numbers = process.run(
            state_to_dict(state), "Pair", lambda fraction, text: seen.append((fraction, text))
        )
        assert page.startswith("<!DOCTYPE html>")
        assert numbers["monte_carlo"]["builds"] == 4 and "advice" in numbers
        assert seen and seen[-1][1] == "Done"
        empty = state_to_dict(doublet_pair_state())
        empty["elements"] = []
        with pytest.raises(ValueError, match="no lens"):
            process.run(empty, "Nothing", lambda fraction, text: None)
    finally:
        process.close()
