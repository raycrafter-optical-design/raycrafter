"""The whole tolerance analysis with its Monte Carlo, the report and its worker (#252).

Slower than the unit tests (``tests/test_unit/test_tolerance_analyses.py``), as it simulates
builds.
"""

import json
import re
from dataclasses import replace

import numpy as np
import pytest

from raycrafter.core.assemblies import make_assembly
from raycrafter.core.perturbation import SOURCE_INDEX
from raycrafter.core.state import state_to_dict
from raycrafter.core.tolerance_advice import CARE, MUST, HolderAdvice, advise, result_and_advice
from raycrafter.core.tolerance_analyses import run_tolerance_analysis
from raycrafter.core.tolerances import set_element_tolerances, set_tolerances
from raycrafter.report.tolerance_explanations import TOLERANCE_EXPLANATIONS
from raycrafter.report.tolerance_figures import draw_shim
from raycrafter.report.tolerance_process import ToleranceProcess
from raycrafter.report.tolerance_report import _method_html, build_tolerance_report
from raycrafter.report.tolerance_summary import LIVE_START, headline, stopped_page, top_cards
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
    state, result = shimmed_run
    page = build_tolerance_report(result, "Doublet pair", state)
    assert page.startswith("<!DOCTYPE html>") and "Doublet pair" in page
    for key in (
        "tol_design",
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
    # The finding first, then the verdict in three tiers.
    # The finding first, then what to read it against and what it assumes.
    assert '<h1 class="finding">9 builds in 10 should have a Strehl ratio of at least' in page
    assert "everywhere in the ±2° field</h1>" in page
    assert '<p class="finding-context">The perfectly built design has a Strehl ratio of ' in page
    # Decentre is not in this run, so no holder figure; the gap is shimmed.
    assert (
        ". It will need refocusing after assembly. The design includes a compensator at the" in page
    )
    assert 'class="tier must"' in page
    # This pair is as good with refocus alone, so its gap need not be adjustable.
    assert "Shim the gap" not in page and "need not be adjustable" in page
    assert page.count("<svg") >= 3  # the design drawn too, the focal plane and the shim
    assert page.count('<div class="chart"><script') == 1  # the yield curve
    assert page.count('<li class="rank"') >= 3  # the ranked errors, as bars
    # A finished report does not reload itself.
    assert LIVE_START not in page and "location.reload" not in page
    # Each tolerance is marked with its source, written once below the table.
    assert '<ul class="footnotes">' in page and "<sup>*</sup>" in page
    # One lens's own tolerances are for the AI assistant (#255).
    assert 'class="ask-ai"' in page
    # The source's placing is not in this run's included kinds: it has no row in the holder table,
    # and the table of what was checked says so (#614).
    holders = re.search(r'holder-table">.*?</table>', page, re.S)
    checked = re.search(r'checked-table">.*?</table>', page, re.S)
    assert holders is not None and "Input beam" not in holders.group()
    assert checked is not None and "Input beam" in checked.group()
    assert "left out of this analysis" in checked.group() and "not tried" in checked.group()


@pytest.mark.parametrize(
    "strehl, allowed_loss, words",
    [
        (0.101, 0.02, ""),
        (0.099, 0.02, "Build errors have next to nothing left to spoil"),
        (0.45, 0.5, "An error is allowed to cost 0.5 here, more than there is to lose"),
        (0.55, 0.5, ""),
    ],
)
def test_when_a_design_is_too_blurred_to_judge_its_errors(shimmed_run, strehl, allowed_loss, words):
    state, result = shimmed_run
    nominal = result.nominal_compensated
    result = replace(
        result,
        nominal_compensated=replace(nominal, strehl=np.full_like(nominal.strehl, strehl)),
        tolerance_set={**result.tolerance_set, "strehl_drop": allowed_loss},
    )
    page = build_tolerance_report(result, "Doublet pair", state)
    assert advise(result).design_is_blurred == bool(words)
    assert ("blurred before any build error" in page) == bool(words) and words in page


def test_a_design_already_blurred_is_not_told_that_its_errors_are_harmless(shimmed_run):
    """The Keplerian example, its Strehl ratio 0 as designed, read "Must do: nothing" and "17
    errors take twice their tolerance before the image suffers"."""
    state, result = shimmed_run
    blurred = replace(
        result,
        nominal_compensated=replace(
            result.nominal_compensated,
            strehl=np.full_like(result.nominal_compensated.strehl, 0.004),
        ),
        monte_carlo=replace(
            result.monte_carlo, worst_strehl=np.zeros(BUILDS), refocus_only_worst_strehl=None
        ),
        holder_limits=[replace(limit, limit=None) for limit in result.holder_limits],
    )
    assert advise(blurred).design_is_blurred and not advise(result).design_is_blurred
    page = build_tolerance_report(blurred, "Doublet pair", state)
    assert "blurred before any build error: its Strehl ratio falls to 0.00 within the ±2°" in page
    assert "Improve the design first" in page and "Not known" in page
    for wrong in ("before the image suffers", "Nothing: every error", "● relaxed"):
        assert wrong not in page and wrong in build_tolerance_report(
            replace(result, holder_limits=blurred.holder_limits), "Doublet pair", state
        )


def with_shim(result, gain: float, at_limit: bool):
    """The run with its builds ``gain`` better than with refocus alone, and its gap at the end of
    its range in all of them, or in none."""
    monte_carlo = result.monte_carlo
    return replace(
        result,
        monte_carlo=replace(
            monte_carlo,
            refocus_only_worst_strehl=monte_carlo.worst_strehl - gain,
            gaps_at_limit=np.full((BUILDS, 1), at_limit),
        ),
    )


def verdict_columns(page: str) -> dict[str, str]:
    """The text under Must do, Take care and Relaxed."""
    return dict(re.findall(r'<div class="tier (\w+)"><div class="th">[^<]*</div>(.*?)</div>', page))


def test_a_gap_that_wins_nothing_need_not_be_adjustable(shimmed_run):
    state, result = shimmed_run
    for at_limit in (False, True):
        shown = with_shim(result, 0.002, at_limit)
        (shim,) = advise(shown).shims
        assert not shim.helps and shim.runs_to_limit == at_limit
        page = build_tolerance_report(shown, "Pair", state)
        columns = verdict_columns(page)
        assert "Shim the gap" not in columns["must"]
        assert "need not be adjustable: setting it wins too little to matter" in columns["relaxed"]
        assert ("it ran to the end of the range" in columns["relaxed"]) == at_limit
        assert "The only adjustment needed after assembly" in page
        assert "but adjusting this gains too little to matter." in page


def test_a_gain_that_is_only_chance_is_no_reason_to_shim(shimmed_run):
    """#641: a shim that helps some builds and harms as many can still move a percentile."""
    _state, result = shimmed_run
    generator = np.random.default_rng(1)
    refocused = generator.uniform(0.1, 0.6, 80)

    def helps(shimmed):
        monte_carlo = replace(
            result.monte_carlo, worst_strehl=shimmed, refocus_only_worst_strehl=refocused
        )
        return advise(replace(result, monte_carlo=monte_carlo)).shims[0].helps

    chance = [helps(refocused + generator.normal(0.0, 0.03, 80)) for _run in range(20)]
    assert sum(chance) <= 2
    assert helps(refocused + 0.05) and not helps(refocused + 0.015)


def test_a_gap_worth_setting_is_named_as_the_compensator(shimmed_run):
    state, result = shimmed_run
    shown = with_shim(result, 0.2, False)
    _finding, context = headline(shown, advise(shown))
    assert (
        "The design includes a compensator (arrowed in the bench below) at the gap between "
        in context
    )
    assert context.endswith("This can be shimmed or adjusted to improve performance.")
    assert "detector" not in context and "diffraction" not in context


def test_a_range_that_ended_at_its_limit_is_not_given_as_what_builds_need(shimmed_run):
    state, result = shimmed_run
    columns = verdict_columns(build_tolerance_report(with_shim(result, 0.1, True), "Pair", state))
    assert "How far is not known yet</b>: 100% of builds ran to" in columns["must"]
    assert "for 95 % of builds" not in columns["must"]
    columns = verdict_columns(build_tolerance_report(with_shim(result, 0.1, False), "Pair", state))
    assert re.search(r"Allow <b>±[\d.]+ mm</b> for 95 % of builds", columns["must"])


def test_the_gap_to_shim_comes_first_and_the_parts_to_hold_have_a_row_each(shimmed_run):
    """Rob 261231: the shim was the last of ten paragraphs, one for each error to be held."""
    state, result = shimmed_run
    shown = with_shim(result, 0.2, False)
    advice = advise(shown)
    index, tolerance = 0, 0.15
    advice.holders = [
        HolderAdvice(index, "Lens <A>", error, False, tolerance, limit, -loss, MUST)
        for error, limit, loss in (("decentre_x_mm", 0.1, 0.02), ("decentre_y_mm", 0.05, 0.3))
    ] + [HolderAdvice(1, "Lens B", "decentre_x_mm", False, tolerance, 0.12, -0.1, MUST)]
    advice.holders += [
        HolderAdvice(SOURCE_INDEX, "Input beam", "decentre_x_mm", True, 0.1, 0.08, -0.05, MUST),
        HolderAdvice(1, "Lens B", "tilt_x_deg", True, 0.1, 0.15, -0.01, CARE),
    ]
    advice.axis_shift_90_um, advice.refocus_range_90_um = 40.0, (-100.0, 200.0)
    page = "".join(top_cards(shown, advice, state))
    must = verdict_columns(page)["must"]
    assert must.index("Shim the gap") < must.index("Hold these parts better")
    rows = re.findall(r"<tr><td>(.*?)</tr>", must)
    assert len(rows) == 3 and "Lens &lt;A&gt;" in rows[0] and "<td>0.300</td>" in rows[0]
    assert rows[0].index("decentre y") < rows[0].index("decentre x")  # the costlier first
    assert "<b>±50 µm</b> <small>(assumed ±150 µm)</small>" in rows[0]
    assert "Input beam" in rows[2] and "place and align it" in rows[2]
    care = verdict_columns(page)["care"]
    assert "Lens B" in care and "<b>±9.0′</b> <small>(assumed ±6.0′)</small>" in care
    assert "up to 40 µm sideways" in page and "-100 µm to +200 µm of focus travel from" in page
    assert "9 builds in 10 have a Strehl ratio of at least" in page  # what "poor" or "good" rates
    assert "The losses come mostly from" not in page  # the table says it


def test_with_nothing_to_hold_better_the_costliest_errors_are_named(shimmed_run):
    state, result = shimmed_run
    advice = advise(result)
    advice.holders = []
    assert "The losses come mostly from" in "".join(top_cards(result, advice, state))


def test_the_verdict_is_the_first_card(shimmed_run):
    state, result = shimmed_run
    page = "".join(top_cards(result, advise(result), state))
    assert page.index('data-card="tol_verdict"') < page.index('data-card="tol_design"')


def test_builds_that_all_end_at_one_gap_are_seen_in_the_histogram(shimmed_run):
    _state, result = shimmed_run
    same = 2.0 + np.linspace(-1e-14, 1e-14, BUILDS)[:, None]
    shown = replace(result, monte_carlo=replace(result.monte_carlo, gap_changes_mm=same))
    bars = [bar for bar in draw_shim(shown, 0).axes[0].patches if bar.get_height() > 0]
    assert sum(bar.get_height() for bar in bars) == BUILDS
    assert min(bar.get_width() for bar in bars) > 0.01


def test_the_range_of_nine_builds_in_ten_holds_nine_in_ten(shimmed_run):
    _state, result = shimmed_run
    page = build_tolerance_report(result)
    values = result.monte_carlo.refocus_um
    low, high = np.percentile(values, [5, 95])
    row = re.search(r"Focus travel from the last lens.*?</tr>", page).group()
    assert f"<td>{low:+.0f} to {high:+.0f}</td>" in row
    assert "9 builds in 10 (5th to 95th percentile)" in page
    assert np.mean((values >= low) & (values <= high)) >= 0.86  # of 30 builds, 4 at most outside


def test_the_report_says_how_gaps_were_tried_and_what_is_left_out(shimmed_run):
    assert "position of the source" not in " ".join(TOLERANCE_EXPLANATIONS["tol_method"][1])
    _state, result = shimmed_run
    tried = replace(
        result,
        compensator_gaps=[],
        gap_pick_scores={0: 0.9},
        monte_carlo=None,
        tolerance_set=result.tolerance_set | {"auto_pick_gap": True},
    )
    assert "against the two focal-length errors that cost most" in _method_html(tried)


def test_the_source_has_a_row_of_its_own_in_the_report():
    state = doublet_pair_state()
    set_tolerances(state, included_tolerances=["decentre_mm", "source"])
    result = run_tolerance_analysis(state, monte_carlo=False)
    page = build_tolerance_report(result, "Pair", state)
    assert "<td>Input beam</td>" in page  # in the holder spec and in the method's table
    assert page.count("<td>Input beam</td>") == 2
    assert "placed across the axis to 0.1 mm" in page  # its basis, as a footnote


@pytest.mark.parametrize("as_one", [False, True])
def test_the_report_does_not_say_an_assembly_is_left_out_that_moved(as_one):
    state = doublet_pair_state()
    make_assembly(state, 0, 1, "Whole pair")
    set_tolerances(state, included_tolerances=["decentre_mm"], assemblies_as_one=as_one)
    result = run_tolerance_analysis(state, monte_carlo=False)
    page = build_tolerance_report(result, "Pair", state)
    assert ("an assembly moving as one body (its lenses" in page) != as_one
    asked = page.split("Re-run the tolerance analysis with the ")[1].split(" held to")[0]
    assert "Whole pair" not in asked and asked != "source"


def test_the_monte_carlo_hands_out_its_results_as_it_goes():
    state = doublet_pair_state()
    set_tolerances(state, included_tolerances=["decentre_mm"], monte_carlo_builds=5)
    partial = []
    result = run_tolerance_analysis(state, on_partial=partial.append, partial_every=2)
    assert [each.monte_carlo.builds for each in partial] == [2, 4]
    assert all(each.monte_carlo.planned_builds == 5 for each in partial)
    assert not partial[0].monte_carlo.is_complete and result.monte_carlo.is_complete
    # The same builds as at the end, so far.
    np.testing.assert_allclose(
        partial[1].monte_carlo.worst_strehl, result.monte_carlo.worst_strehl[:4]
    )
    # A page of a run still going says how far it has got, and reloads itself.
    page = build_tolerance_report(partial[0])
    assert "<b>2 of 5</b> builds so far" in page and "location.reload" in page
    assert "so far: 2 of 5 builds" in page
    # Once the run is stopped, it no longer reloads, and says it was stopped.
    stopped = stopped_page(page, 2)
    assert "location.reload" not in stopped and "stopped after <b>2</b>" in stopped


def test_without_a_monte_carlo_the_report_estimates_the_build():
    state = doublet_pair_state()
    set_tolerances(state, included_tolerances=["tilt_deg"])
    result = run_tolerance_analysis(state, monte_carlo=False)
    advice = advise(result)
    assert not advice.from_monte_carlo and advice.median_strehl <= advice.design_strehl
    page = build_tolerance_report(result)
    assert "(estimated)" in page and "no builds were simulated" in page
    assert "location.reload" not in page


def test_the_worker_writes_the_report_as_it_goes(tmp_path):
    state = doublet_pair_state()
    set_tolerances(state, included_tolerances=["decentre_mm"], monte_carlo_builds=5)
    process = ToleranceProcess()
    seen, pages = [], []
    path = tmp_path / "pair_tolerance_261204_1200.html"
    try:
        numbers = process.run(
            state_to_dict(state),
            "Pair",
            path,
            lambda fraction, text: seen.append((fraction, text)),
            pages.append,
            partial_every=2,  # so that a short run writes pages before the end
        )
        assert numbers["monte_carlo"]["builds"] == 5 and "advice" in numbers
        assert seen and seen[-1][1] == "Done"
        assert pages == [2, 4, 5]  # two pages part-way, then the finished report
        page = path.read_text(encoding="utf-8")
        assert page.startswith("<!DOCTYPE html>") and "location.reload" not in page
        assert re.search(r"5 simulated builds", page)
        assert not path.with_name(path.name + ".part").exists()
        empty = state_to_dict(doublet_pair_state())
        empty["elements"] = []
        with pytest.raises(ValueError, match="no lens"):
            process.run(empty, "Nothing", path, lambda fraction, text: None, pages.append)
    finally:
        process.close()
