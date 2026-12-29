"""The tolerance analysis: sensitivity, holder spec and gap auto-pick (#252).

The Monte Carlo is slow and is checked in ``tests/test_integration/test_tolerance_run.py``.
"""

import json
import math
from dataclasses import replace

import numpy as np
import pytest

from raycrafter import Bench
from raycrafter.core import tolerance_analyses
from raycrafter.core.assemblies import make_assembly
from raycrafter.core.evaluation_plane import set_evaluation_plane
from raycrafter.core.perturbation import SOURCE_INDEX, ElementErrors, errors_from_plain
from raycrafter.core.state import ObjectPoint
from raycrafter.core.tolerance_analyses import (
    OBJECT_TILT_NOTE,
    STOP_FILLED_DECENTRE_NOTE,
    evaluate_errors,
    is_round,
    run_tolerance_analysis,
)
from raycrafter.core.tolerance_terms import error_terms
from raycrafter.core.tolerances import set_tolerances
from raycrafter.core.tolerancing import GRID_POINTS, LINE_POINTS, evaluate_build, field_grid
from raycrafter.report.tolerance_figures import draw_ranked
from raycrafter.report.tolerance_report import _method_html, build_tolerance_report


def doublet_pair_state():
    """Two AC254-100-A doublets back to back (a 1:1 relay focused at infinity), beams at 0
    and 2 deg, 633 nm."""
    bench = Bench(empty=True)
    bench.add_lens("AC254-100-A")
    bench.add_lens("AC254-100-A", front_z_mm=140.0)
    bench.flip_lens(1)
    bench.set_field(0, diameter_mm=8.0, wavelength_nm=633.0)
    bench.add_field(angle_deg=2.0)
    bench.select_field(0)
    bench.autofocus()
    return bench.state()


@pytest.fixture(scope="module")
def mounting_result():
    """The analysis of the pair, with its mounting tolerances only and no Monte Carlo."""
    state = doublet_pair_state()
    set_tolerances(state, included_tolerances=["decentre_mm", "tilt_deg"], decentre_mm=0.1)
    return state, run_tolerance_analysis(state, monte_carlo=False)


def test_each_lens_has_a_term_for_each_included_error():
    state = doublet_pair_state()
    names = [term.name for term in error_terms(state, [])]
    # Six kinds of tolerance give nine errors (x and y); the last lens has no gap behind it.
    # The source comes first: decentre and tilt in x and y, but no distance, as the source
    # plane is on the first lens.
    assert names[:4] == [
        "Input beam: decentre x",
        "Input beam: decentre y",
        "Input beam: tilt x",
        "Input beam: tilt y",
    ]
    assert len(names) == 4 + 9 + 8
    assert "AC254-100-A: gap behind" in names
    assert len(error_terms(state, [0])) == 4 + 8 + 8  # a shimmed gap has no error of its own
    set_tolerances(state, included_tolerances=["focal_length_percent"])
    assert len(error_terms(state, [])) == 2


def test_the_source_is_named_not_looked_up_as_an_element():
    state = doublet_pair_state()
    set_tolerances(state, included_tolerances=["source"], source_tilt_deg=0.2)
    result = run_tolerance_analysis(state, monte_carlo=False)
    assert {row.term.element_index for row in result.sensitivity} == {SOURCE_INDEX}
    assert result.name_of(SOURCE_INDEX) == "Input beam"
    # A tilted beam is a field off the grid's: it costs image quality at the edge.
    tilt = next(row for row in result.sensitivity if row.term.error == "tilt_x_deg")
    assert tilt.strehl_change < 0.0 and tilt.axis_image_um > 100.0


def test_what_if_takes_the_errors_of_the_source():
    """``evaluate_errors`` refused them as "no element -1", though the tool's help offers them."""
    state = doublet_pair_state()
    what_if = evaluate_errors(state, errors_from_plain({"source": {"tilt_x_deg": 0.1}}), [])
    assert what_if["errors"] == {"source": {"tilt_x_deg": 0.1}}
    assert what_if["axis_image_shift_um"] > 100.0 and "notes" not in what_if
    with pytest.raises(ValueError, match="no element -2"):
        evaluate_errors(state, {-2: ElementErrors(tilt_x_deg=0.1)}, [])


def test_the_results_say_that_a_tilt_of_the_object_is_left_out():
    """Points off the axis of a tilted object would be nearer or further; none is moved."""
    bench = Bench(empty=True)
    bench.add_paraxial_lens(50.0, front_z_mm=200.0)
    state = bench.state()
    state.source_gap_locked, state.source_z = False, 100.0
    state.fields = [ObjectPoint(height_y_mm=2.0, numerical_aperture=0.02)]
    state.image_z = 300.0
    tilted = evaluate_errors(state, {SOURCE_INDEX: ElementErrors(tilt_x_deg=1.0)}, [])
    assert tilted["notes"] == [OBJECT_TILT_NOTE] and tilted["worst_strehl_change"] == 0.0
    assert "notes" not in evaluate_errors(state, {SOURCE_INDEX: ElementErrors(gap_mm=0.1)}, [])
    set_tolerances(state, included_tolerances=["source"])
    assert OBJECT_TILT_NOTE in run_tolerance_analysis(state, monte_carlo=False).notes


def test_what_if_says_that_a_filled_stop_places_the_beams():
    state = doublet_pair_state()
    state.elements[0].is_stop = True
    state.fields_fill_stop = True
    decentred = evaluate_errors(state, {SOURCE_INDEX: ElementErrors(decentre_y_mm=0.5)}, [])
    assert decentred["notes"] == [STOP_FILLED_DECENTRE_NOTE]
    assert decentred["worst_strehl_change"] == pytest.approx(0.0, abs=1e-6)


def test_the_sensitivity_ranks_the_costliest_first(mounting_result):
    _state, result = mounting_result
    changes = [row.strehl_change for row in result.ranked()]
    assert changes == sorted(changes) and changes[0] < 0.0
    assert len(result.sensitivity) == 8  # 2 lenses x decentre and tilt in x and y
    # Without a shimmed gap, compensated is refocus alone.
    assert all(row.strehl_change == row.refocus_only_change for row in result.sensitivity)
    assert result.compensator_gaps == [] and result.monte_carlo is None


def test_a_holder_limit_is_where_the_strehl_ratio_has_dropped_by_the_allowed_loss(
    mounting_result,
):
    state, result = mounting_result
    grid = field_grid(state)
    nominal = result.nominal_compensated.worst_strehl
    searched = [limit for limit in result.holder_limits if not limit.from_twin and limit.limit]
    assert searched
    for limit in searched[:2]:
        worst = min(
            evaluate_build(state, grid, limit.term.errors(sign * limit.limit)).worst_strehl
            for sign in (1, -1)
        )
        assert nominal - worst == pytest.approx(0.02, abs=0.002)


@pytest.mark.parametrize("gain", [1.0, -1.0])  # no gap is shimmed, one is
def test_the_builds_alone_are_the_same_builds(monkeypatch, gain):
    monkeypatch.setattr(tolerance_analyses, "AUTO_PICK_GAIN", gain)
    state = doublet_pair_state()
    set_tolerances(
        state,
        included_tolerances=["focal_length_percent", "gap_mm", "decentre_mm"],
        monte_carlo_builds=6,
    )
    whole = run_tolerance_analysis(state)
    told, so_far = [], []
    alone = run_tolerance_analysis(
        state,
        lambda fraction, text: told.append(fraction),
        on_partial=so_far.append,
        partial_every=4,
        builds_only=True,
    )
    assert alone.compensator_gaps == whole.compensator_gaps == ([0] if gain < 0.0 else [])
    assert alone.gap_pick_scores == whole.gap_pick_scores
    np.testing.assert_array_equal(alone.monte_carlo.worst_strehl, whole.monte_carlo.worst_strehl)
    assert alone.nominal_compensated.worst_strehl == whole.nominal_compensated.worst_strehl
    assert whole.sensitivity and whole.holder_limits
    assert alone.sensitivity == [] and alone.holder_limits == []
    assert alone.monte_carlo.refocus_only_worst_strehl is None
    np.testing.assert_array_equal(
        so_far[0].monte_carlo.worst_strehl, whole.monte_carlo.worst_strehl[:4]
    )
    assert told == sorted(told) and told[-1] <= 1.0
    json.dumps(alone.to_dict())


def test_a_round_design_searches_y_errors_once_as_x(mounting_result):
    state, result = mounting_result
    assert is_round(state, field_grid(state))
    twins = [limit for limit in result.holder_limits if limit.from_twin]
    assert len(twins) == 4 and all(
        limit.term.error.endswith(("_y_mm", "_y_deg")) for limit in twins
    )
    by_name = {(lim.term.element_index, lim.term.error): lim.limit for lim in result.holder_limits}
    assert by_name[(0, "decentre_y_mm")] == by_name[(0, "decentre_x_mm")]


@pytest.mark.parametrize("part", ["tilted plate", "slit", "slab", "off-centre disc", "parabola"])
def test_a_design_that_is_not_round_searches_x_and_y_errors_separately(part):
    """An error in y does not do what the same error in x does behind a tilted plate, an
    off-axis parabola, or an opening or shadow that is not a centred circle."""
    bench = Bench(empty=True)
    bench.add_lens("AC254-100-A", front_z_mm=0.0)
    bench.set_field(0, diameter_mm=8.0, wavelength_nm=633.0)
    bench.add_field(angle_deg=2.0)
    assert is_round(bench.state(), field_grid(bench.state()))
    if part == "tilted plate":
        bench.add_window(20.0, thickness_mm=3.0)
        bench.set_plate_tilt(1, 45.0)
    elif part == "slit":
        bench.add_aperture(20.0, width_mm=8.0, height_mm=2.0)
    elif part == "parabola":
        bench.add_mirror(60.0, part_number="MPD129-P01")
    elif part == "slab":
        bench.add_obstruction("rectangle", width_mm=2.0, height_mm=1.0, vane_count=0)
    else:
        bench.add_obstruction("round", diameter_mm=2.0, centre_y_mm=1.0, vane_count=0)
    state = bench.state()
    assert not is_round(state, field_grid(state))


def test_a_tilted_plate_gives_x_and_y_errors_limits_of_their_own():
    """Behind a doublet, a plate at 45 degrees has astigmatism and coma in y: the limits of a
    lens tilt about x and about y are not the same, and neither is copied from the other."""
    bench = Bench(empty=True)
    bench.add_lens("AC254-100-A", front_z_mm=0.0)
    bench.set_field(0, diameter_mm=12.0, wavelength_nm=633.0)
    bench.add_field(angle_deg=1.0)
    bench.add_window(20.0, thickness_mm=3.0)
    bench.set_plate_tilt(1, 45.0)
    bench.autofocus()
    state = bench.state()
    set_tolerances(state, included_tolerances=["tilt_deg"], tilt_deg=0.2)
    result = run_tolerance_analysis(state, monte_carlo=False)
    limits = {
        limit.term.error: limit.limit
        for limit in result.holder_limits
        if limit.term.element_index == 0
    }
    assert not any(limit.from_twin for limit in result.holder_limits)
    assert limits["tilt_x_deg"] != limits["tilt_y_deg"]


def test_a_gap_that_takes_up_focal_length_errors_is_picked():
    """In the original scan lens a 1 % focal-length error costs about 0.1 of Strehl that a
    shim takes back (``test_tolerancing``); here the pair's own spacing does the same."""
    state = doublet_pair_state()
    set_tolerances(state, included_tolerances=["focal_length_percent"])
    result = run_tolerance_analysis(state, monte_carlo=False)
    # The pair focused at infinity is barely changed by a 1 % focal length: refocus is enough.
    assert result.compensator_gaps == [] and set(result.gap_pick_scores) == {0}
    set_tolerances(state, compensator_gaps=[0], auto_pick_gap=False)
    chosen = run_tolerance_analysis(state, monte_carlo=False)
    assert chosen.compensator_gaps == [0] and not chosen.gap_was_picked
    assert all(len(row.gap_changes_mm) == 1 for row in chosen.sensitivity)


def test_a_gap_inside_an_assembly_is_not_picked():
    """It is fixed, so no shim can set it; a gap beside the assembly is still tried."""
    state = doublet_pair_state()
    set_tolerances(state, included_tolerances=["focal_length_percent"])
    make_assembly(state, 0, 1)
    result = run_tolerance_analysis(state, monte_carlo=False)
    assert result.gap_pick_scores == {} and result.compensator_gaps == []
    assert "no gap was tried" in _method_html(result)


def test_refocused_alone_the_shimmed_gap_has_its_own_error():
    """A gap that is not adjusted is as it was built. The builds with it set are the same
    whatever its tolerance."""
    runs = []
    for gap_mm in (0.0, 1.0):
        state = doublet_pair_state()
        set_tolerances(
            state,
            included_tolerances=["gap_mm", "decentre_mm"],
            gap_mm=gap_mm,
            compensator_gaps=[0],
            monte_carlo_builds=3,
        )
        runs.append(run_tolerance_analysis(state).monte_carlo)
    exact, loose = runs
    np.testing.assert_array_equal(exact.worst_strehl, loose.worst_strehl)
    changes = np.abs(exact.refocus_only_worst_strehl - loose.refocus_only_worst_strehl)
    assert np.all(changes > 1e-6)


def test_zero_builds_in_the_set_leave_out_the_monte_carlo():
    state = doublet_pair_state()
    set_tolerances(state, included_tolerances=["decentre_mm"], monte_carlo_builds=0)
    result = run_tolerance_analysis(state)
    assert result.monte_carlo is None and "no builds were simulated" in build_tolerance_report(
        result
    )


@pytest.mark.parametrize("points, words", [(13, "four diagonals"), (5, "one scanner"), (1, "axis")])
def test_the_report_gives_the_number_of_field_points_traced(mounting_result, points, words):
    _state, result = mounting_result
    chosen = {13: GRID_POINTS, 5: LINE_POINTS, 1: GRID_POINTS[:1]}[points]
    text = _method_html(replace(result, grid=replace(result.grid, points=list(chosen))))
    fields = text.split("<b>Fields</b>: ")[1].split("</li>")[0]
    assert words in fields and (f"{points} points" in fields) == (points > 1)


def test_the_result_is_plain_numbers(mounting_result):
    _state, result = mounting_result
    data = result.to_dict()
    assert data["field_grid"]["max_angle_deg"] == 2.0 and len(data["field_grid"]["points"]) == 13
    assert data["tolerance_set"]["decentre_mm"] == 0.1
    assert {"strehl_change", "refocus_only_strehl_change", "focal_tilt_mrad"} <= set(
        data["sensitivity"][0]
    )
    assert all(row["limit"] is None or math.isfinite(row["limit"]) for row in data["holder_spec"])


def test_progress_is_reported_from_start_to_end():
    state = doublet_pair_state()
    set_tolerances(state, included_tolerances=["decentre_mm"])
    seen = []
    told = lambda fraction, text: seen.append((fraction, text))  # noqa: E731
    result = run_tolerance_analysis(state, told, False)
    fractions = [fraction for fraction, _text in seen]
    assert fractions[0] == 0.0 and fractions == sorted(fractions) and seen[-1][1] == "Done"
    # It moves with every error, in the sensitivity and in the holder spec.
    for part in ("Sensitivity", "Holder spec"):
        steps = {fraction for fraction, text in seen if text.startswith(part)}
        assert len(steps) >= len(result.sensitivity), part


def test_a_separate_evaluation_plane_is_where_the_analysis_judges_and_refocuses():
    """The analysis of a design with an intermediate image as its evaluation plane (#253): the
    lens behind the plane has no sensitivity, the lens in front of it has, the result and the
    report name the plane, and a design without one says nothing of it."""
    bench = Bench(empty=True)
    bench.add_lens("AC254-100-A", front_z_mm=100.0)
    bench.add_lens("AC254-050-A", front_z_mm=300.0)
    bench.set_field(0, diameter_mm=8.0, angle_deg=2.0, wavelength_nm=587.6)
    bench.autofocus()
    state = bench.state()
    set_tolerances(state, included_tolerances=["decentre_mm", "tilt_deg"], tilt_deg=0.2)
    plain = run_tolerance_analysis(state, monte_carlo=False)
    assert "evaluation_z_mm" not in plain.to_dict() and plain.notes == []
    set_evaluation_plane(state, 203.7)
    result = run_tolerance_analysis(state, monte_carlo=False)
    assert result.evaluation_z_mm == pytest.approx(203.7)
    assert result.to_dict()["evaluation_z_mm"] == pytest.approx(203.7)
    assert any("evaluation plane" in note for note in result.notes)
    changes = {
        (row.term.element_index, row.term.error): row.strehl_change for row in result.sensitivity
    }
    assert all(change == 0.0 for (index, _), change in changes.items() if index == 1)
    assert changes[(0, "tilt_x_deg")] < -1e-3
    assert 106.5 < result.nominal.image_z_mm < 300.0
    page = build_tolerance_report(result)
    assert "the evaluation plane (z = 203.7 mm" in page
    assert "the evaluation plane (z = " not in _method_html(plain)


def test_the_ranked_plot_has_an_axis_when_no_error_lowers_the_strehl_ratio(mounting_result):
    """Every error raising the Strehl ratio (all drops negative) must not leave the plot's axis
    from 0 to 0 (matplotlib warns of identical limits; the tests make warnings errors)."""
    _state, result = mounting_result
    rows = [
        replace(row, strehl_change=0.01, refocus_only_change=0.01) for row in result.sensitivity
    ]
    figure = draw_ranked(replace(result, sensitivity=rows))
    left, right = figure.axes[0].get_xlim()
    assert left == 0.0 and right > 0.0


def test_a_refocus_that_does_not_converge_is_in_the_notes_and_the_numbers(monkeypatch):
    """A design 60 mm out of focus is refocused to its focus (nothing noted); with the most
    steps cut to one, its builds are marked, counted in the Monte Carlo and noted (#281)."""
    state = doublet_pair_state()
    state = replace(state, image_z=state.image_z - 60.0, tolerances=state.tolerances)
    set_tolerances(
        state, included_tolerances=["decentre_mm"], decentre_mm=0.1, monte_carlo_builds=2
    )
    converged = run_tolerance_analysis(state)
    assert converged.nominal.refocus_converged and converged.nominal.refocus_mm > 55.0
    assert not any("converge" in note for note in converged.notes)
    assert "refocus_not_converged_builds" not in converged.to_dict()["monte_carlo"]
    monkeypatch.setattr("raycrafter.core.tolerancing.REFOCUS_MOST_STEPS", 1)
    result = run_tolerance_analysis(state)
    assert not result.nominal.refocus_converged
    assert result.monte_carlo.unconverged_builds == 2
    (note,) = [note for note in result.notes if "converge" in note]
    # Each build once: the design, each error at + and -, and the Monte Carlo (no shimmed gap,
    # so no second set refocused alone).
    assert not result.compensator_gaps
    judged = 1 + 2 * len(result.sensitivity) + 2  # all of them 60 mm out, none converged
    assert note.startswith(f"The refocus did not converge for {judged} of the {judged} builds")
    assert result.to_dict()["nominal"]["refocus_converged"] is False
