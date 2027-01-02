"""Mirrors after coarse and after fine alignment (#642)."""

from dataclasses import replace

import numpy as np
import pytest

from raycrafter.core.model import OpticalModel
from raycrafter.core.tolerance_advice import advise
from raycrafter.core.tolerance_analyses import run_tolerance_analysis
from raycrafter.core.tolerance_set import tolerances_from_file, tolerances_to_file
from raycrafter.core.tolerance_terms import error_terms, fine_terms_of
from raycrafter.core.tolerances import set_element_tolerances, set_tolerances
from raycrafter.report.tolerance_report import build_tolerance_report
from tests.test_unit.test_tolerance_analyses import doublet_pair_state

BUILDS = 6
COARSE, FINE = 10.0 / 60.0, 3.0 / 60.0


def engine():
    model = OpticalModel(empty=True)
    model.add_instrument("parabolic_scan_engine", {})
    return model.state


@pytest.fixture(scope="module")
def analysed():
    state = engine()
    set_tolerances(state, included_tolerances=["tilt_deg", "turn_deg"], monte_carlo_builds=BUILDS)
    partial = []
    result = run_tolerance_analysis(state, on_partial=partial.append, partial_every=3)
    return state, result, partial


def test_a_mirrors_angles_are_not_the_lens_mounts():
    state = engine()
    set_tolerances(state, tilt_deg=0.01)
    angles = [term for term in error_terms(state, []) if term.fine_tolerance is not None]
    assert {term.error for term in angles} == {"tilt_x_deg", "tilt_y_deg", "turn_deg"}
    assert all(term.tolerance == COARSE and term.fine_tolerance == FINE for term in angles)


def test_a_mirrors_own_angle_is_used_for_both():
    state = engine()
    set_element_tolerances(state, 1, tilt_deg=0.02)
    fine = {(t.element_index, t.error): t.tolerance for t in fine_terms_of(error_terms(state, []))}
    assert fine[1, "tilt_x_deg"] == 0.02 and fine[1, "turn_deg"] == FINE
    assert fine[2, "tilt_x_deg"] == FINE


def test_lenses_have_no_fine_alignment():
    assert fine_terms_of(error_terms(doublet_pair_state(), [])) == []


def test_the_same_builds_are_better_after_fine_alignment(analysed):
    _state, result, _partial = analysed
    fine = result.fine_alignment
    assert fine.builds == result.monte_carlo.builds == BUILDS
    assert np.all(fine.worst_strehl >= result.monte_carlo.worst_strehl)
    advice = advise(result)
    assert advice.fine_nine_in_ten > advice.nine_in_ten_strehl + 0.1
    assert result.to_dict()["fine_alignment"]["builds"] == BUILDS


def test_the_report_gives_both_and_says_finer_may_be_possible(analysed):
    state, result, partial = analysed
    page = build_tolerance_report(result, "Engine", state)
    assert "after coarse alignment only of the mirrors, and" in page
    assert "±10′ (coarse alignment only) or ±3′ (fine alignment)" in page
    assert "Finer alignment may be possible" in page and "wavefront sensor" in page
    assert 'live-banner"' not in page
    # While they are simulated the page says which, and keeps reloading
    assert result.is_complete and not any(each.is_complete for each in partial)
    assert "Monte Carlo after fine alignment under way" in build_tolerance_report(
        partial[-1], "Engine", state
    )


def test_no_second_result_where_the_angles_cost_nothing():
    state = engine()
    set_tolerances(
        state,
        included_tolerances=["tilt_deg"],
        monte_carlo_builds=2,
        mirror_coarse_tilt_deg=0.002,
        mirror_fine_tilt_deg=0.001,
    )
    assert run_tolerance_analysis(state).fine_alignment is None


def test_both_angles_are_saved_and_an_older_file_has_the_defaults():
    state = engine()
    ids = [element.element_id for element in state.elements]
    data = tolerances_to_file(state.tolerances, ids)
    assert "mirror_coarse_tilt_deg" not in data  # a design that says nothing keeps its file
    assert tolerances_from_file(data, ids, "t").mirror_fine_tilt_deg == FINE
    changed = replace(state.tolerances, mirror_coarse_tilt_deg=0.1, mirror_fine_tilt_deg=0.02)
    assert tolerances_from_file(tolerances_to_file(changed, ids), ids, "t") == changed


def test_fine_alignment_cannot_be_the_coarser():
    model = OpticalModel(empty=True)
    with pytest.raises(ValueError, match="cannot leave mirrors further off"):
        model.set_tolerances(mirror_coarse_tilt_deg=0.05, mirror_fine_tilt_deg=0.1)


def test_a_figure_from_fewer_builds_says_so(analysed):
    """A report stopped during the second set of builds must not pass them off as all."""
    state, result, _partial = analysed
    fine = replace(result.fine_alignment, planned_builds=500)
    page = build_tolerance_report(replace(result, fine_alignment=fine), "Engine", state)
    assert f"so far: {fine.builds} of 500 builds" in page
