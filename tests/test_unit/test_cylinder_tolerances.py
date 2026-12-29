"""Tolerancing a design with cylindrical lenses (#402): the turn about the axis, as an error and
as a tolerance. Zemax's check of the builds is in the evaluation repo
(``designs/from_raycrafter/cylinder_crossed_pair``, ``perturbed``)."""

import json
from dataclasses import replace

import numpy as np
import pytest

from raycrafter import Bench
from raycrafter.core.perturbation import ElementErrors, perturbed
from raycrafter.core.project_file import load_project, project_to_dict, save_project
from raycrafter.core.tolerance_analyses import is_round, run_tolerance_analysis
from raycrafter.core.tolerance_set import DEFAULT_TURN_DEG
from raycrafter.core.tolerance_terms import error_terms
from raycrafter.core.tolerances import (
    ROUND_TURN_BASIS,
    lens_tolerances,
    set_element_tolerances,
    set_tolerances,
    tolerance_set_summary,
)
from raycrafter.core.tolerancing import field_grid, tolerancing_unavailable_reason
from raycrafter.report.tolerance_report import build_tolerance_report
from tests.test_unit.test_cylinders import bench, plano_convex, trace_rays


def crossed_pair():
    """Two plano-convex cylinders, the second turned by 90 degrees, the image between their
    line foci."""
    return bench(plano_convex(True), plano_convex(True, rotation_deg=90.0, z=25.0))


def test_a_turn_error_turns_a_cylinder_as_placing_it_turned_does():
    state = crossed_pair()
    turned = perturbed(state, {1: ElementErrors(turn_deg=2.0)})
    placed = crossed_pair()
    placed.elements[1] = replace(placed.elements[1], rotation_deg=92.0)
    x, y = np.array([1.0, -0.5, 1.5]), np.array([0.5, 1.2, -1.0])

    by_error, by_placing = trace_rays(turned, x, y), trace_rays(placed, x, y)
    unturned = trace_rays(state, x, y)

    assert np.allclose(by_error.x, by_placing.x, atol=1e-12)
    assert np.allclose(by_error.y, by_placing.y, atol=1e-12)
    assert np.abs(np.asarray(by_error.x) - np.asarray(unturned.x)).max() > 1e-3


def test_a_cylinder_has_a_turn_tolerance_and_a_round_lens_none():
    state = crossed_pair()
    cylinder = lens_tolerances(state, 0)
    assert cylinder.turn_deg == DEFAULT_TURN_DEG
    assert "assumed" in cylinder.basis["turn_deg"]

    round_state = Bench(empty=True)
    round_state.add_lens("LA1509-A")
    round_lens = lens_tolerances(round_state.state(), 0)
    assert round_lens.turn_deg == 0.0 and round_lens.basis["turn_deg"] == ROUND_TURN_BASIS
    set_element_tolerances(round_state.state(), 0, turn_deg=1.0)  # a round lens keeps none
    assert lens_tolerances(round_state.state(), 0).turn_deg == 0.0


def test_a_design_with_cylinders_is_toleranced_with_x_and_y_apart():
    state = crossed_pair()
    assert not tolerancing_unavailable_reason(state)
    assert not is_round(state, field_grid(state))
    names = [term.name for term in error_terms(state, [])]
    assert names.count("PCX: turn") == 2

    set_tolerances(state, included_tolerances=["decentre_mm", "turn_deg"])
    result = run_tolerance_analysis(state, monte_carlo=False)
    by_error = {(row.term.element_index, row.term.error): row for row in result.sensitivity}
    assert (1, "turn_deg") in by_error and (1, "decentre_x_mm") in by_error
    assert not any(limit.from_twin for limit in result.holder_limits)
    # turning the second cylinder of a crossed pair moves its focus along the axis
    assert abs(by_error[(1, "turn_deg")].refocus_um) > 1.0

    report = build_tolerance_report(result, state=state)
    assert "<th>Turn</th>" in report


def test_a_round_designs_report_has_no_turn_column():
    bench_round = Bench(empty=True)
    bench_round.add_lens("AC254-100-A")
    bench_round.set_field(0, diameter_mm=8.0, wavelength_nm=633.0)
    bench_round.autofocus()
    state = bench_round.state()
    set_tolerances(state, included_tolerances=["decentre_mm"])
    result = run_tolerance_analysis(state, monte_carlo=False)
    assert "Turn" not in build_tolerance_report(result, state=state)


def test_a_file_keeps_a_turn_tolerance_and_an_older_file_takes_the_default(tmp_path):
    state = crossed_pair()
    set_element_tolerances(state, 1, turn_deg=0.2)
    path = tmp_path / "turned.raycrafter"
    save_project(state, path)
    assert tolerance_set_summary(load_project(path)) == tolerance_set_summary(state)

    older = project_to_dict(crossed_pair())
    older["tolerances"] = project_to_dict(state)["tolerances"]
    for entry in older["tolerances"]["elements"]:
        del entry["turn_deg"]
    older["tolerances"]["included"].remove("turn_deg")
    old_path = tmp_path / "older.raycrafter"
    old_path.write_text(json.dumps(older))
    loaded = load_project(old_path)
    assert lens_tolerances(loaded, 1).turn_deg == DEFAULT_TURN_DEG
    assert "turn_deg" in loaded.tolerances.included_tolerances


@pytest.mark.parametrize("included", [["decentre_mm"], ["decentre_mm", "tilt_deg"]])
def test_a_file_that_left_kinds_out_does_not_gain_the_turn(tmp_path, included):
    state = crossed_pair()
    set_tolerances(state, included_tolerances=included)
    path = tmp_path / "some.raycrafter"
    save_project(state, path)
    assert load_project(path).tolerances.included_tolerances == included
