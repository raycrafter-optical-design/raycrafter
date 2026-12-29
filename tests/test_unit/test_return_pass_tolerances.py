"""Build errors of a design with a return pass (#588): a lens met twice has one set of errors.

The signs are proved as those of the return pass itself are (``test_return_pass_optics``): whatever
the lenses' errors, light sent back along the way it came out returns to where it began, as the
whole path is its own mirror image. A decentre, tilt, wedge or turn wrong on one pass breaks this.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from raycrafter.control.tools import DesignTools
from raycrafter.core import return_pass
from raycrafter.core.perturbation import ElementErrors, PerturbedState, perturbed
from raycrafter.core.state import OpticalState, PlacedLens
from raycrafter.core.tolerance_analyses import (
    RETURN_PASS_NOTE,
    evaluate_errors,
    run_tolerance_analysis,
)
from raycrafter.core.tolerance_terms import error_terms
from raycrafter.core.tolerances import compensator_gap_indices, tolerance_set_summary
from raycrafter.core.tolerancing import tolerancing_unavailable_reason
from tests.return_pass_benches import double_pass_bench, tools_for_empty_bench
from tests.test_unit.test_return_pass_optics import BENCHES, bench_of, traced

ALL_ERRORS = ElementErrors(
    decentre_x_mm=0.3,
    decentre_y_mm=-0.2,
    tilt_x_deg=0.8,
    tilt_y_deg=-0.5,
    wedge_x_deg=0.3,
    wedge_y_deg=0.2,
    focal_length_percent=1.0,
    centre_thickness_mm=0.2,
    gap_mm=0.7,
    turn_deg=1.5,
)


def way_back_error_mm(build: OpticalState) -> float:
    """How far rays sent back along their way out land from where they began."""
    mirror = return_pass.layout(build).mirror
    build = replace(build, image_z=2.0 * build.elements[mirror].z)
    x, y = np.array([0.5, -1.0, 1.5, 0.0]), np.array([1.0, 0.7, -1.2, 0.0])
    slope_x, slope_y = np.array([0.0, 0.002, -0.003, 0.004]), np.array([0.001, 0.0, 0.003, -0.002])
    x_out, y_out, l_out, m_out = traced(build, x, y, slope_x, slope_y)
    assert np.all(np.isfinite(x_out))
    x_back, y_back, _l, _m = traced(build, x_out, y_out, -l_out, -m_out)
    return float(np.max(np.hypot(x_back - x, y_back - y)))


def errors_of_every_lens(state: OpticalState) -> dict[int, ElementErrors]:
    """``ALL_ERRORS``, a little different for each lens of the first pass."""
    mirror = return_pass.layout(state).mirror
    errors = {}
    for index, element in enumerate(state.elements[:mirror]):
        if isinstance(element, PlacedLens):
            values = {name: value * (1.0 + 0.3 * index) for name, value in vars(ALL_ERRORS).items()}
            if element.is_paraxial or element.is_black_box:
                values["centre_thickness_mm"] = 0.0
            errors[index] = ElementErrors(**values)
    return errors


@pytest.mark.parametrize("name", list(BENCHES))
def test_light_sent_back_through_a_build_returns_to_where_it_began(name):
    state = bench_of(*BENCHES[name])
    build = perturbed(state, errors_of_every_lens(state))
    assert isinstance(build, PerturbedState)
    assert return_pass.difference(build) is None  # places and lenses are exact mirror images
    assert way_back_error_mm(build) < 1e-9


@pytest.mark.parametrize("wrong", ["tilt_x_deg", "tilt_y_deg", "wedge_x_deg", "decentre_y_mm"])
def test_a_wrong_sign_on_the_way_back_would_be_seen(wrong):
    state = bench_of(*BENCHES["an achromat"])
    build = perturbed(state, {0: ALL_ERRORS})
    again = build.elements[2].element_id
    met = build.misalignments[again]
    build.misalignments[again] = replace(met, **{wrong: -getattr(met, wrong)})
    assert way_back_error_mm(build) > 1e-4


def test_the_wedge_is_on_the_surface_met_first_on_the_way_back():
    state = bench_of(*BENCHES["an achromat"])
    build = perturbed(state, {0: ElementErrors(wedge_x_deg=0.3)})
    again = build.elements[2].element_id
    build.misalignments[again] = replace(build.misalignments[again], wedge_is_in_front=False)
    assert way_back_error_mm(build) > 1e-4


# ---------------------------------------------------------------------- the size of the effect


def mirror_at_focus() -> DesignTools:
    """A collimated beam, an achromat (f = 200 mm) with a flat mirror in its focus, and the light sent
    back; behind it an ideal lens of the same focal length focuses the beam that comes out."""
    tools = tools_for_empty_bench()
    tools.add_lens("ACT508-200-A")
    tools.autofocus()
    focus_mm = tools.model.state.image_z - tools.model.state.elements[0].back_z
    tools.add_mirror(incidence_deg=0.0)
    tools.set_gap(0, focus_mm)
    tools.add_paraxial_lens(focal_length_mm=200.0, diameter_mm=50.0)
    tools.send_light_back(1)
    tools.set_field(0, diameter_mm=10.0)
    tools.autofocus()
    return tools


def object_at_focus() -> DesignTools:
    """An object point in the focus of the achromat, the light collimated at the mirror, and the image
    where the light comes back to."""
    tools = tools_for_empty_bench()
    tools.set_finite_object(True)
    tools.add_lens("ACT508-200-A")
    tools.move_element(0, 250.0)
    tools.put_source_on_focus()
    tools.add_mirror(incidence_deg=0.0)
    tools.set_gap(0, 50.0)
    tools.send_light_back(1)
    tools.autofocus()
    return tools


def image_shifts_um(tools: DesignTools) -> tuple[float, float]:
    """How far 0.1 mm of decentre moves the image: of the lens met twice, and of a lens that is
    decentred on its first pass only."""
    errors = {0: ElementErrors(decentre_y_mm=0.1)}
    met_twice = evaluate_errors(tools.model.state, errors)["axis_image_shift_um"]
    tools.release_return_pass()
    return met_twice, evaluate_errors(tools.model.state, errors)["axis_image_shift_um"]


def test_with_the_mirror_at_the_focus_a_decentre_moves_the_image_by_almost_nothing():
    """The second meeting undoes the first, so 0.1 mm of decentre moves the image by 0.01 um; taken as
    two lenses with errors of their own, each moves it by 100 um (82 um RMS over random builds)."""
    met_twice, first_pass_only = image_shifts_um(mirror_at_focus())
    assert met_twice < 0.02
    assert first_pass_only == pytest.approx(100.0, rel=0.02)


def test_with_collimated_light_at_the_mirror_a_decentre_counts_twice():
    met_twice, first_pass_only = image_shifts_um(object_at_focus())
    assert first_pass_only == pytest.approx(100.0, rel=0.02)
    assert met_twice == pytest.approx(200.0, rel=0.02)


# ------------------------------------------------------------------------------- the lengths


def test_a_longer_gap_is_passed_twice_and_what_is_behind_keeps_its_distance_from_the_parting():
    state = double_pass_bench().model.state  # iris, two lenses, mirror, two again, a lens
    z = np.array([each.z for each in state.elements])
    moved = np.array([e.z for e in perturbed(state, {1: ElementErrors(gap_mm=0.5)}).elements]) - z
    np.testing.assert_allclose(moved, [0.0, 0.0, 0.5, 0.5, 0.5, 1.0, 1.0], atol=1e-9)
    # The gap in front of the first element met twice: the light passes it again on its way out.
    build = perturbed(state, {1: ElementErrors(centre_thickness_mm=0.1)})
    moved = np.array([each.z for each in build.elements]) - z
    np.testing.assert_allclose(moved, [0.0, 0.0, 0.1, 0.1, 0.1, 0.1, 0.2], atol=1e-9)
    assert build.image_z - state.image_z == pytest.approx(0.2)


def test_what_is_held_to_the_last_return_element_moves_with_it():
    tools = double_pass_bench()
    state = tools.model.state
    gap_mm = state.elements[6].z - state.elements[5].back_z
    tools.lock_gap(5)
    build = perturbed(state, {2: ElementErrors(gap_mm=0.4)})
    assert build.elements[6].z - build.elements[5].back_z == pytest.approx(gap_mm)


def test_the_gap_behind_the_way_back_has_an_error_of_its_own():
    state = double_pass_bench().model.state
    build = perturbed(state, {5: ElementErrors(gap_mm=0.4)})
    moved = [now.z - was.z for now, was in zip(build.elements, state.elements)]
    assert moved == pytest.approx([0.0] * 6 + [0.4])


# --------------------------------------------------------------------------- one set of errors


def test_each_lens_met_twice_has_one_set_of_errors():
    state = double_pass_bench().model.state
    places = return_pass.layout(state)
    of_way_back = [t for t in error_terms(state, []) if places.is_return(t.element_index)]
    assert [(t.element_index, t.error) for t in of_way_back] == [(5, "gap_mm")]
    assert "way back" in of_way_back[0].name
    assert [each["element"] for each in tolerance_set_summary(state)["lenses"]] == [1, 2, 6]


def test_errors_given_to_the_way_back_are_refused_with_the_element_to_give_them_to():
    state = double_pass_bench().model.state
    with pytest.raises(ValueError, match="give its errors to element 1"):
        evaluate_errors(state, {5: ElementErrors(decentre_y_mm=0.1)})
    with pytest.raises(ValueError, match="error to element 1"):
        perturbed(state, {4: ElementErrors(gap_mm=0.1)})


def test_a_shimmed_gap_of_the_way_back_is_the_first_passs():
    tools = double_pass_bench()
    changed = tools.changed_design(dict(compensator_gaps=[4]), {"5": {"tilt_deg": 0.3}})
    assert compensator_gap_indices(changed) == [1]
    assert list(changed.tolerances.element_tolerances) == [changed.elements[1].element_id]


def test_one_build_shims_the_gaps_that_the_tolerance_set_would():
    state = double_pass_bench().model.state
    errors = {1: ElementErrors(gap_mm=0.3)}
    on_the_way_back = evaluate_errors(state, errors, compensator_gaps=[4])
    assert on_the_way_back["compensator_gaps"] == [1]
    on_the_way_there = evaluate_errors(state, errors, compensator_gaps=[1])
    assert on_the_way_back["build"]["worst_strehl"] == on_the_way_there["build"]["worst_strehl"]
    assert on_the_way_back["refocus_um"] == on_the_way_there["refocus_um"]
    with pytest.raises(ValueError, match="always refocused"):
        evaluate_errors(state, errors, compensator_gaps=[len(state.elements) - 1])
    with pytest.raises(ValueError, match="no element"):
        evaluate_errors(state, errors, compensator_gaps=[-1])


def test_the_analysis_runs():
    tools = mirror_at_focus()
    assert tolerancing_unavailable_reason(tools.model.state) == ""
    tools.set_tolerances(monte_carlo_builds=3, included_tolerances=["decentre_mm", "tilt_deg"])
    result = run_tolerance_analysis(tools.model.state)
    assert RETURN_PASS_NOTE in result.notes
    assert {row.term.element_index for row in result.sensitivity} == {0, 1, 3}
    assert result.monte_carlo.builds == 3
    # The lens met twice hardly moves the image; the one behind moves it by its own decentre.
    by_term = {(r.term.element_index, r.term.error): r.axis_image_um for r in result.sensitivity}
    assert by_term[(0, "decentre_y_mm")] < 0.05 < 40.0 < by_term[(3, "decentre_y_mm")]
