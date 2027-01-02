"""What to make adjustable (#642), and the loss that is only a tilted focal plane."""

from dataclasses import replace

import numpy as np
import pytest

from raycrafter.core import tolerance_adjustments
from raycrafter.core.build_model import imaging_model
from raycrafter.core.model import OpticalModel
from raycrafter.core.perturbation import ElementErrors, perturbed
from raycrafter.core.tolerance_adjustments import CENTRING, TIP_TILT, plan_adjustments
from raycrafter.core.tolerance_advice import advise
from raycrafter.core.tolerance_analyses import run_tolerance_analysis
from raycrafter.core.tolerance_terms import error_terms
from raycrafter.core.tolerances import set_element_tolerances, set_tolerances
from raycrafter.core.tolerancing import (
    STREHL_PUPIL_SAMPLES,
    evaluate_build,
    field_grid,
    judged_waves,
)
from raycrafter.report.tolerance_adjustable import adjustments_card
from tests.test_unit.test_tolerance_analyses import doublet_pair_state

PARABOLAS = (1, 2)  # their indices in the scan engine, between its scan mirrors


@pytest.fixture(scope="module")
def parabolas():
    """The parabolic scan engine with a beam wide enough to be spoilt by its mirrors' angles, and
    nothing else off."""
    model = OpticalModel(empty=True)
    model.add_instrument("parabolic_scan_engine", {})  # with its ideal scan lens
    state = model.state
    state = replace(state, fields=[replace(each, diameter_mm=8.0) for each in state.fields])
    state.ignore_field_curvature = False  # a flat focal plane
    set_tolerances(state, included_tolerances=["tilt_deg", "turn_deg"])
    return state


@pytest.fixture(scope="module")
def plan(parabolas):
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(tolerance_adjustments, "TRACED_BUILDS", 8)
        return plan_adjustments(parabolas, field_grid(parabolas))


def test_the_angles_of_the_parabolas_are_what_to_adjust(parabolas, plan):
    first = plan.adjustments[0]
    assert first.kind == TIP_TILT
    assert first.element_index in PARABOLAS
    # Set, the builds are nearly as good as the design; each adjustment helps
    design = evaluate_build(parabolas, field_grid(parabolas), {}).worst_strehl
    assert plan.focus_only_median < design - 0.2
    assert plan.adjustments[-1].median_strehl > design - 0.05
    sums = [plan.focus_only_median + plan.focus_only_nine_in_ten]
    sums += [each.median_strehl + each.nine_in_ten_strehl for each in plan.adjustments]
    assert np.all(np.diff(sums) > 0.0)


def test_each_adjustment_says_how_far_and_how_finely(plan):
    for each in plan.adjustments:
        assert each.is_angle and 0.0 < each.precision < each.travel < 1.0
    card = adjustments_card(plan)
    assert "tip and tilt" in card and "′" in card and "Focus only" in card


def test_one_parabola_makes_up_for_the_other(parabolas):
    """The adjusted build traced alone: a tilt of the first is nearly undone by the second."""
    grid = field_grid(parabolas)
    first, second = PARABOLAS
    spoilt = {first: ElementErrors(tilt_x_deg=0.15)}
    alone = evaluate_build(parabolas, grid, spoilt).worst_strehl
    best = max(
        evaluate_build(
            parabolas, grid, {**spoilt, second: ElementErrors(tilt_x_deg=tilt)}
        ).worst_strehl
        for tilt in (-0.15, 0.15)
    )
    assert best > alone + 0.2


def test_a_lens_off_its_axis_is_to_be_centred(monkeypatch):
    monkeypatch.setattr(tolerance_adjustments, "TRACED_BUILDS", 8)
    state = doublet_pair_state()
    set_tolerances(state, included_tolerances=["decentre_mm"], decentre_mm=0.0)
    set_element_tolerances(state, 1, decentre_mm=1.0)
    found = plan_adjustments(state, field_grid(state))
    assert [(each.element_index, each.kind) for each in found.adjustments] == [(1, CENTRING)]


def test_a_design_that_loses_little_has_nothing_to_adjust(monkeypatch):
    monkeypatch.setattr(tolerance_adjustments, "TRACED_BUILDS", 4)
    state = doublet_pair_state()
    set_tolerances(state, included_tolerances=["decentre_mm"], decentre_mm=0.005)
    found = plan_adjustments(state, field_grid(state))
    assert found.adjustments == [] and "No adjustment" in adjustments_card(found)


def test_a_wave_refocused_is_the_wave_traced_there(parabolas):
    build = perturbed(parabolas, {1: ElementErrors(tilt_x_deg=0.1)})
    lights = field_grid(parabolas).lights[:3]
    here = judged_waves(build, lights, STREHL_PUPIL_SAMPLES)
    there = judged_waves(replace(build, image_z=build.image_z + 0.3), lights, STREHL_PUPIL_SAMPLES)
    for before, traced in zip(here, there, strict=True):
        moved = before.refocused(0.3)
        assert moved.rms_waves == pytest.approx(traced.rms_waves, abs=1e-4)
        assert moved.strehl(True)[0] == pytest.approx(traced.strehl(True)[0], abs=1e-3)


def test_its_own_focus_takes_out_the_tilt_and_not_the_blur(parabolas):
    """The scan mirror's tilt mostly tilts the focal plane; a parabola's blurs every field."""
    grid = field_grid(parabolas)
    design = evaluate_build(parabolas, grid, {}, with_other_way=True).worst_strehl
    of_scanner = evaluate_build(
        parabolas, grid, {0: ElementErrors(tilt_x_deg=1.0 / 6.0)}, with_other_way=True
    )
    assert of_scanner.focal_tilt_mrad > 5.0
    assert of_scanner.worst_strehl < design - 0.1
    assert of_scanner.other_way_strehl > design - 0.03
    of_parabola = evaluate_build(
        parabolas, grid, {1: ElementErrors(tilt_x_deg=1.0 / 6.0)}, with_other_way=True
    )
    assert of_parabola.worst_strehl <= of_parabola.other_way_strehl < design - 0.2


def test_the_analysis_holds_the_plan_and_the_other_way_of_judging(parabolas, monkeypatch):
    monkeypatch.setattr(tolerance_adjustments, "TRACED_BUILDS", 3)
    state = replace(parabolas, tolerances=replace(parabolas.tolerances, monte_carlo_builds=6))
    told = []
    result = run_tolerance_analysis(state, lambda fraction, text: told.append(fraction))
    assert result.adjustments is not None and result.to_dict()["adjustments"]["adjustments"]
    advice = advise(result)
    assert advice.other_way_median >= advice.median_strehl
    assert told == sorted(told) and told[-1] == 1.0


def test_nothing_inside_an_assembly_is_offered():
    model = OpticalModel(empty=True)
    model.add_instrument("parabolic_scan_engine", {})
    terms = error_terms(model.state, [])
    build_model = imaging_model(model.state, field_grid(model.state), terms, [])
    kinds = {choice.kind for choice in tolerance_adjustments._choices(model.state, build_model)}
    assert kinds == {tolerance_adjustments.TIP_TILT, tolerance_adjustments.TURN}
