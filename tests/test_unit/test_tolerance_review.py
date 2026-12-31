"""What the second review of tolerancing found (#611): errors of thought, each with the bench that showed it."""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from raycrafter import Bench
from raycrafter.core.availability import collects_light
from raycrafter.core.found_on_bench import with_scanner
from raycrafter.core.gap_search import GapChange, GapsOptimisation
from raycrafter.core.perturbation import SOURCE_INDEX, ElementErrors, is_known_only_as_a_whole
from raycrafter.core.quick_builds import simulated_builds, strehl_of_build
from raycrafter.core.tolerance_analyses import run_tolerance_analysis
from raycrafter.core.tolerances import lens_tolerances
from raycrafter.core.tolerancing import (
    evaluate_build,
    field_grid,
    tolerancing_unavailable_reason,
)
from raycrafter.report.comparison_metrics import MetricRow, best_columns
from raycrafter.report.tolerance_report import _other_effects_table


def microscope(focal_mm: float = 20.0, aperture: float = 0.5) -> Bench:
    """A datasheet objective and a tube lens: ten times, or more."""
    bench = Bench(empty=True)
    bench.set_finite_object(True)
    objective = bench.add_objective(focal_mm, aperture, 1.0, working_distance_mm=2.0)
    bench.add_lens("AC508-200-A", front_z_mm=objective.back_z_mm + 100.0)
    bench.set_field_wavelengths([550.0])
    bench.autofocus("wavefront")
    return bench


@pytest.mark.parametrize("part, beam_mm, wavelength_nm", [("A240TM-A", 7.0, 780.0)])
def test_an_asphere_of_another_focal_length_is_as_good(part, beam_mm, wavelength_nm):
    """Only its radius was changed: a Strehl ratio of 0.05 for 1 per cent."""
    bench = Bench(empty=True)
    bench.add_lens(part, front_z_mm=20.0)
    bench.set_field(0, diameter_mm=beam_mm, wavelength_nm=wavelength_nm)
    bench.autofocus("wavefront")
    state = bench.state()
    grid = field_grid(state)
    for percent in (1.0, -1.0):
        build = evaluate_build(state, grid, {0: ElementErrors(focal_length_percent=percent)})
        assert build.worst_strehl > 0.95


def test_a_microscope_is_focused_with_the_object():
    """With only the camera refocused, nine builds in ten had no image worth the name."""
    state = microscope().state()
    grid = field_grid(state)
    assert grid.sets_object
    build = evaluate_build(state, grid, {0: ElementErrors(focal_length_percent=1.0)})
    assert build.object_change_mm == pytest.approx(0.2, abs=0.005)  # 1 % of 20 mm
    assert abs(build.refocus_mm) < 0.05 and build.worst_strehl > 0.95
    moved = {SOURCE_INDEX: ElementErrors(gap_mm=0.5)}
    assert evaluate_build(state, grid, moved).object_change_mm == pytest.approx(-0.5, abs=0.005)
    assert strehl_of_build(state, grid, moved).min() > 0.95  # the searches' builds too
    *_, builds = simulated_builds(state, [550.0], 10, 10, lambda _share, _words: None)
    assert builds.strehl.min() > 0.8 and builds.adjusted_gap is None


def test_an_object_that_is_not_magnified_stays_where_it_is():
    bench = Bench(empty=True)
    bench.set_finite_object(True)
    bench.add_lens("AC254-100-A", front_z_mm=350.0)
    bench.autofocus()
    assert not field_grid(bench.state()).sets_object


def test_an_objective_of_many_lenses_is_one_aligned_part():
    bench = Bench(empty=True)
    bench.add_instrument("twinkle")
    state = bench.state()
    objective = state.elements[-1]
    assert is_known_only_as_a_whole(objective)
    errors = lens_tolerances(state, len(state.elements) - 1)
    assert errors.focal_length_percent == errors.wedge_deg == 0.0 < errors.decentre_mm


def test_an_ideal_lens_is_not_tilted():
    bench = Bench(empty=True)
    bench.add_paraxial_lens(10.0, front_z_mm=50.0, diameter_mm=10.0)
    errors = lens_tolerances(bench.state(), 0)
    assert errors.tilt_deg == 0.0 and "ideal" in errors.basis["tilt_deg"]


def test_a_scanners_place_is_off_and_not_the_beam_in_front_of_it():
    from raycrafter.core.build_limits import SCANNER_LIMITS
    from raycrafter.core.fast_trace import Light

    bench = Bench(empty=True)
    bench.add_lens("AC254-050-B", front_z_mm=50.0)
    bench.set_field(0, diameter_mm=4.0, wavelength_nm=920.0)
    bench.lock_source_gap(False)
    bench.autofocus()
    state = SCANNER_LIMITS.put_on(bench.state())
    light = Light(semi_diameter_mm=2.0, field_deg=3.0, wavelengths_nm=(920.0,))
    scanning = with_scanner(state, light, None)
    own = scanning.tolerances.element_tolerances[scanning.elements[0].element_id]
    assert (own.decentre_mm, own.gap_mm) == (1.0, 1.0)
    assert scanning.tolerances.source_decentre_mm < 1.0 > scanning.tolerances.source_gap_mm


def test_a_design_that_collects_light_or_makes_a_line_says_so_before_it_runs():
    guide = Bench(empty=True)
    guide.add_lens("ACL50832U-A", front_z_mm=60.0)
    guide.set_light_guide(diameter_mm=5.0, numerical_aperture=0.4)
    assert not collects_light(guide.state())  # no detector: what the light is for is not known
    guide.set_detector(part_number="PDA45")
    assert collects_light(guide.state())
    assert "collects light" in tolerancing_unavailable_reason(guide.state())
    line = Bench(empty=True)
    line.add_lens("LJ1703RM-A", front_z_mm=80.0)
    line.autofocus()
    assert "a line" in tolerancing_unavailable_reason(line.state())


def test_nothing_is_best_where_the_numbers_read_the_same():
    row = MetricRow("Spot", "µm", "lower", 2)
    assert best_columns(row, [2.501, 2.504]) == set()
    assert best_columns(row, [2.501, 2.504, 2.6]) == {0, 1}
    assert best_columns(row, [2.5, 2.6]) == {0}


def test_the_gap_optimiser_says_when_the_detector_gets_less_light():
    """The sharpest spot halved a light guide's light on a photomultiplier, and nothing said so."""
    check = SimpleNamespace(missed=[], task=SimpleNamespace(met=True), rays_through=(1,))
    result = GapsOptimisation(
        request=None,
        changes=(GapChange(0, "", 1.0, 2.0),),
        before=check,
        after=check,
        stopped=False,
        starting_points=1,
        same_design=1,
        unsettled_gaps=(),
        gaps_at_limit=(),
        trials=1,
        design="",
        light_on_detector=(0.957, 0.532),
    )
    assert result.notes()[0].startswith("Less light on the detector: 53.2 %")
    better = replace(result, light_on_detector=(0.5, 0.6))
    assert better.notes() == ["60.0 % of the light reaches the detector, and 50.0 % before"]


def test_how_far_the_object_moves_in_the_builds_is_shown():
    state = microscope().state()
    state.tolerances = replace(state.tolerances, monte_carlo_builds=10)
    result = run_tolerance_analysis(state, builds_only=True)
    moved = result.monte_carlo.object_change_um
    assert moved.size == 10 and np.ptp(moved) > 10.0
    assert "object_change_um" in str(result.to_dict())
    assert "Object moved to focus" in _other_effects_table(result)
