"""The tolerance analysis with each scan point judged at its own best focus (#646)."""

from dataclasses import replace

import numpy as np
import pytest

from raycrafter.core import own_focus, quick_builds
from raycrafter.core.aberrated_lens import from_waves
from raycrafter.core.build_model import imaging_model
from raycrafter.core.placement import make_paraxial_lens
from raycrafter.core.state import BeamField, OpticalState
from raycrafter.core.tolerance_advice import advise
from raycrafter.core.tolerance_analyses import run_tolerance_analysis
from raycrafter.core.tolerance_terms import error_terms
from raycrafter.core.tolerancing import (
    _mean_variance_at_best_focus,
    evaluate_build,
    field_grid,
)
from raycrafter.report.tolerance_report import build_tolerance_report

WAVELENGTH_NM = 632.8


def lens_with(aberrations: dict[str, float], ignore: bool | None) -> OpticalState:
    """An ideal lens with these Seidel aberrations (waves, at the edge of a +/- 5 degree field),
    a little wider than the beam, so that it cuts none of it."""
    lens = make_paraxial_lens(
        100.0, 10.0, diameter_mm=10.0, aberrations=from_waves(aberrations, 5.0, WAVELENGTH_NM)
    )
    beams = [
        BeamField(diameter_mm=9.8, wavelength_nm=WAVELENGTH_NM, angle_deg=angle)
        for angle in (0.0, 5.0)
    ]
    return OpticalState(
        elements=[lens],
        fields=beams,
        source_z=10.0,
        image_z=110.0,
        source_gap_locked=False,
        ignore_field_curvature=ignore,
    )


def test_field_curvature_counts_or_not_as_chosen():
    flat, free = (lens_with({"W220": 1.0}, ignore) for ignore in (False, True))
    on_a_plane = evaluate_build(flat, field_grid(flat), {}, with_other_way=True)
    in_focus = evaluate_build(free, field_grid(free), {}, with_other_way=True)
    assert on_a_plane.worst_strehl < 0.5
    assert in_focus.worst_strehl == pytest.approx(1.0, abs=2e-3)
    # Each says what the other would
    assert on_a_plane.other_way_strehl == pytest.approx(in_focus.worst_strehl, abs=1e-6)
    assert in_focus.other_way_strehl == pytest.approx(on_a_plane.worst_strehl, abs=1e-6)
    # The focal surface is measured all the same
    assert in_focus.focal_flatness_um == pytest.approx(on_a_plane.focal_flatness_um)
    assert in_focus.focal_flatness_um > 300.0


def test_astigmatism_counts_either_way():
    state = lens_with({"W222": 1.0}, True)
    assert evaluate_build(state, field_grid(state), {}).worst_strehl < 0.45


def test_nothing_changes_on_a_bench_without_scanners_until_it_is_chosen():
    untouched, flat = (lens_with({"W220": 0.5, "W131": 0.3}, ignore) for ignore in (None, False))
    first = evaluate_build(untouched, field_grid(untouched), {})
    second = evaluate_build(flat, field_grid(flat), {})
    np.testing.assert_array_equal(first.strehl, second.strehl)


def test_wavelengths_share_each_points_focus():
    """A colour error along the axis is not taken out by judging each point by itself."""
    state = lens_with({"W220": 1.0}, True)
    grid = field_grid(state, [WAVELENGTH_NM, 532.0])
    assert grid.own_focus and len(grid.lights) == 2 * len(grid.points)
    model = imaging_model(state, grid, [], [])
    groups = model.focus_groups.reshape(2, -1)
    np.testing.assert_array_equal(groups[0], groups[1])
    assert len(set(groups[0])) == len(grid.points)


def test_the_fast_builds_judge_as_the_traced_ones_do():
    state = lens_with({"W220": 1.0, "W222": 0.3, "W131": 0.2}, True)
    grid = field_grid(state)
    model = imaging_model(state, grid, error_terms(state, []), [])
    nothing = np.zeros((1, len(model.coordinates)))
    fast = model.strehl_of_lights(nothing)[0]
    traced = evaluate_build(state, grid, {}).strehl
    np.testing.assert_allclose(fast, traced, atol=0.01)
    assert model.worst_strehl(nothing)[0][0] == pytest.approx(traced.min(), abs=0.01)


def test_the_report_says_how_it_judged_and_what_the_other_way_gives():
    state = lens_with({"W220": 0.6}, True)
    tolerances = replace(state.tolerances, monte_carlo_builds=4)
    state = replace(state, tolerances=tolerances)
    result = run_tolerance_analysis(state)
    advice = advise(result)
    assert advice.ignores_field_curvature
    assert advice.median_strehl > advice.other_way_median + 0.2
    assert result.to_dict()["nominal"]["ignores_field_curvature"] is True
    page = build_tolerance_report(result)
    assert "Field curvature and tilt of the focal plane are not counted" in page
    assert "If the focal plane must be flat" in page
    flat = replace(state)
    own_focus.set_ignore_field_curvature(flat, False)
    page = build_tolerance_report(run_tolerance_analysis(flat))
    assert "tilt of the focal plane are not counted" not in page
    assert "may be curved or tilted" in page


def test_the_searches_builds_give_each_point_its_own_focus():
    """Good points and poor ones, which are traced again with more rays."""
    for aberrations in ({"W220": 2.0, "W131": 0.2}, {"W220": 2.0, "W222": 1.2}):
        state = lens_with(aberrations, True)
        grid = field_grid(state)
        traced = evaluate_build(state, grid, {}).strehl
        fast = quick_builds.strehl_of_build(state, grid, {})
        good = traced > 0.5
        np.testing.assert_allclose(fast[good], traced[good], atol=0.01)
        assert np.all(fast[~good] <= traced[~good] + 0.01)  # not at the brightest focus
        on_a_plane = quick_builds.strehl_of_build(state, replace(grid, own_focus=False), {})
        assert fast.min() > on_a_plane.min() + 0.05


def test_wavelengths_in_one_use_share_a_focus_at_each_point():
    state = lens_with({"W220": 2.0}, True)
    wavelengths = [WAVELENGTH_NM, 532.0]
    grid = field_grid(state, wavelengths)
    uses = [(WAVELENGTH_NM,), (532.0,), (WAVELENGTH_NM, 532.0)]
    found = quick_builds._strehl_in_uses(state, grid, {}, uses)
    assert found.strehl.shape == (3, len(grid.points))
    assert found.strehl.min() > 0.99  # an ideal lens has no colour: only the curvature was to lose
    flat = quick_builds._strehl_in_uses(state, replace(grid, own_focus=False), {}, uses)
    assert flat.strehl.min() < 0.3


def test_a_shim_is_set_for_the_focus_that_the_wavelengths_share():
    """Two wavelengths of one point, in focus at different places: no plane has both sharp."""

    class Wave:
        unavailable_reason = ""
        phase_mm = np.zeros(9)

        def __init__(self, focus_mm):
            self.focus_mm = focus_mm

        def focus_parabola(self):
            return self.focus_mm**2, -self.focus_mm, 1.0

    # Two points, then the same two at the next wavelength
    waves = [Wave(focus_mm) for focus_mm in (0.0, 5.0, 2.0, 7.0)]
    assert _mean_variance_at_best_focus(waves, 2) == pytest.approx(1.0)
    assert _mean_variance_at_best_focus(waves, 4) == pytest.approx(0.0)
    assert _mean_variance_at_best_focus(waves) > 1.0
