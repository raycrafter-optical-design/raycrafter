"""While something is dragged, aiming gives up sooner on rays that will not aim (#447).

A filled stop's beam that the system cuts heavily has many hopeless pupil probes, each of
which used every aiming step, and again from the linear start. The drag route
(``spots.quickly_refit_spots``) now uses ``aiming.WHILE_DRAGGING``; the exact route is
unchanged. Bench: the Nikon CFI75 LWD 16XW patent objective with its own stop filled, a
paraxial f = 200 mm tube lens and an object point 14.7 mm in front of it (the bench of #447).
"""

import numpy as np
import pytest

from raycrafter.api import Bench
from raycrafter.core import aiming, analysis, pupil_fit
from raycrafter.core.aim_memory import AimMemory
from raycrafter.core.analysis import SPOT_RINGS, spot_pupil
from raycrafter.core.field_launch import (
    transmitted,
)
from raycrafter.core.optic_builder import build_optic

NIKON = "NIKON-CFI75-LWD16XW-JP2005189732-EX1"


@pytest.fixture(scope="module")
def cut_beam_state():
    """The state of the bench: its off-axis field (y = 0.5 mm) has most of its beam cut."""
    bench = Bench(empty=True)
    bench.add_lens(NIKON, front_z_mm=100.0)
    bench.add_paraxial_lens(200.0, front_z_mm=300.0)
    bench.set_finite_object()
    state = bench._tools.model.state
    state.source_z = state.elements[0].z - 14.7
    bench.set_field(0, height_y_mm=0.0, numerical_aperture=0.8)
    bench.add_field(height_y_mm=0.5)
    state.selected_field_index = 0
    state.image_z = 500.0
    state.image_gap_locked = False
    state.fields_fill_stop = True
    return state


def fit_counting_steps(state, effort, monkeypatch):
    """Fit field 1's pattern to its light; return the fit and (aim calls, evaluation calls)."""
    counts = {"aims": 0, "evaluations": 0}
    real_aim = aiming.aim

    def counting_aim(evaluate, *arguments, **keywords):
        counts["aims"] += 1

        def counting_evaluate(unknowns, rows):
            counts["evaluations"] += 1
            return evaluate(unknowns, rows)

        return real_aim(counting_evaluate, *arguments, **keywords)

    monkeypatch.setattr(aiming, "aim", counting_aim)
    optic = build_optic(state)
    pattern = spot_pupil(SPOT_RINGS)
    fit = pupil_fit.trace_fitted(state, optic, state.fields[1], pattern.x, pattern.y, None, effort)
    return fit, counts


def test_dragging_uses_fewer_aiming_traces_and_loses_no_rays(cut_beam_state, monkeypatch):
    exact, exact_counts = fit_counting_steps(cut_beam_state, aiming.EXACT, monkeypatch)
    quick, quick_counts = fit_counting_steps(cut_beam_state, aiming.WHILE_DRAGGING, monkeypatch)

    assert exact is not None and quick is not None
    assert exact.light_share < 0.5  # the beam really is heavily cut
    assert quick_counts["evaluations"] < 0.8 * exact_counts["evaluations"]
    # The rays that reach the image, and the box they come from, are the same.
    assert transmitted(quick.rays).sum() == transmitted(exact.rays).sum()
    assert quick.light_share == pytest.approx(exact.light_share, rel=0.01)


def test_the_effort_limits_the_steps_of_one_aiming():
    """``aim`` stops at ``max_steps``: a ray that never arrives costs that many traces."""
    calls = []

    def never_arrives(unknowns, rows):
        calls.append(1)
        # Never within 1 of the target (0), and so rough that no step helps.
        return np.column_stack([2.0 + np.sin(1e3 * unknowns.sum(axis=1))] * 2)

    start = np.array([[1.0, 1.0]])
    slopes = np.array([[[0.01, 0.0], [0.0, 0.01]]])
    for steps in (aiming.MAX_STEPS, aiming.MAX_STEPS_WHILE_DRAGGING):
        calls.clear()
        _unknowns, on_target, _slopes = aiming.aim(
            never_arrives, start, np.zeros((1, 2)), slopes, np.array([0]), 1e-6,
            safe=start, max_steps=steps,
        )  # fmt: skip
        assert not on_target.any()
        assert len(calls) <= steps + 1  # the first trace, then one a step at most


def test_the_drag_effort_is_the_one_the_drag_route_uses():
    assert aiming.WHILE_DRAGGING.max_steps == 12
    assert not aiming.WHILE_DRAGGING.retry_from_linear_start
    assert aiming.EXACT.max_steps == aiming.MAX_STEPS
    assert aiming.EXACT.retry_from_linear_start


def test_a_spot_after_edits_is_that_of_the_design_opened_anew():
    """A few of the measuring rays, aimed from the last redraw's solutions, were those that cross
    the stop from the other side of a folded pupil: the RMS radius read 14.0 um, not 9.0 um."""
    bench = Bench(empty=True)
    bench.add_lens("US02528212-1", front_z_mm=60.0)
    bench.flip_lens(0)
    bench.set_field(0, diameter_mm=9.0, wavelength_nm=550.0)
    bench.add_field(angle_deg=2.0)
    bench.autofocus()
    to_focus_mm = bench.image_z_mm - bench.elements[0].back_z_mm
    to_stop_mm = min(0.15 * to_focus_mm, 3.0)
    stop_mm = 9.0 * (1.0 - to_stop_mm / to_focus_mm)
    bench.add_aperture(bench.elements[0].back_z_mm + to_stop_mm, diameter_mm=stop_mm)
    bench.set_stop(1)
    bench.set_fields_fill_stop(True)
    bench.autofocus()
    model = bench._tools.model
    model.trace_fast()
    for edit in (
        lambda: bench.set_aperture(1, diameter_mm=1.2 * stop_mm),
        lambda: bench.set_field(1, angle_deg=3.0),
        lambda: bench.set_aperture(1, diameter_mm=0.6 * stop_mm),
    ):
        edit()
        edited = model.trace_fast(from_memory=True).spots[1]
    anew = analysis.trace_fast(model.state, 0, AimMemory()).spots[1]
    assert edited.pattern_rays_through == anew.pattern_rays_through > 40
    assert edited.rms_radius == pytest.approx(anew.rms_radius, rel=0.01)
