"""Aiming maps and remembered chief rays: a quicker start for aiming, never another answer.

``aim_maps`` fits a field's solved rays and ``stop_aiming`` starts the next aiming of the field
from the fit, and a launch on the very same system takes its chief rays from the launch before.
Each check compares with aiming from scratch: the rays must be the same (to the aiming
tolerance), and fewer traces must be needed.
"""

import numpy as np
import pytest

from raycrafter.core import availability, pupil_fit, stop_aiming
from raycrafter.core.aim_maps import AimMap, fit_map
from raycrafter.core.aim_memory import (
    AimMemory,
)
from raycrafter.core.analysis import trace_fast
from raycrafter.core.field_launch import (
    pupil_points,
)
from raycrafter.core.optic_builder import build_optic
from raycrafter.core.ray_launch import (
    launch_fields,
)
from raycrafter.core.state import BeamField, ObjectPoint
from tests.test_unit.test_stop import bench, fill

# -------------------------------------------------------------------------- the map itself


def cubic(points: np.ndarray) -> np.ndarray:
    """A known map from stop coordinates (mm) to two unknowns."""
    x, y = points[:, 0], points[:, 1]
    return np.column_stack([0.1 * x + 0.02 * x * y**2, 0.12 * y - 0.01 * x**2 * y + 0.003 * y**3])


def grid(half_width_mm: float, count: int = 11) -> np.ndarray:
    along = np.linspace(-half_width_mm, half_width_mm, count)
    return np.column_stack([each.ravel() for each in np.meshgrid(along, along)])


def test_a_map_reproduces_a_polynomial_and_its_slopes():
    targets = grid(4.0)
    fitted = fit_map(targets, cubic(targets), scale_mm=4.0)
    assert isinstance(fitted, AimMap)

    probes = np.array([[0.3, -1.7], [2.5, 2.9], [-3.1, 0.4]])
    offsets, slopes = fitted.guess(probes)
    assert offsets == pytest.approx(cubic(probes), abs=1e-12)
    # The slopes are d(stop position)/d(unknowns): the inverse of the map's own derivative.
    step = 1e-6
    derivative = np.stack(
        [
            (cubic(probes + [step, 0.0]) - cubic(probes)) / step,
            (cubic(probes + [0.0, step]) - cubic(probes)) / step,
        ],
        axis=-1,
    )
    assert slopes == pytest.approx(np.linalg.inv(derivative), rel=1e-4)


def test_a_map_is_used_only_about_the_rays_it_was_fitted_to():
    fitted = fit_map(grid(1.0), cubic(grid(1.0)), scale_mm=4.0)
    assert fitted is not None
    assert fitted.covers(np.array([[0.0, 0.0], [1.0, -1.0], [3.0, 0.0]])).tolist() == [
        True,
        True,
        False,
    ]


def test_too_few_rays_give_a_lower_degree_or_no_map():
    few = grid(1.0, count=3)  # 9 rays: enough for degree 1 only (3 terms, 2 rays each)
    fitted = fit_map(few, cubic(few), scale_mm=1.0)
    assert fitted is not None and fitted.degree == 1
    assert fit_map(few[:5], cubic(few[:5]), scale_mm=1.0) is None


# -------------------------------------------------------------- aiming that starts from them


def object_points_through_a_stopped_lens():
    """Object points imaged by two lenses, the stop filled at an iris between them: the stop's
    place depends on the rays' slopes through the first lens nonlinearly."""
    model = bench(("LA1951-A", 50.0), ("iris", 70.0, 8.0), ("LA1951-A", 90.0))
    model.state.source_z = 20.0
    model.state.fields = [
        ObjectPoint(height_y_mm=0.0, numerical_aperture=0.2),
        ObjectPoint(height_y_mm=3.0, numerical_aperture=0.2),
    ]
    fill(model, 1)
    return model.state


def count_traces(monkeypatch) -> list[int]:
    """Counts the traces the aiming makes (each call of ``Aim._positions``)."""
    calls = [0]
    original = stop_aiming.Aim._positions

    def counted(self, *args, **kwargs):
        calls[0] += 1
        return original(self, *args, **kwargs)

    monkeypatch.setattr(stop_aiming.Aim, "_positions", counted)
    return calls


def positions(rays_list) -> np.ndarray:
    return np.concatenate([np.column_stack([rays.x, rays.y, rays.L, rays.M]) for rays in rays_list])


def test_a_launch_from_the_maps_of_another_gives_the_same_rays_with_fewer_traces(monkeypatch):
    state = object_points_through_a_stopped_lens()
    optic = build_optic(state)
    calls = count_traces(monkeypatch)
    memory = AimMemory()
    launch_fields(state, state.fields, optic, *pupil_points("hexapolar", 6), memory)
    assert memory.maps  # each field's map, for other pupil points

    other_x, other_y = pupil_points("hexapolar", 5)  # other points: a fresh aiming
    calls[0] = 0
    fresh = launch_fields(state, state.fields, optic, other_x, other_y)
    fresh_traces = calls[0]
    calls[0] = 0
    from_maps = launch_fields(state, state.fields, optic, other_x, other_y, memory)
    assert calls[0] < fresh_traces
    assert positions(from_maps) == pytest.approx(positions(fresh), abs=1e-6)


def test_a_probed_pupil_starts_from_the_redraw_and_finds_the_same_light(monkeypatch):
    state = object_points_through_a_stopped_lens()
    optic = build_optic(state)
    light = state.fields[1]
    pattern_x, pattern_y = pupil_points("hexapolar", 4)
    calls = count_traces(monkeypatch)
    alone = pupil_fit.trace_fitted(state, optic, light, pattern_x, pattern_y)
    alone_traces = calls[0]

    memory = AimMemory()
    launch_fields(state, state.fields, optic, *pupil_points("hexapolar", 6), memory)
    calls[0] = 0
    started = pupil_fit.trace_fitted(state, optic, light, pattern_x, pattern_y, memory)
    assert calls[0] < alone_traces
    assert alone is not None and started is not None
    assert started.light_share == pytest.approx(alone.light_share, abs=1e-9)
    assert positions([started.rays]) == pytest.approx(positions([alone.rays]), abs=1e-6)


def test_a_map_of_another_system_loses_no_ray_and_changes_no_spot():
    # Review of the speed fixes: a map from before a big edit (the iris moved 15 mm, as by a
    # typed value or an undo) used to leave some rays unaimed, changing the spot.
    from raycrafter.core.analysis import trace_fast as fast

    state = object_points_through_a_stopped_lens()
    state.fields = [BeamField(diameter_mm=10.0), BeamField(diameter_mm=10.0, angle_deg=3.0)]
    memory = AimMemory()
    fast(state, memory=memory)
    for iris_z in (85.0, 100.0, 95.0):
        state.elements[1].z = iris_z
        fresh = fast(state).spots
        remembered = fast(state, memory=memory).spots
        for spot_fresh, spot_remembered in zip(fresh, remembered, strict=True):
            assert spot_remembered.x.size == spot_fresh.x.size
            assert spot_remembered.rms_radius == pytest.approx(spot_fresh.rms_radius, rel=1e-6)


def test_chief_rays_are_taken_from_a_launch_on_the_same_system_only(monkeypatch):
    state = object_points_through_a_stopped_lens()
    optic = build_optic(state)
    memory = AimMemory()
    launch_fields(state, state.fields, optic, *pupil_points("hexapolar", 6), memory)
    found = [0]
    original = stop_aiming.Aim.find_chiefs

    def counted(self):
        found[0] += 1
        return original(self)

    monkeypatch.setattr(stop_aiming.Aim, "find_chiefs", counted)
    pattern_x, pattern_y = pupil_points("hexapolar", 4)
    pupil_fit.trace_fitted(state, optic, state.fields[1], pattern_x, pattern_y, memory)
    assert found[0] == 0  # the same system: its chief ray is the one just found

    # A system built again (as on the next redraw of a drag) is solved afresh.
    pupil_fit.trace_fitted(state, build_optic(state), state.fields[1], pattern_x, pattern_y, memory)
    assert found[0] == 1


def test_availability_from_the_redraws_spot_is_that_from_a_spot_of_its_own():
    state = object_points_through_a_stopped_lens()
    spot = trace_fast(state).spots[state.selected_field_index]
    assert availability.unavailable_reasons(state, spot) == availability.unavailable_reasons(state)
