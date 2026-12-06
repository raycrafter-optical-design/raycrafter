"""The outermost rays of a field that fills the stop are at the stop's edge (#239).

They are aimed a hair inside it, so that a ray solved to the aiming tolerance is never just
outside, where the stop would block it. Zemax's are exactly at the edge, so the inset is
the error of a ray-by-ray comparison with Zemax: it was 2e-5 of the radius, which showed as
4 Partial rows of the evaluation.
"""

import numpy as np
import pytest

from raycrafter.core import analysis, ray_launch
from raycrafter.core.optic_builder import build_optic
from raycrafter.core.ray_launch import launch_rays, pupil_points, trace_rays, transmitted
from raycrafter.core.state import BeamField
from raycrafter.core.stop import STOP_FILL_FRACTION, filled_stop
from tests.test_unit.test_stop import bench, fill

# How near the edge the rim rays must be, as a fraction of the stop's radius. The inset was 2e-5.
RIM_PRECISION = 1e-6


def rim_rays_at_the_stop(model, field_number: int):
    """The radii (as a fraction of the stop's) at which the outermost ring of a field crosses
    the stop, and whether every ray of the field is transmitted by the whole system."""
    stop = filled_stop(model.state)
    optic = build_optic(model.state)
    pupil_x, pupil_y = pupil_points("hexapolar", 6)
    rays = launch_rays(model.state, model.state.fields[field_number], optic, pupil_x, pupil_y)
    trace_rays(optic, rays)
    x = np.asarray(optic.surfaces.x[stop.surface_index])
    y = np.asarray(optic.surfaces.y[stop.surface_index])
    radius = np.hypot(x, y) / stop.radius_mm
    rim = np.isclose(np.hypot(pupil_x, pupil_y), 1.0)
    assert rim.sum() == 36
    return radius[rim], transmitted(rays)


def test_the_inset_is_much_nearer_the_edge_than_it_was():
    assert 1.0 - STOP_FILL_FRACTION <= RIM_PRECISION


def test_the_inset_is_wider_than_the_aiming_tolerances():
    # Otherwise a rim ray solved to its tolerance can land outside the stop and be blocked.
    inset = 1.0 - STOP_FILL_FRACTION
    assert inset >= 2.0 * max(ray_launch.AIM_TOLERANCE, ray_launch.WARM_AIM_TOLERANCE)


@pytest.mark.parametrize(
    "elements",
    [
        (("lens", 100.0, 100.0, 40.0), ("iris", 150.0, 5.0)),
        (("AC254-050-A", 100.0), ("iris", 130.0, 8.0)),
        (("AC254-100-A", 100.0), ("iris", 150.0, 6.0), ("AC254-050-A", 200.0)),
    ],
)
def test_rim_rays_are_at_the_stops_edge_and_none_is_blocked(elements):
    model = bench(*elements, fields=[BeamField(angle_deg=angle) for angle in (0.0, 1.0, 3.0)])
    fill(model, 1)
    for field_number in range(3):
        radius, transmitted_rays = rim_rays_at_the_stop(model, field_number)
        np.testing.assert_allclose(radius, 1.0, atol=RIM_PRECISION)
        assert radius.max() < 1.0  # inside, never outside
        assert transmitted_rays.all()  # the rim rays are not clipped by the stop's own edge


def test_rim_rays_stay_at_the_edge_and_unblocked_when_aimed_from_the_last_solution():
    model = bench(("AC254-100-A", 100.0), ("iris", 150.0, 6.0), ("AC254-050-A", 200.0))
    model.state.fields = [BeamField(angle_deg=angle) for angle in (0.0, 1.0)]
    fill(model, 1)
    model.trace_fast()  # something to start from
    for _ in range(5):
        model.state.elements[2].z += 0.3
        warm = model.trace_fast()
        cold = analysis.trace_fast(model.state)
        for warm_spot, cold_spot in zip(warm.spots, cold.spots):
            assert warm_spot.x.size == cold_spot.x.size
    assert model.aim_memory.solutions
    # The rays aimed from the last solution are as near the edge as the fresh ones.
    stop = filled_stop(model.state)
    optic = build_optic(model.state)
    pupil_x, pupil_y = pupil_points("hexapolar", 6)
    rays = ray_launch.launch_fields(
        model.state, model.state.fields, optic, pupil_x, pupil_y, memory=model.aim_memory
    )
    for field_rays in rays:
        trace_rays(optic, field_rays)
        radius = np.hypot(
            np.asarray(optic.surfaces.x[stop.surface_index]),
            np.asarray(optic.surfaces.y[stop.surface_index]),
        )
        rim = np.isclose(np.hypot(pupil_x, pupil_y), 1.0)
        np.testing.assert_allclose(radius[rim] / stop.radius_mm, 1.0, atol=RIM_PRECISION)
