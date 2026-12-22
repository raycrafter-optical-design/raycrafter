"""Rims are inclusive to ``RIM_TOLERANCE_MM`` (#390): a beam as wide as an opening keeps all the
rays of its pattern, and a ray clearly outside is still stopped."""

import numpy as np
import pytest

from raycrafter.control.tools import DesignTools
from raycrafter.core import obstructions
from raycrafter.core.obstructions import make_obstruction
from raycrafter.core.optic_apertures import RIM_TOLERANCE_MM, ObstructionAperture
from tests.test_unit.test_curved_mirror import APERTURE_MM, mirror_bench

# Zemax, and RayCrafter's own fine quadrature, for the sphere's on-axis RMS spot (mm).
SPHERE_RMS_SPOT_MM = 0.0627825
FULL_PATTERN = 127  # drawn rays of the spot pattern


def spot_on_axis(conic: float):
    """The on-axis spot of the f/5 mirror (2000 mm radius) filled by a beam as wide as it."""
    model = mirror_bench(conic)
    model.state.fields_fill_stop = False
    model.state.fields[0].diameter_mm = APERTURE_MM
    return DesignTools(model).get_summary()["spots"][0]


def test_beam_equal_to_a_mirror_keeps_every_ray_of_the_pattern():
    spot = spot_on_axis(-1.0)
    assert spot["rays_transmitted"] == FULL_PATTERN  # 72 outer-ring rays among them: none lost


def test_sphere_rms_spot_matches_zemax():
    spot = spot_on_axis(0.0)
    assert spot["rays_transmitted"] == FULL_PATTERN
    assert spot["rms_radius_um"] / 1000.0 == pytest.approx(SPHERE_RMS_SPOT_MM, abs=2e-6)


def test_beam_equal_to_an_iris_keeps_every_ray():
    from tests.act508 import act508_model
    from tests.test_unit.test_apertures import add_iris

    bench = act508_model()
    bench.state.fields[0].diameter_mm = 10.0
    add_iris(bench, 50.0, 10.0)
    spot = DesignTools(bench).get_summary()["spots"][0]
    assert spot["rays_transmitted"] == FULL_PATTERN


def test_a_ray_outside_a_rim_is_still_stopped():
    from raycrafter.core.optic_apertures import radial_aperture

    aperture = radial_aperture(10.0)
    inside, outside = np.array([10.0, 10.0 + 1e-6]), np.zeros(2)
    assert list(aperture.contains(inside, outside)) == [True, False]


def test_a_ray_on_an_obstructions_edge_passes_and_just_inside_is_stopped():
    obstruction = make_obstruction(0.0, diameter_mm=10.0)
    aperture = ObstructionAperture(obstruction)
    radius = obstruction.half_width_mm
    x = np.array([radius, radius - 1e-6, radius + 1e-6])
    assert list(aperture.contains(x, np.zeros(3))) == [True, False, True]
    assert obstructions.blocked(obstruction, x, np.zeros(3)).tolist() == [True, True, False]
    assert RIM_TOLERANCE_MM < 1e-6
