"""Rays that leave a lens surface just beyond the next surface, where two rims overlap (#226)."""

from pathlib import Path

import numpy as np
import pytest
from optiland.coordinate_system import CoordinateSystem
from optiland.geometries import StandardGeometry
from optiland.rays import RealRays

from raycrafter.core import OpticalModel
from raycrafter.core.field_launch import (
    pupil_points,
    transmitted,
)
from raycrafter.core.optic_builder import _ConicNearestVertexPlane, build_optic
from raycrafter.core.ray_launch import (
    launch_rays,
    trace_rays,
)
from raycrafter.core.zmx_import import load_zmx

# US08964096-2, surface 5 (radius 78.28 mm), met by a ray that left the aspheric surface in front
# of it at the rim of the lens (height 16.76 mm), where that surface reaches 1.87 mm along the
# axis from the vertex plane of this one, while this one is only 1.82 mm out from it: the ray
# starts 0.06 mm beyond it, heading steeply outward.
RADIUS_MM = 78.28
START = dict(x=0.0, y=-16.7589, z=1.8727)
DIRECTION_ALONG_Z, DIRECTION_ALONG_Y = 58.2, 92.9


def steep_ray() -> RealRays:
    norm = np.hypot(DIRECTION_ALONG_Z, DIRECTION_ALONG_Y)
    return RealRays(
        [START["x"]],
        [START["y"]],
        [START["z"]],
        [0.0],
        [DIRECTION_ALONG_Y / norm],
        [DIRECTION_ALONG_Z / norm],
        [1.0],
        [0.55],
    )


def test_optiland_still_needs_the_overlapping_rims_workaround():
    """Optiland takes the far side of the sphere for a ray that started just beyond it. When a
    release meets the surface behind the ray, this fails: delete the workaround then
    (``optiland_fix.md``)."""
    geometry = StandardGeometry(CoordinateSystem(), RADIUS_MM, 0.0)
    distance = float(np.asarray(geometry.distance(steep_ray()))[0])
    assert distance > 10.0


def test_a_ray_that_started_just_beyond_a_surface_meets_it_a_short_way_back():
    geometry = _ConicNearestVertexPlane(CoordinateSystem(), RADIUS_MM, 0.0)
    rays = steep_ray()
    distance = float(np.asarray(geometry.distance(rays))[0])
    assert -0.2 < distance < 0.0
    x, y = rays.x[0], rays.y[0] + distance * rays.M[0]
    z = rays.z[0] + distance * rays.N[0]
    assert z == pytest.approx(geometry.sag(x, y), abs=1e-9)  # on the surface


def test_an_ordinary_ray_meets_the_surface_ahead_as_before():
    plain = StandardGeometry(CoordinateSystem(), 25.0, -0.5)
    checked = _ConicNearestVertexPlane(CoordinateSystem(), 25.0, -0.5)
    count = 200
    slope = np.random.default_rng(1).uniform(-0.3, 0.3, (count, 2))
    norm = np.sqrt(1.0 + (slope**2).sum(axis=1))

    def make() -> RealRays:
        return RealRays(
            np.linspace(-8, 8, count),
            np.linspace(4, -4, count),
            np.full(count, -3.0),
            slope[:, 0] / norm,
            slope[:, 1] / norm,
            1.0 / norm,
            np.ones(count),
            np.full(count, 0.55),
        )

    np.testing.assert_array_equal(checked.distance(make()), plain.distance(make()))


def test_a_ray_on_the_surface_already_is_not_taken_back_to_it():
    """Where the next surface is the same sphere at the same place (zero thickness), the ray's
    zero distance is a self-hit and keeps Optiland's answer."""
    plain = StandardGeometry(CoordinateSystem(), 40.0, 0.0)
    checked = _ConicNearestVertexPlane(CoordinateSystem(), 40.0, 0.0)
    height = 5.0
    sag = float(plain.sag(0.0, height))

    def make() -> RealRays:
        return RealRays([0.0], [height], [sag], [0.0], [0.0], [1.0], [1.0], [0.55])

    assert checked.distance(make()) == pytest.approx(plain.distance(make()))


def test_the_rim_rays_of_us08964096_2_at_16_degrees_all_get_through():
    """Zemax passes all 331 rays of the 16 degree field; RayCrafter lost the nine at the lower
    edge of the pupil, at the rim where the aspheric surface meets the next lens."""
    path = Path(__file__).parent.parent / "data" / "zemax" / "US08964096-2_patent_lens.zmx"
    state = load_zmx(str(path), OpticalModel().catalog).state
    optic = build_optic(state)
    field = next(beam for beam in state.fields if beam.angle_deg == 16.0)
    pupil_x, pupil_y = pupil_points("hexapolar", 10)
    rays = trace_rays(optic, launch_rays(state, field, optic, pupil_x, pupil_y))
    assert pupil_x.size == 331 and transmitted(rays).all()
