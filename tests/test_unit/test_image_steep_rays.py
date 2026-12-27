"""Steep rays onto a curved image: each meets it nearest its vertex plane (evaluation#87)."""

import numpy as np
import pytest
from optiland.coordinate_system import CoordinateSystem
from optiland.geometries import StandardGeometry
from optiland.rays import RealRays

from raycrafter.core.collection import compute_collection
from raycrafter.core.optic_builder import build_optic
from raycrafter.core.placement import make_paraxial_lens
from raycrafter.core.state import Detector, DetectorShape, ObjectPoint, OpticalState

RADIUS_MM = -8.0  # the centre is on the lens's side: curved towards the lens
AIMED_AT = (0.3, 0.2)  # where the rays cross the plane through the image's vertex
RAYS = 24


def bench(**image) -> OpticalState:
    """A point 20 mm in front of an ideal lens of f = 10 mm, and its image 20 mm behind it."""
    shape = {"image_tangential_radius_mm": RADIUS_MM, "image_sagittal_radius_mm": RADIUS_MM}
    return OpticalState(
        elements=[make_paraxial_lens(10.0, z=20.0, diameter_mm=60.0)],
        fields=[ObjectPoint(numerical_aperture=0.8, wavelength_nm=550.0)],
        source_z=0.0,
        image_z=40.0,
        **(shape | image),
    )


def cone_aimed_at_the_vertex(half_angle_deg: float) -> RealRays:
    """Rays from 25 mm in front of the image, in the image's own axes."""
    around = np.linspace(0.0, 2.0 * np.pi, RAYS, endpoint=False)
    slope = np.tan(np.radians(half_angle_deg))
    along_z = np.full(RAYS, np.cos(np.radians(half_angle_deg)))
    return RealRays(
        x=AIMED_AT[0] - 25.0 * slope * np.cos(around),
        y=AIMED_AT[1] - 25.0 * slope * np.sin(around),
        z=np.full(RAYS, -25.0),
        L=slope * np.cos(around) * along_z,
        M=slope * np.sin(around) * along_z,
        N=along_z,
        intensity=np.ones(RAYS),
        wavelength=np.full(RAYS, 0.55),
    )


def test_optiland_still_takes_a_steep_ray_to_the_rim_of_a_curved_image():
    """When a release meets it at the vertex, this fails: delete ``image_optiland`` then
    (``optiland_fix.md``)."""
    rays = cone_aimed_at_the_vertex(53.0)
    distance = np.asarray(StandardGeometry(CoordinateSystem(), RADIUS_MM, 0.0).distance(rays))
    assert np.all(np.hypot(rays.x + distance * rays.L, rays.y + distance * rays.M) > 7.0)


@pytest.mark.parametrize(
    "image",
    [
        {},
        {"image_conic": -0.5},
        {"image_aspheric_coefficients": (0.0, 1e-5)},
        {"image_sagittal_radius_mm": -9.0},  # a toroid
        {"image_tangential_radius_mm": 8.0, "image_sagittal_radius_mm": 8.0},
    ],
    ids=["sphere", "conic", "asphere", "toroid", "curved away"],
)
@pytest.mark.parametrize("half_angle_deg", [20.0, 44.0, 46.0, 53.0, 64.0])
def test_a_ray_aimed_at_the_vertex_of_a_curved_image_lands_by_it(image, half_angle_deg):
    optic = build_optic(bench(**image))
    rays = cone_aimed_at_the_vertex(half_angle_deg)
    distance = np.asarray(optic.surfaces.surfaces[-1].geometry.distance(rays))
    x, y = rays.x + distance * rays.L, rays.y + distance * rays.M
    assert np.hypot(x - AIMED_AT[0], y - AIMED_AT[1]).max() < 0.03
    # and it lands on the surface: to third order in height every one is r^2 / 2R there
    state = bench(**image)
    sag = x**2 / (2.0 * state.image_sagittal_radius_mm) + y**2 / (
        2.0 * state.image_tangential_radius_mm
    )
    assert rays.z + distance * rays.N == pytest.approx(sag, abs=1e-4)


@pytest.mark.parametrize("numerical_aperture", [0.7, 0.8, 0.9])
def test_a_wide_cone_is_all_counted_on_a_curved_detector(numerical_aperture):
    state = bench()
    # The point emits all round, and the rim of the lens sets the cone: as wide behind it
    diameter_mm = 40.0 * np.tan(np.arcsin(numerical_aperture))
    state.elements[0] = make_paraxial_lens(10.0, z=20.0, diameter_mm=diameter_mm)
    state.detector = Detector(DetectorShape.ROUND, diameter_mm=5.0)
    assert compute_collection(state).geometric == pytest.approx(1.0)
