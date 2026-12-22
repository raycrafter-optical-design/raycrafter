"""Colouring rays by their height in the pupil (#360): which rays, spot points and ray fan
points belong to each height."""

import numpy as np
import pytest

from raycrafter.core import OpticalModel
from raycrafter.core.aberrated_lens import from_waves
from raycrafter.core.analysis import SPOT_RINGS, trace_fast
from raycrafter.core.field_launch import (
    pupil_points,
)
from raycrafter.core.height_colours import (
    HEIGHT_CLASS_COUNT,
    HEIGHT_RAY_COUNT,
    LIGHT_GUIDE_REASON,
    NO_CLASS,
    ONE_FIELD_REASON,
    colour_by_height_reason,
    fan_points_by_class,
    fan_ray_classes,
    spot_ray_classes,
)
from raycrafter.core.state import LightGuide

FOCAL_LENGTH_MM = 100.0
LENS_Z_MM = 50.0


def spherical_bench(w040_waves: float = 5.0) -> OpticalModel:
    """A paraxial lens with spherical aberration alone as the stop, one collimated beam filling
    it on the axis, and the image at its paraxial focus."""
    model = OpticalModel(empty=True)
    aberrations = from_waves({"W040": w040_waves}, 5.0, 555.0)
    model.insert_element(model.make_paraxial_lens(FOCAL_LENGTH_MM, LENS_Z_MM, 20.0, aberrations))
    beam = model.state.selected_field
    beam.diameter_mm, beam.wavelength_nm = 20.0, 555.0
    model.state.image_z = LENS_Z_MM + FOCAL_LENGTH_MM
    return model


def test_the_drawn_rays_are_coloured_by_their_distance_from_the_chief_ray():
    assert fan_ray_classes().tolist() == [3, 2, 1, 0, 1, 2, 3]
    assert HEIGHT_CLASS_COUNT == HEIGHT_RAY_COUNT // 2 + 1 == 4


def test_the_spot_rings_through_the_drawn_heights_take_their_colours():
    # The spot's 6 hexapolar rings: rings 2, 4 and 6 are at the heights of the 7 drawn rays.
    x, y = pupil_points("hexapolar", SPOT_RINGS)
    classes = spot_ray_classes(np.hypot(x, y))
    assert [int(np.sum(classes == height_class)) for height_class in range(4)] == [1, 12, 24, 36]
    assert np.sum(classes == NO_CLASS) == x.size - 73  # rings 1, 3 and 5


def test_the_trace_draws_the_rays_asked_for_without_changing_the_design():
    model = spherical_bench()
    model.state.rays_per_field = 11
    fast = trace_fast(model.state, ray_count=HEIGHT_RAY_COUNT)
    assert fast.paths[0].y.shape[1] == HEIGHT_RAY_COUNT
    assert model.state.rays_per_field == 11
    assert trace_fast(model.state).paths[0].y.shape[1] == 11
    spot = fast.spots[0]
    assert spot.drawn_pupil_radius is not None
    assert spot.drawn_pupil_radius.shape == spot.x.shape
    # The rim ring of pure spherical aberration at the paraxial focus is the outermost.
    rim = spot_ray_classes(spot.drawn_pupil_radius) == HEIGHT_CLASS_COUNT - 1
    assert np.hypot(spot.x, spot.y)[rim].min() > np.hypot(spot.x, spot.y)[~rim].max()


def test_the_fan_points_of_spherical_aberration_grow_as_the_cube_of_their_height():
    # Known value: at the paraxial focus, W040 alone gives a transverse error in proportion to
    # h^3, so the point at a third of the rim misses by 1/27 of the rim's, at two thirds 8/27.
    model = spherical_bench()
    points = fan_points_by_class(model.compute_ray_fan())
    assert points[0][1] == pytest.approx([0.0, 0.0], abs=1e-12)  # the chief ray
    rim_pupil, rim_error = points[3]
    assert rim_pupil[:2] == pytest.approx([-1.0, 1.0])  # tangential at -1 and +1
    for height_class, share in ((1, 1 / 27), (2, 8 / 27)):
        pupil, error = points[height_class]
        height = height_class / 3
        assert pupil[:2] == pytest.approx([-height, height])
        # Read off the fan's line between rays 1/20 of the pupil apart: close to the cube.
        assert error[:2] == pytest.approx(share * rim_error[:2], rel=0.02)
    # On the axis the sagittal fan is the tangential one.
    assert points[2][1][2:] == pytest.approx(points[2][1][:2])


def test_it_needs_one_field_and_no_light_guide():
    model = spherical_bench()
    assert colour_by_height_reason(model.state) == ""
    model.add_field()
    assert colour_by_height_reason(model.state) == ONE_FIELD_REASON
    model.remove_fields([1])
    model.state.light_guide = LightGuide()
    assert colour_by_height_reason(model.state) == LIGHT_GUIDE_REASON
