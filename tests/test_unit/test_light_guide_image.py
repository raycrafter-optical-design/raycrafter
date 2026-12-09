"""A light guide as an extended source (#330; Rob, 261209): the image of its whole core, and
the analyses that do not apply to it."""

import math

import pytest

from raycrafter.core import availability
from raycrafter.core.light_guide import set_light_guide
from raycrafter.core.light_guide_image import compute_core_image, core_sample_points
from raycrafter.core.model import OpticalModel
from tests.test_unit.test_collection import relay


def test_the_core_is_sampled_evenly_on_a_hexagonal_grid():
    points = core_sample_points(2.0)
    assert len(points) == 19 and points[0] == (0.0, 0.0)
    radii = sorted({round(math.hypot(*point), 6) for point in points})
    assert radii == pytest.approx([0.0, 1.0, math.sqrt(3.0), 2.0])
    assert sum(x for x, _y in points) == pytest.approx(0.0, abs=1e-12)


def test_a_4f_relay_images_the_core_at_its_own_size():
    """Ideal lenses at magnification -1: every ray of a point of the core lands on its image,
    so the image is the sampled core itself, as large, with that RMS radius."""
    state = relay()
    set_light_guide(state, diameter_mm=1.0, numerical_aperture=0.15)
    image = compute_core_image(state)
    assert image.has_light and image.point_count == 19
    reach_um = max(math.hypot(x, y) for x, y in zip(image.x_um, image.y_um, strict=True))
    assert reach_um == pytest.approx(500.0, rel=1e-6)
    samples = core_sample_points(0.5)
    expected_rms_um = 1000.0 * math.sqrt(sum(x * x + y * y for x, y in samples) / len(samples))
    assert image.rms_radius_um == pytest.approx(expected_rms_um, rel=1e-6)
    assert (image.centroid_x_mm, image.centroid_y_mm) == pytest.approx((0.0, 0.0), abs=1e-9)


def test_the_analyses_of_one_field_do_not_apply_to_a_guide():
    state = relay()
    assert not any(availability.unavailable_reasons(state).values())
    set_light_guide(state)
    reasons = availability.unavailable_reasons(state)
    assert reasons["mtf"] == availability.LIGHT_GUIDE_REASON
    assert reasons["seidel"] == availability.LIGHT_GUIDE_REASON
    assert "spot_diagram" not in reasons and "detector" not in reasons
    assert availability.light_guide_reason(state, "footprint") == ""


def test_the_detector_takes_the_share_of_the_core_imaged_on_it():
    """Rob, 261209: the detector should show the image of the whole core, not of three points.
    Through a 4f relay (magnification -1) a detector 0.6 mm across takes the 7 of the 19
    points of a 1 mm core that lie within 0.3 mm of the axis, whole."""
    model = OpticalModel(empty=True)
    model.state = relay()
    model.set_light_guide(1.0, 0.15)
    model.set_detector("round", diameter_mm=0.6)
    light = model.compute_core_on_detector()
    assert len(light) == 1  # one wavelength
    assert light[0].fraction == pytest.approx(7 / 19, rel=1e-6)
    reach_mm = max(math.hypot(x, y) for x, y in zip(light[0].x, light[0].y, strict=True))
    assert reach_mm == pytest.approx(0.5, rel=1e-6)  # the core's edge
