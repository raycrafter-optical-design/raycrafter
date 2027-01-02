"""A light guide as an extended source (#330; Rob, 261209): the image of its whole core, and
the analyses that do not apply to it."""

import math

import pytest

from raycrafter.core import availability, light_guide
from raycrafter.core.analysis import trace_spot
from raycrafter.core.beam_profile import set_beam_profile
from raycrafter.core.light_guide import set_light_guide
from raycrafter.core.light_guide_image import (
    compute_core_image,
    core_image_from_spots,
    core_sample_points,
    guide_point_shares,
)
from raycrafter.core.model import OpticalModel
from raycrafter.core.optic_builder import build_optic
from tests.test_unit.test_collection import relay


def test_the_core_is_sampled_evenly_by_area():
    """Review of #330: a hexagonal grid's 19 points had equal weights, but its rim points hold
    about a third of the centre's share of the core, so the image's RMS radius was 12% large."""
    points = core_sample_points(2.0)
    assert len(points) == 19
    radii = sorted(math.hypot(*point) for point in points)
    assert radii == pytest.approx([2.0 * math.sqrt((k + 0.5) / 19) for k in range(19)])
    mean_square = sum(radius**2 for radius in radii) / 19
    assert math.sqrt(mean_square) == pytest.approx(2.0 / math.sqrt(2.0))  # a uniform disc's


def edge_mm(radius_mm: float) -> float:
    """How far from the centre the outermost of ``core_sample_points`` is."""
    return max(math.hypot(*point) for point in core_sample_points(radius_mm))


def test_a_4f_relay_images_the_core_at_its_own_size():
    """Ideal lenses at magnification -1: every ray of a point of the core lands on its image,
    so the image is the sampled core itself, as large, with that RMS radius."""
    state = relay()
    set_light_guide(state, diameter_mm=1.0, numerical_aperture=0.15)
    image = compute_core_image(state)
    assert image.has_light and image.point_count == 19
    x_um = image.x_um + 1000.0 * image.centroid_x_mm  # from the axis
    y_um = image.y_um + 1000.0 * image.centroid_y_mm
    reach_um = max(math.hypot(x, y) for x, y in zip(x_um, y_um, strict=True))
    assert reach_um == pytest.approx(1000.0 * edge_mm(0.5), rel=1e-3)
    # A uniform core's RMS radius is r / sqrt(2); the sunflower's centroid is a little off
    # the axis, which takes a little off the RMS about it.
    assert image.rms_radius_um == pytest.approx(500.0 / math.sqrt(2.0), rel=0.03)


def test_a_uniform_guide_through_a_perfect_relay_images_as_a_uniform_disc():
    """Review of #330: the 0.2 mm core imaged with RMS 79.5 um, not a disc's 70.7 um."""
    state = relay()
    set_light_guide(state, diameter_mm=0.2, numerical_aperture=0.15)
    set_beam_profile(state, "uniform")
    assert compute_core_image(state).rms_radius_um == pytest.approx(70.71, rel=0.03)
    # The fast path's three points, each weighed by the share of the core it stands for
    spots = [trace_spot(state, light, build_optic(state)) for light in state.fields]
    quick = core_image_from_spots(spots, 3, guide_point_shares(state.fields))
    assert quick.rms_radius_um == pytest.approx(70.71, rel=1e-3)


def test_the_analyses_of_one_field_do_not_apply_to_a_guide():
    state = relay()
    reasons = availability.unavailable_reasons(state)
    # A relay of a near object has no stars at infinity (#379) and is no telescope, so has no
    # eyepiece view (#417); everything else is available.
    assert "at infinity" in reasons.pop("star_field") and "at infinity" in reasons.pop("star_test")
    assert "needs a telescope" in reasons.pop("eyepiece_view")
    assert "two scanners" in reasons.pop("scan_map")  # nothing scans (#645)
    # Two-photon excitation is for light over 700 nm (#595)
    assert "700 nm" in reasons.pop("two_photon") and "700 nm" in reasons.pop("two_photon_scan")
    assert not any(reasons.values())
    set_light_guide(state)
    reasons = availability.unavailable_reasons(state)
    assert reasons["mtf"] == availability.LIGHT_GUIDE_REASON
    assert reasons["seidel"] == availability.LIGHT_GUIDE_REASON
    assert "spot_diagram" not in reasons and "detector" not in reasons
    assert light_guide.light_guide_reason(state, "footprint") == ""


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
    assert reach_mm == pytest.approx(edge_mm(0.5), rel=1e-3)  # the outermost point's image
