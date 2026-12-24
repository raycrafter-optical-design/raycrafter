"""The PSF and MTF of a curved image are laid out on its tangent plane at the chief ray's
point, not on the plane across the axis (#570, found by evaluation #264)."""

import math

import numpy as np
import pytest

from raycrafter import Bench
from raycrafter.core.image_surface import ImageShape, image_normal, image_shape
from raycrafter.core.tangent_plane import TangentPlane
from raycrafter.core.wavefront import trace_wavefronts

WAVELENGTH_NM = 587.6
FIELD_ANGLE_DEG = 10.0
FOCAL_LENGTH_MM = 100.0
RADIUS_MM = 60.0  # the image is a bowl, its centre beyond: the normal at P tilts away


def ideal_lens_image(radius_mm: float | None) -> Bench:
    """A perfect f = 100 mm lens, a 10 mm beam at 10 degrees, on a flat image or on a sphere
    through the point where the beam focuses (so that the wavefront there is perfect)."""
    bench = Bench(empty=True)
    bench.add_paraxial_lens(FOCAL_LENGTH_MM, front_z_mm=100.0)
    bench.set_field(0, diameter_mm=10.0, angle_deg=FIELD_ANGLE_DEG, wavelength_nm=WAVELENGTH_NM)
    bench.set_image_z(100.0 + FOCAL_LENGTH_MM)
    if radius_mm is not None:
        bench.set_image_radius(radius_mm)
        height = FOCAL_LENGTH_MM * math.tan(math.radians(FIELD_ANGLE_DEG))
        sag = height**2 / (radius_mm * (1.0 + math.sqrt(1.0 - height**2 / radius_mm**2)))
        bench.set_image_z(100.0 + FOCAL_LENGTH_MM - sag)
    return bench


def tangential_scale(bench: Bench) -> float:
    """k = cos(chief ray, surface normal) / cos(chief ray, z) at the chief ray's point."""
    state = bench.state()
    (wave,) = trace_wavefronts(state, [state.selected_field], 33)
    normal = image_normal(image_shape(state), *wave.chief_point_mm)
    direction = wave.chief.direction / np.linalg.norm(wave.chief.direction)
    return float(abs(direction @ normal) / abs(direction[2]))


def test_the_tangent_plane_has_the_normal_and_two_axes_square_to_it():
    normal = np.array([0.0, 0.3, 0.95])
    normal /= np.linalg.norm(normal)
    plane = TangentPlane.at(normal)
    first, second = plane.axes
    assert first @ normal == pytest.approx(0.0, abs=1e-15)
    assert second @ normal == pytest.approx(0.0, abs=1e-15)
    assert first @ second == pytest.approx(0.0, abs=1e-15)
    assert np.linalg.norm(first) == pytest.approx(1.0)
    assert np.linalg.norm(second) == pytest.approx(1.0)
    np.testing.assert_allclose(first, [1.0, 0.0, 0.0], atol=1e-15)  # across the tilt: x
    # A wave along the normal has no frequency in the plane; one along z has cos(tilt) along y.
    along_normal = plane.cosines(
        np.array([normal[0]]), np.array([normal[1]]), 1.0
    )
    np.testing.assert_allclose(along_normal, 0.0, atol=1e-15)


def test_the_image_normal_of_a_sphere_points_from_its_centre_and_a_flat_image_has_none():
    shape = ImageShape(RADIUS_MM, RADIUS_MM)
    height = 15.0
    normal = image_normal(shape, 0.0, height)
    expected = np.array([0.0, -height, math.sqrt(RADIUS_MM**2 - height**2)]) / RADIUS_MM
    np.testing.assert_allclose(normal, expected, atol=1e-12)
    assert image_normal(shape, 0.0, 0.0) is None  # at the vertex it is z
    assert image_normal(ImageShape(), 3.0, 4.0) is None


def test_a_curved_image_scales_the_tangential_cutoff_by_the_tilt_and_the_sagittal_not():
    """A perfect lens: the pupil is the same, so the MTF on the tangent plane is the plane
    across the axis's with the tangential frequencies times k (and nothing else)."""
    flat = ideal_lens_image(None).mtf()
    curved_bench = ideal_lens_image(RADIUS_MM)
    curved = curved_bench.mtf()
    scale = tangential_scale(curved_bench)
    assert scale == pytest.approx(0.904, abs=0.002)  # the test must have a tilt to find

    frequency = curved.frequency
    for name in ("tangential", "limit_tangential"):
        expected = np.interp(frequency / scale, flat.frequency, getattr(flat, name), right=0.0)
        np.testing.assert_allclose(getattr(curved, name), expected, atol=0.002)
        # ... which the plane across the axis would have got wrong by far more.
        assert np.max(np.abs(getattr(curved, name) - getattr(flat, name))) > 0.03
    for name in ("sagittal", "limit_sagittal"):
        np.testing.assert_allclose(getattr(curved, name), getattr(flat, name), atol=0.002)


def test_the_psf_is_on_the_same_plane_as_the_mtf():
    """Tangentially the PSF of the perfect lens is the plane across the axis's stretched by
    1 / k: I_curved(y') = I_flat(k y'); sagittally it is the same."""
    flat, curved = ideal_lens_image(None).psf(), ideal_lens_image(RADIUS_MM).psf()
    scale = tangential_scale(ideal_lens_image(RADIUS_MM))
    assert curved.strehl == pytest.approx(1.0, abs=0.002)

    def through_the_peak(result):
        row, column = np.unravel_index(np.argmax(result.intensity), result.intensity.shape)
        return (
            result.y_um - result.y_um[row],
            result.intensity[:, column],
            result.x_um - result.x_um[column],
            result.intensity[row, :],
        )

    y_flat, tangential_flat, x_flat, sagittal_flat = through_the_peak(flat)
    y_curved, tangential_curved, x_curved, sagittal_curved = through_the_peak(curved)
    np.testing.assert_allclose(
        tangential_curved, np.interp(scale * y_curved, y_flat, tangential_flat), atol=0.015
    )
    assert np.max(np.abs(tangential_curved - np.interp(y_curved, y_flat, tangential_flat))) > 0.05
    np.testing.assert_allclose(
        sagittal_curved, np.interp(x_curved, x_flat, sagittal_flat), atol=0.002
    )


def test_a_flat_image_is_not_tilted_and_nor_is_a_curved_one_at_its_vertex():
    """Nothing changes there: no tangent plane is made (``PupilWave.tangent`` is None, and the
    cosines are returned as they were), and a bowl's MTF at its vertex is the flat image's."""
    flat = ideal_lens_image(None)
    state = flat.state()
    assert trace_wavefronts(state, [state.selected_field], 33)[0].tangent is None

    on_axis_flat, on_axis_bowl = Bench(empty=True), Bench(empty=True)
    for bench in (on_axis_flat, on_axis_bowl):
        bench.add_paraxial_lens(FOCAL_LENGTH_MM, front_z_mm=100.0)
        bench.set_field(0, diameter_mm=10.0, wavelength_nm=WAVELENGTH_NM)
        bench.set_image_z(200.0)
    on_axis_bowl.set_image_radius(RADIUS_MM)
    bowl_state = on_axis_bowl.state()
    assert trace_wavefronts(bowl_state, [bowl_state.selected_field], 33)[0].tangent is None
    flat_result, bowl_result = on_axis_flat.mtf(), on_axis_bowl.mtf()
    for name in ("frequency", "tangential", "sagittal", "limit_tangential", "limit_sagittal"):
        np.testing.assert_allclose(
            getattr(bowl_result, name), getattr(flat_result, name), atol=1e-9
        )
