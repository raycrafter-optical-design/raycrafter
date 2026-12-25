"""The PSF and MTF of a curved image are laid out on its tangent plane at the chief ray's
point, not on the plane across the axis (#570, found by evaluation #264), and so are its NA and
encircled-energy limit (#574)."""

import math

import numpy as np
import pytest
from scipy.special import j0, j1

from raycrafter import Bench
from raycrafter.core.encircled_energy import compute_encircled_energy
from raycrafter.core.image_surface import ImageShape, image_normal, image_shape
from raycrafter.core.tangent_plane import TangentPlane, on_plane_mm
from raycrafter.core.wavefront import PSF_PUPIL_SAMPLES, PupilWave, trace_wavefronts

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
    along_normal = plane.cosines(np.array([normal[0]]), np.array([normal[1]]), 1.0)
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


def test_points_on_the_image_are_measured_along_its_tangent_plane():
    """Two points of a surface tilted about x, a step dy apart in y, are dy / n_z apart on it;
    a step in x is the same; with no plane (a flat image) the points are left as they are."""
    normal = np.array([0.0, -0.3, 1.0]) / math.hypot(0.3, 1.0)
    plane = TangentPlane.at(normal)
    points = np.array([[1.0, 2.0], [1.0, 2.5], [1.2, 2.0]])
    on_plane = on_plane_mm(points, plane, (1.0, 2.0))
    np.testing.assert_allclose(on_plane[0], 0.0, atol=1e-15)
    np.testing.assert_allclose(on_plane[1], [0.0, 0.5 / normal[2]], atol=1e-12)
    np.testing.assert_allclose(on_plane[2], [0.2, 0.0], atol=1e-12)
    assert on_plane_mm(points, None, (1.0, 2.0)) is points


def test_the_geometric_mtf_of_a_curved_image_is_on_the_same_plane_as_the_diffraction_limit():
    """A perfect lens defocused by 0.5 mm, on a flat image and on a bowl through the same chief
    ray's point: the spot on the bowl is the flat image's stretched by 1 / k along the tilt (the
    rays cross the tilted plane further apart), so its geometric MTF there (times the diffraction
    limit, also on the plane) is the flat image's at f / k. Measured in x and y on the bowl, it
    would be off by n_z (0.955 here) along the tilt: 0.04."""
    defocus_mm = 0.5
    flat = ideal_lens_image(None)
    flat.set_image_z(100.0 + FOCAL_LENGTH_MM + defocus_mm)
    state = flat.state()
    height = trace_wavefronts(state, [state.selected_field], 33)[0].chief_point_mm[1]
    curved = ideal_lens_image(RADIUS_MM)
    sag = height**2 / (RADIUS_MM * (1.0 + math.sqrt(1.0 - height**2 / RADIUS_MM**2)))
    curved.set_image_z(100.0 + FOCAL_LENGTH_MM + defocus_mm - sag)
    scale = tangential_scale(curved)

    flat_result, curved_result = flat.mtf(geometric=True), curved.mtf(geometric=True)
    frequency = curved_result.frequency
    expected = np.interp(
        frequency / scale, flat_result.frequency, flat_result.tangential, right=0.0
    )
    np.testing.assert_allclose(curved_result.tangential, expected, atol=0.01)
    np.testing.assert_allclose(
        curved_result.sagittal,
        np.interp(frequency, flat_result.frequency, flat_result.sagittal),
        atol=0.002,
    )


def elliptical_airy_share(radius_mm, across_na, along_na, wavelength_mm, angles=4000):
    """The share of a perfect lens's light within each radius on a plane where its pupil is an
    ellipse of these NAs (along the plane's two axes): the PSF is the Airy pattern of NA 1 at
    (across x, along y) (2 pi / lambda), and a circle of radius r there is an ellipse of half
    axes across r and along r. The light within a region round the centre is the mean over the
    polar angle of the Airy share within its radius at that angle (Born and Wolf 8.5)."""
    polar = (np.arange(angles) + 0.5) * 2.0 * np.pi / angles
    reach = (
        np.asarray(radius_mm)[:, None]
        * across_na
        * along_na
        / np.hypot(along_na * np.cos(polar), across_na * np.sin(polar))
    )
    v = 2.0 * np.pi * reach / wavelength_mm
    return np.mean(1.0 - j0(v) ** 2 - j1(v) ** 2, axis=1)


def local_numerical_apertures(bench: Bench, lens_radius_mm: float) -> tuple[float, float]:
    """The NAs of the perfect lens's cone on the image's tangent plane at P, from its rim rays
    alone: half the spread of their directions along the plane's axes, across the tilt (x) and
    along it. The lens is at z = 100 and P is f beyond it, at the chief ray's height."""
    state = bench.state()
    (wave,) = trace_wavefronts(state, [state.selected_field], 33)
    point = np.array([*wave.chief_point_mm, FOCAL_LENGTH_MM])
    normal = image_normal(image_shape(state), *wave.chief_point_mm)
    across, along = TangentPlane.at(normal).axes

    def direction(x_mm, y_mm):
        towards = point - np.array([x_mm, y_mm, 0.0])
        return towards / np.linalg.norm(towards)

    rim = lens_radius_mm
    across_na = 0.5 * abs((direction(-rim, 0.0) - direction(rim, 0.0)) @ across)
    along_na = 0.5 * abs((direction(0.0, -rim) - direction(0.0, rim)) @ along)
    return float(across_na), float(along_na)


@pytest.mark.parametrize("angle_deg", [10.0, 17.0])
def test_the_encircled_energy_limit_of_a_curved_image_is_the_perfect_lens_on_its_plane(angle_deg):
    """#574: on the tangent plane a perfect lens's spot is an ellipse. Its local NA across the
    tilt is n' sin(theta) and along it n' sin(theta) cos(beta), beta the chief ray's angle to
    the normal (here also less the pupil's own obliquity), so the limit is the elliptical
    Airy pattern's share, not the Airy curve of the larger NA (0.046 / 0.16 above it at 10 /
    17 degrees). The perfect lens's own curve is that limit too."""
    bench = ideal_lens_image(RADIUS_MM)
    bench.set_field(0, angle_deg=angle_deg)
    height = FOCAL_LENGTH_MM * math.tan(math.radians(angle_deg))
    sag = height**2 / (RADIUS_MM * (1.0 + math.sqrt(1.0 - height**2 / RADIUS_MM**2)))
    bench.set_image_z(100.0 + FOCAL_LENGTH_MM - sag)
    state = bench.state()
    result = compute_encircled_energy(state)
    across_na, along_na = local_numerical_apertures(bench, 5.0)
    assert along_na < 0.9 * across_na  # the test must have a tilt to find

    wavelength_mm = WAVELENGTH_NM * 1e-6
    radius_mm = result.radius_um * 1e-3
    near = result.radius_um <= 3.0 * result.airy_radius_um
    expected = elliptical_airy_share(radius_mm[near], across_na, along_na, wavelength_mm)
    # 0.008: the 65-ray grid's stepped rim puts 0.005 more into the rings on the axis too.
    np.testing.assert_allclose(result.limit[near], expected, atol=0.008)
    np.testing.assert_allclose(result.diffraction, result.limit, atol=0.002)
    v = 2.0 * np.pi * across_na * radius_mm[near] / wavelength_mm
    assert np.max(np.abs(1.0 - j0(v) ** 2 - j1(v) ** 2 - expected)) > 0.04  # the old limit
    # The Airy radius is that of the larger local NA, across the tilt, as before.
    assert result.airy_radius_um == pytest.approx(0.61 * WAVELENGTH_NM * 1e-3 / across_na, rel=2e-3)


def test_a_flat_image_keeps_the_airy_curve_of_its_numerical_aperture():
    """Off the axis of a flat image nothing changes (#574): the limit is the Airy curve of the
    wave's NA, half the larger spread of its cosines along x and y."""
    bench = ideal_lens_image(None)
    bench.set_field(0, angle_deg=17.0)
    state = bench.state()
    result = compute_encircled_energy(state)
    (wave,) = trace_wavefronts(state, [state.selected_field], PSF_PUPIL_SAMPLES)
    assert wave.tangent is None
    numerical_aperture = 0.5 * max(np.ptp(wave.cosine_l), np.ptp(wave.cosine_m))
    assert wave.numerical_aperture == numerical_aperture
    v = 2.0 * np.pi * numerical_aperture * result.radius_um * 1e-3 / wave.wavelength_mm
    np.testing.assert_allclose(result.limit, 1.0 - j0(v) ** 2 - j1(v) ** 2, rtol=0, atol=1e-12)


def test_the_numerical_aperture_of_a_curved_image_is_measured_on_its_tangent_plane():
    """A meridional fan of half angle theta about a chief ray at gamma to z, on a plane whose
    normal is at alpha: along the plane it spans sin(gamma - alpha +- theta), so its local NA
    is sin(theta) cos(beta), beta = gamma - alpha, not sin(theta) cos(gamma) as along y (#574).
    The fan is twice as wide along the tilt as across, so that NA is the wave's."""
    gamma, alpha, theta = np.radians(30.0), np.radians(20.0), np.radians(3.0)
    along = np.linspace(-theta, theta, 41)
    across = 0.5 * np.linspace(-theta, theta, 41)
    angle_along, angle_across = (each.ravel() for each in np.meshgrid(along, across))
    direction = np.column_stack(
        [np.sin(angle_across), np.sin(gamma + angle_along), np.cos(gamma + angle_along)]
    )
    direction /= np.linalg.norm(direction, axis=1)[:, None]
    normal = np.array([0.0, np.sin(alpha), np.cos(alpha)])
    wave = PupilWave(
        WAVELENGTH_NM,
        phase_mm=np.zeros(len(direction)),
        cosine_l=direction[:, 0],
        cosine_m=direction[:, 1],
        tangent=TangentPlane.at(normal),
    )
    expected = np.sin(theta) * np.cos(gamma - alpha)
    assert wave.numerical_aperture == pytest.approx(expected, rel=1e-3)
    flat = PupilWave(
        WAVELENGTH_NM, phase_mm=wave.phase_mm, cosine_l=wave.cosine_l, cosine_m=wave.cosine_m
    )
    assert flat.numerical_aperture == pytest.approx(np.sin(theta) * np.cos(gamma), rel=2e-3)


def test_the_encircled_energy_limit_of_a_curved_image_is_lit_uniformly_as_a_flat_images_is():
    """#574 review: a Gaussian beam's limit is that of a uniform pupil on a flat image (the Airy
    curve), so on a curved one it is the same pupil lit uniformly too. Lit as the beam is, it
    would change its meaning between a flat image and one curved by almost nothing: there the
    80 % radius was 4.96 um against the flat image's 5.36 um."""

    def limits(radius_mm):
        bench = ideal_lens_image(radius_mm)
        uniform = compute_encircled_energy(bench.state())
        bench.set_beam_profile("gaussian", 1.0)
        gaussian = compute_encircled_energy(bench.state())
        assert gaussian.diffraction[-1] > 0.9  # the Gaussian light is there, and differs
        assert np.max(np.abs(gaussian.diffraction - uniform.diffraction)) > 0.02
        return uniform, gaussian

    flat_uniform, flat_gaussian = limits(None)
    np.testing.assert_array_equal(flat_gaussian.limit, flat_uniform.limit)
    for radius_mm in (1e5, RADIUS_MM):
        uniform, gaussian = limits(radius_mm)
        np.testing.assert_allclose(gaussian.limit, uniform.limit, rtol=0, atol=1e-12)
    nearly_flat, _ = limits(1e5)
    assert nearly_flat.radius_for_share_um(0.8, "limit") == pytest.approx(
        flat_uniform.radius_for_share_um(0.8, "limit"), rel=0.02
    )
