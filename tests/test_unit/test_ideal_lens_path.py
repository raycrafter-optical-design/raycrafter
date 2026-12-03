"""WORKAROUND tests for Optiland issue 1248: the optical path through an ideal lens.

An ideal lens has no aberrations, so a system of ideal lenses in focus must have a flat
wavefront and a Strehl ratio of 1, on and off the axis, wherever the light comes from.
"""

import numpy as np
import pytest

from raycrafter.api import Bench
from raycrafter.core import wavefront
from raycrafter.core.ideal_lens_path import POLYNOMIAL_DEGREE, _degree_for, _path_added
from raycrafter.core.wavefront import trace_wavefronts


def collimated(pivot_in_front_mm: float) -> Bench:
    """Beams at 0, 5 and 10 degrees into a 100 mm lens, turning about a point in front."""
    bench = Bench(empty=True)
    bench.add_paraxial_lens(100.0, 200.0, diameter_mm=40.0)
    bench.lock_source_gap(False)
    bench.set_source_z(200.0 - pivot_in_front_mm)
    bench.set_field(0, diameter_mm=10.0)
    bench.add_field(angle_deg=5.0)
    bench.add_field(angle_deg=10.0)
    bench.set_image_z(300.0)
    return bench


def finite_conjugates() -> Bench:
    """An object 200 mm in front of a 100 mm lens, imaged 200 mm behind it."""
    bench = Bench(empty=True)
    bench.add_paraxial_lens(100.0, 200.0, diameter_mm=50.0)
    bench.set_finite_object()
    bench.lock_source_gap(False)
    bench.set_source_z(0.0)
    bench.set_field(0, numerical_aperture=0.05)
    bench.add_field(height_y_mm=5.0)
    bench.set_image_z(400.0)
    return bench


def microscope() -> Bench:
    """An object at the focus of a 30 mm lens, and a 200 mm tube lens."""
    bench = Bench(empty=True)
    bench.add_paraxial_lens(30.0, 100.0)
    bench.add_paraxial_lens(200.0, 280.0)
    bench.set_finite_object()
    bench.lock_source_gap(False)
    bench.set_source_z(70.0)
    bench.set_field(0, numerical_aperture=0.2)
    bench.add_field(height_y_mm=1.0)
    bench.set_image_z(480.0)
    return bench


def scan_relay() -> Bench:
    """A scanned beam through a 4f relay into an ideal objective."""
    bench = Bench(empty=True)
    bench.add_paraxial_lens(50.0, 100.0)
    bench.add_paraxial_lens(200.0, 350.0)
    bench.add_paraxial_lens(20.0, 570.0, diameter_mm=40.0)
    bench.lock_source_gap(False)
    bench.set_source_z(50.0)
    bench.set_field(0, diameter_mm=3.0)
    bench.add_field(angle_deg=5.0)
    bench.set_image_z(590.0)
    return bench


def negative_then_positive() -> Bench:
    bench = Bench(empty=True)
    bench.add_paraxial_lens(-50.0, 200.0)
    bench.add_paraxial_lens(40.0, 230.0)
    bench.set_field(0, diameter_mm=8.0)
    bench.add_field(angle_deg=4.0)
    bench.autofocus()
    return bench


def diverging_beam() -> Bench:
    bench = Bench(empty=True)
    bench.add_paraxial_lens(100.0, 200.0)
    bench.set_field(0, diameter_mm=10.0, vergence_dioptres=-5.0)
    bench.add_field(angle_deg=5.0)
    bench.autofocus()
    return bench


DESIGNS = {
    "pivot at the front focus": lambda: collimated(100.0),
    "pivot between": lambda: collimated(50.0),
    "pivot at the lens": lambda: collimated(0.0),
    "finite conjugates": finite_conjugates,
    "microscope": microscope,
    "scan relay": scan_relay,
    "negative lens": negative_then_positive,
    "diverging beam": diverging_beam,
}


def waves_of(bench: Bench):
    state = bench.state()
    return trace_wavefronts(state, list(state.fields), 33)


@pytest.mark.parametrize("name", DESIGNS)
def test_ideal_lenses_have_a_flat_wavefront_on_and_off_the_axis(name):
    for wave in waves_of(DESIGNS[name]()):
        assert wave.rms_waves < 1e-3
        assert wave.strehl()[0] == pytest.approx(1.0, abs=1e-5)


def test_optiland_still_needs_the_workaround(monkeypatch):
    """When this fails, Optiland computes the path rightly: delete ``ideal_lens_path``."""
    monkeypatch.setattr(
        wavefront,
        "path_correction",
        lambda _state, _optic, _groups, arrived, _wavelengths=None: 0.0 * arrived,
    )

    off_axis = waves_of(collimated(0.0))[1]

    assert off_axis.rms_waves > 0.1


def lens_points() -> tuple[np.ndarray, np.ndarray]:
    """Where rays cross a lens: a 20 mm disc, off centre, on a coarse grid (mm)."""
    line = np.linspace(-10.0, 10.0, 21)
    x, y = np.meshgrid(line + 3.0, line - 2.0)
    inside = (x - 3.0) ** 2 + (y + 2.0) ** 2 <= 100.0
    return x[inside], y[inside]


@pytest.mark.parametrize("before, after", [(1.0, 1.0), (1.0, 1.33), (1.33, 1.0)])
def test_a_spherical_wave_gets_the_path_of_a_perfect_image(before, after):
    """Light from the point (-10, 5), 150 mm in front of a 100 mm lens, is brought to a point
    behind it: the path from the source through the lens to that point is the same for every ray."""
    focal_length, distance, source_x, source_y = 100.0, 150.0, -10.0, 5.0
    x, y = lens_points()
    slope_x, slope_y = (x - source_x) / distance, (y - source_y) / distance
    # Leaving slopes are linear in x and y, A (x, y) + B; they meet at distance behind the lens.
    along = (before / distance - 1.0 / focal_length) / after
    image_distance = -1.0 / along
    image_x = -before * source_x / distance / after * image_distance
    image_y = -before * source_y / distance / after * image_distance

    added = _path_added(x, y, slope_x, slope_y, np.ones(x.size, bool), focal_length, before, after)

    path_in = before * np.sqrt((x - source_x) ** 2 + (y - source_y) ** 2 + distance**2)
    path_out = after * np.sqrt((image_x - x) ** 2 + (image_y - y) ** 2 + image_distance**2)
    total = path_in + added + path_out
    assert np.ptp(total) < 1e-9


def strongly_aberrated(at_x, at_y):
    """Slopes of a beam with spherical aberration up to the sixth power of the radius and a
    tilt, as an F/0.6 lens behind a singlet receives it (more than a degree-4 polynomial holds)."""
    radius_squared = (at_x**2 + at_y**2) / 12.0**2
    spread = 1.0 + 0.5 * radius_squared + 0.4 * radius_squared**2 + 0.3 * radius_squared**3
    return 0.1 + at_x / 35.0 * spread, -0.03 + at_y / 35.0 * spread


def bent_change(focal_length, at_x, at_y, arriving):
    """The change in direction cosines at (at_x, at_y) for light arriving as ``arriving`` gives."""
    slope_x, slope_y = arriving(at_x, at_y)
    leaving_x, leaving_y = slope_x - at_x / focal_length, slope_y - at_y / focal_length
    norm_in = np.sqrt(1 + slope_x**2 + slope_y**2)
    norm_out = np.sqrt(1 + leaving_x**2 + leaving_y**2)
    return leaving_x / norm_out - slope_x / norm_in, leaving_y / norm_out - slope_y / norm_in


def integral_from_the_vertex(focal_length, x, y, arriving):
    """The line integral of the change from the lens's axis point to each (x, y), by a fine sum."""
    steps = 4001
    total = np.zeros(x.size)
    for fraction in (np.arange(steps) + 0.5) / steps:
        change_x, change_y = bent_change(focal_length, fraction * x, fraction * y, arriving)
        total += (change_x * x + change_y * y) / steps
    return total


def test_an_aberrated_wave_gets_the_integral_of_the_change_in_direction_cosines():
    """With slopes that have a cubic (spherical aberration) term the path is still the line
    integral of the bent rays' direction cosines from the lens's axis point, here worked out
    with a fine sum."""
    focal_length = 40.0
    x, y = lens_points()

    def arriving(at_x, at_y):
        cubic = 2e-5 * (at_x**2 + at_y**2)
        return 0.05 + 0.002 * at_x + cubic * at_x, -0.02 + 0.002 * at_y + cubic * at_y

    slope_x, slope_y = arriving(x, y)
    total = integral_from_the_vertex(focal_length, x, y, arriving)

    added = _path_added(x, y, slope_x, slope_y, np.ones(x.size, bool), focal_length, 1.0, 1.0)

    assert added == pytest.approx(total, abs=1e-7)


def test_a_strongly_aberrated_wave_is_followed_to_a_fraction_of_a_wave():
    """Slopes of high order (an F/0.6 lens behind a singlet: 18 waves of spherical aberration)
    need a polynomial of degree 10 or so: the old fixed degree 4 left 0.5 waves in 58 (#233)."""
    focal_length = 12.5
    line = np.linspace(-11.0, 11.0, 45)
    grid_x, grid_y = np.meshgrid(line, line + 1.0)
    inside = grid_x**2 + (grid_y - 1.0) ** 2 <= 11.0**2
    x, y = grid_x[inside], grid_y[inside]
    slope_x, slope_y = strongly_aberrated(x, y)
    total = integral_from_the_vertex(focal_length, x, y, strongly_aberrated)

    added = _path_added(x, y, slope_x, slope_y, np.ones(x.size, bool), focal_length, 1.0, 1.0)

    # 1e-4 mm is 0.2 waves at 555 nm; the path added is some 1.5 mm.
    assert np.sqrt(np.mean((added - total) ** 2)) < 2e-5
    assert np.ptp(total) > 0.5


def test_the_path_of_a_ray_does_not_depend_on_the_other_rays_traced_with_it():
    """The same rays with and without half of the others: the same path (the old fit to every
    ray's slopes moved it, #233)."""
    focal_length = 12.5
    line = np.linspace(-11.0, 11.0, 45)
    grid_x, grid_y = np.meshgrid(line, line + 1.0)
    inside = grid_x**2 + (grid_y - 1.0) ** 2 <= 11.0**2
    x, y = grid_x[inside], grid_y[inside]
    slope_x, slope_y = strongly_aberrated(x, y)
    everything = np.ones(x.size, bool)
    every_other = np.arange(x.size) % 2 == 0

    with_all = _path_added(x, y, slope_x, slope_y, everything, focal_length, 1.0, 1.0)
    with_half = _path_added(x, y, slope_x, slope_y, every_other, focal_length, 1.0, 1.0)

    assert with_half == pytest.approx(with_all, abs=2e-5)


def test_a_beam_far_from_the_axis_is_integrated_from_its_own_middle():
    """Where the beam does not reach the lens's axis point the integral starts at the beam's
    middle, not out in the polynomial's unfitted space: a spherical wave still makes a perfect
    image."""
    focal_length, distance, before, after = 100.0, 150.0, 1.0, 1.0
    line = np.linspace(-5.0, 5.0, 15)
    x, y = np.meshgrid(line + 40.0, line - 30.0)
    x, y = x.ravel(), y.ravel()
    slope_x, slope_y = (x + 10.0) / distance, (y - 5.0) / distance
    along = (before / distance - 1.0 / focal_length) / after
    image_distance = -1.0 / along
    image_x = -before * -10.0 / distance / after * image_distance
    image_y = -before * 5.0 / distance / after * image_distance

    added = _path_added(x, y, slope_x, slope_y, np.ones(x.size, bool), focal_length, before, after)

    path_in = before * np.sqrt((x + 10.0) ** 2 + (y - 5.0) ** 2 + distance**2)
    path_out = after * np.sqrt((image_x - x) ** 2 + (image_y - y) ** 2 + image_distance**2)
    assert np.ptp(path_in + added + path_out) < 1e-9


def test_a_plane_wave_along_the_axis_gets_optilands_path():
    x, y = lens_points()
    zero = np.zeros(x.size)
    focal_length = 50.0

    added = _path_added(x, y, zero, zero, np.ones(x.size, bool), focal_length, 1.0, 1.0)

    # The integral starts at the lens's axis point, where Optiland's path is zero.
    assert added == pytest.approx(focal_length - np.sqrt(x**2 + y**2 + focal_length**2), abs=1e-9)


def test_the_polynomial_is_lower_where_there_are_few_rays():
    assert _degree_for(1000) == POLYNOMIAL_DEGREE
    assert _degree_for(20) == 2
    assert _degree_for(10) == 1
    assert _degree_for(3) == 1
