"""WORKAROUND tests for Optiland issue 1248: the optical path through an ideal lens.

An ideal lens has no aberrations, so a system of ideal lenses in focus must have a flat
wavefront and a Strehl ratio of 1, on and off the axis, wherever the light comes from.
"""

import dataclasses
from collections import OrderedDict

import numpy as np
import pytest

from raycrafter.api import Bench
from raycrafter.core import ideal_lens_path, wavefront
from raycrafter.core.ideal_lens_path import (
    POLYNOMIAL_DEGREE,
    _degree_for,
    _path_added,
    fit_slopes,
)
from raycrafter.core.state import BeamField, OpticalState
from raycrafter.core.wavefront import trace_pupil_points, trace_wavefronts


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


def path_added(x, y, slope_x, slope_y, focal_length, before, after):
    """What ``_path_added`` gives for rays arriving at (x, y) with these slopes, fitted to them."""
    return _path_added(x, y, fit_slopes(x, y, slope_x, slope_y), focal_length, before, after)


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
        lambda _state, _optic, _lights, groups: np.zeros(groups[-1].stop),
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

    added = path_added(x, y, slope_x, slope_y, focal_length, before, after)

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

    added = path_added(x, y, slope_x, slope_y, focal_length, 1.0, 1.0)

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

    added = path_added(x, y, slope_x, slope_y, focal_length, 1.0, 1.0)

    # 1e-4 mm is 0.2 waves at 555 nm; the path added is some 1.5 mm.
    assert np.sqrt(np.mean((added - total) ** 2)) < 2e-5
    assert np.ptp(total) > 0.5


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

    added = path_added(x, y, slope_x, slope_y, focal_length, before, after)

    path_in = before * np.sqrt((x + 10.0) ** 2 + (y - 5.0) ** 2 + distance**2)
    path_out = after * np.sqrt((image_x - x) ** 2 + (image_y - y) ** 2 + image_distance**2)
    assert np.ptp(path_in + added + path_out) < 1e-9


def test_a_plane_wave_along_the_axis_gets_optilands_path():
    x, y = lens_points()
    zero = np.zeros(x.size)
    focal_length = 50.0

    added = path_added(x, y, zero, zero, focal_length, 1.0, 1.0)

    # The integral starts at the lens's axis point, where Optiland's path is zero.
    assert added == pytest.approx(focal_length - np.sqrt(x**2 + y**2 + focal_length**2), abs=1e-9)


def test_the_polynomial_is_lower_where_there_are_few_rays():
    assert _degree_for(1000) == POLYNOMIAL_DEGREE
    assert _degree_for(20) == 2
    assert _degree_for(10) == 1
    assert _degree_for(3) == 1


# Numbers from Zemax (OpticStudio 24.1.3, evaluation repo, designs/from_raycrafter/
# ideal_lens_behind_aberrated_singlet, Zemax_reference_output/as_exported/
# rays_at_paraxial_surface_3.csv, #233): a 10 mm F/0.52 beam behind a N-BK7 singlet into a
# Paraxial surface of f = 12.5 mm (OPD mode 1), which the singlet's spherical aberration makes
# strongly aberrated. The rows are the on-axis ray fan along +x (px = 0 to 1 in steps of 1/40):
# where each ray crosses the lens, the slope (L / N) it arrives with, and the path Zemax's
# Paraxial surface adds to it, OPTH after - OPTH before - the distance travelled (air, index 1).
ZEMAX_FAN_X_MM = np.array(
    [0, 0.210305425, 0.420589689, 0.630831551, 0.841009603, 1.05110218, 1.2610873, 1.47094254,
     1.68064495, 1.890171, 2.09949644, 2.30859619, 2.51744427, 2.72601365, 2.93427615,
     3.14220227, 3.3497611, 3.55692014, 3.76364511, 3.96989983, 4.17564596, 4.38084283,
     4.58544719, 4.78941295, 4.99269091, 5.19522843, 5.39696909, 5.59785231, 5.79781289,
     5.99678058, 6.19467951, 6.39142758, 6.58693578, 6.78110743, 6.97383732, 7.16501065,
     7.35450196, 7.54217377, 7.72787513, 7.91143981, 8.09268434]
)  # fmt: skip
ZEMAX_FAN_SLOPE = np.array(
    [0, -0.00718704513, -0.0143772413, -0.0215737477, -0.0287797396, -0.0359984169,
     -0.0432330123, -0.0504867999, -0.0577631042, -0.0650653093, -0.0723968685, -0.0797613141,
     -0.0871622685, -0.0946034549, -0.10208871, -0.109621995, -0.117207411, -0.124849216,
     -0.132551833, -0.140319875, -0.148158163, -0.156071741, -0.164065903, -0.172146218,
     -0.180318555, -0.188589113, -0.196964458, -0.205451554, -0.214057809, -0.22279112,
     -0.231659926, -0.240673264, -0.249840837, -0.259173088, -0.268681286, -0.278377624,
     -0.288275328, -0.298388787, -0.308733705, -0.319327265, -0.330188338]
)  # fmt: skip
ZEMAX_FAN_ADDED_MM = np.array(
    [0, -0.00176878081, -0.00707016786, -0.0158893307, -0.0282016699, -0.0439729919,
     -0.0631597481, -0.085709335, -0.111560448, -0.140643482, -0.172880975, -0.208188081,
     -0.246473067, -0.28763783, -0.331578416, -0.378185544, -0.427345122, -0.478938744,
     -0.532844178, -0.588935816, -0.647085106, -0.707160943, -0.769030026, -0.832557177,
     -0.897605613, -0.964037185, -1.03171257, -1.10049141, -1.17023242, -1.24079344,
     -1.31203146, -1.38380258, -1.45596191, -1.52836351, -1.60086013, -1.67330306,
     -1.74554184, -1.81742392, -1.88879432, -1.95949514, -2.02936509]
)  # fmt: skip


def test_the_path_added_matches_zemax_for_an_aberrated_beam_on_the_axis():
    """The on-axis rows of Zemax's own numbers, turned about the axis into a two-dimensional
    beam: the path added to each ray is Zemax's to 0.001 waves (555 nm), of a path that
    reaches 2 mm (3600 waves)."""
    angles = np.linspace(0.0, 2.0 * np.pi, 12, endpoint=False)
    x = np.outer(np.cos(angles), ZEMAX_FAN_X_MM).ravel()
    y = np.outer(np.sin(angles), ZEMAX_FAN_X_MM).ravel()
    slope_x = np.outer(np.cos(angles), ZEMAX_FAN_SLOPE).ravel()
    slope_y = np.outer(np.sin(angles), ZEMAX_FAN_SLOPE).ravel()

    added = path_added(x, y, slope_x, slope_y, 12.5, 1.0, 1.0)

    expected = np.tile(ZEMAX_FAN_ADDED_MM, angles.size)
    assert np.max(np.abs(added - expected)) < 0.001 * 0.555e-3


# Five rays of the 10 degree field, from the same file: where they cross the lens, and their
# direction cosines before and after it.
ZEMAX_OFF_AXIS_RAYS = np.array(
    [  # x, y, L before, M before, N before, L after, M after, N after
        [2.56537459e-17, 1.7273027, -8.86822591e-19, 0.147527425, 0.989057965,
         -2.94875566e-18, 0.0109746569, 0.999939777],
        [-2.17072938, 2.95157813, 0.0757786669, 0.104805384, 0.991601445,
         0.240688374, -0.125535429, 0.962449979],
        [2.82082199, -2.22255863, -0.101307462, 0.289115647, 0.951918558,
         -0.28665254, 0.415639878, 0.863176583],
        [4.79420438, 5.88668234, -0.177521634, -0.00648636098, 0.984095522,
         -0.453536132, -0.384048276, 0.804246168],
        [1.16464136, 9.26863094, -0.044729458, -0.142063729, 0.988846385,
         -0.103085122, -0.659270153, 0.744806232],
    ]
)  # fmt: skip


def test_zemax_bends_rays_by_the_slope_rule_off_axis_too():
    """Zemax's Paraxial surface (f = 12.5 mm) bends an aberrated, 10 degree beam by
    n' (slope after) = n (slope before) - (x, y) / f, to rounding (the rule the path added
    is the integral of, and the one Optiland uses)."""
    x, y, before_l, before_m, before_n, after_l, after_m, after_n = ZEMAX_OFF_AXIS_RAYS.T

    slope_x = before_l / before_n - x / 12.5
    slope_y = before_m / before_n - y / 12.5

    assert after_l / after_n == pytest.approx(slope_x, abs=1e-8)
    assert after_m / after_n == pytest.approx(slope_y, abs=1e-8)


def aberrated_singlet_bench() -> Bench:
    """The evaluation repo's probe design (``ideal_lens_behind_aberrated_singlet``): a 20 mm
    collimated beam at 555 nm, fields 0, 5 and 10 degrees, into a Thorlabs LB1811-B singlet and
    3.2 mm behind it an ideal f = 12.5 mm lens, 25 mm wide. The light reaches the ideal lens
    with 18 waves rms of spherical aberration."""
    bench = Bench(empty=True)
    bench.add_lens("LB1811-B", 100.0)
    bench.add_paraxial_lens(12.5, 110.0, diameter_mm=25.0)
    bench.lock_source_gap(False)
    bench.set_source_z(100.0)
    bench.set_field(0, diameter_mm=20.0, wavelength_nm=555.0)
    bench.add_field(angle_deg=5.0, diameter_mm=20.0, wavelength_nm=555.0)
    bench.add_field(angle_deg=10.0, diameter_mm=20.0, wavelength_nm=555.0)
    bench.set_image_z(118.45775635549037)
    return bench


# Zemax's per-ray OPD at the image (OpticStudio 24.1.3, the same design, Paraxial OPD mode 1,
# ``Zemax_reference_output/as_exported/rays_at_image.csv`` and
# ``rays_at_image_sagittal_fan.csv``, #233): on each field the tangential fan (px = 0, py from
# -1 to 1) and the sagittal fan (py = 0, px from -1 to 1) in steps of 0.1 of the pupil.
ZEMAX_OPD_ROWS = np.array(
    [  # field, px, py, Zemax's opd (waves)
        [1, 0.00, -1.00, -60.4662547],
        [1, 0.00, -0.90, -68.1542622],
        [1, 0.00, -0.80, -69.5645359],
        [1, 0.00, -0.70, -65.5524473],
        [1, 0.00, -0.60, -57.1835607],
        [1, 0.00, -0.50, -45.7717698],
        [1, 0.00, -0.40, -32.8767153],
        [1, 0.00, -0.30, -20.2327345],
        [1, 0.00, -0.20, -9.59225956],
        [1, 0.00, -0.10, -2.49339481],
        [1, 0.00, 0.00, 0],
        [1, 0.00, 0.10, -2.49339481],
        [1, 0.00, 0.20, -9.59225956],
        [1, 0.00, 0.30, -20.2327345],
        [1, 0.00, 0.40, -32.8767153],
        [1, 0.00, 0.50, -45.7717698],
        [1, 0.00, 0.60, -57.1835607],
        [1, 0.00, 0.70, -65.5524473],
        [1, 0.00, 0.80, -69.5645359],
        [1, 0.00, 0.90, -68.1542622],
        [1, 0.00, 1.00, -60.4662547],
        [1, -1.00, 0.00, -60.4662547],
        [1, -0.90, 0.00, -68.1542622],
        [1, -0.80, 0.00, -69.5645359],
        [1, -0.70, 0.00, -65.5524473],
        [1, -0.60, 0.00, -57.1835607],
        [1, -0.50, 0.00, -45.7717698],
        [1, -0.40, 0.00, -32.8767153],
        [1, -0.30, 0.00, -20.2327345],
        [1, -0.20, 0.00, -9.59225956],
        [1, -0.10, 0.00, -2.49339481],
        [1, 0.00, 0.00, 0],
        [1, 0.00, 0.00, 0],
        [1, 0.10, 0.00, -2.49339481],
        [1, 0.20, 0.00, -9.59225956],
        [1, 0.30, 0.00, -20.2327345],
        [1, 0.40, 0.00, -32.8767153],
        [1, 0.50, 0.00, -45.7717698],
        [1, 0.60, 0.00, -57.1835607],
        [1, 0.70, 0.00, -65.5524473],
        [1, 0.80, 0.00, -69.5645359],
        [1, 0.90, 0.00, -68.1542622],
        [1, 1.00, 0.00, -60.4662547],
        [2, 0.00, -1.00, -2.90439013],
        [2, 0.00, -0.90, -21.4894725],
        [2, 0.00, -0.80, -32.8698666],
        [2, 0.00, -0.70, -37.823357],
        [2, 0.00, -0.60, -37.3090669],
        [2, 0.00, -0.50, -32.5185866],
        [2, 0.00, -0.40, -24.9001658],
        [2, 0.00, -0.30, -16.1260502],
        [2, 0.00, -0.20, -7.97880375],
        [2, 0.00, -0.10, -2.15248297],
        [2, 0.00, 0.00, 0],
        [2, 0.00, 0.10, -2.2951035],
        [2, 0.00, 0.20, -9.09070008],
        [2, 0.00, 0.30, -19.7269436],
        [2, 0.00, 0.40, -32.9832403],
        [2, 0.00, 0.50, -47.313609],
        [2, 0.00, 0.60, -61.0858531],
        [2, 0.00, 0.70, -72.7643308],
        [2, 0.00, 0.80, -81.0126141],
        [2, 0.00, 0.90, -84.7232818],
        [2, 0.00, 1.00, -82.99786],
        [2, -1.00, 0.00, -52.1130029],
        [2, -0.90, 0.00, -60.8605263],
        [2, -0.80, 0.00, -63.3735315],
        [2, -0.70, 0.00, -60.4800165],
        [2, -0.60, 0.00, -53.2143326],
        [2, -0.50, 0.00, -42.8533344],
        [2, -0.40, 0.00, -30.9136304],
        [2, -0.30, 0.00, -19.0824455],
        [2, -0.20, 0.00, -9.06519693],
        [2, -0.10, 0.00, -2.35912158],
        [2, 0.00, 0.00, 0],
        [2, 0.00, 0.00, 0],
        [2, 0.10, 0.00, -2.35912158],
        [2, 0.20, 0.00, -9.06519693],
        [2, 0.30, 0.00, -19.0824455],
        [2, 0.40, 0.00, -30.9136304],
        [2, 0.50, 0.00, -42.8533344],
        [2, 0.60, 0.00, -53.2143326],
        [2, 0.70, 0.00, -60.4800165],
        [2, 0.80, 0.00, -63.3735315],
        [2, 0.90, 0.00, -60.8605263],
        [2, 1.00, 0.00, -52.1130029],
        [3, 0.00, -1.00, 90.2774449],
        [3, 0.00, -0.90, 55.608974],
        [3, 0.00, -0.80, 29.2560062],
        [3, 0.00, -0.70, 10.5271309],
        [3, 0.00, -0.60, -1.39011775],
        [3, 0.00, -0.50, -7.4878247],
        [3, 0.00, -0.40, -8.98702817],
        [3, 0.00, -0.30, -7.34761775],
        [3, 0.00, -0.20, -4.21089046],
        [3, 0.00, -0.10, -1.25859984],
        [3, 0.00, 0.00, 0],
        [3, 0.00, 0.10, -1.53567275],
        [3, 0.00, 0.20, -6.37292383],
        [3, 0.00, 0.30, -14.3593158],
        [3, 0.00, 0.40, -24.7557828],
        [3, 0.00, 0.50, -36.4145101],
        [3, 0.00, 0.60, -47.9934769],
        [3, 0.00, 0.70, -58.1433703],
        [3, 0.00, 0.80, -65.6310486],
        [3, 0.00, 0.90, -69.3948096],
        [3, 0.00, 1.00, -68.5465198],
        [3, -1.00, 0.00, -26.8323166],
        [3, -0.90, 0.00, -38.775369],
        [3, -0.80, 0.00, -44.6202735],
        [3, -0.70, 0.00, -45.1104086],
        [3, -0.60, 0.00, -41.1845005],
        [3, -0.50, 0.00, -34.0064233],
        [3, -0.40, 0.00, -24.9617716],
        [3, -0.30, 0.00, -15.5944389],
        [3, -0.20, 0.00, -7.46683944],
        [3, -0.10, 0.00, -1.9519041],
        [3, 0.00, 0.00, 0],
        [3, 0.00, 0.00, 0],
        [3, 0.10, 0.00, -1.9519041],
        [3, 0.20, 0.00, -7.46683944],
        [3, 0.30, 0.00, -15.5944389],
        [3, 0.40, 0.00, -24.9617716],
        [3, 0.50, 0.00, -34.0064233],
        [3, 0.60, 0.00, -41.1845005],
        [3, 0.70, 0.00, -45.1104086],
        [3, 0.80, 0.00, -44.6202735],
        [3, 0.90, 0.00, -38.775369],
        [3, 1.00, 0.00, -26.8323166],
    ]
)  # fmt: skip


def zemax_rows(field: int, fan: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The pupil points and Zemax's OPD of the tangential ("tangential") or sagittal fan of a
    field (1, 2 or 3)."""
    rows = ZEMAX_OPD_ROWS[ZEMAX_OPD_ROWS[:, 0] == field]
    rows = rows[rows[:, 1] == 0.0] if fan == "tangential" else rows[rows[:, 2] == 0.0]
    return rows[:, 1], rows[:, 2], rows[:, 3]


def rms_difference_waves(bench: Bench, field: int, fan: str) -> float:
    """RayCrafter's per-ray phase (waves, about the chief ray) of a fan against minus Zemax's OPD,
    traced as a fan on its own (no other rays), as RMS over the rays that get through."""
    state = bench.state()
    px, py, opd = zemax_rows(field, fan)
    wave = trace_pupil_points(state, [state.fields[field - 1]], px, py)[0]
    ours = wave.phase_mm / (wave.wavelength_nm * 1e-6)
    zemax_opd = opd[wave.row]
    return float(np.sqrt(np.mean((ours + zemax_opd) ** 2)))


def test_a_fan_alone_is_as_accurate_as_the_full_set_against_zemax_on_axis_and_tangentially():
    """Zemax's mode 1 OPD of an 18 wave aberrated beam, per ray, along a fan traced on its own:
    on the axis and along the tangential fan of every field RayCrafter is within 0.002 waves
    (the old degree 4 polynomial of the traced rays was 0.5 waves off, #233)."""
    bench = aberrated_singlet_bench()

    for field in (1, 2, 3):
        assert rms_difference_waves(bench, field, "tangential") < 0.002
    assert rms_difference_waves(bench, 1, "sagittal") < 0.002


@pytest.mark.parametrize("field, limit", [(2, 0.03), (3, 0.25)])
def test_the_sagittal_fan_off_axis_stays_within_the_known_difference_from_zemax(field, limit):
    """Zemax's path across the lens (undocumented) is not RayCrafter's straight line from the
    lens's axis point once the light is aberrated and oblique: the sagittal fan of the 5 and 10
    degree fields differs by up to 0.02 and 0.17 waves rms (of 52 and 42, #233). A bound, to
    notice a change, not a target."""
    assert rms_difference_waves(aberrated_singlet_bench(), field, "sagittal") < limit


def test_the_phase_of_a_ray_does_not_depend_on_the_other_rays_traced_with_it():
    """A fan on its own, the same fan among a full grid, and a different grid give the same
    phase for the same ray (the slopes are fitted to RayCrafter's own rays, not the caller's,
    #233): to 1e-9 mm (2e-6 waves)."""
    bench = aberrated_singlet_bench()
    state = bench.state()
    light = state.fields[2]  # 10 degrees: the beam is oblique and strongly aberrated
    px, py, _ = zemax_rows(3, "sagittal")
    line = np.linspace(-1.0, 1.0, 21)
    grid_x, grid_y = np.meshgrid(line, line)
    inside = grid_x**2 + grid_y**2 <= 1.0
    others = (grid_x[inside], grid_y[inside])

    def phase(points_x, points_y):
        wave = trace_pupil_points(state, [light], points_x, points_y)[0]
        return dict(zip(zip(wave.pupil_x.round(9), wave.pupil_y.round(9)), wave.phase_mm))

    alone = phase(px, py)
    among_others = phase(np.concatenate([px, others[0]]), np.concatenate([py, others[1]]))
    half_of_them = phase(np.concatenate([px, others[0][::2]]), np.concatenate([py, others[1][::2]]))

    for key, value in alone.items():
        assert among_others[key] == pytest.approx(value, abs=1e-9)
        assert half_of_them[key] == pytest.approx(value, abs=1e-9)


def test_the_fit_is_made_once_for_a_design_and_field_and_remembered():
    """The slopes' fit is cached: a second wave of the same design and field traces no more
    sampling rays."""
    from raycrafter.core import ideal_lens_path

    state = collimated(0.0).state()
    ideal_lens_path._fits.clear()

    trace_wavefronts(state, list(state.fields), 17)
    remembered = {key: dict(value) for key, value in ideal_lens_path._fits.items()}
    trace_wavefronts(state, list(state.fields), 33)

    assert len(remembered) == len(state.fields)
    assert all(
        ideal_lens_path._fits[key][surface] is fit
        for key, fits in remembered.items()
        for surface, fit in fits.items()
    )


def test_more_fields_than_are_remembered_are_all_fitted(monkeypatch):
    """A sweep over many fields (more than the cache keeps) still gets a fit for every field."""
    from raycrafter.core import ideal_lens_path

    monkeypatch.setattr(ideal_lens_path, "REMEMBERED_FITS", 2)
    monkeypatch.setattr(ideal_lens_path, "_fits", OrderedDict())
    state = collimated(0.0).state()
    state.fields = [BeamField(diameter_mm=10.0, angle_deg=angle) for angle in (0, 1, 2, 3, 4)]

    waves = trace_wavefronts(state, list(state.fields), 17)

    assert len(waves) == 5
    assert all(wave.rms_waves < 1e-3 for wave in waves)
    assert len(ideal_lens_path._fits) == 2


def test_a_lower_highest_degree_is_not_served_from_the_fits_of_a_higher_one(monkeypatch):
    """The cache is keyed by the fit's settings too: the evaluation's degree check lowers
    ``POLYNOMIAL_DEGREE`` and must get fits of that degree."""
    from raycrafter.core import ideal_lens_path

    bench = aberrated_singlet_bench()
    full = rms_difference_waves(bench, 1, "tangential")
    monkeypatch.setattr(ideal_lens_path, "POLYNOMIAL_DEGREE", 4)

    capped = rms_difference_waves(bench, 1, "tangential")

    assert full < 0.002
    assert capped > 0.1


def test_a_fit_forgotten_by_another_thread_while_tracing_is_still_returned(monkeypatch):
    """The window's exact-spot pass fits on its own thread and may forget any design (#462)."""
    monkeypatch.setattr(ideal_lens_path, "_fits", OrderedDict())
    state = OpticalState()
    lights = list(state.fields)
    first = lights[0]
    second = dataclasses.replace(first, angle_deg=first.angle_deg + 1.0)

    def forget_everything_and_fit(state, optic, lights):
        ideal_lens_path._fits.clear()
        return [{} for _ in lights]

    monkeypatch.setattr(ideal_lens_path, "_fit_fields", forget_everything_and_fit)
    ideal_lens_path.slope_fits(state, None, [first])

    assert ideal_lens_path.slope_fits(state, None, [first, second]) == [{}, {}]
