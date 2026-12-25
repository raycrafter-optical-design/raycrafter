"""Each ray of a spot counts for the area of the pupil it stands for (#170)."""

import math
from dataclasses import replace

import numpy as np
import pytest

from raycrafter.api import Bench
from raycrafter.core import key_planes
from raycrafter.core.analysis import trace_spot
from raycrafter.core.field_launch import (
    pupil_points,
)
from raycrafter.core.focal_rays import compute_focal_rays
from raycrafter.core.optic_builder import build_optic
from raycrafter.core.ray_launch import (
    launch_rays,
    trace_rays,
)
from raycrafter.core.spot_pupil import SPOT_RINGS, quadrature_pupil, spot_pupil
from raycrafter.core.spots import PLAIN_GRID
from tests.whole_glass import open_to_the_rim

F_MM = 100.0
BEAM_MM = 10.0


def ideal_lens() -> Bench:
    bench = Bench(empty=True)
    bench.add_paraxial_lens(F_MM, 100.0, diameter_mm=40.0)
    bench.set_field(0, diameter_mm=BEAM_MM)
    return bench


def singlet() -> Bench:
    """A plano-convex lens, flat side first: plenty of spherical aberration."""
    bench = Bench(empty=True)
    bench.add_lens("LA1509-A", 100.0)
    bench.flip_lens(0)
    bench.set_field(0, diameter_mm=BEAM_MM)
    bench.set_image_z(250.0)
    return bench


def crossing_z(bench: Bench, diameter_mm: float) -> float:
    """Where the edge of a beam along the axis crosses it."""
    bench.set_field(0, diameter_mm=diameter_mm)
    spot = trace_spot(bench.state())
    edge = np.argmax(np.hypot(spot.slope_x, spot.slope_y))
    position = np.array([spot.position_x[edge], spot.position_y[edge]])
    slope = np.array([spot.slope_x[edge], spot.slope_y[edge]])
    return bench.image_z_mm - position @ slope / (slope @ slope)


def test_a_defocused_perfect_spot_has_the_rms_radius_of_a_uniform_disc():
    bench = ideal_lens()
    defocus_mm = 2.0
    bench.set_image_z(200.0 + defocus_mm)
    disc_radius_mm = defocus_mm * (BEAM_MM / 2.0) / F_MM

    rms = trace_spot(bench.state()).rms_radius

    assert rms == pytest.approx(disc_radius_mm / np.sqrt(2.0), rel=1e-6)


def test_a_defocused_gaussian_beam_has_its_own_rms_radius():
    bench = ideal_lens()
    bench.set_beam_profile("gaussian")
    bench.set_image_z(202.0)
    edge_mm = 2.0 * (BEAM_MM / 2.0) / F_MM
    # The mean of r^2 under exp(-2 r^2) cut off at r = 1.
    mean_square = 0.5 - np.exp(-2.0) / (1.0 - np.exp(-2.0))

    rms = trace_spot(bench.state()).rms_radius

    assert rms == pytest.approx(edge_mm * np.sqrt(mean_square), rel=3e-3)


def way_to_marginal(bench: Bench, find_z) -> float:
    """How far (0 to 1) from the paraxial to the marginal focus a place is."""
    paraxial_z, marginal_z = crossing_z(bench, 0.1), crossing_z(bench, BEAM_MM)
    return (find_z(bench) - paraxial_z) / (marginal_z - paraxial_z)


def marked_focus_z(bench: Bench) -> float:
    (focus,) = key_planes.foci(bench.state())
    return focus.z_mm


def focal_rays_z(bench: Bench) -> float:
    (rays,) = compute_focal_rays(bench.state()).wavelengths
    return bench.image_z_mm + rays.best_focus_mm


@pytest.mark.parametrize("find_z", [Bench.autofocus, marked_focus_z, focal_rays_z])
def test_the_smallest_spot_is_two_thirds_of_the_way_to_the_marginal_focus(find_z):
    """The textbook result for primary spherical aberration, wherever a best focus is given."""
    assert way_to_marginal(singlet(), find_z) == pytest.approx(2.0 / 3.0, abs=0.005)


def test_the_quadrature_averages_powers_of_the_radius_over_the_pupil():
    pattern = quadrature_pupil()
    assert (pattern.area > 0.0).all()
    assert pattern.area.sum() == pytest.approx(1.0)
    # Exact for r^(2 k) up to k = 2 * rings - 1; and for the angles, symmetric.
    for power in range(2 * 6):
        average = pattern.area @ (pattern.x**2 + pattern.y**2) ** power
        assert average == pytest.approx(1.0 / (power + 1.0), rel=1e-12)
    assert pattern.area @ pattern.x == pytest.approx(0.0, abs=1e-15)
    assert pattern.area @ pattern.y == pytest.approx(0.0, abs=1e-15)


def test_a_spot_draws_its_hexapolar_rays_and_measures_with_the_others():
    pattern = spot_pupil()
    hexapolar_x, hexapolar_y = pupil_points("hexapolar", SPOT_RINGS)
    drawn = hexapolar_x.size
    assert pattern.drawn.tolist() == [True] * drawn + [False] * quadrature_pupil().size
    assert np.array_equal(pattern.x[:drawn], hexapolar_x)
    assert np.array_equal(pattern.y[:drawn], hexapolar_y)
    assert (pattern.area[:drawn] == 0.0).all()

    spot = trace_spot(singlet().state())
    assert spot.x.size == spot.pattern_rays_through == drawn
    assert spot.measuring_ray_count == quadrature_pupil().size


def fine_rms_mm(state, light) -> float:
    """RMS spot radius summed over the pupil far more finely than a spot does: Gauss-Legendre
    in r^2, 30 rings of 64 rays."""
    nodes, node_weights = np.polynomial.legendre.leggauss(30)
    radius = np.sqrt((nodes + 1.0) / 2.0)[:, None]
    angle = 2.0 * np.pi * (np.arange(64) + 0.5)[None, :] / 64
    weight = np.repeat(node_weights, 64)
    optic = build_optic(state)
    rays = trace_rays(
        optic,
        launch_rays(
            state, light, optic, (radius * np.cos(angle)).ravel(), (radius * np.sin(angle)).ravel()
        ),
    )
    x, y = np.asarray(rays.x), np.asarray(rays.y)
    x, y = x - np.average(x, weights=weight), y - np.average(y, weights=weight)
    return float(np.sqrt(np.average(x**2 + y**2, weights=weight)))


@pytest.mark.parametrize("angle_deg", [0.0, 1.0])
def test_the_rms_spot_of_a_strong_asphere_is_converged(angle_deg):
    """#170: the AL7560 at its best focus, as in the evaluation repo. With 6 evenly spaced
    rings, even weighed by area, its RMS spot on the axis was 32% too big (Zemax's RMS operand
    gives the fine sum)."""
    bench = Bench(empty=True)
    bench.add_lens("AL7560", 100.0)
    bench.set_field(0, diameter_mm=60.0, angle_deg=angle_deg, wavelength_nm=587.6)
    bench.autofocus()
    state = bench.state()

    rms = trace_spot(state).rms_radius

    assert rms == pytest.approx(fine_rms_mm(state, state.selected_field), rel=1e-3)


def test_the_smallest_rms_spot_is_that_of_a_dense_even_sampling():
    bench = singlet()
    bench.autofocus()
    state = bench.state()
    count = 10_000
    radius = np.sqrt((np.arange(count) + 0.5) / count)  # a sunflower: equal areas
    angle = np.pi * (1.0 + np.sqrt(5.0)) * np.arange(count)
    optic = build_optic(state)
    launched = launch_rays(
        state, state.selected_field, optic, radius * np.cos(angle), radius * np.sin(angle)
    )
    rays = trace_rays(optic, launched)
    x, y = np.asarray(rays.x), np.asarray(rays.y)

    rms = np.sqrt(x.var() + y.var())

    assert trace_spot(state).rms_radius == pytest.approx(rms, rel=1e-3)


def test_the_drawn_rings_are_a_parameter_laid_out_as_zemax_hexapolar_grid():
    # Zemax's grid (and the evaluation repo's ``hexapolar_index``): the centre, then ring r
    # of 6 r points at r / rings of the radius, the first at angle 0, going round.
    rings = 10
    expected = [(0.0, 0.0)]
    for ring in range(1, rings + 1):
        for step in range(6 * ring):
            angle = 2.0 * np.pi * step / (6 * ring)
            expected.append((ring / rings * np.cos(angle), ring / rings * np.sin(angle)))
    pattern = spot_pupil(rings)
    drawn = int(pattern.drawn.sum())
    assert drawn == 331
    assert np.allclose(np.column_stack([pattern.x, pattern.y])[:drawn], expected, atol=1e-12)
    assert pattern.size == 331 + quadrature_pupil().size
    assert spot_pupil().drawn.sum() == 127  # the default is unchanged


def test_bench_spots_draw_the_rings_asked_for_and_measure_the_same():
    bench = Bench()
    _ = bench.autofocus()
    default = bench.spots()[0]
    more = bench.spots(rings=10)[0]
    assert default.x.size == 127
    assert more.x.size == 331
    assert more.rms_radius == pytest.approx(default.rms_radius, rel=1e-12)
    assert more.centroid_y == pytest.approx(default.centroid_y, abs=1e-12)


def test_a_cone_cut_by_total_internal_reflection_is_measured_on_a_plain_grid():
    """#474: a point's NA 0.2 cone overfills a steep plano-convex (LJ1075L1-A's prescription made
    spherical and round, R 12.86 mm, flat side first): its curved back face reflects the outer
    rays back, an edge no rim makes, so no shadow rays can be laid out. The fitted pattern read
    the RMS widths 1.652 mm; an independent Snell's-law trace of 2 million rays gives 1.6875
    along x and 1.6853 along y (the scratch script of the #365 audit)."""
    bench = Bench(empty=True)
    bench.add_lens("LJ1075L1-A")
    open_to_the_rim(bench)
    bench.flip_lens(0)
    bench.set_finite_object(True)
    bench.set_source_z(0.0)
    bench.remove_fields(list(range(1, len(bench.fields))))
    bench.set_field(0, height_y_mm=0.0, height_x_mm=0.0, numerical_aperture=0.2)
    bench.set_image_z(118.0)
    state = bench.state()
    (cylinder,) = state.elements
    spherical = [replace(surface, is_cylinder=False) for surface in cylinder.surfaces]
    state = replace(state, elements=[replace(cylinder, surfaces=spherical, rectangle_mm=None)])

    spot = trace_spot(state)
    assert spot.measured_by == PLAIN_GRID
    share = spot.weight / spot.weight.sum()
    width_x = math.sqrt(share @ (spot.position_x - share @ spot.position_x) ** 2)
    width_y = math.sqrt(share @ (spot.position_y - share @ spot.position_y) ** 2)
    assert width_x == pytest.approx(1.6875, rel=0.004)
    assert width_y == pytest.approx(1.6853, rel=0.004)
