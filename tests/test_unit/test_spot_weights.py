"""Each ray of a spot counts for the area of the pupil it stands for."""

import numpy as np
import pytest

from raycrafter.api import Bench
from raycrafter.core import key_planes
from raycrafter.core.analysis import trace_spot
from raycrafter.core.beam_profile import ring_weights
from raycrafter.core.focal_rays import compute_focal_rays
from raycrafter.core.optic_builder import build_optic
from raycrafter.core.ray_launch import launch_rays, pupil_points, trace_rays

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


@pytest.mark.parametrize("rings", [1, 2, 3, 4, 5, 6, 8, 12, 24])
def test_ring_weights_are_positive_and_average_the_pupil(rings):
    x, y = pupil_points("hexapolar", rings)
    weights = ring_weights(x.size)
    assert (weights > 0.0).all()
    assert weights.mean() == pytest.approx(1.0)
    for power in range(min(3, rings - 1) + 1):
        average = np.average((x**2 + y**2) ** power, weights=weights)
        assert average == pytest.approx(1.0 / (power + 1.0))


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

    assert trace_spot(state).rms_radius == pytest.approx(rms, rel=0.01)


def test_only_a_hexapolar_pattern_has_ring_weights():
    assert ring_weights(1).tolist() == [1.0]
    with pytest.raises(ValueError, match="hexapolar"):
        ring_weights(100)
