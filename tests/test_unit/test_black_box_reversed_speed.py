"""A black box turned round is traced about as quickly as one facing forwards (#302).

Rob: "With the Cousa backwards the bench becomes insanely slow", "30 s to collimate the beam: one
on-axis beam and one at +2 mm". The inverse (``black_box_inverse``) now starts from an
approximate inverse fitted once per wavelength, gives up at once the rays the box cannot send
out, and needs no Jacobian for the rays it lets through. These tests count the work rather than
time it, so that they cannot be flaky.
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest

from raycrafter import Bench
from raycrafter.core import black_box_inverse
from raycrafter.core.black_box import RayTransfer
from raycrafter.core.black_box_inverse import approximate_inverse, solve_input_ray
from raycrafter.core.gap_optimisation import COLLIMATE, optimise_gap
from raycrafter.core.gaps import SOURCE_GAP_INDEX
from raycrafter.lenscatalog import whitebox

COUSA = "Pacific Optica Cousa"
ALL_BOXES = sorted(whitebox.load_lenses())


def rays_across_the_domain(domain, count: int, seed: int, reach: float = 1.0) -> np.ndarray:
    """Rays (n, 4) spread evenly over the domain's discs of position and direction."""
    rng = np.random.default_rng(seed)
    radius = np.sqrt(rng.uniform(0.0, 1.0, count)) * domain.radius_mm * reach
    sine = np.sqrt(rng.uniform(0.0, 1.0, count)) * domain.sine * reach
    turn, tilt = rng.uniform(0.0, 2.0 * np.pi, (2, count))
    return np.column_stack(
        [radius * np.cos(turn), radius * np.sin(turn), sine * np.cos(tilt), sine * np.sin(tilt)]
    )


class Counting:
    """Counts the rays put through a transfer's polynomials, and through its Jacobian."""

    def __init__(self, monkeypatch) -> None:
        self.rays = 0
        self.jacobian_rays = 0
        call, with_jacobian = RayTransfer.__call__, RayTransfer.with_jacobian

        def counted_call(transfer, rays):
            self.rays += len(rays)
            return call(transfer, rays)

        def counted_jacobian(transfer, rays):
            self.jacobian_rays += len(rays)
            return with_jacobian(transfer, rays)

        monkeypatch.setattr(RayTransfer, "__call__", counted_call)
        monkeypatch.setattr(RayTransfer, "with_jacobian", counted_jacobian)


def test_the_jacobian_is_that_of_the_polynomials():
    """``with_jacobian`` (exact, from the Legendre derivatives) against central differences."""
    for part_number in ALL_BOXES:
        surrogate = whitebox.surrogate(part_number)
        transfer = surrogate.wavelengths[0].transfer
        rays = rays_across_the_domain(surrogate.domain, 200, seed=1, reach=0.9)
        image, jacobian = transfer.with_jacobian(rays)
        assert image == pytest.approx(transfer(rays)[0], abs=1e-12)
        domain = surrogate.domain
        steps = np.array([domain.radius_mm] * 2 + [domain.sine] * 2) * 1e-6
        differences = np.stack(
            [
                (transfer(rays + step)[0] - transfer(rays - step)[0]) / (2.0 * size)
                for step, size in zip(np.diag(steps), steps)
            ],
            axis=2,
        )
        assert np.abs(jacobian - differences).max() < 1e-6 * np.abs(differences).max()


@pytest.mark.parametrize("part_number", ALL_BOXES)
def test_the_approximate_inverse_starts_every_ray_the_box_lets_through_near_its_solution(
    part_number,
):
    """At both ends of each band: the start is far closer than the margins that give a ray up
    (``START_REACH``, ``START_RESIDUAL``), and every ray is then found exactly, but for one in
    some 25 000 on the very rim of what the box passes, whose start is just on the blocked side."""
    surrogate = whitebox.surrogate(part_number)
    domain = surrogate.domain
    scale = np.array([domain.radius_mm] * 2 + [domain.sine] * 2)
    for band in surrogate.fitted_bands:
        for um in (band.low_um, band.high_um):
            entry = surrogate.at(um)
            # just inside the edge: the fit is poorest at the very edge of the domain
            rays = rays_across_the_domain(domain, 4000, seed=2, reach=0.99)
            rays = rays[~entry.clipping.blocked(rays)]
            image, path_mm = entry.transfer(rays)
            start = approximate_inverse(entry.transfer, entry.clipping).scaled_start(image) * scale
            start_error = np.abs(start - rays) / scale
            assert start_error.max() < 0.2 * (black_box_inverse.START_REACH - 1)
            found, found_path_mm, solved = solve_input_ray(entry.transfer, image, entry.clipping)
            on_the_rim = entry.clipping.blocked(start)
            assert on_the_rim.sum() <= 2
            assert solved[~on_the_rim].all()
            assert np.abs(found - rays)[solved].max() < 1e-8
            assert np.abs(found_path_mm - path_mm)[solved].max() < 1e-8


@pytest.mark.parametrize("wavelength_um", [0.51, 0.92])
def test_the_inverse_puts_each_ray_through_the_polynomials_about_twice(monkeypatch, wavelength_um):
    """The work of the inverse, counted: the forward map takes each ray once, the inverse
    at most two and a half times (the image of its start, then of one correction for most),
    with no Jacobian for rays the box lets through. Before #302 it was about 30 times."""
    surrogate = whitebox.surrogate(COUSA)
    entry = surrogate.at(wavelength_um)
    approximate_inverse(entry.transfer, entry.clipping)  # fitted once, before the count
    rays = rays_across_the_domain(surrogate.domain, 2000, seed=3, reach=0.75)
    image, _ = entry.transfer(rays)
    counting = Counting(monkeypatch)
    _, _, solved = solve_input_ray(entry.transfer, image, entry.clipping)
    assert solved.all()
    assert counting.rays <= 2.5 * len(rays)
    assert counting.jacobian_rays <= 0.01 * len(rays)


def test_light_the_objective_does_not_accept_is_given_up_without_iterating(monkeypatch):
    """A point source's wide cone at the reversed Cousa's sample side: most of it is outside
    what the objective takes in, and costs one evaluation of the approximate inverse only."""
    surrogate = whitebox.surrogate(COUSA)
    entry = surrogate.at(0.51)
    approximate_inverse(entry.transfer, entry.clipping)
    rng = np.random.default_rng(5)
    sines = rng.uniform(-1.0, 1.0, (4000, 2)) * 0.9
    sines = sines[np.hypot(sines[:, 0], sines[:, 1]) < 0.9]
    arriving = np.column_stack([np.full(len(sines), 0.3), np.zeros(len(sines)), sines])
    counting = Counting(monkeypatch)
    _, _, solved = solve_input_ray(entry.transfer, arriving, entry.clipping)
    assert 0 < solved.sum() < 0.1 * len(sines)
    assert counting.rays <= 3 * solved.sum() + 0.05 * len(sines)
    assert counting.jacobian_rays == 0


def collecting_bench(wavelength_nm: float) -> Bench:
    """Rob's bench: the Cousa turned round, point sources on its axis and 2 mm off it on its
    sample side's focal plane."""
    bench = Bench(empty=True)
    bench.set_field(0, wavelength_nm=wavelength_nm)
    bench.add_lens(COUSA)
    bench.flip_lens(0)
    bench.set_finite_object()
    bench.add_field(height_y_mm=2.0)
    return bench


@pytest.mark.parametrize("wavelength_nm", [510.0, 920.0])
def test_collimating_from_points_at_the_reversed_cousa_is_quick_and_warns_of_nothing(
    monkeypatch, wavelength_nm
):
    """Collimate (the gap from the source plane) as Rob did. It took 30 s, Brent's method
    warning of NaN at each gap that lost light (its merit was infinite); now the polynomials
    take no more rays than about 25 traces of the forward map would, and nothing warns."""
    state = collecting_bench(wavelength_nm)._tools.model.state
    counting = Counting(monkeypatch)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        result = optimise_gap(state, SOURCE_GAP_INDEX, COLLIMATE)
    assert result.rays_through_after == result.rays_launched
    assert result.merit_after < 25.0  # µrad: collimated
    assert result.gap_after_mm == pytest.approx(result.gap_before_mm, abs=0.02)  # at its focus
    assert counting.jacobian_rays == 0
    assert counting.rays < 400_000  # about 190 000; it was about 25 million
