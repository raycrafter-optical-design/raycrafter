"""Interpolation through the grid of rays that ``shadow_quadrature`` traces (#410, #412).

The grid (``shadow_quadrature.grid_pupil``) has ``GRID_RINGS`` Gauss-Legendre rings (in r^2)
on each of ``SPOKES`` spokes, at ``spoke_angles``; spoke s + SPOKES / 2 is opposite spoke s.
A value of its rays (where each crosses a surface, or meets the image) is interpolated at any
pupil point (``values_at``): along every diameter (a spoke and the one opposite) by the
polynomial through its rays in the signed radius, then round the pupil by the trigonometric
polynomial through the spokes. Along a line, the values at ``ALONG_NODES`` Chebyshev points
(``chebyshev_nodes``) are carried to any other point by the polynomial through them
(``chebyshev_basis``).

It has no Qt code.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np

SPOKES = 36  # equal steps of angle round the pupil; even, so that spokes pair into diameters
GRID_RINGS = 6  # Gauss-Legendre rings (in r^2) of the traced grid
ALONG_NODES = 17  # Chebyshev points along a line at which the grid is interpolated


def values_on_spokes(values: np.ndarray, radii: np.ndarray) -> np.ndarray:
    """``values`` of the grid rays (rows, each in ``grid_pupil``'s order) interpolated at
    ``radii`` along every spoke from the middle of the pupil: (rows, spokes, radii)."""
    basis = interpolation_basis(np.asarray(radii, dtype=float))  # (radii, rays on a diameter)
    diameters = _on_diameters(values)  # (rows, diameters, rays on a diameter)
    outward = diameters @ basis.T  # spokes 0 to SPOKES / 2 - 1
    # On the spoke opposite, the signed radius is -r, and the Lagrange polynomial of node j
    # at -r is that of the mirrored node at r: the nodes are symmetric about 0.
    opposite = diameters @ basis[:, ::-1].T
    return np.concatenate([outward, opposite], axis=1)


def values_along_spokes(values: np.ndarray, spoke: np.ndarray, radius: np.ndarray) -> np.ndarray:
    """``values`` of the grid rays (rows, each in ``grid_pupil``'s order) interpolated at
    points ``radius`` along the grid's ``spoke`` (one each): (rows, points)."""
    half = SPOKES // 2
    signed = np.where(spoke < half, radius, -radius)  # along the diameter of spoke % half
    diameters = _on_diameters(values)[:, spoke % half, :]  # (rows, points, rays on a diameter)
    return np.einsum("pk,qpk->qp", interpolation_basis(signed), diameters)


def values_at(values: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """``values`` of the grid rays (rows, each in ``grid_pupil``'s order) interpolated at each
    point (x, y): along every spoke at the point's radius, then round the pupil at its angle
    (``angle_basis``). (rows, points)."""
    on_spokes = values_on_spokes(values, np.hypot(x, y))  # (rows, spokes, points)
    return np.einsum("qsp,ps->qp", on_spokes, angle_basis(np.arctan2(y, x)))


def _on_diameters(values: np.ndarray) -> np.ndarray:
    """``values`` of the grid rays (rows) as (rows, diameter, signed radius from -1 to 1):
    diameter d is spoke d + SPOKES / 2 (inwards) then spoke d (outwards)."""
    per_spoke = values.reshape(values.shape[0], SPOKES, GRID_RINGS)
    half = SPOKES // 2
    return np.concatenate([per_spoke[:, half:, ::-1], per_spoke[:, :half]], axis=2)


def angle_basis(angles: np.ndarray) -> np.ndarray:
    """For each angle (radians), the weights that interpolate values on the spokes
    (``spoke_angles``) there: the trigonometric polynomial through them, (angles, spokes).

    For an even number N of equally spaced spokes it is sin(N h) cos(h) / (N sin(h)), h half
    the angle from each spoke: 1 on its own spoke and 0 on every other. Spoke k is at
    (k + 1/2) 2 pi / N, so sin(N h) is -(-1)^k cos(N a) (a half the angle), and the sine and
    cosine of h follow from those of a and of the spokes' half angles, with no more sines."""
    half_angle = 0.5 * np.asarray(angles, dtype=float)[:, None]
    sin_a, cos_a = np.sin(half_angle), np.cos(half_angle)
    spoke_half = 0.5 * spoke_angles()[None, :]
    sin_b, cos_b = np.sin(spoke_half), np.cos(spoke_half)
    sin_h = sin_a * cos_b - cos_a * sin_b
    cos_h = cos_a * cos_b + sin_a * sin_b
    alternating = np.where(np.arange(SPOKES) % 2 == 0, -1.0, 1.0)[None, :]
    sin_n_h = alternating * np.cos(SPOKES * half_angle)
    on_spoke = np.abs(sin_h) < 1e-12
    weights = sin_n_h * cos_h / (SPOKES * np.where(on_spoke, 1.0, sin_h))
    return np.where(on_spoke, 1.0, weights)


@lru_cache(maxsize=1)
def _diameter_nodes() -> tuple[np.ndarray, np.ndarray]:
    """The signed radii of the grid's rays along a diameter, from -1 to 1, and their
    barycentric weights for interpolation."""
    radius = np.sqrt(unit_nodes(GRID_RINGS))
    nodes = np.concatenate([-radius[::-1], radius])
    differences = nodes[:, None] - nodes[None, :]
    np.fill_diagonal(differences, 1.0)
    return nodes, 1.0 / differences.prod(axis=1)


def interpolation_basis(points: np.ndarray) -> np.ndarray:
    """For each of ``points`` (signed radii), the weights that interpolate values on a
    diameter's grid rays (``_diameter_nodes``) there: the Lagrange polynomials through them,
    in barycentric form."""
    nodes, weights = _diameter_nodes()
    differences = points[:, None] - nodes[None, :]
    on_node = differences == 0.0
    differences[on_node] = 1.0
    terms = weights[None, :] / differences
    basis = terms / terms.sum(axis=1, keepdims=True)
    hit = on_node.any(axis=1)
    basis[hit] = on_node[hit].astype(float)
    return basis


@lru_cache(maxsize=1)
def chebyshev_nodes() -> np.ndarray:
    """``ALONG_NODES`` Chebyshev points (of the second kind) on 0..1, ends included."""
    return (1.0 - np.cos(np.pi * np.arange(ALONG_NODES) / (ALONG_NODES - 1))) / 2.0


def chebyshev_basis(points: np.ndarray) -> np.ndarray:
    """For each of ``points`` on 0..1, the weights that interpolate values at
    ``chebyshev_nodes`` there (the polynomial through them, in barycentric form)."""
    nodes = chebyshev_nodes()
    weights = (-1.0) ** np.arange(ALONG_NODES)
    weights[[0, -1]] *= 0.5
    differences = np.asarray(points, dtype=float)[:, None] - nodes[None, :]
    on_node = differences == 0.0
    terms = weights[None, :] / np.where(on_node, 1.0, differences)
    basis = terms / terms.sum(axis=1, keepdims=True)
    hit = on_node.any(axis=1)
    basis[hit] = on_node[hit].astype(float)
    return basis


def unit_nodes(count: int) -> np.ndarray:
    """Gauss-Legendre nodes moved from -1..1 onto 0..1."""
    return (np.polynomial.legendre.leggauss(count)[0] + 1.0) / 2.0


def spoke_angles() -> np.ndarray:
    """The spokes' angles (radians), half a step off the x axis."""
    return (np.arange(SPOKES) + 0.5) * (2.0 * np.pi / SPOKES)
