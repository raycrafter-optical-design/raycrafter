"""The inverse of a black box's ray transfer, to trace a box turned round (#299).

A lossless lens is reciprocal: a ray sent back along the path of a ray that went through
retraces it, with the same optical path. So a ray arriving at the *output* plane of a box that is
turned round is the reverse of one that left the box forwards: if the forward map takes the
input-plane ray ``q = (x, y, l, m)`` to ``(X, Y, L, M)`` on the output plane, the ray arriving
there with position ``(X, Y)`` and direction cosines ``(-L, -M)`` (it travels the other way, so
its transverse direction is the forward one's reversed) leaves the input plane at ``(x, y)`` with
direction ``(-l, -m)``, having covered the optical path ``E(q)``.

The fitted polynomials give the forward map only, so ``solve_input_ray`` finds ``q`` by Newton's
method, from the paraxial inverse, vectorised over rays. The Jacobian is a central difference of
the polynomials; a step that does not reduce the residual is halved, and the iterates are held
near the domain, as the polynomials grow without limit outside it. A ray has no solution if the
iteration fails to converge or leaves the sampled domain: the caller stops such a ray.
"""

from __future__ import annotations

from typing import Any

import numpy as np

# The residual that counts as solved, in mm (positions) and direction cosines. The fit's own
# error is about 3e-6 mm (``Surrogate.source``), and double precision on a degree-9 polynomial
# gives about 1e-13, so this is far below the fit and above the rounding.
POSITION_TOLERANCE_MM = 1e-10
DIRECTION_TOLERANCE = 1e-12
MAX_ITERATIONS = 30
JACOBIAN_STEP = 1e-6  # of the domain, for the central differences
MAX_STEP = 0.5  # of the domain: a Newton step is cut to this, so a poor start cannot fly off
# A start (the paraxial inverse) farther outside the domain than this, as a multiple of it, has
# no solution inside it: not worth iterating
START_SLACK = 3.0
DOMAIN_REACH = 1.05  # of the domain: iterates are kept within this
HALVINGS = 8  # a Newton step that does not reduce the residual is halved this many times


def paraxial_inverse(matrix: np.ndarray, targets: np.ndarray) -> np.ndarray:
    """The input-plane rays (n, 4) whose paraxial image is ``targets`` (n, 4: X, Y, L, M).

    ``matrix`` is ``[[A, B], [C, D]]`` (``RayTransfer.paraxial_matrix``): ``(X, L) = matrix
    (x, l)`` and the same for y and m.
    """
    inverse = np.linalg.inv(matrix)
    guess = np.empty_like(targets, dtype=float)
    for axis in (0, 1):
        pair = np.column_stack([targets[:, axis], targets[:, 2 + axis]]) @ inverse.T
        guess[:, axis], guess[:, 2 + axis] = pair[:, 0], pair[:, 1]
    return guess


def solve_input_ray(
    transfer: Any, targets: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The input-plane ray whose forward image is each of ``targets``.

    Parameters
    ----------
    transfer : RayTransfer
        The forward map at one wavelength (``black_box.RayTransfer``).
    targets : numpy.ndarray
        (n, 4): ``X_mm, Y_mm, L, M`` on the output plane, the forward ray to be found.

    Returns
    -------
    rays : numpy.ndarray
        (n, 4) the input-plane rays ``x_mm, y_mm, l, m``; NaN where there is none.
    path_mm : numpy.ndarray
        (n,) their optical path to the output plane; NaN where there is none.
    found : numpy.ndarray
        (n,) bool: Newton converged, to a ray inside the sampled domain.
    """
    domain = transfer.domain
    scale = np.array([domain.radius_mm, domain.radius_mm, domain.sine, domain.sine])
    targets = np.asarray(targets, dtype=float)
    count = len(targets)
    rays = np.full((count, 4), np.nan)
    found = np.zeros(count, bool)
    with np.errstate(all="ignore"):
        start = paraxial_inverse(transfer.paraxial_matrix(), targets)
        # Anything far outside the domain at the start has no solution inside it
        plausible = np.isfinite(targets).all(1) & (np.abs(start / scale) <= START_SLACK).all(1)
        todo = np.flatnonzero(plausible)
        scaled = _kept_near_domain(start[todo] / scale)
        wanted = targets / scale
        tolerance = np.array([POSITION_TOLERANCE_MM] * 2 + [DIRECTION_TOLERANCE] * 2) / scale

        def residual_of(points: np.ndarray, which: np.ndarray) -> np.ndarray:
            return transfer(points * scale)[0] / scale - wanted[which]

        residual = residual_of(scaled, todo)
        for _ in range(MAX_ITERATIONS):
            done = (np.abs(residual) <= tolerance).all(1)
            found[todo[done]] = True
            rays[todo[done]] = scaled[done] * scale
            keep = ~done & np.isfinite(residual).all(1)
            todo, scaled, residual = todo[keep], scaled[keep], residual[keep]
            if not len(todo):
                break
            step = np.linalg.solve(_jacobian(transfer, scaled, scale), residual[..., None])[..., 0]
            biggest = np.abs(step).max(1)
            step *= np.minimum(1.0, MAX_STEP / np.where(biggest > 0, biggest, 1.0))[:, None]
            scaled, residual = _damped(scaled, step, residual, todo, residual_of)
    path_mm = np.full(count, np.nan)
    if found.any():
        path_mm[found] = transfer(rays[found])[1]
        found[found] = domain.inside(rays[found])
        rays[~found] = np.nan
        path_mm[~found] = np.nan
    return rays, path_mm, found


def _kept_near_domain(scaled: np.ndarray) -> np.ndarray:
    """The scaled rays with position and direction brought back to ``DOMAIN_REACH`` of the
    domain's edge if beyond it: the polynomials mean nothing far outside it and grow without
    limit there, and a solution is inside it, so Newton is kept where they can be trusted."""
    kept = scaled.copy()
    for part in (slice(0, 2), slice(2, 4)):
        length = np.hypot(kept[:, part][:, 0], kept[:, part][:, 1])
        shrink = np.minimum(1.0, DOMAIN_REACH / np.where(length > 0, length, 1.0))
        kept[:, part] *= shrink[:, None]
    return kept


def _damped(
    scaled: np.ndarray, step: np.ndarray, residual: np.ndarray, which: np.ndarray, residual_of: Any
) -> tuple[np.ndarray, np.ndarray]:
    """``scaled - step``, with the step halved (up to ``HALVINGS`` times) for each ray where
    it does not reduce the residual; the rays after it and their residuals."""
    factor = np.ones(len(scaled))
    new_points = _kept_near_domain(scaled - step)
    new_residual = residual_of(new_points, which)
    before = np.abs(residual).max(1)
    for _ in range(HALVINGS):
        worse = ~(np.abs(new_residual).max(1) < before)  # also where it is NaN
        if not worse.any():
            break
        factor[worse] *= 0.5
        new_points[worse] = _kept_near_domain(scaled[worse] - factor[worse, None] * step[worse])
        new_residual[worse] = residual_of(new_points[worse], which[worse])
    return new_points, new_residual


def _jacobian(transfer: Any, scaled: np.ndarray, scale: np.ndarray) -> np.ndarray:
    """The (n, 4, 4) Jacobian of the forward map in scaled variables, by central differences.

    A ray whose matrix is singular (or not finite) gets the identity, so one bad ray cannot
    stop the others: it simply does not converge.
    """
    count = len(scaled)
    steps = JACOBIAN_STEP * np.eye(4)
    shifted = np.concatenate([scaled + step for step in steps] + [scaled - step for step in steps])
    image, _ = transfer(shifted * scale)
    image = image / scale
    forward, backward = image[: 4 * count], image[4 * count :]
    columns = [
        (forward[k * count : (k + 1) * count] - backward[k * count : (k + 1) * count])
        / (2.0 * JACOBIAN_STEP)
        for k in range(4)
    ]
    jacobian = np.stack(columns, axis=2)
    usable = np.isfinite(jacobian).all((1, 2)) & (np.abs(np.linalg.det(jacobian)) > 1e-12)
    jacobian[~usable] = np.eye(4)
    return jacobian
