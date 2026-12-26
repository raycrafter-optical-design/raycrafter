"""The inverse of a black box's ray transfer, to trace a box turned round (#299).

A lossless lens is reciprocal: a ray sent back along the path of a ray that went through
retraces it, with the same optical path. So a ray arriving at the *output* plane of a box that is
turned round is the reverse of one that left the box forwards: if the forward map takes the
input-plane ray ``q = (x, y, l, m)`` to ``(X, Y, L, M)`` on the output plane, the ray arriving
there with position ``(X, Y)`` and direction cosines ``(-L, -M)`` (it travels the other way, so
its transverse direction is the forward one's reversed) leaves the input plane at ``(x, y)`` with
direction ``(-l, -m)``, having covered the optical path ``E(q)``.

The fitted polynomials give the forward map only, so ``solve_input_ray`` finds ``q`` by
iteration, vectorised over rays. It must be about as quick as the forward map (#302: Rob found
the window "insanely slow" with the Cousa turned round, and 30 s to collimate), as the window
traces a box turned round as often as any other lens. The start is an approximate inverse ``G``
(``approximate_inverse``): polynomials of the forward map's rotationally symmetric form, fitted
once per wavelength by least squares to the forward images of a grid of rays the box lets
through, and kept with the transfer. Its own correction, ``q + G(target) - G(F(q))``, then
reaches the polynomials' precision in one or two steps, each one evaluation of ``F`` and one of
``G``. Where it does not at least halve the residual, a damped Newton step with the exact
Jacobian (``RayTransfer.with_jacobian``) is taken instead. A ray whose start is outside the
domain, blocked, or with an image far from its target, is one the box cannot send out, and is
given up at once: most of the light of a point source that the objective does not accept. So is
a ray that no Newton step brings closer. The caller stops a ray with no solution.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from raycrafter.core.black_box import basis, polynomial_values

# The residual that counts as solved, in mm (positions) and direction cosines. The fit's own
# error is about 3e-6 mm (``Surrogate.source``), and double precision on a degree-11 polynomial
# gives about 1e-13, so this is far below the fit and above the rounding.
POSITION_TOLERANCE_MM = 1e-10
DIRECTION_TOLERANCE = 1e-12
MAX_ITERATIONS = 10  # a ray let through takes one or two corrections, rarely three
MAX_STEP = 0.5  # of the domain: a Newton step is cut to this, so a poor start cannot fly off
DOMAIN_REACH = 1.05  # of the domain: iterates are kept within this
HALVINGS = 6  # a Newton step that does not reduce the residual is halved up to this many times
SINGULAR = 1e-12  # a Jacobian whose determinant (scaled) is smaller has no Newton step

# The approximate inverse: its order, and the grid of forward rays it is fitted to (points from
# the axis to the edge of the domain, directions across the sine's disc, and the angle between
# them; rotational symmetry gives the rest).
INVERSE_ORDER = 7
INVERSE_GRID = (17, 17, 13)
# A start farther out than this (scaled to the domain: 1 on its edge) has no solution inside the
# domain. The approximate inverse puts the rays the box lets through within 5e-4 of where they
# are, out to 0.99 of the domain's edge (checked by a test; at the very edge, beyond the Cousa's
# stop, up to 0.04), so a ray whose solution is inside starts within this. Most of a point
# source's light outside the objective's acceptance starts beyond it, and costs nothing more.
START_REACH = 1.02
# A start whose image is farther than this from the target (in the solver's scaled variables:
# mm over the domain's radius, cosines over its sine) has no solution: the fit was reaching beyond
# the rays the box can send out. The rays it lets through start within 5e-4 of theirs.
START_RESIDUAL = 0.1
# ``beyond_fit``: the approximate inverse is trusted to say where a ray would start, outside the
# domain too, only for a target within this of the images it was fitted to (1 on the edge of
# those images; farther out its polynomials fold back and mean nothing).
TARGET_REACH = 1.1


@dataclass(frozen=True)
class InverseFit:
    """An approximate inverse of a ``RayTransfer``: the input-plane ray from the output-plane one.

    It has the forward map's form, ``r = A'(s) R + B'(s) D`` and ``d = C'(s) R + D'(s) D``, where
    ``R``, ``D`` are the output ray's position and direction scaled by ``radius_mm`` and ``sine``,
    ``r``, ``d`` the input ray's scaled to the domain, and ``s`` is made from ``R.R``, ``D.D`` and
    ``R.D`` as for the forward map.

    Attributes
    ----------
    radius_mm, sine : float
        The farthest from the axis, and the steepest, that the domain's rays leave the box.
    order : int
        Total degree of the polynomials.
    coefficients : numpy.ndarray
        (terms, 4): A', B', C', D'.
    error : float
        The largest error (scaled to the domain) on the rays it was fitted to.
    """

    radius_mm: float
    sine: float
    order: int
    coefficients: np.ndarray
    error: float = 0.0

    def scaled_start(self, targets: np.ndarray) -> np.ndarray:
        """The input-plane rays (n, 4), scaled to the domain, whose images are about ``targets``
        (n, 4: X_mm, Y_mm, L, M on the output plane)."""
        position, direction, points = _scaled(targets, self.radius_mm, self.sine)
        a, b, c, d = polynomial_values(points, self.order, self.coefficients).T
        return np.hstack(
            [
                a[:, None] * position + b[:, None] * direction,
                c[:, None] * position + d[:, None] * direction,
            ]
        )


def approximate_inverse(transfer: Any, clipping: Any = None) -> InverseFit:
    """The approximate inverse of ``transfer`` (a ``black_box.RayTransfer``), fitted the first
    time it is asked for and kept in ``transfer.cache``.

    With ``clipping`` (the ``black_box.Clipping`` at the same wavelength) it is fitted only to
    the rays the box lets through. Among those it blocks the polynomials can fold over (two rays
    with one image, at the shortest wavelengths of the Cousa), where no inverse fits: a fit made
    there too is poor everywhere, and could start a ray that gets through on one that does not.
    """
    key = "inverse" if clipping is None else "inverse of the rays let through"
    if key not in transfer.cache:
        transfer.cache[key] = _fit_inverse(transfer, clipping)
    return transfer.cache[key]


def _scaled(rays: np.ndarray, radius_mm: float, sine: float) -> tuple[np.ndarray, ...]:
    """Position and direction of ``rays`` (n, 4) scaled, and ``(2u - 1, 2v - 1, w)`` from them,
    as ``black_box.Domain.scaled`` does with the domain's scales."""
    position = rays[:, 0:2] / radius_mm
    direction = rays[:, 2:4] / sine
    u, v = (position * position).sum(1), (direction * direction).sum(1)
    w = (position * direction).sum(1)
    return position, direction, np.column_stack([2 * u - 1, 2 * v - 1, w])


def _grid_rays(transfer: Any) -> np.ndarray:
    """Rays (n, 4) on the input plane across the domain. By rotational symmetry the point can
    stay on the x axis, with the direction going round half its disc."""
    radii, sines, angles = INVERSE_GRID
    # Cosine spacing puts more points near the edges, where a polynomial fit is weakest
    radius = 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, radii)))
    sine = 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, sines)))
    angle = np.linspace(0.0, np.pi, angles)
    radius, sine, angle = (each.ravel() for each in np.meshgrid(radius, sine, angle))
    domain = transfer.domain
    return np.column_stack(
        [
            radius * domain.radius_mm,
            np.zeros_like(radius),
            sine * np.cos(angle) * domain.sine,
            sine * np.sin(angle) * domain.sine,
        ]
    )


def _fit_inverse(transfer: Any, clipping: Any) -> InverseFit:
    """Fit ``InverseFit`` by least squares to the forward images of ``_grid_rays`` (those that
    ``clipping``, if given, lets through)."""
    rays = _grid_rays(transfer)
    if clipping is not None:
        rays = rays[~clipping.blocked(rays)]
    image, _ = transfer(rays)
    radius_mm = float(np.hypot(image[:, 0], image[:, 1]).max())
    sine = float(np.hypot(image[:, 2], image[:, 3]).max())
    position, direction, points = _scaled(image, radius_mm, sine)
    terms = basis(points, INVERSE_ORDER)
    # x = A' X + B' L and y = A' Y + B' M share A' and B'; the same rows give C', D' for l, m
    design = np.vstack(
        [
            np.hstack([terms * position[:, 0:1], terms * direction[:, 0:1]]),
            np.hstack([terms * position[:, 1:2], terms * direction[:, 1:2]]),
        ]
    )
    domain = transfer.domain
    wanted = rays / np.array([domain.radius_mm] * 2 + [domain.sine] * 2)
    targets = np.column_stack(
        [np.concatenate([wanted[:, 0], wanted[:, 1]]), np.concatenate([wanted[:, 2], wanted[:, 3]])]
    )
    solution = np.linalg.lstsq(design, targets, rcond=None)[0]
    count = terms.shape[1]
    coefficients = np.column_stack(
        [solution[:count, 0], solution[count:, 0], solution[:count, 1], solution[count:, 1]]
    )
    fit = InverseFit(radius_mm, sine, INVERSE_ORDER, coefficients)
    error = float(np.abs(fit.scaled_start(image) - wanted).max())
    return InverseFit(radius_mm, sine, INVERSE_ORDER, coefficients, error)


def solve_input_ray(
    transfer: Any, targets: np.ndarray, clipping: Any = None
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The input-plane ray whose forward image is each of ``targets``.

    Parameters
    ----------
    transfer : RayTransfer
        The forward map at one wavelength (``black_box.RayTransfer``).
    targets : numpy.ndarray
        (n, 4): ``X_mm, Y_mm, L, M`` on the output plane, the forward ray to be found.
    clipping : Clipping, optional
        Where the box blocks rays at that wavelength: the start is then fitted to the rays it
        lets through (``approximate_inverse``).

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
    path_mm = np.full(count, np.nan)
    found = np.zeros(count, bool)
    tolerance = np.array([POSITION_TOLERANCE_MM] * 2 + [DIRECTION_TOLERANCE] * 2) / scale
    wanted = targets / scale
    inverse = approximate_inverse(transfer, clipping)

    def image_of(points: np.ndarray) -> _Image:
        """The forward images of ``points`` (scaled), scaled, and their optical paths."""
        image, path = transfer(points * scale)
        return _Image(image / scale, path)

    with np.errstate(all="ignore"):
        usable = np.flatnonzero(np.isfinite(targets).all(1))
        start = np.full((count, 4), np.nan)
        start[usable] = inverse.scaled_start(targets[usable])
        # A start far outside the domain: the box sends out no such ray. One that the box
        # blocks: it is stopped whether or not it is solved, and the fit, made to the rays let
        # through, means little there, so it is not worth iterating.
        plausible = _reach(start[usable]) <= START_REACH
        if clipping is not None:
            plausible[plausible] = ~clipping.blocked(start[usable[plausible]] * scale)
        todo = usable[plausible]
        scaled = start[todo]  # within START_REACH, so inside DOMAIN_REACH
        image = image_of(scaled)
        # A start whose image is far from the target: the fit was reaching beyond the rays the
        # box can send out, where there is no solution
        near = (np.abs(image.scaled - wanted[todo]) <= START_RESIDUAL).all(1)
        todo, scaled, image = todo[near], scaled[near], image[near]
        for _ in range(MAX_ITERATIONS):
            residual = image.scaled - wanted[todo]
            done = (np.abs(residual) <= tolerance).all(1)
            found[todo[done]] = True
            rays[todo[done]] = scaled[done] * scale
            path_mm[todo[done]] = image.path_mm[done]
            keep = ~done & np.isfinite(residual).all(1)
            todo, scaled, residual, image = todo[keep], scaled[keep], residual[keep], image[keep]
            if not len(todo):
                break
            # First the approximate inverse's own correction: it takes the image where the
            # target is, to the precision of its fit, for the cost of one evaluation of each
            # map. It must at least halve the residual.
            corrected = scaled + start[todo] - inverse.scaled_start(image.scaled * scale)
            corrected_image = image_of(corrected)
            corrected_residual = np.abs(corrected_image.scaled - wanted[todo]).max(1)
            good = corrected_residual <= 0.5 * np.abs(residual).max(1)
            scaled[good], image[good] = corrected[good], corrected_image[good]
            # Where it does not, a Newton step with the exact Jacobian
            if (~good).any():
                newton = np.flatnonzero(~good)
                better, points, newton_image = _newton_step(
                    transfer, scaled[newton], residual[newton], wanted[todo[newton]], image_of
                )
                scaled[newton], image[newton] = points, newton_image
                # A ray that no shorter step brings closer is as close as it gets: no solution
                keep = np.ones(len(todo), bool)
                keep[newton[~better]] = False
                todo, scaled, image = todo[keep], scaled[keep], image[keep]
    if found.any():
        found[found] = domain.inside(rays[found])
        rays[~found] = np.nan
        path_mm[~found] = np.nan
    return rays, path_mm, found


def beyond_fit(
    transfer: Any,
    targets: np.ndarray,
    clipping: Any = None,
    stop_radius_mm: float | None = None,
) -> np.ndarray:
    """Which of ``targets`` (n, 4, rays on the output plane with no solution in the domain)
    would be the images of rays outside the domain, where the surrogate says nothing: their
    approximate start (``approximate_inverse``) lies outside the domain, but not beyond the
    input stop (``stop_radius_mm``, the vendor file's stop, which would stop them whatever the
    lens does).

    A box turned round is met by light from any angle, and a ray it cannot send out is stopped.
    Most such light is beyond what the lens accepts, and starts beyond the stop or far beyond
    the images the inverse was fitted to (``TARGET_REACH``): it is truly stopped. A ray from a
    point beyond the fitted field (the Cousa beyond 8.5 degrees), or one the fitted beam is too
    narrow for, is not known to be stopped: the fit has no rays there (#299 review).
    """
    targets = np.asarray(targets, dtype=float)
    if not len(targets):
        return np.zeros(0, bool)
    inverse = approximate_inverse(transfer, clipping)
    domain = transfer.domain
    with np.errstate(all="ignore"):
        position, direction, _ = _scaled(targets, inverse.radius_mm, inverse.sine)
        near_fitted = np.maximum(np.hypot(*position.T), np.hypot(*direction.T)) <= TARGET_REACH
        result = np.zeros(len(targets), bool)
        start = inverse.scaled_start(targets[near_fitted])
        outside = (_reach(start) > 1.0 + 1e-9) & np.isfinite(start).all(1)
        if stop_radius_mm is not None:
            outside &= np.hypot(start[:, 0], start[:, 1]) * domain.radius_mm <= stop_radius_mm
    result[near_fitted] = outside
    return result


class _Image:
    """Forward images of rays: ``scaled`` (n, 4, scaled to the domain) and ``path_mm`` (n,).
    Indexing takes some of them; assigning to an index replaces some."""

    def __init__(self, scaled: np.ndarray, path_mm: np.ndarray) -> None:
        self.scaled, self.path_mm = scaled, path_mm

    def __getitem__(self, which: Any) -> _Image:
        return _Image(self.scaled[which], self.path_mm[which])

    def __setitem__(self, which: Any, other: _Image) -> None:
        self.scaled[which], self.path_mm[which] = other.scaled, other.path_mm


def _newton_step(
    transfer: Any, scaled: np.ndarray, residual: np.ndarray, wanted: np.ndarray, image_of: Any
) -> tuple[np.ndarray, np.ndarray, _Image]:
    """One damped Newton step with the exact Jacobian, for rays (scaled) whose images are
    ``residual`` away from ``wanted``: cut to ``MAX_STEP``, then halved (up to ``HALVINGS``
    times) for each ray where it does not reduce the residual. Returns which rays it brought
    closer, and the points and images after it (a ray not brought closer keeps its own)."""
    domain = transfer.domain
    scale = np.array([domain.radius_mm, domain.radius_mm, domain.sine, domain.sine])
    _, jacobian = transfer.with_jacobian(scaled * scale)
    jacobian *= scale[None, None, :] / scale[None, :, None]  # in the scaled variables
    # A singular (or not finite) Jacobian has no step: the ray is given up
    usable = np.isfinite(jacobian).all((1, 2))
    usable[usable] = np.abs(np.linalg.det(jacobian[usable])) > SINGULAR
    step = np.zeros_like(scaled)
    step[usable] = np.linalg.solve(jacobian[usable], residual[usable][..., None])[..., 0]
    biggest = np.abs(step).max(1)
    step *= np.minimum(1.0, MAX_STEP / np.where(biggest > 0, biggest, 1.0))[:, None]

    before = np.abs(residual).max(1)
    points = scaled.copy()
    image = _Image(residual + wanted, np.full(len(scaled), np.nan))
    better = np.zeros(len(scaled), bool)
    trying = np.flatnonzero(usable)
    factor = 1.0
    for _ in range(HALVINGS + 1):
        if not len(trying):
            break
        trial = _kept_near_domain(scaled[trying] - factor * step[trying])
        trial_image = image_of(trial)
        improved = np.abs(trial_image.scaled - wanted[trying]).max(1) < before[trying]
        chosen = trying[improved]  # (False above where it is NaN)
        points[chosen], image[chosen] = trial[improved], trial_image[improved]
        better[chosen] = True
        trying = trying[~improved]
        factor *= 0.5
    return better, points, image


def _reach(scaled: np.ndarray) -> np.ndarray:
    """How far out each ray (n, 4, scaled to the domain) is: the larger of the lengths of its
    position and its direction, 1 on the edge of the domain."""
    return np.maximum(np.hypot(scaled[:, 0], scaled[:, 1]), np.hypot(scaled[:, 2], scaled[:, 3]))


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
