"""A first guess for aiming rays at a filled stop, from the field's last aiming.

Aiming a ray at a filled stop (``stop_aiming.Aim``) solves its two unknowns (where a beam's ray
crosses the reference plane, or an object point's slopes) so that it crosses the stop where
wanted, by Newton's method (``aiming``). Starting from the straight-line guess about the chief
ray, a lens with strong pupil aberrations (a microscope objective, say) needs about eight traces
to come within the tolerance. A field is often aimed many times on the same system, at other
pupil points: when a cut beam's pupil is probed (``pupil_fit``), or from one redraw to the
next of a drag. So the solved rays of a field are fitted by a polynomial map from where they
cross the stop to their unknowns (about the chief ray), and the next aiming of that field starts
from the map, and from the slopes it implies. Only the start changes: every ray is solved to
the same targets and tolerance as before. A map may be of a system since changed a lot (an
undo, a typed value): a ray its start leaves off target is aimed again from the straight-line
guess (``stop_aiming.Aim.launch``), so a map never loses a ray that guess would find.

The map is used only for targets inside the box its rays covered (with ``BOX_MARGIN``): a
polynomial is not to be trusted beyond the points it was fitted to. Elsewhere the
straight-line guess stays.

This module has no Qt code and does not use Optiland.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

MIN_RAYS_PER_TERM = 2  # a map is fitted only to at least this many rays per term
BOX_MARGIN = 0.05  # of the box's size: how far beyond its rays a map is still used
MAX_DEGREE = 5  # the highest power of the stop coordinates in a map


@dataclass
class AimMap:
    """One field's map from where a ray crosses the stop to its unknowns about the chief ray.

    Attributes
    ----------
    scale_mm : float
        The stop coordinates are divided by this before the powers are taken.
    degree : int
        The highest power in the polynomial.
    coefficients : numpy.ndarray
        (terms, 2): the polynomial's coefficients for each unknown.
    low, high : numpy.ndarray
        The box (x, y, mm on the stop) in which the map may be used.
    """

    scale_mm: float
    degree: int
    coefficients: np.ndarray
    low: np.ndarray
    high: np.ndarray

    def covers(self, targets: np.ndarray) -> np.ndarray:
        """Whether each target (n x 2, mm) is inside the box where the map may be used."""
        return np.all((targets >= self.low) & (targets <= self.high), axis=1)

    def guess(self, targets: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The unknowns about the chief ray (n x 2) and the slopes d(stop position) /
        d(unknowns) (n x 2 x 2, NaN where the map cannot be inverted) at the targets."""
        scaled = targets / self.scale_mm
        offsets = _powers(scaled, self.degree) @ self.coefficients
        # d(unknowns)/d(stop position): the map's own derivative, then inverted for the slopes.
        along_x = _powers_dx(scaled, self.degree) @ self.coefficients / self.scale_mm
        along_y = _powers_dy(scaled, self.degree) @ self.coefficients / self.scale_mm
        derivative = np.stack([along_x, along_y], axis=-1)  # n x unknown x stop coordinate
        x_by_x, x_by_y = derivative[:, 0, 0], derivative[:, 0, 1]
        y_by_x, y_by_y = derivative[:, 1, 0], derivative[:, 1, 1]
        determinant = x_by_x * y_by_y - x_by_y * y_by_x
        with np.errstate(divide="ignore", invalid="ignore"):
            inverse = np.stack(
                [np.stack([y_by_y, -x_by_y], -1), np.stack([-y_by_x, x_by_x], -1)], -2
            )
            slopes = inverse / determinant[:, None, None]
        return offsets, slopes


def fit_map(targets: np.ndarray, offsets: np.ndarray, scale_mm: float) -> AimMap | None:
    """The map fitted to solved rays: where they cross the stop (n x 2, mm) and their
    unknowns about the chief ray (n x 2); None if there are too few rays, or the fit fails.

    The degree is the highest, up to ``MAX_DEGREE``, that has ``MIN_RAYS_PER_TERM`` rays
    for each of its terms.
    """
    finite = np.isfinite(targets).all(axis=1) & np.isfinite(offsets).all(axis=1)
    targets, offsets = targets[finite], offsets[finite]
    degree = MAX_DEGREE
    # A polynomial in two variables up to ``degree`` has (degree + 1)(degree + 2) / 2 terms.
    while degree >= 1 and len(targets) < MIN_RAYS_PER_TERM * (degree + 1) * (degree + 2) // 2:
        degree -= 1
    if degree < 1 or scale_mm <= 0.0:
        return None
    matrix = _powers(targets / scale_mm, degree)
    coefficients, _residuals, rank, _values = np.linalg.lstsq(matrix, offsets, rcond=None)
    if rank < matrix.shape[1] or not np.isfinite(coefficients).all():
        return None
    low, high = targets.min(axis=0), targets.max(axis=0)
    margin = BOX_MARGIN * np.maximum(high - low, 1e-12)
    return AimMap(scale_mm, degree, coefficients, low - margin, high + margin)


def _exponents(degree: int) -> list[tuple[int, int]]:
    """The powers (of x, of y) of each term, lowest total power first."""
    return [
        (total - power_y, power_y) for total in range(degree + 1) for power_y in range(total + 1)
    ]


def _powers(points: np.ndarray, degree: int) -> np.ndarray:
    x, y = points[:, 0], points[:, 1]
    return np.stack([x**i * y**j for i, j in _exponents(degree)], axis=1)


def _powers_dx(points: np.ndarray, degree: int) -> np.ndarray:
    x, y = points[:, 0], points[:, 1]
    return np.stack(
        [i * x ** max(i - 1, 0) * y**j if i else np.zeros_like(x) for i, j in _exponents(degree)],
        axis=1,
    )


def _powers_dy(points: np.ndarray, degree: int) -> np.ndarray:
    x, y = points[:, 0], points[:, 1]
    return np.stack(
        [j * x**i * y ** max(j - 1, 0) if j else np.zeros_like(x) for i, j in _exponents(degree)],
        axis=1,
    )
