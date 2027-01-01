"""Drawn rays at the edge of an aperture: which of them stop, and where.

A beam as wide as a lens's opening has its outermost drawn ray *on* the edge, so a rim a few um
inside it stopped that ray: a full lens looked as though it cut its beam, with none of the light
lost (the Avocado, whose opening is 9.997 mm at 800 nm in a 10 mm beam). So each outermost ray has
a stand-in launched just inside it (``EDGE_SHARE``), and where only the outermost is stopped the
stand-in is drawn. This is for the drawing alone: no number uses it.

A ray that is stopped all the same gets a mark at its end (``stopped_ends``).

It has no Qt code.
"""

from __future__ import annotations

import numpy as np

# How far inside the beam's edge the stand-in is, as a share of its radius: 50 um of a 10 mm radius.
# The ring between holds 1 % of an evenly lit beam.
EDGE_SHARE = 0.005


def stand_ins(pupil_x: np.ndarray, pupil_y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The pupil points just inside the first and last ray of a drawn fan."""
    inside = 1.0 - EDGE_SHARE
    return pupil_x[[0, -1]] * inside, pupil_y[[0, -1]] * inside


def gets_through(z: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Whether each drawn ray (a column) reaches the last surface."""
    return np.isfinite(z[-1]) & np.isfinite(y[-1])


def with_stand_ins(
    fan: tuple[np.ndarray, ...], inner: tuple[np.ndarray, ...]
) -> tuple[np.ndarray, ...]:
    """A fan's paths (z, y and x: a row per surface, a column per ray), its first and last ray
    replaced by their stand-ins (``inner``, two columns) where only the stand-in gets through."""
    drawn = tuple(np.array(values) for values in fan)
    swap = ~gets_through(*fan[:2])[[0, -1]] & gets_through(*inner[:2])
    for number, column in enumerate((0, -1)):
        if swap[number]:
            for values, inside in zip(drawn, inner, strict=True):
                values[:, column] = inside[:, number]
    return drawn


def stopped_ends(z: np.ndarray, across: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Where the rays that are stopped on the way end: z and height (mm), a point for each."""
    lit = np.isfinite(z) & np.isfinite(across)
    last = lit.shape[0] - 1 - np.argmax(lit[::-1], axis=0)
    stopped = np.flatnonzero(lit.any(axis=0) & (last > 0) & (last < lit.shape[0] - 1))
    return z[last[stopped], stopped], across[last[stopped], stopped]
