"""What the wavefront error of a field is made of, in a few words: "0.76 waves astigmatism" (#647).

The kinds are those of the Zernike terms (``zernike``), with the terms of one kind put together: the two of
astigmatism, at 0 and 45 degrees, are one aberration, as large as the root of the sum of their squares,
whichever way it lies. Piston and tilt are left out, as in the RMS wavefront error.

The Zernike terms themselves are independent of one another only over a whole, evenly lit disc, and the
light of a scan is often cut a little at some mirror or lens. So the terms are first made independent over
the light there is, in their usual order (Gram-Schmidt, by ``numpy.linalg.qr``): each then stands for what
it adds to those before it, and the squares of all the kinds add up to the square of the RMS wavefront
error. For a whole, evenly lit pupil they are the Zernike terms of the window's plot; for a cut pupil, or a
Gaussian beam, they differ from those. It has no Qt code.
"""

from __future__ import annotations

import numpy as np

from raycrafter.core.pupil_wave import PupilWave
from raycrafter.core.zernike import kind_of_term, zernike_terms, zernike_values

SPHERICAL = "spherical aberration"
HIGHER_ORDERS = "higher orders"  # what the terms leave out
FIRST_TERM = 4  # those before it (Noll) are piston and tilt
SMALLEST_WAVES = 0.01  # smaller ones are not worth a line
SMALLEST_SHARE = 0.1  # of the largest
MOST_LINES = 3
NONE_TEXT = f"No aberration over {SMALLEST_WAVES:g} waves"


def error_sources(wave: PupilWave) -> dict[str, float]:
    """The size (RMS, waves) of each kind of aberration of a wave, by its name.

    Parameters
    ----------
    wave : PupilWave
        The wave at the plane it is judged at, with the points that its RMS is integrated over
        (``wavefront_results.with_points``); of parallel light, that against a plane wave.

    Returns
    -------
    dict
        Empty with no light, or too little of it to tell the terms apart, and for a wavefront that
        jumps from ray to ray.
    """
    terms = zernike_terms()[FIRST_TERM - 1 :]
    if wave.unavailable_reason or not wave.phase_mm.size or not wave.has_no_jumps:
        return {}
    nodes = wave.nodes
    if np.count_nonzero(nodes.weight) <= 2 * len(terms):
        return {}
    share = np.sqrt(nodes.weight / nodes.weight.sum())
    error_waves = share * wave.error_at_nodes_waves(nodes)
    plane = [np.ones_like(share), *wave.tilt_coordinates(nodes)]  # already out of the error
    shapes = [zernike_values(term, nodes.pupil_x, nodes.pupil_y) for term in terms]
    independent, _ = np.linalg.qr(share[:, None] * np.column_stack([*plane, *shapes]))
    sizes = error_waves @ independent
    squares: dict[str, float] = {}
    for term, size in zip(terms, sizes[len(plane) :]):
        kind = kind_of_term(term).lower()
        kind = SPHERICAL if kind == "spherical" else kind
        squares[kind] = squares.get(kind, 0.0) + float(size) ** 2
    squares[HIGHER_ORDERS] = float(np.sum((error_waves - independent @ sizes) ** 2))
    return {kind: float(np.sqrt(square)) for kind, square in squares.items()}


def source_lines(sources: dict[str, float]) -> list[str]:
    """The largest few in words, the largest first: "0.76 waves astigmatism"; none if not known."""
    if not sources:
        return []
    largest = max(sources.values())
    counted = [
        (waves, kind)
        for kind, waves in sources.items()
        if waves >= SMALLEST_WAVES and waves >= SMALLEST_SHARE * largest
    ]
    lines = [f"{waves:.2f} waves {kind}" for waves, kind in sorted(counted, reverse=True)]
    return lines[:MOST_LINES] or [NONE_TEXT]
