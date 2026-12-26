"""Where the diffraction MTF's default curves get points between their usual ones (#440).

The usual frequencies (``mtf.MTF_FREQUENCIES``) lie evenly from 0 to the cutoff, and a plot, or
anyone reading the curve, joins them by straight lines. Out of focus the curve falls and swings
within a few of them, and lines between right values are then wrong: by up to 0.25 for a
round f/10 beam just before the method changes (``shifted_pupil``). Points are then added where the
lines leave the curve, and only there; every usual one stays, with its value.

**The curve between the points** comes from the complex OTF over the diffraction limit. That is
how the aberrations alone change the light, and it is smooth: it has neither the limit's corner
at 0 nor the MTF's sharp nulls. A spline follows it, and the limit is put back in straight lines.

**How closely it must be known** follows from the wavefront. The OTF sums the light of rays that
land at y with the phase f y, so between two known frequencies ``step`` apart no ray's phase
changes by more than step x (the farthest ray's distance from the middle of the spot). A spline
of degree n follows a phase that turns by t cycles in a step to within (t / (1 - t))^(n + 1) of
itself: for the farthest rays 0.004 at ``LARGEST_TURN_CYCLES``, and far less for the others. Where
they turn by more in a usual step, the OTF is worked out at parts of one too (``parts_of_a_step``).
A wavefront the usual sum can be trusted for (``pupil_wave.LARGEST_PHASE_STEP_WAVES`` from ray to
ray) turns by at most 0.65 cycles in a usual step with 129 rays across, and by 1.9 with 385.

It has no Qt code.
"""

from __future__ import annotations

import numpy as np
from scipy.interpolate import make_interp_spline

# The most the straight lines may leave the curve before points are added. The MTF is held to 0.005
# of the exact one; 0.001 of that is left for the spline that judges it. A curve within this keeps
# its usual points alone, to the last bit.
WELL_DRAWN = 0.004
# How near the lines come to the spline where points are added.
DRAWN_WITHIN = 0.001
SPLINE_DEGREE = 7
# How far a ray's phase may turn between known frequencies.
LARGEST_TURN_CYCLES = 1.0 / 3.0
PARTS_OF_A_STEP = (1, 2, 4, 8)
# The places in a usual step the lines are compared with the spline at: to see whether any
# points are needed, and to choose them. The MTF is steepest beside a null, some 0.9 in a usual
# step at worst, so that places this close show it down to 0.004.
PLACES_TO_JUDGE = 8
PLACES_TO_CHOOSE = 128


def parts_of_a_step(step: float, farthest_mm: float) -> int | None:
    """How many parts of a usual ``step`` (cycles/mm) the OTF must be known at, given how far from
    the middle of the spot its farthest ray lands. None if more than PARTS_OF_A_STEP: only for a
    cylindrical lens, whose light may be a line of any length."""
    turn_cycles = step * farthest_mm
    return next(
        (parts for parts in PARTS_OF_A_STEP if turn_cycles <= parts * LARGEST_TURN_CYCLES), None
    )


def last_seen(modulation: np.ndarray) -> int:
    """The number of the last usual frequency at which a curve can still be told from 0 as it is
    drawn (``WELL_DRAWN``). Beyond it no points are needed."""
    return int(np.flatnonzero(modulation > WELL_DRAWN)[-1])


def curve_between(
    frequency: np.ndarray, transfer: np.ndarray, limit: np.ndarray, places: np.ndarray
) -> np.ndarray:
    """The MTF at the frequencies ``places``, from the complex OTF and the diffraction limit at
    ``frequency`` (from 0 up)."""
    limit_there = np.interp(places, frequency, limit)
    lit = int(np.count_nonzero(limit > 1e-9))  # past its own cutoff an axis has no light
    if 2 * lit - 1 <= SPLINE_DEGREE:
        return np.interp(places, frequency, np.abs(transfer))
    known = frequency[:lit]
    # Turned so that its phase starts flat, as if the image lay about its middle: smoother.
    turn = np.angle(transfer[1] / transfer[0]) / known[1]
    share = transfer[:lit] / limit[:lit] * np.exp(-1j * turn * known)
    # At -f the OTF is the conjugate of that at f: with both, 0 is no end of the spline.
    spline = make_interp_spline(
        np.concatenate([-known[:0:-1], known]),
        np.concatenate([np.conj(share[:0:-1]), share]),
        SPLINE_DEGREE,
    )
    return np.abs(spline(np.minimum(places, known[-1]))) * limit_there


def is_well_drawn(frequency: np.ndarray, transfer: np.ndarray, limit: np.ndarray) -> bool:
    """True if straight lines between the usual points follow the curve (``WELL_DRAWN``)."""
    if frequency.size < 2 or not frequency[1] > 0.0:
        return True
    places = _places(frequency, PLACES_TO_JUDGE)
    lines = np.interp(places, frequency, np.abs(transfer))
    off = np.abs(curve_between(frequency, transfer, limit, places) - lines)
    return bool(off.max() <= WELL_DRAWN)


def points_to_draw(usual: np.ndarray, places: np.ndarray, curves: list[np.ndarray]) -> np.ndarray:
    """The ``usual`` frequencies with as few of the ``places`` (which include them) added as bring
    the lines within ``DRAWN_WITHIN`` of every one of ``curves`` (given at the places): again and
    again, the place in each gap where the lines are farthest off."""
    drawn = np.isin(places, usual)
    while True:
        off = np.max(
            [np.abs(each - np.interp(places, places[drawn], each[drawn])) for each in curves],
            axis=0,
        )
        starts = np.flatnonzero(drawn)
        farthest = np.maximum.reduceat(off, starts)
        gap = np.cumsum(drawn) - 1
        worst = np.flatnonzero((off > DRAWN_WITHIN) & (off == farthest[gap]))
        if not worst.size:
            return places[drawn]
        drawn[worst] = True


def places_up_to(usual: np.ndarray, last: int) -> np.ndarray:
    """The usual frequencies, with those up to number ``last`` in ``PLACES_TO_CHOOSE`` parts."""
    return np.concatenate([_places(usual[: last + 1], PLACES_TO_CHOOSE), usual[last + 1 :]])


def _places(frequency: np.ndarray, parts: int) -> np.ndarray:
    """The frequencies, and the places that cut each step between them in ``parts``."""
    share = np.arange(parts) / parts
    between = frequency[:-1, None] + share * np.diff(frequency)[:, None]
    return np.append(between.ravel(), frequency[-1])
