"""Real ray aiming: the numerical solver that makes rays cross a plane where they are wanted.

Many rays are solved at once, as one trace of them all costs little more than a trace of
one. Each ray has two unknowns (e.g. where it crosses the source plane) and two targets (x
and y on the stop). Newton's method is used, with the slopes (the Jacobian) measured once
and then updated from each step (Broyden's method), so later steps cost one trace each.
What the unknowns mean is the caller's business (``stop_aiming``); this module knows no
optics. It has no Qt code.
"""

from __future__ import annotations

import contextlib
from collections.abc import Callable, Iterator
from contextvars import ContextVar
from dataclasses import dataclass

import numpy as np

MAX_STEPS = 30  # a ray not on target after this many is given up
MAX_STEPS_WHILE_DRAGGING = 12  # as MAX_STEPS, for the quick pupil probes of a drag frame (#447)
MAX_HALVINGS = 8  # of a first guess that misses a surface


@dataclass(frozen=True)
class AimingEffort:
    """How hard aiming tries for a ray that is hard to place on its target.

    A ray that no aiming can bring to its target (a filled stop's beam heavily cut by the
    system, #447) uses every step it is given, which makes a drag frame slow. While something
    is dragged the pupil probes may give up sooner: a ray lost then only thins the light
    box's estimate slightly, and the redraw on release aims exactly (``EXACT``).

    Attributes
    ----------
    max_steps : int
        Newton steps given to each ray.
    retry_from_linear_start : bool
        Whether a ray that a remembered aiming map's start leaves off target is aimed again
        from the linear start (``stop_aiming``), so that an out-of-date map loses no ray.
    """

    max_steps: int = MAX_STEPS
    retry_from_linear_start: bool = True


EXACT = AimingEffort()
WHILE_DRAGGING = AimingEffort(max_steps=MAX_STEPS_WHILE_DRAGGING, retry_from_linear_start=False)

# evaluate(unknowns, rows) -> positions: ``rows`` says which ray each row of ``unknowns``
# (n x 2) belongs to; the result (n x 2) is where it crosses the plane, NaN if it never does.
Evaluate = Callable[[np.ndarray, np.ndarray], np.ndarray]


class AimingGivenUp(Exception):
    """Aiming stopped because its result is no longer wanted (``given_up_when``)."""


# Set within ``given_up_when``; a context variable, so no other thread's aiming is affected.
_no_longer_wanted: ContextVar[Callable[[], bool] | None] = ContextVar(
    "aiming_no_longer_wanted", default=None
)


@contextlib.contextmanager
def given_up_when(no_longer_wanted: Callable[[], bool]) -> Iterator[None]:
    """Within this block, in this thread, aiming asks ``no_longer_wanted`` before each step and
    raises ``AimingGivenUp`` once it says True: for work in a thread that an edit overtakes."""
    token = _no_longer_wanted.set(no_longer_wanted)
    try:
        yield
    finally:
        _no_longer_wanted.reset(token)


def _check_still_wanted() -> None:
    no_longer_wanted = _no_longer_wanted.get()
    if no_longer_wanted is not None and no_longer_wanted():
        raise AimingGivenUp


def jacobians(evaluate: Evaluate, unknowns: np.ndarray, rows: np.ndarray, step: float):
    """d(position)/d(unknowns) of each ray, n x 2 x 2, by finite differences (one trace)."""
    _check_still_wanted()
    count = len(rows)
    offsets = np.array([[0.0, 0.0], [step, 0.0], [0.0, step]])
    probes = (unknowns[None, :, :] + offsets[:, None, :]).reshape(3 * count, 2)
    positions = evaluate(probes, np.tile(rows, 3)).reshape(3, count, 2)
    return np.stack([positions[1] - positions[0], positions[2] - positions[0]], axis=-1) / step


def solve_2x2(matrices: np.ndarray, vectors: np.ndarray) -> np.ndarray:
    """The solutions of many 2 x 2 linear systems, NaN where one is singular."""
    a, b = matrices[:, 0, 0], matrices[:, 0, 1]
    c, d = matrices[:, 1, 0], matrices[:, 1, 1]
    determinant = a * d - b * c
    with np.errstate(divide="ignore", invalid="ignore"):
        x = (d * vectors[:, 0] - b * vectors[:, 1]) / determinant
        y = (a * vectors[:, 1] - c * vectors[:, 0]) / determinant
    return np.stack([x, y], axis=-1)


def aim(
    evaluate: Evaluate,
    start: np.ndarray,
    targets: np.ndarray,
    slopes: np.ndarray,
    rows: np.ndarray,
    tolerance: float,
    safe: np.ndarray,
    max_steps: int = MAX_STEPS,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Find each ray's unknowns so that it crosses the plane at its target.

    Parameters
    ----------
    evaluate : callable
        See ``Evaluate``.
    start : numpy.ndarray
        First guesses, n x 2.
    targets : numpy.ndarray
        Wanted positions, n x 2.
    slopes : numpy.ndarray
        First estimates of the Jacobians, n x 2 x 2.
    rows : numpy.ndarray
        Which ray each of the n is, passed on to ``evaluate``.
    tolerance : float
        How close to its target a ray must come, in the units of the positions.
    safe : numpy.ndarray
        For each ray, unknowns known to reach the plane (n x 2): a first guess that misses a
        surface is drawn back towards these until it does not.
    max_steps : int
        Most Newton steps to give a ray (``AimingEffort.max_steps``).

    Returns
    -------
    unknowns : numpy.ndarray
        The solutions, n x 2.
    on_target : numpy.ndarray
        Boolean: whether each ray got there.
    slopes : numpy.ndarray
        The Jacobians as updated on the way, to start a later search from.
    """
    unknowns = np.where(np.isfinite(start), start, safe)
    slopes = slopes.copy()
    errors = evaluate(unknowns, rows) - targets
    for _ in range(MAX_HALVINGS):
        lost = np.flatnonzero(~np.isfinite(errors).all(axis=1))
        if lost.size == 0:
            break
        unknowns[lost] = 0.5 * (unknowns[lost] + safe[lost])
        errors[lost] = evaluate(unknowns[lost], rows[lost]) - targets[lost]

    for _ in range(max_steps):
        _check_still_wanted()
        error_size = np.hypot(errors[:, 0], errors[:, 1])
        unsolved = np.flatnonzero(~(error_size <= tolerance) & np.isfinite(error_size))
        if unsolved.size == 0:
            break
        step = -solve_2x2(slopes[unsolved], errors[unsolved])
        usable = np.isfinite(step).all(axis=1)
        unsolved, step = unsolved[usable], step[usable]
        if unsolved.size == 0:
            break
        trial = unknowns[unsolved] + step
        trial_errors = evaluate(trial, rows[unsolved]) - targets[unsolved]
        arrived = np.isfinite(trial_errors).all(axis=1)
        # A step that misses a surface was too long: shorten it and try again next time.
        slopes[unsolved[~arrived]] *= 2.0

        kept, kept_step = unsolved[arrived], step[arrived]
        change = trial_errors[arrived] - errors[kept]
        # Broyden: the smallest change to the slopes that explains what this step did.
        unexplained = change - np.einsum("nij,nj->ni", slopes[kept], kept_step)
        length_squared = np.sum(kept_step**2, axis=1)
        moved = length_squared > 0.0
        slopes[kept[moved]] += (
            unexplained[moved, :, None] * kept_step[moved, None, :]
        ) / length_squared[moved, None, None]
        unknowns[kept] = trial[arrived]
        errors[kept] = trial_errors[arrived]
    return unknowns, np.hypot(errors[:, 0], errors[:, 1]) <= tolerance, slopes
