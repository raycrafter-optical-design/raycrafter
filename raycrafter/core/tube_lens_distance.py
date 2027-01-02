"""How far from the objective a tube lens stands, where the search may choose (#593).

Slanted beams walk outwards on their way to the first lens, so the distance decides how wide the
light is there and where it passes the lenses: nearer is often better, not always. Someone who
does not mind the distance lets the search choose it (``farthest_pupil_distance_mm`` of the request):

- ``best_distance`` tries ``DISTANCES_TRIED`` of them, evenly spread, with single lenses and pairs,
  which takes seconds, and the whole search is then done at the best.
- ``good_range_mm`` says for a design that was found over which distances it stays about as good:
  the camera is focused anew at each, the lenses and their gaps stay. RayCrafter's own wavefronts
  say so, at both ends that are given.

It has no Qt code.
"""

from __future__ import annotations

import copy
import math
from collections.abc import Callable
from dataclasses import replace

import numpy as np

from raycrafter.core.design_summary import compute_design_summary
from raycrafter.core.fast_trace import Light
from raycrafter.core.model import OpticalModel
from raycrafter.core.quick_builds import strehl_of_build
from raycrafter.core.search_limits import BEFORE
from raycrafter.core.searched_design import reported_fields
from raycrafter.core.state import OpticalState
from raycrafter.core.tolerancing import FieldGrid
from raycrafter.core.tube_lens_request import TubeLensRequest, checked
from raycrafter.lenscatalog.catalog import LensCatalog

# From the back of the objective to the first glass: the threads, and the first lens's own mount
LEAST_FOR_MOUNTS_MM = 20.0
DISTANCES_TRIED = 4
BETTER_BY = 0.01  # a farther place must be better by this share of the merit
ABOUT_AS_GOOD = 0.05  # of the worst Strehl ratio on paper
HALVINGS = 3  # the end of the range is found to an eighth of what the search may choose from

Stop = Callable[[], bool]


def distances_to_try(request: TubeLensRequest) -> list[float]:
    """The distances from the pupil to the first lens, the nearest first."""
    assert request.pupil_distance_mm is not None
    assert request.farthest_pupil_distance_mm is not None
    nearest, farthest = request.pupil_distance_mm, request.farthest_pupil_distance_mm
    if farthest <= nearest or request.field_deg == 0.0:  # parallel light is the same anywhere
        return [nearest]
    return [float(each) for each in np.linspace(nearest, farthest, DISTANCES_TRIED)]


def best_distance(
    asked: TubeLensRequest,
    merit_at: Callable[[TubeLensRequest], float],
    tell: Callable[[int, int], None],
    stop: Stop,
) -> tuple[TubeLensRequest, str]:
    """The request at the best distance, and a sentence that says what was tried.

    Parameters
    ----------
    asked : TubeLensRequest
        As the user gave it: what follows from the distance is worked out for each.
    merit_at : callable
        The merit (in waves) of the best simple design for a checked request, infinite if none.
    tell : callable
        Told the number of the distance, from 1, and of how many.
    stop : callable
        Once it returns True, the best of those tried is taken.
    """
    tried = distances_to_try(checked(asked))
    best, best_merit = checked(replace(asked, pupil_distance_mm=tried[0])), math.inf
    if len(tried) == 1:
        return best, ""
    done = []
    for number, distance_mm in enumerate(tried):
        if stop():
            break
        tell(number + 1, len(tried))
        one = checked(replace(asked, pupil_distance_mm=distance_mm))
        merit = merit_at(one)
        done.append(distance_mm)
        if merit < best_merit * (1.0 - BETTER_BY):
            best, best_merit = one, merit
    return best, (
        f"The first lens may stand {tried[0]:g} to {tried[-1]:g} mm from the pupil. Of "
        f"{', '.join(f'{each:g}' for each in done)} mm, tried with one and two lenses, "
        f"{best.pupil_distance_mm:g} mm was the best, and every design is made for it."
        if done
        else f"Every design is made for {best.pupil_distance_mm:g} mm from the pupil."
    )


def good_range_mm(
    state: OpticalState,
    light: Light,
    request: TubeLensRequest,
    nearest_mm: float,
    catalog: LensCatalog,
    stop: Stop,
) -> tuple[float, float] | None:
    """Over which distances from the pupil a design stays about as good (``ABOUT_AS_GOOD``), the
    camera focused anew; None if it was stopped or cannot be told.

    Parameters
    ----------
    state : OpticalState
        The design, made for ``request.pupil_distance_mm``. It is not changed.
    light : Light
    request : TubeLensRequest
        At the distance used.
    nearest_mm : float
        The least distance allowed.
    """
    used, farthest = request.pupil_distance_mm, request.farthest_pupil_distance_mm
    assert used is not None and farthest is not None
    here = strehl_at(state, light, used, catalog)
    if here is None:
        return None

    def is_good(distance_mm: float) -> bool:
        there = strehl_at(state, light, distance_mm, catalog)
        return there is not None and there >= here - ABOUT_AS_GOOD

    # A rim that is hollow reaches into a space kept free in front: no nearer than it was made for
    keeps_space = request.free_space_mm is not None and request.free_space_at == BEFORE
    ends = []
    for end in (used if keeps_space else nearest_mm, farthest):
        found = farthest_good(used, end, is_good, stop)
        if found is None:
            return None
        ends.append(found)
    return ends[0], ends[1]


def farthest_good(
    start: float, end: float, is_good: Callable[[float], bool], stop: Stop
) -> float | None:
    """How far from ``start`` towards ``end`` it is still good, by halving; None if stopped."""
    if abs(end - start) < 1e-6:
        return start
    good, bad = start, end
    for number in range(HALVINGS + 1):
        if stop():
            return None
        tried = end if number == 0 else 0.5 * (good + bad)
        if is_good(tried):
            good = tried
            if number == 0:
                break
        else:
            bad = tried
    return good


def strehl_at(
    state: OpticalState, light: Light, distance_mm: float, catalog: LensCatalog
) -> float | None:
    """The worst Strehl ratio of a design ``distance_mm`` from the pupil, over the field and the
    wavelengths, in the best flat image plane, or each angle in its own where that is how the search
    judges (not ``Light.flat_field``); None if light is lost or it cannot be told."""
    model = OpticalModel(catalog, empty=True)
    model.state = copy.deepcopy(state)
    model.set_source_gap_locked(False)
    model.set_source_gap(float(distance_mm))
    moved = model.state
    summary = compute_design_summary(moved)
    if summary.rays_transmitted != summary.rays_launched:
        return None
    try:  # a build without errors
        worst = float(strehl_of_build(moved, _measured_grid(moved, light), {}).min())
    except ValueError:
        return None
    return worst if math.isfinite(worst) else None


def _measured_grid(state: OpticalState, light: Light) -> FieldGrid:
    """The angles and wavelengths that a found design is measured at: those of its beams."""
    angles = [(0.0, share) for share in reported_fields(light)]
    wavelengths = [float(each) for each in light.wavelengths_nm]
    return FieldGrid(
        list(state.fields), angles, wavelengths, light.field_deg, 0, own_focus=not light.flat_field
    )
