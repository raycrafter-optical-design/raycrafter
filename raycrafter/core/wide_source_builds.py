"""Simulated builds of a collimator for a wide source (#630), which no Strehl ratio tells apart.

The builds are those of the tolerance analysis: the same errors, drawn from the design's limits, on the
bench of ``turned_design.to_judge`` (source, lenses turned round, ideal lens). The distance to the
source is set anew in each, as one focuses a collimator. A build is judged by ``parallel_share``: how
much of the spread of the beam is the source's own, from the RMS radius of the widest spot, at the
middle and at four points of the source's edge, in every colour. The rays that a rim stops are not in
that radius, so a beam that nearly fills its lenses is judged by what gets through. It has no Qt code.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, replace
from functools import cache

import numpy as np

from raycrafter.core.analysis import trace_spot
from raycrafter.core.perturbation import ElementErrors, moved_light, perturbed
from raycrafter.core.searched_design import Stopped
from raycrafter.core.state import AnyField, OpticalState
from raycrafter.core.tolerance_terms import error_terms
from raycrafter.core.tolerancing import (
    GAP_SEARCH_SPAN_MM,
    MIN_COMPENSATOR_GAP_MM,
    SOURCE_INDEX,
    FieldGrid,
    best_change_mm,
    field_grid,
    object_steps_mm,
    with_gap_changed,
)

# The middle of the source and the four points of its edge, as ``field_grid`` names its points
MIDDLE_AND_EDGE = ((0.0, 0.0), (0.0, 1.0), (0.0, -1.0), (1.0, 0.0), (-1.0, 0.0))
TRAVEL_SHARE = 0.04  # of the focal length, that the source can be moved either way
EVEN_DISC = 1.0 / (2.0 * math.sqrt(2.0))  # the RMS radius of an evenly lit disc, over its width


@dataclass(frozen=True)
class SpreadBuilds:
    """The simulated builds of one design: shares from 0 to 1 (module docstring).

    Attributes
    ----------
    each : tuple of float
        Of every build.
    median, low, high : float
        Their median, what nine builds in ten reach, and what one in ten reaches.
    designed : float
        The same measure of the design without errors.
    """

    each: tuple[float, ...]
    median: float
    low: float
    high: float
    designed: float


def spread_builds(
    judged: OpticalState,
    wavelengths_nm: list[float],
    source_mm: float,
    focal_length_mm: float,
    builds: int,
    progress: Callable[[float, str], None] | None = None,
    stop: Callable[[], bool] | None = None,
) -> SpreadBuilds:
    """Build a collimator for a wide source ``builds`` times.

    Parameters
    ----------
    judged : OpticalState
        The bench of ``turned_design.to_judge``, with the limits of the builds as its tolerances.
    wavelengths_nm : list of float
    source_mm : float
        The width of the source.
    focal_length_mm : float
        That of the lenses without the ideal one.
    builds : int
    progress : callable, optional
        Called with the fraction done and what is being done.
    stop : callable, optional
        Asked before each build.

    Raises
    ------
    searched_design.Stopped
        If ``stop`` returned True.
    ValueError
        If the design cannot be toleranced, or no light of its own gets through.
    """
    grid = field_grid(judged, wavelengths_nm)
    lights = [
        light
        for number, light in enumerate(grid.lights)
        if grid.points[number % len(grid.points)] in MIDDLE_AND_EDGE
    ]
    # The source's radius (RMS) as the ideal lens images it, um
    ideal = judged.elements[-1]
    image_um = 1000.0 * EVEN_DISC * source_mm * (judged.image_z - ideal.z) / focal_length_mm

    def share(errors: dict[int, ElementErrors]) -> float:
        blur_um = _best_blur_um(judged, grid, lights, errors, focal_length_mm)
        return image_um / math.hypot(image_um, blur_um) if math.isfinite(blur_um) else 0.0

    designed = share({})
    if designed == 0.0:
        raise ValueError("No light of the source gets through")
    terms = error_terms(judged, [])
    generator = np.random.default_rng(judged.tolerances.seed)
    each = []
    for number in range(builds):
        if stop is not None and stop():
            raise Stopped
        if progress is not None:
            progress(number / builds, f"build {number + 1} of {builds}")
        drawn: dict[int, dict[str, float]] = {}
        for term, draw in zip(terms, generator.uniform(-1.0, 1.0, len(terms)), strict=True):
            drawn.setdefault(term.element_index, {})[term.error] = draw * term.tolerance
        each.append(share({index: ElementErrors(**values) for index, values in drawn.items()}))
    low, median, high = np.percentile(each, (10, 50, 90))
    return SpreadBuilds(tuple(each), float(median), float(low), float(high), designed)


def _source_travel_mm(
    state: OpticalState, errors: dict[int, ElementErrors], focal_length_mm: float
) -> tuple[float, float]:
    """How far the source may be moved in a build, towards the lenses (negative) and away: as far as
    errors of focal length call for, which grows with the focal length, and never into the glass."""
    span_mm = max(GAP_SEARCH_SPAN_MM, TRAVEL_SHARE * focal_length_mm)
    nominal_mm = state.elements[0].z - state.source_z
    off_mm = errors.get(SOURCE_INDEX, ElementErrors()).gap_mm
    nearest_mm = max(MIN_COMPENSATOR_GAP_MM, nominal_mm - span_mm)
    return min(nearest_mm - nominal_mm - off_mm, 0.0), span_mm - off_mm


def _best_blur_um(
    state: OpticalState,
    grid: FieldGrid,
    lights: list[AnyField],
    errors: dict[int, ElementErrors],
    focal_length_mm: float,
) -> float:
    """The widest RMS spot radius of a build once the source's distance is set for the least of it;
    infinite if some point's light does not get through, or the build cannot be made."""
    source = errors.get(SOURCE_INDEX, ElementErrors())
    moved = [moved_light(light, source) for light in lights]

    @cache  # the best one is asked for again
    def widest_um(change_mm: float) -> float:
        build = perturbed(state, with_gap_changed(errors, SOURCE_INDEX, change_mm))
        radii = [trace_spot(replace(build, fields=moved), light).rms_radius for light in moved]
        widest = 1000.0 * max(radii)
        return widest if all(map(math.isfinite, radii)) else math.inf

    def squared(change_mm: float) -> float:
        # The radius itself is V-shaped about the focus, where ``best_change_mm``, which fits
        # parabolas, stops far short of it; its square is a parabola
        return widest_um(change_mm) ** 2

    try:
        steps = object_steps_mm(replace(grid, lights=lights))
        best_mm = best_change_mm(
            squared, *_source_travel_mm(state, errors, focal_length_mm), *steps
        )
        return widest_um(best_mm)
    except ValueError:
        return math.inf
