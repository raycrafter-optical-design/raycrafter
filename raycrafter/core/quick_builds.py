"""The builds of the tolerance analysis for a search that compares many designs, in seconds (#593).

``tolerancing.evaluate_build`` takes seconds for a build with a field and five wavelengths: it
looks for each image's peak in a picture summed over a grid of rays, and moves the plane step by
step. A dozen designs of one search took 25 minutes. ``simulated_builds`` makes the SAME builds (the
same tolerances and random numbers, each one traced), but

- each light is traced at the few points of a quadrature (``build_model.FEW_RAYS``), which give the
  wavefront error of a smooth pupil as well as many rays do, or at ``MANY_RAYS`` if a rim cuts any;
- what moving the image plane adds to each wavefront is known from the rays
  (``build_model.imaging_model``), so all of them are traced once, where a few lights say that the
  plane belongs: over a millimetre that rule is a few thousandths of a wave off;
- the peak is found by a few Newton steps. A wavefront with an error over ``SCATTERED_WAVES`` (a
  Strehl ratio under about 0.3) is traced again with ``MANY_RAYS``, and its peak looked for around
  the middle first: few rays gave such images anything from 0 to 0.7.

Of twenty very different designs each build came out within 0.02 of the full analysis (most within
0.005) and the median within 0.004, ten to fifty times faster. Below 0.02 the two differ more: the full
analysis calls an image that it cannot resolve 0.

Where the analysis would set a gap at assembly, one is chosen by the same rule
(``tolerance_analyses._pick_gap``), and how far it goes in each build comes from what each error by
itself does to the wavefronts (``BuildModel.best_settings``).

With ``uses`` each wavelength has a focus of its own in every build, and the same builds are judged with
some wavelengths in one focus too (``wavelength_uses``, #636). It has no Qt code.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field, replace
from typing import Protocol

import numpy as np

from raycrafter.core.build_model import (
    FEW_RAYS,
    MANY_RAYS,
    SCATTERED_WAVES,
    BuildModel,
    imaging_model,
)
from raycrafter.core.gaps import air_gaps, touching_gap_mm
from raycrafter.core.perturbation import SOURCE_INDEX, ElementErrors, moved_light, perturbed
from raycrafter.core.state import AnyField, OpticalState
from raycrafter.core.tolerance_analyses import AUTO_PICK_GAIN, FOCAL_TERMS_FOR_PICK
from raycrafter.core.tolerance_terms import ErrorTerm, error_terms
from raycrafter.core.tolerances import compensator_gap_indices
from raycrafter.core.tolerancing import (
    AXIS_POINT,
    GAP_SEARCH_SPAN_MM,
    MIN_COMPENSATOR_GAP_MM,
    NO_STREHL,
    FieldGrid,
    best_change_mm,
    field_grid,
    object_steps_mm,
    object_travel_mm,
    with_gap_changed,
)
from raycrafter.core.wavelength_uses import Use, lights_of
from raycrafter.core.work_sharing import in_order

Coordinates = Sequence[tuple[int, str]]  # as those of ``BuildModel``


class Setter(Protocol):
    """Something set in every build (``scanner_setting.ScannerSetter``)."""

    def prepare(self, grid: FieldGrid) -> None: ...

    def __call__(self, errors: dict[int, ElementErrors]) -> dict[int, ElementErrors]: ...

    def unused(self) -> Setter: ...

    def notes(self) -> tuple[list[float], ...]: ...

    def add(self, notes: tuple[list[float], ...]) -> None: ...


@dataclass
class InUse:
    """Builds with some wavelengths in one focus.

    Attributes
    ----------
    strehl : ndarray [builds, points]
        The Strehl ratio at each point of the field, the lowest of the wavelengths.
    design : ndarray [points]
        That of the design without errors.
    focus_mm : float
        How far from the image plane the design's focus is for these wavelengths.
    """

    strehl: np.ndarray
    design: np.ndarray
    focus_mm: float


@dataclass
class Builds:
    """The builds of one design, so far.

    Attributes
    ----------
    grid : FieldGrid
        The fields and wavelengths each is judged at.
    strehl : ndarray
        The Strehl ratio by build and by light of the grid, once the focus is set: for each
        wavelength by itself if ``uses`` were asked for, else once for all.
    design_strehl : float
        The lowest of the design without errors.
    adjusted_gap : int or None
        The gap (its element's index) that is set in every build; None if only the focus is.
    in_use : dict
        What was asked for with ``uses``.
    """

    grid: FieldGrid
    strehl: np.ndarray
    design_strehl: float
    adjusted_gap: int | None
    in_use: dict[Use, InUse] = field(default_factory=dict)


@dataclass
class _Judging:
    """What the builds of one design have in common (``simulated_builds``)."""

    state: OpticalState
    grid: FieldGrid
    coordinates: Coordinates
    uses: Sequence[Use]
    setter: Setter | None = None


def _judged(
    judging: _Judging, build: dict[int, ElementErrors]
) -> tuple[np.ndarray, _InGroups | None]:
    """The Strehl ratios of one build, and those in each use if there are any."""
    grid, uses = judging.grid, judging.uses
    if not uses:
        return strehl_of_build(judging.state, grid, build), None
    found = _strehl_in_uses(judging.state, grid, build, uses)
    alone = [found.strehl[uses.index((each,))] for each in grid.wavelengths_nm]
    return np.concatenate(alone), found


def _judged_as_set(
    judging: _Judging, row: np.ndarray
) -> tuple[np.ndarray, _InGroups | None, tuple[list[float], ...]]:
    """``_judged`` of the errors in ``row``, once the setter has been used, and the setter's notes."""
    build = errors_of(judging.coordinates, row)
    if judging.setter is None:
        return *_judged(judging, build), ()
    setter = judging.setter.unused()
    return *_judged(judging, setter(build)), setter.notes()


def simulated_builds(
    state: OpticalState,
    wavelengths_nm: list[float],
    builds: int,
    batch: int,
    tell: Callable[[float, str], None],
    setter: Setter | None = None,
    along_y: bool = False,
    uses: Sequence[Use] = (),
) -> Iterator[Builds]:
    """The builds so far, after every ``batch`` of them and at the end (module docstring).

    Parameters
    ----------
    state : OpticalState
        The design, with its tolerances.
    wavelengths_nm : list of float
        Where each build is judged.
    builds : int
        How many.
    batch : int
        How many between two results.
    tell : callable
        Told the fraction done and what is being done before each build. It may raise.
    setter : Setter, optional
        What the user sets in each build beside the focus: it changes the build's errors.
    along_y : bool
        As for ``tolerancing.field_grid``.
    uses : sequence of tuple of float
        Wavelengths that share a focus (``wavelength_uses.uses_of``), each wavelength by itself among
        them; empty for one focus for all.

    Raises
    ------
    ValueError
        If the design cannot be toleranced.
    """
    tell(0.0, "The design as built")
    grid, terms, adjusted = prepared(state, wavelengths_nm, along_y)
    shimmed = (adjusted or 0, "gap_mm")
    coordinates: Coordinates = [(term.element_index, term.error) for term in terms]
    generator = np.random.default_rng(state.tolerances.seed)
    errors = generator.uniform(-1.0, 1.0, (builds, len(terms)))
    errors = errors * np.array([term.tolerance for term in terms])
    nothing = np.zeros((1, len(terms)))
    if adjusted is not None:
        try:
            model = imaging_model(state, grid, terms, [shimmed])
            coordinates = model.coordinates
            errors, nothing = (
                _with_gap_set(state, model, adjusted, np.column_stack([rows, np.zeros(len(rows))]))
                for rows in (errors, nothing)
            )
        except ValueError:  # an error keeps a field's light out: only the focus is set
            adjusted = None

    judging = _Judging(state, grid, coordinates, uses, setter)
    of_design, design = _judged(judging, errors_of(coordinates, nothing[0]))
    design_strehl = float(of_design.min())
    if setter is not None:
        setter.prepare(grid)
    strehl: list[np.ndarray] = []
    together: list[np.ndarray] = []  # by build, use and point
    results = in_order(_judged_as_set, judging, errors)
    for number in range(builds):
        tell(number / builds, f"build {number + 1} of {builds}")
        of_build, in_uses, notes = next(results)
        if setter is not None:
            setter.add(notes)
        strehl.append(of_build)
        if in_uses is not None:
            together.append(in_uses.strehl)
        if len(strehl) % batch == 0 or len(strehl) == builds:
            in_use = {}
            if design is not None:
                by_use = np.swapaxes(np.array(together), 0, 1)
                parts = zip(uses, by_use, design.strehl, design.focus_mm, strict=True)
                in_use = {use: InUse(each, own, float(mm)) for use, each, own, mm in parts}
            yield Builds(grid, np.array(strehl), design_strehl, adjusted, in_use)


def prepared(
    state: OpticalState, wavelengths_nm: list[float], along_y: bool = False
) -> tuple[FieldGrid, list[ErrorTerm], int | None]:
    """What the builds of a design need: where they are judged, the errors, and the gap that is set in each
    build (its element's index; None if only the focus is), which has no error of its own."""
    grid = field_grid(state, wavelengths_nm, along_y)
    terms = error_terms(state, [])
    adjusted = _picked_gap(state, grid, terms)
    if adjusted is not None:
        shimmed = (adjusted, "gap_mm")
        terms = [term for term in terms if (term.element_index, term.error) != shimmed]
    return grid, terms, adjusted


def worst_strehls(
    state: OpticalState,
    grid: FieldGrid,
    terms: Sequence[ErrorTerm],
    adjusted: int | None,
    errors: np.ndarray,
) -> np.ndarray:
    """The lowest Strehl ratio of builds with chosen errors: a row each, in the order of ``terms``. The focus,
    and the gap ``adjusted``, are set in each as in ``simulated_builds``."""
    coordinates: Coordinates = [(term.element_index, term.error) for term in terms]
    if adjusted is not None:
        try:
            model = imaging_model(state, grid, terms, [(adjusted, "gap_mm")])
            errors = _with_gap_set(
                state, model, adjusted, np.column_stack([errors, np.zeros(len(errors))])
            )
            coordinates = model.coordinates
        except ValueError:  # as there: only the focus is set
            pass
    judging = _Judging(state, grid, coordinates, ())
    return np.array([each[0].min() for each in in_order(_judged_as_set, judging, errors)])


def errors_of(coordinates: Coordinates, row: np.ndarray) -> dict[int, ElementErrors]:
    """One build's errors by element, as ``perturbation`` takes them."""
    by_element: dict[int, dict[str, float]] = {}
    for (element, error), value in zip(coordinates, row, strict=True):
        by_element.setdefault(element, {})[error] = float(value)
    return {element: ElementErrors(**values) for element, values in by_element.items()}


def strehl_of_build(
    state: OpticalState, grid: FieldGrid, errors: dict[int, ElementErrors]
) -> np.ndarray:
    """The Strehl ratio of every light of ``grid`` in one build, traced with few rays, the image
    plane where its worst light is best (or each point's own, ``FieldGrid.own_focus``); ``NO_STREHL``
    for all if it cannot be built or a field's light does not get through."""
    nothing = np.zeros((1, 0))
    try:
        build, grid, rays_of = _near_its_focus(state, grid, errors)
        model = imaging_model(build, grid, [], [], rays_of)
        strehl = model.strehl_of_lights(nothing)[0]
        travel_mm, waves = (each[0] for each in model.best_focus(nothing))
        poor = np.flatnonzero(waves > SCATTERED_WAVES)
        if len(poor) and grid.own_focus:  # each point has a plane of its own, not one for all
            finer = imaging_model(build, grid, [], [], MANY_RAYS)
            strehl[poor] = finer.strehl_of_lights(nothing)[0][poor]
        elif len(poor):
            build = replace(build, image_z=build.image_z + float(travel_mm))
            lights = replace(grid, lights=[grid.lights[number] for number in poor])
            strehl[poor] = imaging_model(build, lights, [], [], MANY_RAYS).strehl_as_it_is
    except ValueError:
        return np.full(len(grid.lights), NO_STREHL)
    return strehl


def _near_its_focus(
    state: OpticalState, grid: FieldGrid, errors: dict[int, ElementErrors]
) -> tuple[OpticalState, FieldGrid, tuple[int, int]]:
    """One build with its image plane near where all its lights are best, the lights as they enter it,
    and the rays that each needs."""
    source = errors.get(SOURCE_INDEX)
    if source is not None:
        grid = replace(grid, lights=[moved_light(light, source) for light in grid.lights])
    if grid.sets_object:
        errors = with_object_set(state, grid, errors)
    build = perturbed(state, errors)
    rough = imaging_model(build, replace(grid, lights=_few_lights(grid), own_focus=False), [], [])
    travel_mm = float(rough.best_focus(np.zeros((1, 0)))[0][0])
    if math.isfinite(travel_mm):
        build = replace(build, image_z=build.image_z + travel_mm)
    return build, grid, MANY_RAYS if rough.is_cut else FEW_RAYS


@dataclass
class _InGroups:
    """One build in several uses: the lowest Strehl ratio of the wavelengths by use and point, and how
    far from the design's image plane the focus is for each use."""

    strehl: np.ndarray
    focus_mm: np.ndarray


def _strehl_in_uses(
    state: OpticalState, grid: FieldGrid, errors: dict[int, ElementErrors], uses: Sequence[Use]
) -> _InGroups:
    """``strehl_of_build``, with one focus for the wavelengths of each use only (at each point by
    itself with ``FieldGrid.own_focus``; the focus given is then that of the first, on the axis)."""
    points = len(grid.points)
    strehl = np.full((len(uses), points), float(NO_STREHL))
    focus_mm = np.full(len(uses), np.nan)
    try:
        build, grid, rays_of = _near_its_focus(state, grid, errors)
        model = imaging_model(build, grid, [], [], rays_of)
        finer = None
        for count in sorted({len(use) for use in uses}):  # those of as many wavelengths at once
            rows = np.array([row for row, use in enumerate(uses) if len(use) == count])
            groups = np.array([lights_of(uses[row], grid.wavelengths_nm, points) for row in rows])
            if grid.own_focus:  # a group for each use and point, of its wavelengths
                groups = np.swapaxes(groups.reshape(len(rows), count, points), 1, 2)
                groups = groups.reshape(len(rows) * points, count)
            found, waves, travel = model.strehl_in_groups(groups)
            poor = np.flatnonzero(waves.max(axis=1) > SCATTERED_WAVES)
            if len(poor) and rays_of != MANY_RAYS:
                finer = finer or imaging_model(build, grid, [], [], MANY_RAYS)
                found[poor] = finer.strehl_in_groups(groups[poor])[0]
            if grid.own_focus:
                found = np.swapaxes(found.reshape(len(rows), points, count), 1, 2)
                travel = travel.reshape(len(rows), points)[:, AXIS_POINT]
            strehl[rows] = found.reshape(len(rows), count, points).min(axis=1)
            focus_mm[rows] = travel + build.image_z - state.image_z
    except ValueError:  # it cannot be built, or a field's light does not get through
        pass
    return _InGroups(strehl, focus_mm)


def _few_lights(grid: FieldGrid) -> list[AnyField]:
    """Every field at the first wavelength, and the axis at each."""
    first_nm = grid.lights[0].wavelength_nm
    return [
        light
        for number, light in enumerate(grid.lights)
        if number % len(grid.points) == 0 or light.wavelength_nm == first_nm
    ]


def with_object_set(
    state: OpticalState, grid: FieldGrid, errors: dict[int, ElementErrors]
) -> dict[int, ElementErrors]:
    """A build's errors with the object at its best distance, as ``tolerancing.evaluate_build`` puts it."""
    few = replace(grid, lights=_few_lights(grid))

    def merit(change_mm: float) -> float:
        build = perturbed(state, with_gap_changed(errors, SOURCE_INDEX, change_mm))
        return imaging_model(build, few, [], []).mean_square_as_it_is

    change_mm = best_change_mm(merit, *object_travel_mm(state, errors), *object_steps_mm(grid))
    return with_gap_changed(errors, SOURCE_INDEX, change_mm)


def _picked_gap(state: OpticalState, grid: FieldGrid, terms: Sequence[ErrorTerm]) -> int | None:
    """The gap that best takes up the costliest errors of focal length, if one is worth it."""
    chosen = compensator_gap_indices(state)
    if chosen and not grid.sets_object:
        return chosen[0]  # the design's own choice; one gap is set here
    focal = [term for term in terms if term.error == "focal_length_percent"]
    gaps = [index for index, gap in enumerate(air_gaps(state)[:-1]) if not gap.in_assembly]
    if grid.sets_object or not focal or not gaps or not state.tolerances.auto_pick_gap:
        return None
    try:
        model = imaging_model(state, grid, focal, [(gap, "gap_mm") for gap in gaps])
    except ValueError:
        return None

    def lowest(rows: np.ndarray) -> list[float]:
        judging = _Judging(state, grid, model.coordinates, ())
        return [float(each[0].min()) for each in in_order(_judged_as_set, judging, rows)]

    alone = np.zeros((2 * len(focal), len(model.coordinates)))
    for number, term in enumerate(focal):
        alone[2 * number : 2 * number + 2, number] = term.tolerance, -term.tolerance
    before = np.array(lowest(alone)).reshape(-1, 2).min(axis=1)
    costliest = np.argsort(before, kind="stable")[:FOCAL_TERMS_FOR_PICK]
    rows = np.concatenate([alone[2 * number : 2 * number + 2] for number in costliest])
    scores = [min(lowest(_with_gap_set(state, model, gap, rows))) for gap in gaps]
    nominal = lowest(0.0 * alone[:1])[0]
    best = int(np.argmax(scores))
    return (
        gaps[best] if scores[best] - min(float(before.min()), nominal) >= AUTO_PICK_GAIN else None
    )


def _with_gap_set(
    state: OpticalState, model: BuildModel, gap: int, errors: np.ndarray
) -> np.ndarray:
    """The errors with one gap set for the best image of each build, as far as it may go."""
    front, back = state.elements[gap], state.elements[gap + 1]
    room_mm = back.z - front.back_z - touching_gap_mm(front, back) - MIN_COMPENSATOR_GAP_MM
    column = model.coordinates.index((gap, "gap_mm"))
    errors = errors.copy()
    errors[:, column] = 0.0
    lowest = np.array([-min(GAP_SEARCH_SPAN_MM, max(room_mm, 0.0))])
    highest = np.array([GAP_SEARCH_SPAN_MM])
    errors[:, column] = model.best_settings(errors, [column], lowest, highest)[:, 0]
    return errors
