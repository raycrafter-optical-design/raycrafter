"""The light collection search (``collection_search``) for the search window (#593).

It has two forms: ``joined_form`` for the light of a guide, and ``joined_phantom_form`` for that of the
tissue phantom on the bench. ``run`` is the search from the values of either to a report. See
``search_adapter`` for what an adapter is. It has no Qt code.
"""

from __future__ import annotations

import json
import math
import os
import re
from collections.abc import Mapping
from dataclasses import replace
from functools import lru_cache
from typing import Any

import numpy as np

from raycrafter.core.back_aperture import back_aperture_index, clear_radius_mm
from raycrafter.core.cage_cubes import build as build_cube
from raycrafter.core.collection_bench_form import (
    GOES_IN,
    GUIDE_MM,
    GUIDE_NA,
    PAIR,
    TO_LENS,
    Bench,
    build_rows,
    into_guide_form,
    is_into_guide,
    phantom_form,
    source_of,
)
from raycrafter.core.collection_build_errors import GUIDE_ERRORS, errors_in_words, errors_of
from raycrafter.core.collection_builds import BUILDS, TRAVEL_MM
from raycrafter.core.collection_phantom import PhantomSource, starts_at
from raycrafter.core.collection_problem import Prepared, cube_inputs
from raycrafter.core.collection_results import (
    CollectionSearchResult,
    FoundDesign,
    design_state,
    finish,
)
from raycrafter.core.collection_scene import (
    ANY_CUBE,
    BEFORE_DETECTOR,
    CAGE_LENS_MM,
    DEFAULT_CLEARANCE_MM,
    OPEN_LENS_MM,
    REFLECTED,
    CageCube,
    CollectionScene,
    DetectorChoice,
    check_scene,
    cube_choices,
    into_guide,
    recipe_a,
)
from raycrafter.core.collection_scene import ceiling as ceiling_of
from raycrafter.core.collection_search import Candidate, search_collection
from raycrafter.core.collection_words import free_words, placing_lines
from raycrafter.core.detector_parts import DetectorPart, housing_profile_mm
from raycrafter.core.search_adapter import (
    News,
    Stop,
    Teller,
    part_of,
    preferred_of,
    suppliers_of,
    tie_groups,
)
from raycrafter.core.search_form import (
    FROM_NM,
    TO_NM,
    SearchForm,
    Values,
    wavelengths_of,
    with_follower,
    without_rows,
)
from raycrafter.core.search_forms import (
    COLOURS,
    FREE_SPACE,
    ONTO_DETECTOR,
    OWN_DETECTOR,
    PULSE,
    USUAL_CUBE,
    is_phantom,
    onto_detector_form,
)
from raycrafter.core.search_limits import BEHIND
from raycrafter.core.search_report import (
    FOUND,
    LIGHT_IN_A_MOUNT,
    LIGHT_INTO_THE_GUIDE,
    SIMPLE,
    Fact,
    FirstSize,
    Measure,
    ReportedDesign,
    SearchReport,
    SearchResult,
    drawing_of,
)
from raycrafter.core.search_sketch import (
    Sketch,
    SketchCube,
    add_space,
    onto_detector,
    pair_into_guide,
)
from raycrafter.core.state import OpticalState, detector_from_dict, state_from_dict
from raycrafter.core.strehl_adapter import lens_counts_shown, why_not_the_first
from raycrafter.lenscatalog.vendors import load_catalog
from raycrafter.optomech import load_part

USUAL_BEAM_MM = 20.0  # behind an objective, for the drawing where the bench does not say
NOT_TAKEN = ("coating", PULSE)  # rows that the search has no choice for
FIRST_TRY_KEY = "first try"
# In per cent of the light. The bench's error is the spread of a few runs, which agree by chance now
# and then: a figure counted on photons is never shown as having none
LEAST_ERROR_SHOWN = 0.1
WORST_SHOWN_PERCENT = 3.0  # of the builds, the rest stand at the scale's end
USUAL_CAGE = "30 mm cage"
ROOM_FOR_LENSES_MM = 150.0  # of the longest design to start with, beside the cubes
FOR_A_PAIR_MM = 100.0  # more for a 4f pair, whose light comes to a focus between the lenses
MOST_THREADS = 4
HARDLY_MORE_PERCENT = 1.0  # than the best: what a pair that was ruled out could still bring
MOST_ORDERS = 6  # of the lenses among the cubes, that the report lists with their best share
READ, BOUNDS, SEARCH, TUNE, CHECK = range(5)
STAGES = (
    "Read the lenses",
    "Work out what each lens can do at best",
    "Set the gaps of the likeliest",
    "Set the gaps of the best finely",
    "Check and build the best",
)
# About what share of the time each takes with one kind of cube, by the number of lenses. Four
# lenses have no bounds to work out
SHARES = {
    2: (0.07, 0.30, 0.05, 0.13, 0.45),
    3: (0.02, 0.08, 0.57, 0.08, 0.25),
    4: (0.01, 0.0, 0.79, 0.07, 0.13),
    5: (0.01, 0.0, 0.85, 0.04, 0.10),
}
SHARES_INTO_GUIDE = (0.06, 0.0, 0.34, 0.12, 0.48)
# With no cube between two lenses nearly every pair could be the best, so none is ruled out early
SHARES_OF_TWO_WITHOUT_CUBES = (0.05, 0.10, 0.52, 0.07, 0.26)
# How the engine's notes on a lens read here
GLASS_NOTE = re.compile(r"^(.+): no absorption data for .+; taken as clear$")
BENCH_NOTE = "The bench warns: "
ELEMENT = re.compile(r"\belement (\d+)\b")  # as the bench counts, which has the cubes among them


def joined_form() -> SearchForm:
    """The form for the light of a guide, with only the rows the search takes, and those for the limits
    of the simulated builds."""
    form = _form_without_builds()
    return replace(form, rows=(*form.rows, *build_rows(source="Guide", start=GUIDE_ERRORS)))


def _form_without_builds() -> SearchForm:
    form = without_rows(onto_detector_form(ceiling, sketch_of), *NOT_TAKEN)
    form = with_follower(form, "longest", usual_length_mm)

    def problem(values: Values) -> tuple[str, str]:
        row, why = form.problem(values)
        least_mm = least_length_mm(values)
        if not row and _needs_a_cube(values):
            return FREE_SPACE, "There is no cube: keep it free in front of the detector"
        if not row and values["longest"] <= least_mm:
            what = "The first distance, cubes" if TO_LENS in values else "Cubes"
            return "longest", f"{what} and housing alone take {least_mm:.0f} mm"
        if not row:
            try:
                check_scene(scene_of(values))
            except ValueError as refused:
                return "cubes" if "cube" in str(refused) else "source_mm", str(refused)
        return row, why

    def hints(values: Values) -> dict[str, str]:
        words = form.hints(values)
        taken = cubes_mm(values)
        if taken:
            ends = " to ".join(dict.fromkeys(f"{each:.0f}" for each in (taken[0], taken[-1])))
            cubes = "the cube takes" if values["cubes"] == 1 else "the cubes take"
            words["longest"] = f"from guide to detector; {cubes} {ends} mm of it"
        return words

    return replace(form, hints=hints, problem=problem)


def joined_phantom_form(now: Bench) -> SearchForm:
    """The form for the light of the tissue phantom and the objective on the user's bench, which
    ``now`` gives as it is by then."""
    form = phantom_form(_form_without_builds(), now)
    return replace(form, sketch=lambda values: sketch_of(values, now()))


def joined_into_guide_form(now: Bench) -> SearchForm:
    """The same for a light guide in place of the detector."""
    form = into_guide_form(joined_phantom_form(now), now)
    form = replace(form, sketch=lambda values: into_guide_sketch(values, now()))
    form = with_follower(form, "longest", usual_length_mm)

    def problem(values: Values) -> tuple[str, str]:
        row, why = form.problem(values)
        least_mm = least_length_mm(values)
        if not row and values["longest"] <= least_mm:
            return "longest", f"The distance to the first lens alone takes {least_mm:.0f} mm"
        return row, why

    return replace(form, problem=problem)


@lru_cache(maxsize=1)
def _guide_values() -> dict[str, float]:
    """What the form for a guide starts with in the rows that only a guide has."""
    start = onto_detector_form(ceiling, sketch_of).starting_values()
    return {key: start[key] for key in ("source_mm", "aperture", FROM_NM, TO_NM)}


def _needs_a_cube(values: Values) -> bool:
    """True if a space is to be kept free next to a cube, and there is none."""
    return values[FREE_SPACE] and values["free_where"] != BEFORE_DETECTOR and not values["cubes"]


def _free_of(values: Values) -> dict[str, Any]:
    """The space to keep free, as the scene has it."""
    if not values.get(FREE_SPACE):
        return {}
    where = values.get("free_where", BEFORE_DETECTOR)
    if where != BEFORE_DETECTOR and not values.get("cubes"):
        where = BEFORE_DETECTOR  # refused by the form, which is drawn all the same
    return {"free_space_mm": values["free_mm"], "free_space_at": where}


def detector_of(values: Values) -> DetectorChoice:
    """The detector that is chosen: a maker's, or the user's own."""
    if values["detector"] != OWN_DETECTOR:
        return DetectorChoice(values["detector"])
    return DetectorChoice(own=detector_from_dict(values[OWN_DETECTOR]))


def _part(scene: CollectionScene) -> DetectorPart:
    part = scene.detector.part
    assert part is not None  # every detector of the form has a housing
    return part


def scene_of(values: Values, source: PhantomSource | None = None) -> CollectionScene:
    """What the form asks for; ``source`` is the bench's light, which takes the place of a guide's
    where the form is that for a phantom."""
    if is_into_guide(values):
        assert source is not None
        return into_guide(
            source,
            values[GUIDE_MM],
            values[GUIDE_NA],
            values[GOES_IN] == PAIR,
            suppliers=suppliers_of(values),
            preferred_supplier=preferred_of(values),
            longest_mm=values["longest"],
            build_errors=errors_of(values),
            **_free_of(values),
        )
    values = {**_guide_values(), **values}
    scene = recipe_a(
        guide_diameter_mm=values["source_mm"],
        numerical_aperture=values["aperture"],
        cubes=values["cubes"],
        lenses=values["most_lenses"],
        cube=values["cube"],
        source=source,
        suppliers=suppliers_of(values),
        preferred_supplier=preferred_of(values),
        longest_mm=values["longest"],
        **_free_of(values),
    )
    if source is None:  # a phantom's light has a colour of its own
        scene = replace(
            scene,
            wavelengths_nm=wavelengths_of(values),
            build_errors=errors_of(values, GUIDE_ERRORS),
        )
    else:
        scene = replace(scene, build_errors=errors_of(values))
    return replace(scene, detector=detector_of(values))


def asked_scene(
    key: str, values: Values, bench: Mapping[str, Any] | None
) -> CollectionScene | None:
    """What a search for a collection path (``key``: which search) was asked for, from the values it was
    started with and the bench it began with (``state_to_dict`` data); None for any other search."""
    if key == ONTO_DETECTOR:
        return scene_of(values)
    if bench is None or not is_phantom(values):
        return None
    return scene_of(values, source_of(values, state_from_dict(dict(bench))))


def _sizes_of(values: Values) -> CollectionScene:
    """``scene_of``, for what depends on its sizes alone: at one wavelength, so that it is there
    too while the range that is being typed is the wrong way round."""
    return scene_of({**values, TO_NM: values.get(FROM_NM, _guide_values()[FROM_NM])})


def cubes_mm(values: Values) -> list[float]:
    """How much of the length the cubes take, for each choice of them, the least first; empty
    without cubes."""
    if not values.get("cubes"):
        return []
    scene = _sizes_of(values)
    return sorted(
        sum(_cube_mm(part) for part in each.parts if isinstance(part, CageCube))
        for each in cube_choices(scene)
    )


@lru_cache(maxsize=32)
def _cube_mm(cube: CageCube) -> float:
    last = build_cube(cube_inputs(cube))[-1]
    return float(last.z + last.thickness)


def usual_length_mm(values: Values) -> float:
    """The longest design to start with: the cubes and the distance from an objective to the first
    lens, and as much room for the lenses as always."""
    taken = cubes_mm(values)
    fixed_mm = values.get(TO_LENS, 0.0) + (taken[-1] if taken else 0.0)
    if values.get(GOES_IN) == PAIR:
        fixed_mm += FOR_A_PAIR_MM
    if values.get(FREE_SPACE):
        fixed_mm += values["free_mm"]
    return 10.0 * round((ROOM_FOR_LENSES_MM + fixed_mm) / 10.0)


def least_length_mm(values: Values) -> float:
    """What the cubes, the detector's housing and the air that is kept take, without a lens; with the
    distance from an objective to the first lens."""
    free_mm = values["free_mm"] if values.get(FREE_SPACE) else 0.0
    if is_into_guide(values):
        return values[TO_LENS] + max(DEFAULT_CLEARANCE_MM, free_mm)
    scene = _sizes_of(values)
    taken = cubes_mm(values)
    detector = _part(scene)
    first_mm = max(values.get(TO_LENS, 0.0), scene.clearance_mm)
    air_mm = first_mm + scene.clearance_mm * len(scene.parts)
    air_mm += max(0.0, free_mm - scene.clearance_mm)
    return (taken[0] if taken else 0.0) + detector.active_depth_mm + air_mm


def _beam_mm(bench: OpticalState | None) -> float:
    """How wide the light is behind the objective of a bench, for the drawing."""
    index = None if bench is None else back_aperture_index(bench)
    if bench is None or index is None:
        return USUAL_BEAM_MM
    return 2.0 * (clear_radius_mm(bench.elements[index]) or 0.5 * USUAL_BEAM_MM)


def sketch_of(values: Values, bench: OpticalState | None = None) -> Sketch:
    """The drawing beside the form, from the scene that the search is given: every place for a lens,
    every cube and the detector's housing, in the order the light meets them. ``bench``: whose
    objective the light comes from, for the form for a phantom."""
    scene = _sizes_of(values)
    way: list[SketchCube | None] = []
    for part in scene.parts:
        if isinstance(part, CageCube):
            name = "any cube" if part.part == ANY_CUBE else part.part
            turns = ", turns the light" if part.way == REFLECTED else ""
            half_mm = 0.5 * float(np.ptp(load_part(_drawn_cube(part)).extent_mm[0]))
            way.append(SketchCube(0.0, half_mm, name + turns))
        else:
            way.append(None)
    housed = _part(scene)
    width_mm = housed.diameter_mm if housed.diameter_mm is not None else housed.width_mm
    assert width_mm is not None
    cubes = [part for part in scene.parts if isinstance(part, CageCube)]
    cage = load_part(_drawn_cube(cubes[0])).cage if cubes else USUAL_CAGE
    from_objective = is_phantom(values)
    return onto_detector(
        _beam_mm(bench) if from_objective else values["source_mm"],
        _guide_values()["aperture"] if from_objective else values["aperture"],
        way,
        0.5 * CAGE_LENS_MM[cage],
        width_mm,
        housing_profile_mm(housed),
        ("objective" if from_objective else "light guide", housed.part_number),
        first_lens=(values[TO_LENS], 0.5 * OPEN_LENS_MM) if from_objective else None,
        free=(scene.free_space_at, scene.free_space_mm) if scene.free_space_mm else None,
    )


def into_guide_sketch(values: Values, bench: OpticalState) -> Sketch:
    """``sketch_of`` for the form for a light guide."""
    names = ("objective", "light guide")
    beam_mm, first_mm = _beam_mm(bench), values[TO_LENS]
    free = (BEFORE_DETECTOR, values["free_mm"]) if values[FREE_SPACE] else None
    if values[GOES_IN] == PAIR:
        drawn = pair_into_guide(beam_mm, first_mm, 0.5 * OPEN_LENS_MM, values[GUIDE_MM], names)
        if free is not None:
            add_space(drawn, BEHIND, free[1], drawn.planes[-1].z)
        return drawn
    lens = first_mm, 0.5 * OPEN_LENS_MM
    guide_mm = values[GUIDE_MM]
    return onto_detector(
        beam_mm, 0.0, [None], lens[1], guide_mm, None, names, first_lens=lens, free=free
    )


def _drawn_cube(cube: CageCube) -> str:
    """The part whose size a cube is drawn with: any one of the usual cage where all are tried."""
    return USUAL_CUBE if cube.part == ANY_CUBE else cube.part


def ceiling(values: Values) -> float | None:
    """The most of the light (0 to 1) that any lenses could bring to the detector; None behind an
    objective, where the search itself has to count it."""
    if is_phantom(values):
        return None
    return _ceiling(
        values["source_mm"],
        values["aperture"],
        json.dumps({key: values[key] for key in ("detector", OWN_DETECTOR)}),
    )


@lru_cache(maxsize=64)  # it is asked for at each letter that is typed
def _ceiling(source_mm: float, aperture: float, detector: str) -> float:
    """``ceiling``, with the values of the detector as JSON, which the cache can tell apart."""
    scene = recipe_a(source_mm, aperture, cubes=0)
    return ceiling_of(replace(scene, detector=detector_of(json.loads(detector))))


# ------------------------------------------------------------------- the progress


def _shares(scene: CollectionScene) -> tuple[float, ...]:
    """About what share of the time each stage takes with one choice of cubes."""
    if scene.detector.numerical_aperture is not None:
        return SHARES_INTO_GUIDE
    if len(scene.slots) == 2 and not any(isinstance(part, CageCube) for part in scene.parts):
        return SHARES_OF_TWO_WITHOUT_CUBES
    return SHARES[len(scene.slots)]


class _Progress:
    """Turns the engine's progress, a share of its own bar and a sentence, into the window's."""

    def __init__(self, scene: CollectionScene, news: News) -> None:
        self.scene = scene
        self.scenes = len(cube_choices(scene))
        self.shares = _shares(scene)  # with one choice of cubes
        shares = list(self.shares)
        for stage in (READ, BOUNDS, SEARCH):  # done anew for each choice of cubes
            shares[stage] *= self.scenes
        self.teller = Teller(STAGES, tuple(shares), news)

    def search(self, fraction: float, text: str) -> None:
        """What the search calls."""
        text, _, cubes = text.partition(" (")
        number = min(int(fraction * self.scenes + 1e-9), self.scenes - 1)
        within = fraction * self.scenes - number  # of this choice of cubes
        where = f"with {cubes.removesuffix(')')}" if cubes else ""
        if text.startswith("Reading"):
            stage, part, doing = READ, 0.0, where
        elif text.startswith("Working out"):
            stage, part, doing = BOUNDS, within / 0.25, where
        else:
            tried = text.split(",")[0] if " tried" in text else "looking up every middle lens"
            stage, part = SEARCH, (within - 0.25) / 0.75
            doing = " ".join(words for words in (tried, where) if words)
        # The first stages come round again for each choice of cubes; the bar only goes on
        shares = self.shares
        gone = number * sum(shares[: SEARCH + 1]) + sum(shares[:stage])
        gone += min(max(part, 0.0), 1.0) * shares[stage]
        self.teller.tell_gone(stage, gone, doing, can_finish=self.teller.best is not None)

    def finish(self, fraction: float, text: str) -> None:
        """What the tuning and the check of the leaders call."""
        if text.startswith("Tuning"):
            self.teller.tell(TUNE, 0.0)
        else:
            self.teller.tell(CHECK, (fraction - 0.2) / 0.8)

    def better(self, prepared: Prepared, candidate: Candidate) -> None:
        """The search has a new best design."""
        chosen, gaps = np.array(candidate.chosen), np.array(candidate.gaps)
        rows = [prepared.rows[row] for row in chosen]
        self.teller.best = ReportedDesign(
            key="best",
            kind=FOUND,
            parts=tuple(part_of(row.part_number, row.turned, None) for row in rows),
            value=100.0 * candidate.score,
            low=None,
            high=None,
            drawing=drawing_of(design_state(prepared, chosen, gaps)),
        )
        self.teller.measure = _measure(100.0, None, prepared.scene)


def run(values: Values, news: News, stop: Stop, bench: OpticalState | None = None) -> SearchResult:
    """Search with the values of the form (see ``search_adapter``), and with the ``bench`` whose
    phantom the light comes from, for the values of the form for a phantom.

    Raises
    ------
    ValueError
        If the values make no sense together, with the reason.
    """
    if is_phantom(values) and bench is None:
        raise ValueError("The light of a tissue phantom needs the bench it is on")
    source = source_of(values, bench) if is_phantom(values) and bench is not None else None
    scene = scene_of(values, source)
    check_scene(scene)
    threads = max(1, min(MOST_THREADS, (os.cpu_count() or 2) // 2))  # the window needs one too
    progress = _Progress(scene, news)
    form = joined_form()
    if bench is not None and source is not None:
        of_values = joined_into_guide_form if is_into_guide(values) else joined_phantom_form
        form = of_values(lambda: bench)
    asked = form.asked({**form.starting_values(), **values})
    try:
        outcome = search_collection(
            scene, progress.search, stop, threads, on_better=progress.better
        )
    except ValueError as why:  # it makes sense, but there is no lens to try
        return SearchResult(_no_lens(asked, scene, str(why)), {})
    return report_of(asked, finish(outcome, progress.finish, threads=threads))


# --------------------------------------------------------------------- the report


def report_of(asked: str, result: CollectionSearchResult) -> SearchResult:
    """The search's result as the window shows it."""
    if not result.designs:
        return SearchResult(_nothing(asked, result), {})
    groups = tie_groups([design.rank for design in result.designs])
    benches: dict[str, OpticalState] = {}
    found = []
    for number, (design, group) in enumerate(zip(result.designs, groups, strict=True), start=1):
        key = f"found {number}"
        found.append(reported(design, key, FOUND, group, result.scene, result.ceiling))
        assert design.state is not None
        benches[key] = design.state
    beside: tuple[ReportedDesign, ...] = ()
    first = result.first_try
    if first is not None and not result.first_try_is_listed:
        assert first.state is not None
        scene, ceiling = result.scene, result.ceiling
        title = "A sensible first try"
        tried = reported(first, FIRST_TRY_KEY, SIMPLE, 0, scene, ceiling, title)
        longest_mm = result.scene.longest_mm
        if longest_mm is not None and first.length_mm > longest_mm + 0.5:
            longer = f"It is longer than the {longest_mm:g} mm you allow."
            tried = replace(tried, notes=(longer, *tried.notes))
        beside = (tried,)
        benches[FIRST_TRY_KEY] = first.state
    has_ties = len(set(groups)) < len(groups)
    figures = [100.0 * design.score_range[0] for design in result.designs]
    # The scale has room for all but the few worst builds of every design
    figures += [
        100.0 * float(np.percentile(design.builds.as_placed, WORST_SHOWN_PERCENT))
        for design in result.designs
        if design.builds is not None
    ]
    report = SearchReport(
        asked=asked,
        measure=_measure(min(figures), 100.0 * result.ceiling, result.scene),
        designs=tuple(found),
        beside=beside,
        lens_counts=lens_counts_shown(result.by_lens_count, found, list(beside)),
        first_sizes=tuple(
            FirstSize(row.size, found[row.position - 1].key if row.position else "")
            for row in result.by_first_lens_size
        ),
        summary=" ".join(
            words
            for words in (
                result.lens_count_advice
                and result.lens_count_advice + why_not_the_first(result, found),
                result.first_lens_advice,
            )
            if words
        ),
        range_words=(
            "Depending on the coatings, and on chance"
            if result.scene.from_objective
            else "Depending on the coatings"
        ),
        order_words=(
            "Shares of the light that the objective collects. " * result.scene.from_objective
            + "Equally good designs are in order of what nine builds in ten reach." * has_ties
            + f" In the builds each part is off by up to: {_errors_words(result.scene)}."
        ).strip(),
        searched=_searched(result),
        left_out=_left_out(result),
        stopped=result.outcome.stopped,
    )
    return SearchResult(report, benches)


def _measure(lowest: float, ceiling_percent: float | None, scene: CollectionScene) -> Measure:
    """The share of the light that lands, in per cent."""
    whose = "the light that the objective collects" if scene.from_objective else "the guide's light"
    return Measure(
        name=LIGHT_IN_A_MOUNT
        if scene.detector.numerical_aperture is None
        else LIGHT_INTO_THE_GUIDE,
        explanation=(
            f"Share of {whose}, less what glass and coatings lose; light outside a lens's "
            "stated clear aperture is not counted, as a mount may block it. Every lens is taken as "
            "perfectly centred in the first figure"
        ),
        lowest=max(0.0, min(50.0, 10.0 * math.floor(lowest / 10.0))),
        highest=100.0,
        decimals=0,
        unit=" %",
        mark=ceiling_percent,
        mark_name=f"the most that fits, by the {_target(scene)}'s size and angles",
    )


def reported(
    design: FoundDesign,
    key: str,
    kind: str,
    group: int,
    scene: CollectionScene,
    ceiling: float,
    title: str = "",
) -> ReportedDesign:
    """One design, for what was asked (``scene``) and the most light that can arrive there."""
    assert design.state is not None
    behind = [design.gaps_mm[2 * slot + 1] for slot in range(len(design.lenses) - 1)]
    low, high = design.score_range
    return ReportedDesign(
        key=key,
        kind=kind,
        parts=tuple(
            part_of(part, turned, gap)
            for part, turned, gap in zip(
                design.lenses, design.turned, [*behind, design.gaps_mm[-1]], strict=True
            )
        ),
        value=100.0 * design.score,
        low=100.0 * low,
        high=100.0 * high,
        drawing=drawing_of(design.state),
        tie_group=group,
        facts=_facts(design, scene, ceiling),
        adjustments_known=False,
        notes=tuple(_note(each, _lens_numbers(design)) for each in design.notes),
        title=title,
        in_builds=None if design.builds is None else 100.0 * design.builds.at_least,
        builds=()
        if design.builds is None
        else tuple(round(100.0 * float(each), 1) for each in design.builds.as_placed),
    )


def _facts(design: FoundDesign, scene: CollectionScene, ceiling: float) -> tuple[Fact, ...]:
    whole = design.checked if math.isfinite(design.checked) else design.whole_glass_score
    facts = [
        Fact(
            "As the bench shows it",
            f"{100.0 * whole:.1f} %",
            "with mounts that block no light: Light delivered on the bench says this one",
        ),
        Fact(
            "Of what is possible",
            f"{100.0 * design.score / ceiling:.0f} %",
            f"{100.0 * ceiling:.0f} % fits at best, by the {_target(scene)}'s size and angles",
        ),
        Fact(
            "Length",
            f"{design.length_mm:.0f} mm",
            f"{scene.source_name} to {_target(scene)}",
        ),
    ]
    if math.isfinite(design.centre_score):
        facts[:0] = [
            Fact("Centre of the field", f"{100.0 * design.centre_score:.0f} %"),
            Fact(
                "Edge of the field",
                f"{100.0 * design.edge_score:.0f} %",
                "of what the objective collects from there",
            ),
        ]
        facts.insert(2, _into_first(design))
        if math.isfinite(design.checked_error):
            error = max(100.0 * design.checked_error, LEAST_ERROR_SHOWN)
            facts[3] = Fact(
                facts[3].name,
                f"{100.0 * whole:.1f} \u00b1 {error:.1f} %",
                "by chance, with other photons; with mounts that block no light",
            )
    if design.cubes:
        facts.append(Fact("Cage cube", ", ".join(design.cubes), "the first turns the light"))
    first, *between, last = design.gaps_mm
    source = scene.source
    facts.append(
        Fact(
            f"{scene.source_name.capitalize()} to first lens",
            f"{first:.1f} mm",
            f"from its {starts_at(source)}" if isinstance(source, PhantomSource) else "",
        )
    )
    if scene.detector.numerical_aperture is None:
        facts.append(Fact("Last lens to detector", f"{last:.1f} mm", "to its active area"))
    else:
        where = "the image of the back aperture" if scene.images_back else ""
        facts.append(Fact("Last lens to light guide", f"{last:.1f} mm", where))
    spacers = (design.scene or scene).spacers
    for number, cubes in enumerate(spacers, start=1):
        behind, before = between[2 * number - 2 : 2 * number]
        if cubes:
            facts.append(Fact(f"Lens {number} to the cube", f"{behind:.1f} mm"))
            facts.append(Fact(f"The cube to lens {number + 1}", f"{before:.1f} mm"))
        else:
            facts.append(Fact(f"Lens {number} to lens {number + 1}", f"{behind + before:.1f} mm"))
    if design.builds is not None:
        facts[:0] = [
            Fact(
                "Nine builds in ten reach",
                f"{100.0 * design.builds.at_least:.0f} %",
                errors_in_words(design.builds.errors, _target(scene), scene.source_name),
            ),
            Fact(
                f"Adjusting {_target(scene)} x/y/z",
                f"{100.0 * design.builds.adjusted_at_least:.0f} %",
                f"nine in ten, slid along x, y and z for most light, up to {TRAVEL_MM:g} mm",
            ),
        ]
    return tuple(facts)


def _errors_words(scene: CollectionScene) -> str:
    return errors_in_words(scene.build_errors, _target(scene), scene.source_name)


def _target(scene: CollectionScene) -> str:
    """What the light goes to, in words."""
    return "detector" if scene.detector.numerical_aperture is None else "light guide"


def _into_first(design: FoundDesign) -> Fact:
    """How much of the light gets into the first lens: the rest is what a wider one would catch."""
    entry = load_catalog().get(design.lenses[0])  # the user's own lens may be in no catalogue
    wide = "" if entry is None else f"it is {entry.outer_diameter_mm:g} mm wide: "
    return Fact(
        "Into the first lens",
        f"{100.0 * design.into_first_lens:.0f} %",
        f"{wide}the rest passes beside its clear aperture",
    )


def _lens_numbers(design: FoundDesign) -> dict[int, int]:
    """Which lens, counted from 1, each lens on the bench is, by its place among the elements."""
    assert design.state is not None
    lenses = [
        place
        for place, each in enumerate(design.state.elements)
        if getattr(each, "part_number", None) in design.lenses
    ]
    return {place: number for number, place in enumerate(lenses, start=1)}


def _note(text: str, lens_numbers: Mapping[int, int]) -> str:
    """One of the engine's notes on a design, in the window's words. ``lens_numbers``: see
    ``_lens_numbers``."""
    text = ELEMENT.sub(
        lambda found: f"lens {lens_numbers.get(int(found[1]), found[1])}",
        text,
    )
    glass = GLASS_NOTE.match(text)
    if glass is not None:
        return f"How much the glass of {glass[1]} absorbs is not known: it is taken as clear."
    if text.startswith(BENCH_NOTE):
        return f"{text.removeprefix(BENCH_NOTE)}. This also counts light that misses the detector."
    return f"{text}."


# ------------------------------------------------------ what was searched, or in the way


def _searched(result: CollectionSearchResult) -> tuple[str, ...]:
    outcome, scene = result.outcome, result.scene
    lines = []
    if outcome.prepared:
        slot_rows = outcome.prepared[0].slot_rows
        first, last = len(slot_rows[0]), len(slot_rows[-1])
        makers = " and ".join(scene.suppliers or ())
        places = (
            f"{first:,} lenses of {makers} for each place"
            if first == last
            else f"{first:,} lenses of {makers} in front of the first cube and {last:,} behind it"
        )
        lines.append(f"{places}, each way round counted.")
    if any(isinstance(part, CageCube) for part in scene.parts) and outcome.prepared:
        tried = [_cubes_of(each.scene) for each in outcome.prepared]
        lines.append(f"With {'; '.join(dict.fromkeys(tried))}.")
    orders = placing_lines(outcome)[:MOST_ORDERS]
    if len(orders) > 1:
        lines.append(f"Best of each order: {'; '.join(orders)}.")
    left = 100.0 * min(outcome.highest_bound_left, 1.0)
    best = 100.0 * max((design.ranking for design in result.designs), default=0.0)
    if scene.detector.numerical_aperture is not None:
        lines.append(result.statement)
    elif result.complete and left <= best + HARDLY_MORE_PERCENT:
        looked_at = ""
        if outcome.looked_up:
            looked_at = (
                f", {outcome.looked_up:,} only at a few, as they were far behind there (a rule of "
                "thumb: one of them may still belong here)"
            )
        compared = "less than the best here" if left <= best else "hardly more than the best here"
        lines.append(
            f"All {outcome.combinations:,} pairs: {outcome.tried:,} at many gaps{looked_at}; each of the "
            f"others can bring at most {left:.0f} %, {compared}."
        )
    else:
        lines.append(result.statement)
    if result.designs:
        lines.append(
            f"Each design was built {BUILDS} times on the computer, every part off its place by up to: "
            f"{_errors_words(scene)}."
        )
    if result.ceiling < 1.0:
        lines.append(_ceiling_words(result))
    if result.designs:
        lines.append(
            "The designs here were checked on the bench, with other photons and more of them. Designs "
            "closer than their statistical errors are about the same."
            if scene.from_objective
            else "The designs here were checked with RayCrafter's full calculation."
        )
    return tuple(lines)


def _ceiling_words(result: CollectionSearchResult) -> str:
    """Where the most that any lenses could do comes from (``collection_scene.ceiling``)."""
    target = _target(result.scene)
    return (
        f"The dotted line, {100.0 * result.ceiling:.0f} %, is no lens's result, real or ideal. Lenses make "
        f"light narrower only by making it steeper (size times angle is kept, the \u00e9tendue), so no more "
        f"than that fits on the {target}'s width within the angles that it takes. What glass and "
        "coatings lose comes on top."
    )


def _cubes_of(scene: CollectionScene) -> str:
    return " and ".join(part.part for part in scene.parts if isinstance(part, CageCube))


def _left_out(result: CollectionSearchResult) -> tuple[str, ...]:
    lines = []
    for prepared in result.outcome.prepared[:1]:
        places = [("", prepared.left_out[0])]
        if prepared.left_out[0] != prepared.left_out[-1]:
            places = [
                ("In front of the first cube, ", prepared.left_out[0]),
                ("Behind it, ", prepared.left_out[-1]),
            ]
        lines += [
            f"{where}{count:,} lenses: {why}."
            for where, left in places
            for why, count in left.items()
        ]
    lines.append(
        f"Lens mounts: glass is only kept {result.scene.clearance_mm:g} mm from everything else."
        + (f" {free_words(result.scene)}" if result.scene.free_space_mm else "")
    )
    if result.scene.from_objective:
        lines.append(
            "A dichroic between objective and first lens: neither its edge nor its losses."
        )
    if result.scene.detector.numerical_aperture is not None:
        lines.append("What the light guide's face reflects, and what is lost along it.")
    lines.append(
        "In the simulated builds: windows and the walls of cubes off their places, a tilted "
        f"{result.scene.source_name} or {_target(result.scene)}."
    )
    return tuple(lines)


def _no_lens(asked: str, scene: CollectionScene, why: str = "") -> SearchReport:
    """The report when there is no lens that can be used; ``why`` is the engine's reason."""
    if "behind the objective" in why:
        nearer = SearchReport(asked, _measure(100.0, None, scene), (), why_nothing=f"{why}.")
        return replace(nearer, try_instead=((TO_LENS, "Put the first lens further away."),))
    # A phantom has the one colour of its light, which no row asks for
    advice = (
        []
        if scene.from_objective
        else [(COLOURS, "Ask for other wavelengths, or a shorter range.")]
    )
    if len(scene.suppliers or ()) < 2:
        advice.append(("makers", "Take the lenses of both makers."))
    return SearchReport(
        asked,
        _measure(100.0, None, scene),
        (),
        why_nothing=(
            f"No lens of {' or '.join(scene.suppliers or ())} fits here and is made for "
            "these colours."
        ),
        try_instead=tuple(advice),
    )


def _nothing(asked: str, result: CollectionSearchResult) -> SearchReport:
    """The report when there is no design: why, and which values would help."""
    stopped = result.outcome.stopped
    nothing = SearchReport(asked, _measure(100.0, None, result.scene), (), stopped=stopped)
    if stopped:
        return replace(nothing, why_nothing="You ended the search before it had found a design.")
    longest_mm = result.scene.longest_mm
    advice = [("longest", "Allow a longer design.")]
    if any(isinstance(part, CageCube) for part in result.scene.parts):
        advice.append(("cubes", "Ask for fewer cage cubes, or a smaller one."))
    if result.scene.free_space_mm:
        advice.append((FREE_SPACE, "Keep a shorter space free, or one in another place."))
    if len(result.scene.suppliers or ()) < 2:
        advice.append(("makers", "Take the lenses of both makers."))
    return replace(
        nothing,
        why_nothing=(
            f"No lenses bring light onto a {_target(result.scene)} {longest_mm:g} mm or less away."
        ),
        try_instead=tuple(advice),
        searched=(result.statement,),
    )
