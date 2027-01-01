"""The search for one to three catalogue lenses that image an object at a magnification (#618).

As the search for a tube lens (``tube_lens_search``, whose parts it uses), it goes in steps, each
slower and nearer the truth:

1. every lens and every pair, with the gap at several lengths, by the fast code (``imaging_task``). The
   magnification is held: it says where the object and the image are;
2. the best that are truly different, as ordinary benches with object points
   (``with_object_points``), measured by RayCrafter's own analyses;
3. the quality as built, from the tolerance analysis's simulated builds, which is what the designs
   are ranked by;
4. what to make adjustable in those that are listed.

The chief rays go through the middle of the first lens, as those of every object point in RayCrafter
do (``state_fields.ObjectPoint``): there is no separate stop. It has no Qt code.
"""

from __future__ import annotations

import math
import time
from collections import Counter
from collections.abc import Callable
from dataclasses import replace

from raycrafter.core.adjustments import AdjustmentAdvice, advice_sentence
from raycrafter.core.fast_trace import PointLight
from raycrafter.core.imaging_request import MOST_LENSES, ImagingRequest, checked_imaging
from raycrafter.core.imaging_task import (
    GAP_SHARES,
    REFINED,
    ImagingTask,
    _all_pairs,
    refined,
)
from raycrafter.core.imaging_triples import grown_triples
from raycrafter.core.lens_search import (
    NOT_ALLOWED,
    Coverage,
    Found,
    _all_single,
    _each_once,
    _merged,
)
from raycrafter.core.lens_shapes import LensShapeTable, lens_shape_table
from raycrafter.core.oriented_lenses import OrientedLenses
from raycrafter.core.search_finish import (
    AdviceFor,
    BestSoFar,
    StepShares,
    advise_designs,
    compare_lens_counts,
    step_shares,
)
from raycrafter.core.search_limits import (
    each_place,
    limit_sentences,
    space_and_pulse,
    task_limits,
    why_over_limits,
)
from raycrafter.core.searched_design import (
    AsBuilt,
    DesignMeasures,
    Stopped,
    build_design,
    measure,
    refocus,
    reported_fields,
)
from raycrafter.core.state import ObjectPoint, OpticalState
from raycrafter.core.tube_lens_result import (
    FOUND,
    FoundDesign,
    TubeLensResult,
    coverage_sentence,
    give_ranks,
    left_out_sentence,
    tie_sentence,
    tolerance_sentence,
)
from raycrafter.core.tube_lens_search import (
    BEST_OF_EACH_COUNT,
    MEASURED_PER_DESIGN,
    SAME_DIAMETER_MM,
    Progress,
    Stop,
    _add_as_built,
    _apply_preference,
    _Candidate,
    _candidates,
    _designs_to_build,
    _first_with_each_count,
    _lenses_for,
    _name,
    _promise,
    _promise_measured,
    _truly_different,
    _wholly_of,
    advice_for_image,
    refuse_unknown_parts,
    with_coated,
)
from raycrafter.core.work_sharing import between_cores
from raycrafter.lenscatalog.catalog import LensCatalog
from raycrafter.lenscatalog.vendors import load_catalog

NAMES = {1: "One lens", 2: "Two lenses", 3: "Three lenses"}  # how progress begins
CLEARANCE_MM = 1.0  # between two lenses; RayCrafter's check allows a tenth less
STAGE_WEIGHTS = {1: 0.02, 2: 0.98, 3: 2.0}
FIELD_DEG = 1.0  # not used for tracing: above 0 where the object has a width (``reported_fields``)


def imaging_light(request: ImagingRequest) -> PointLight:
    """The light of the object's middle, of a point half way to its edge and of one at its edge."""
    return PointLight(
        semi_diameter_mm=1.0,
        field_deg=FIELD_DEG if request.object_mm > 0.0 else 0.0,
        wavelengths_nm=request.wavelengths_nm,
        colours_together=True,
        numerical_aperture=request.numerical_aperture,
        object_half_mm=0.5 * request.object_mm,
    )


def with_object_points(state: OpticalState, light: PointLight) -> OpticalState:
    """The bench with points of the object at its source plane in place of its beams: at the places
    ``reported_fields`` and at every wavelength, in the order ``measure`` expects. Changed in
    place. The points are below the axis, so that the image is above it."""
    state.fields = [
        ObjectPoint(
            height_y_mm=-share * light.object_half_mm + 0.0,
            numerical_aperture=light.numerical_aperture,
            wavelength_nm=float(wavelength),
        )
        for share in reported_fields(light)
        for wavelength in light.wavelengths_nm
    ]
    state.selected_field_index = light.reference
    return state


def imaging_task(request: ImagingRequest, lenses: OrientedLenses) -> ImagingTask:
    """What the fast code is to look for among ``lenses``. The request is checked."""
    return ImagingTask(
        lenses=lenses,
        light=imaging_light(request),
        focal_length_mm=math.nan,
        focal_tolerance=math.nan,
        pupil_distance_mm=math.nan,
        longest_mm=request.longest_mm,
        least_room_behind_mm=request.least_room_image_mm,
        limits=task_limits(request, lenses),
        magnification=request.magnification,
        least_room_object_mm=request.least_room_object_mm,
    )


def search_imaging(
    task: ImagingTask, lens_count: int, progress: Progress, stop: Stop
) -> tuple[Found, Coverage]:
    """The best combinations of one to three lenses for a task, as ``lens_search.search``."""
    parts = []
    for one in each_place(task, lens_count):
        assert isinstance(one, ImagingTask)
        count = len(one.lenses)
        coverage = Coverage(lens_count, count, count**lens_count)
        if lens_count == 1:
            candidates = _all_single(one, coverage)
            combination, gaps_mm, _score = candidates.best(count, 1)
        elif lens_count == 3:
            # Without the limits: a pair that breaks one may keep it as a triple
            if not one.pairs:
                found = _all_pairs(
                    replace(one, limits=None),
                    Coverage(2, count, count**2),
                    lambda share, _text: progress(0.3 * share, "Three lenses: adding to pairs"),
                    stop,
                )
                one.pairs.append(found)
            pairs = one.pairs[0]
            combination, gaps_mm = grown_triples(
                one, pairs, coverage, lambda share, text: progress(0.3 + 0.7 * share, text), stop
            )
        else:
            candidates = _all_pairs(one, coverage, progress, stop)
            if one.limits is None:
                one.pairs.append(candidates)
            combination, gaps_mm, score = candidates.best(REFINED, 2)
            usable = score < NOT_ALLOWED
            combination, gaps_mm = combination[usable], gaps_mm[usable]
            progress(0.8, "Two lenses: moving the gaps of the best")
            gaps_mm = refined(one, combination, gaps_mm, stop)
            coverage.refined = len(combination)
        traced, merit = one.trace(combination, gaps_mm)
        parts.append((_each_once(one, combination, gaps_mm, merit, traced), coverage))
    progress(1.0, f"{NAMES[lens_count]}: done")
    return _merged(parts)


def shares_of(request: ImagingRequest) -> StepShares:
    """About what share of the time each step takes."""
    return step_shares(request, built=0.6, searched=0.6, weights=STAGE_WEIGHTS, adjust=0.3)


def _measured(
    candidate: _Candidate,
    object_distance_mm: float,
    request: ImagingRequest,
    catalog: LensCatalog,
) -> FoundDesign:
    """A candidate as a design, measured by RayCrafter's analyses at its best image plane.

    Raises
    ------
    ValueError
        If RayCrafter cannot place the lenses like this.
    """
    light = imaging_light(request)
    state = build_design(
        catalog,
        candidate.parts,
        candidate.gaps_mm,
        object_distance_mm,
        light,
        candidate.focus_mm,
    )
    with_object_points(state, light)
    refocus(state, light)
    measures = measure(state, light, catalog)
    return FoundDesign(
        kind=FOUND,
        name=_name(candidate.parts),
        parts=candidate.parts,
        part_focal_lengths_mm=candidate.part_focal_lengths_mm,
        coatings=candidate.coatings,
        gaps_mm=candidate.gaps_mm,
        pupil_distance_mm=object_distance_mm,
        suppliers=sorted({part.vendor for part in candidate.parts}),
        merit_waves=candidate.merit_waves,
        spherical_sizes_waves=candidate.spherical_sizes_waves,
        measures=measures,
        notes=[*candidate.any_coating_notes, *_notes_on(candidate, measures)],
        space_and_pulse=space_and_pulse(state, request),
        all_coated=candidate.all_coated,
        state=state,
    )


def _notes_on(candidate: _Candidate, measures: DesignMeasures) -> list[str]:
    """What to know of a design beyond its numbers."""
    notes = []
    if measures.lateral_colour_um > measures.airy_radius_um:
        notes.append(
            f"The wavelengths land {measures.lateral_colour_um:.1f} um apart at the edge of the "
            f"image, more than the Airy radius ({measures.airy_radius_um:.1f} um): the Strehl "
            "ratios, of one wavelength at a time, do not show that"
        )
    diameters = sorted(shape.outer_diameter_mm for shape in candidate.shapes)
    if diameters[-1] - diameters[0] > SAME_DIAMETER_MM:
        notes.append(
            f"Its lenses are {diameters[0]:g} to {diameters[-1]:g} mm wide: each needs a mount "
            "made for its own diameter"
        )
    return notes


def _why_dropped(design: FoundDesign, request: ImagingRequest) -> str:
    """Why RayCrafter's check refuses a design the fast code let through; "" if it does not."""
    measures = design.measures
    if measures.light_through < 0.999:
        return "light is lost at a rim"
    if measures.warnings:
        return "light passes outside a clear aperture"
    if measures.smallest_air_mm is not None and measures.smallest_air_mm < 0.9 * CLEARANCE_MM:
        return "two lenses come too close"
    assert design.space_and_pulse is not None
    return why_over_limits(design.space_and_pulse, request)


def _nothing_found(coverage: list[Coverage], request: ImagingRequest, stopped: bool) -> str:
    if stopped:
        return "NO DESIGN: the search was stopped before it had found one."
    if not any(each.allowed for each in coverage):
        return (
            f"NO DESIGN: no combination of these lenses images at {request.magnification:g} times "
            f"with {request.least_room_object_mm:g} mm or more at the object, "
            f"{request.least_room_image_mm:g} mm or more at the image and "
            f"{request.longest_mm:g} mm or less in all."
        )
    return (
        "NO DESIGN: every combination with this magnification loses light at the rim of a lens, or "
        "was dropped by RayCrafter's check."
    )


@between_cores()
def find_imaging_lenses(
    request: ImagingRequest,
    catalog: LensCatalog | None = None,
    progress: Progress | None = None,
    stop: Stop | None = None,
    on_better: Callable[[FoundDesign], None] | None = None,
) -> TubeLensResult:
    """Search the catalogue for lenses that image an object (module docstring).

    Parameters
    ----------
    request : ImagingRequest
        What is wanted.
    catalog, progress, stop, on_better
        As ``tube_lens_search.find_tube_lenses``.

    Returns
    -------
    TubeLensResult
        Of each design ``pupil_distance_mm`` is the distance from the object to the first vertex.
        There is nothing to compare the designs with (no bought lens, no achromat).

    Raises
    ------
    ValueError
        If the request makes no sense, or no lens of the catalogue can be used for it.
    """
    started = time.monotonic()
    report = progress or (lambda fraction, text: None)
    stop = stop or (lambda: False)
    request = checked_imaging(request)
    best_so_far = BestSoFar(on_better)
    if catalog is None or catalog is load_catalog():
        catalog, table = load_catalog(), lens_shape_table()  # read once, then shared
    else:
        table = LensShapeTable(catalog)
    report(0.0, "Reading the lenses")
    refuse_unknown_parts(request, catalog)

    lenses = _lenses_for(request, table)
    if not len(lenses.oriented):
        raise ValueError(
            f"No lens of {' or '.join(request.suppliers)} can be used. "
            + left_out_sentence(lenses.left_out)
        )
    covered = [
        f"{len(lenses.oriented.shapes)} lens shapes of {' and '.join(request.suppliers)} were "
        "searched: round lenses with spherical surfaces"
        + ("" if request.any_coating else ", sold with a coating made for all the wavelengths")
        + ".",
        left_out_sentence(lenses.left_out),
        f"The magnification is held at {request.magnification:g}, to first order: it sets how far the "
        "object and the image are.",
        *limit_sentences(request),
    ]

    # 1. The fast code
    shares = shares_of(request)
    task = imaging_task(request, lenses.oriented)
    counts = list(range(request.fewest_lenses, request.most_lenses + 1))
    coverage: list[Coverage] = []
    found_with: list[tuple[_Candidate, float]] = []  # and the object's distance
    done = 0.0
    for count in counts:
        share = shares.by_count[count]

        def tell(fraction: float, text: str, base: float = done, share: float = share) -> None:
            report(base + share * fraction, text)

        found, numbers = search_imaging(task, count, tell, stop)
        coverage.append(numbers)
        if count < 3:
            covered.append(
                coverage_sentence(numbers, len(lenses.oriented.shapes), "the magnification")
            )
        else:
            covered.append(
                f"Three lenses: not every group can be tried. A third lens was added in every place of the "
                f"best pairs, and then each lens of the best groups exchanged for every other: "
                f"{numbers.looked_at:,} in all, {numbers.traced:,} of them traced"
                + (". " if numbers.finished else ", until the search was stopped. ")
                + "A good one may have been missed."
            )
        if count == 2:
            covered.append(
                f"Each pair was tried at up to {len(GAP_SHARES)} distances between its lenses, and those "
                f"of the best {numbers.refined} were then moved for the best image. A pair that is "
                "good only at a distance between those can be missed."
            )
        distances = task.pupil_distances(found.combination, found.gaps_mm)
        found_with += zip(_candidates(found, lenses, request), map(float, distances), strict=True)
        done += share
        if stop():
            break
    stopped = stop()

    # 2. RayCrafter's own analyses
    object_distance = {id(candidate): distance for candidate, distance in found_with}
    shortlist = _shortlist([candidate for candidate, _distance in found_with], request, counts)
    if stopped:
        shortlist = shortlist[: request.designs]
    designs: list[FoundDesign] = []
    dropped: Counter = Counter()
    for number, candidate in enumerate(shortlist):
        if len(designs) >= request.designs and stop():  # enough to answer with
            stopped = True
            break
        report(
            done + shares.check * number / len(shortlist),
            f"Checking design {number + 1} of {len(shortlist)} with RayCrafter's analyses",
        )
        try:
            design = _measured(candidate, object_distance[id(candidate)], request, catalog)
        except ValueError as problem:
            dropped[f"RayCrafter refused it ({problem})"] += 1
            continue
        reason = _why_dropped(design, request)
        if reason:
            dropped[reason] += 1
        else:
            designs.append(design)
            best_so_far.add(design)
    if dropped:
        covered.append(
            "RayCrafter's own check dropped "
            + "; ".join(f"{count} design(s) where {reason}" for reason, count in dropped.items())
            + "."
        )
    done += shares.check
    designs.sort(key=_promise_measured)

    # 3. The quality as built
    stopped = stopped or (request.as_built and stop())
    if request.as_built and designs and not stopped:
        to_build = _designs_to_build(designs, request)
        # The best single lens too, which says what the second one is worth
        single = next((each for each in designs if each.lens_count == 1), None)
        if single is not None and single not in to_build:
            to_build.append(single)
        stopped = _build_all(
            to_build,
            request,
            lambda fraction, text: report(done + shares.build * fraction, text),
            stop,
            best_so_far,
        )
        if stopped:
            covered.append(
                "Stopped while the designs' quality as built was worked out: those without "
                "it are ranked behind the others, by their Strehl ratio on paper."
            )
        elif len(designs) > len(to_build):
            covered.append(
                f"The quality as built was worked out for the {len(to_build)} most promising "
                f"of {len(designs)} designs, and the list is of those."
            )
            designs = to_build

    designs.sort(key=lambda design: design.score, reverse=True)
    designs, preference_note = _apply_preference(designs, request)
    if preference_note:
        covered.append(preference_note)
    judged = list(designs)
    designs = _first_with_each_count(designs, request.designs, fewest=1)
    give_ranks(designs)
    if len(designs) > 1:
        covered.append(tie_sentence(designs))
    if not designs:
        covered.append(_nothing_found(coverage, request, stopped))
    elif request.as_built and not stopped:
        covered.append(tolerance_sentence(request.build_limits))

    # 4. What to make adjustable
    if not stopped:
        stopped = advise_designs(
            designs,
            AdviceFor(advice_for_object, request),
            (request.as_built, request.adjustments),
            covered,
            lambda fraction, text: report(1.0 - shares.adjust * (1.0 - fraction), text),
            stop,
        )
    report(1.0, "Done")
    result = TubeLensResult(
        request=request,
        designs=designs,
        single_achromat=None,
        bought_lens=None,
        comparison_notes=[],
        coverage=coverage,
        covered=covered,
        stopped=stopped,
        seconds=time.monotonic() - started,
    )
    compare_lens_counts(
        result,
        judged,
        [],
        counts,
        counts=range(1, MOST_LENSES + 1),
        most_possible=MOST_LENSES,
    )
    return result


def advice_for_object(
    design: FoundDesign, request: ImagingRequest, progress: Progress, stop: Stop
) -> AdjustmentAdvice:
    """What to make adjustable. An image larger than its object is focused by moving the object: that
    takes the magnification squared less travel than moving the image, and keeps the size of
    the image."""
    advice = advice_for_image(design, request, progress, stop)
    if request.magnification <= 1.0:
        return advice
    shorter = 1.0 / request.magnification**2
    advice = replace(
        advice,
        focus_what="the distance to the object",
        focus_travel_mm=shorter * advice.focus_travel_mm,
        focus_precision_mm=shorter * advice.focus_precision_mm,
    )
    return replace(advice, advice=advice_sentence(advice))


def _shortlist(
    candidates: list[_Candidate], request: ImagingRequest, counts: list[int]
) -> list[_Candidate]:
    """The candidates to measure: the most promising that are truly different, the best with each
    number of lenses, and those that the preferred supplier or a coating needs among them."""
    candidates = sorted(candidates, key=_promise)
    shortlist = _truly_different(candidates, math.ceil(MEASURED_PER_DESIGN * request.designs))
    for count in counts:
        of_count = [each for each in candidates if len(each.parts) == count]
        best = _truly_different(of_count, BEST_OF_EACH_COUNT)
        shortlist += [each for each in best if each not in shortlist]
    preferred = request.preferred_supplier
    if preferred is not None:
        own = [each for each in candidates if _wholly_of(each.parts, preferred)]
        best = _truly_different(own, request.designs)
        shortlist += [each for each in best if each not in shortlist]
    return sorted(with_coated(shortlist, candidates, request), key=_promise)


def _build_all(
    designs: list[FoundDesign],
    request: ImagingRequest,
    progress: Progress,
    stop: Stop,
    best_so_far: BestSoFar,
) -> bool:
    """Work out the quality as built of each design; True if it was stopped before the end."""
    best: AsBuilt | None = None
    for number, design in enumerate(designs):

        def tell(fraction: float, text: str, number: int = number, name: str = design.name) -> None:
            progress(
                (number + fraction) / len(designs),
                f"As built, design {number + 1} of {len(designs)} ({name}): {text}",
            )

        try:
            _add_as_built(design, request, tell, stop, best)
        except Stopped:
            return True
        best_so_far.add(design)
        built = design.measures.as_built
        if built is not None and (best is None or built.median_strehl > best.median_strehl):
            best = built
    return False
