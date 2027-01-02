"""Find a scan lens and a tube lens TOGETHER, both made of catalogue lenses (#593).

``find_scan_relays`` takes a ``RelayRequest`` (the objective's back aperture, the scanner and its
beam) and returns relays that truly differ, each an ordinary RayCrafter design measured with
RayCrafter's own analyses. Beside them stand the best scan lens and the best tube lens found APART
and put together, and pairs that can be bought. Only the light that arrives at the objective
counts: what one lens does wrong the other may undo. Where the beam keeps its width, the best relay
that is the same lenses twice (``relay_symmetric``) is ranked with the designs, as one more of them.

**How.** ``relay_lists`` finds the promising relays with its own fast rays. The best that truly
differ are built (``relay_measures.build_relay``) and measured here; the most promising of those are
judged as built, by the same tolerance analysis as in the other searches, and that decides the rank.
Of the relays measured, which are the most promising is asked of a fast model of the builds
(``build_model``), as the third-order guess that the lists use says too little about them.

Where one wavelength is used at a time, designs are judged with the focus set for each
(``RelayRequest.one_at_a_time``, #636), and ranked by that. What they do with two or all wavelengths in
one focus is worked out from the same builds, and the best of those that are made for that are
listed too (``TOGETHER_LISTED``), so that one search answers both.

It has no Qt code.
"""

from __future__ import annotations

import math
import time
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, replace

import numpy as np

from raycrafter.core.adjustments import AdjustmentAdvice, relay_advice
from raycrafter.core.focal_bow import TOO_CURVED, is_over, parallel_at_sample_um
from raycrafter.core.found_on_bench import (
    in_one_colour,
    objective_for,
    put_between_mirrors,
    put_on_bench,
    with_own_focus,
)
from raycrafter.core.lens_search import Found
from raycrafter.core.lens_shapes import LensShapeTable, lens_shape_table
from raycrafter.core.mounting_loss import mounting_loss_waves
from raycrafter.core.oriented_lenses import SearchLenses
from raycrafter.core.own_design_parabolas import is_parabola
from raycrafter.core.relay_lists import SearchedRelays, searched_relays
from raycrafter.core.relay_measures import (
    build_relay,
    focus_relay,
    ideal_lens_label,
    measure_relay,
    spacing_per_focus,
    without_objective,
)
from raycrafter.core.relay_plossl import best_plossls
from raycrafter.core.relay_request import (
    FEWEST_OF_SCAN_LENS,
    MOST_LENSES,
    MOST_OF_EACH,
    PLAIN,
    RelayRequest,
    checked_relay,
    light_of,
    objective_sentences,
    scanner_sentences,
)
from raycrafter.core.relay_result import (
    FOUND_APART,
    PLOSSLS,
    WANDER_ROUNDING_PERCENT,
    RelayDesign,
    RelayResult,
    gain_sentence,
    no_relay,
    on_the_wander_limit,
    over_the_wander_limit,
    pair_sentence,
    relay_coverage_sentences,
    relay_name,
    symmetry_sentence,
    twice_sentence,
    where_it_stands,
)
from raycrafter.core.relay_symmetric import is_mirror_pair
from raycrafter.core.relay_task import Relays, RelayTask
from raycrafter.core.relay_to_buy import (
    SAME_MAGNIFICATION,
    _pairs_to_buy,
    caveats_of_twice,
    not_kept_by_bought,
    scan_lenses_twice,
)
from raycrafter.core.scan_lens_combinations import twins_of
from raycrafter.core.scan_lens_result import poor_sentence
from raycrafter.core.sealed_parts import elements_of_first
from raycrafter.core.search_finish import (
    TOGETHER_BUILT,
    TOGETHER_LISTED,
    AdviceFor,
    BestSoFar,
    adjustments_share,
    advise_designs,
    compare_lens_counts,
    in_turn,
    strehl_together,
)
from raycrafter.core.search_limits import (
    compared_notes,
    gdd_of_lenses,
    limit_sentences,
    space_and_pulse,
    why_over_limits,
)
from raycrafter.core.search_pupil import light_sentence
from raycrafter.core.searched_design import (
    GOOD_STREHL,
    AsBuilt,
    Stopped,
    as_built,
)
from raycrafter.core.tube_lens_result import (
    BOUGHT,
    FOUND,
    FoundDesign,
    give_ranks,
    left_out_sentence,
    tie_sentence,
    tolerance_sentence,
)
from raycrafter.core.tube_lens_search import (
    BEST_OF_EACH_COUNT,
    CLEAR_SHARE_NEEDED,
    Progress,
    Stop,
    _add_as_built,
    _apply_preference,
    _Candidate,
    _candidates,
    _lenses_for,
    _truly_different,
    _wholly_of,
    as_built_wavelengths,
    refuse_unknown_parts,
    rms_error_waves,
    with_coated,
)
from raycrafter.core.work_sharing import between_cores
from raycrafter.lenscatalog.catalog import (
    LensCatalog,
)
from raycrafter.lenscatalog.vendors import load_catalog

MOUNTING_LOSS_WEIGHT = 1.2
MEASURED_PER_DESIGN = 2.0  # relays that RayCrafter measures, for each that is wanted
EXTRA_AS_BUILT = 0
FIRST_BUILDS = 15  # of each relay, to choose those that are built in full
SYMMETRIC_MEASURED = 3  # mirror pairs that RayCrafter measures, to choose the best
SAME_GAP_MM = 0.1  # gaps this near each other count as the same
COMPARED_BUILDS = 20  # of each pair to buy, as in the scan lens search
# Shares of the whole time: the lists, RayCrafter's check; the builds and the advice have the rest
SEARCH_SHARE, CHECK_SHARE, ADVICE_SHARE = 0.78, 0.09, 0.06


@dataclass
class _RelayCandidate(_Candidate):
    """A relay the search found, before RayCrafter has looked at it (``_ScanCandidate`` says what
    the twins are for)."""

    scan_count: int = 1
    mirror_mm: float = 0.0
    objective_mm: float = 0.0
    focal_lengths_mm: tuple[float, float] = (0.0, 0.0)
    mounting_loss_waves: float = 0.0
    twins: tuple[int, ...] = ()
    is_mirror_pair: bool = False

    @property
    def glasses(self) -> list[tuple]:
        return [(twin,) for twin in self.twins]


def _task(request: RelayRequest, lenses: SearchLenses) -> RelayTask:
    assert request.magnification is not None and request.scan_focal_mm is not None
    assert request.most_mirror_distance_mm is not None and request.longest_mm is not None
    assert request.free_space_mm is not None and request.pulse_wavelength_nm is not None
    largest = request.gdd_limit_fs2
    assert request.back_aperture_mm is not None
    return RelayTask(
        lenses=lenses.oriented,
        light=light_of(request),
        magnification=request.magnification,
        scan_focal_mm=request.scan_focal_mm,
        mirror_range_mm=(request.least_mirror_room_mm, request.most_mirror_distance_mm),
        objective_range_mm=(request.free_space_mm, request.longest_mm),
        longest_mm=request.longest_mm,
        wander_limit=request.wander_limit_percent / 100.0,
        back_aperture_mm=request.back_aperture_mm,
        mounting_loss_weight=MOUNTING_LOSS_WEIGHT if request.as_built else 0.0,
        mount=request.build_limits.mount,
        gdd_fs2=(
            None if largest is None else gdd_of_lenses(lenses.oriented, request.pulse_wavelength_nm)
        ),
        largest_gdd_fs2=np.inf if largest is None else largest,
        largest_bow_per_mm=(
            np.inf
            if request.largest_bow_um is None
            else request.largest_bow_um
            / parallel_at_sample_um(
                1.0, request.objective_focal_mm, request.next_mirror is not None
            )
        ),
    )


def lens_counts_of(request: RelayRequest) -> list[tuple[int, int]]:
    """The numbers of lenses of scan lens and tube lens that a request allows."""
    return [
        (scan, tube)
        for scan in range(FEWEST_OF_SCAN_LENS, MOST_OF_EACH + 1)
        for tube in range(1, MOST_OF_EACH + 1)
        if request.fewest_lenses <= scan + tube <= request.most_lenses
    ]


def _of_relays(
    task: RelayTask, relays: Relays, lenses: SearchLenses, request: RelayRequest
) -> list[_RelayCandidate]:
    """The search's relays as parts to buy, best first."""
    if not len(relays):
        return []
    count = relays.scan_count
    traced, _, _, _ = task.trace_at(relays.combination, relays.gaps_mm, relays.mirror_mm)
    losses = mounting_loss_waves(
        task.lenses, relays.combination, relays.gaps_mm, relays.mirror_mm, task.light, task.mount
    )
    focal = task.focal_length(relays.combination[:, :count], relays.gaps_mm[:, : count - 1])
    tube = task.focal_length(relays.combination[:, count:], relays.gaps_mm[:, count:])
    stands_for_it = twins_of(task.lenses)
    _, first_way = np.unique(task.lenses.shape_index, return_index=True)
    twins = stands_for_it[first_way][task.lenses.shape_index]
    mirror_pair = is_mirror_pair(task, relays)
    nothing = np.zeros(len(relays))
    found = Found(
        relays.combination, relays.gaps_mm, relays.merit, nothing, traced.rms_waves, nothing
    )
    return [
        _RelayCandidate(
            **vars(candidate),
            scan_count=count,
            mirror_mm=float(relays.mirror_mm[row]),
            objective_mm=float(relays.objective_mm[row]),
            focal_lengths_mm=(float(focal[row]), float(tube[row])),
            mounting_loss_waves=float(losses[row]),
            twins=tuple(twins[relays.combination[row]].tolist()),
            is_mirror_pair=bool(mirror_pair[row]),
        )
        for row, candidate in enumerate(_candidates(found, lenses, request))
    ]


def _measured(
    candidate: _RelayCandidate, request: RelayRequest, catalog: LensCatalog, kind: str = FOUND
) -> RelayDesign:
    """A candidate as a design, measured by RayCrafter's analyses.

    Raises
    ------
    ValueError
        If RayCrafter cannot place the lenses like this.
    """
    assert request.back_aperture_mm is not None
    light = light_of(request)
    state = build_relay(
        catalog,
        candidate.parts,
        candidate.gaps_mm,
        candidate.mirror_mm,
        candidate.objective_mm,
        light,
        request.back_aperture_mm,
        candidate.focal_lengths_mm[1] / candidate.focal_lengths_mm[0],
        ideal_lens_label(request.next_mirror),
    )
    focus_relay(state, light)
    measures, relay = measure_relay(
        state, light, catalog, request.back_aperture_mm, candidate.focal_lengths_mm
    )
    return RelayDesign(
        kind=kind,
        next_mirror=request.next_mirror,
        name=relay_name(candidate.parts, candidate.scan_count),
        parts=candidate.parts,
        part_focal_lengths_mm=candidate.part_focal_lengths_mm,
        coatings=candidate.coatings,
        gaps_mm=candidate.gaps_mm,
        pupil_distance_mm=candidate.mirror_mm,
        suppliers=sorted({part.vendor for part in candidate.parts}),
        merit_waves=candidate.merit_waves,
        spherical_sizes_waves=None,
        measures=measures,
        notes=[
            *candidate.any_coating_notes,
            *(on_the_wander_limit(relay, request) if kind == FOUND else []),
        ],
        space_and_pulse=space_and_pulse(without_objective(state), request),
        all_coated=candidate.all_coated,
        state=state,
        scan_count=candidate.scan_count,
        objective_distance_mm=candidate.objective_mm,
        relay=relay,
        mounting_loss_waves=candidate.mounting_loss_waves,
        is_mirror_pair=candidate.is_mirror_pair,
    )


def _why_not(design: RelayDesign, request: RelayRequest) -> str:
    """Why RayCrafter's check refuses a relay the fast code let through; "" if it does not."""
    measures, relay = design.measures, design.relay
    assert relay is not None and design.space_and_pulse is not None
    if measures.light_through < 0.999:
        return "light is lost at a rim"
    if measures.warnings:
        return "light passes outside a clear aperture"
    if measures.smallest_air_mm is not None and measures.smallest_air_mm < 0.9:
        return "two lenses come too close"
    if not 100.0 * relay.wander_share <= request.wander_limit_percent + WANDER_ROUNDING_PERCENT:
        return f"the beam wanders too far on {request.arrives_at}"
    if is_over(design.bow_um_with(request.objective_focal_mm), request.largest_bow_um):
        return TOO_CURVED
    return why_over_limits(design.space_and_pulse, request)


def _put_on_bench(designs: list[RelayDesign], request: RelayRequest) -> None:
    """Give each design its scan mirror and an objective of a real one's size, or the next mirror,
    for the bench."""
    light = light_of(request)
    assert request.back_aperture_mm is not None
    for design in designs:
        assert design.relay is not None and design.state is not None
        scan_count = elements_of_first(design.state, design.scan_count)
        if light.own_focus:
            _put_on_bench_in_one_colour(design, request)
            continue
        if request.next_mirror is not None:
            part = None if request.next_mirror == PLAIN else request.next_mirror
            put_between_mirrors(
                design,
                light,
                request.scanner,
                part,
                design.relay.lit_mm,
                scan_count,
                request.mirror_width_mm,
            )
            continue
        width_mm = max(request.back_aperture_mm, design.relay.lit_mm)
        design.objective = objective_for(
            width_mm, request.objective_focal_mm, design.relay.objective_angle_deg
        )
        put_on_bench(
            design,
            light,
            request.scanner,
            design.objective,
            scan_count,
            request.mirror_width_mm,
        )


def _put_on_bench_in_one_colour(design: RelayDesign, request: RelayRequest) -> None:
    """``_put_on_bench`` where the focus is set for each wavelength: the bench that opens has the
    middle one, and its focus. The fixed beams beside it have them all, in one focus."""
    assert design.state is not None
    judged = design.state
    _put_on_bench([design], replace(request, colours_together=True))
    every_colour = design.on_bench
    design.state, middle_nm = in_one_colour(judged, light_of(request))
    try:
        _put_on_bench([design], replace(request, wavelengths_nm=(middle_nm,)))
    finally:
        design.state = judged
    design.on_bench = [with_own_focus(design.on_bench[0], middle_nm), *every_colour[1:]]


def _expected_errors(design: RelayDesign, request: RelayRequest) -> tuple[float, float]:
    """``_expected_error`` with the focus as it is ranked by, and with one for all wavelengths (the
    same, unless one is used at a time)."""
    ranked = _expected_error(design, request)
    in_one_focus = design.measures.strehl_in_one_focus
    if not in_one_focus:
        return ranked, ranked
    paper, together = (
        rms_error_waves(min(each)) for each in (design.measures.strehl, in_one_focus)
    )
    return ranked, math.sqrt(max(ranked**2 - paper**2, 0.0) + together**2)


def _expected_error(design: RelayDesign, request: RelayRequest) -> float:
    """The RMS wavefront error (waves) of a relay as built at its worst point, as far as a few
    seconds tell; it chooses which relays are built in full. What errors of mounting add comes from
    a few builds with the limits asked for and the scanner set, at the middle wavelength alone (#625: a model
    of the builds put relays in quite another order), and the design's own error from RayCrafter at all of
    them. Infinite if the design cannot be toleranced."""
    assert design.state is not None
    paper = rms_error_waves(min(design.measures.strehl))
    if not request.as_built:
        return paper
    wavelengths = request.wavelengths_nm
    state = request.build_limits.with_source_moved().put_on(design.state)
    try:
        found = as_built(state, [wavelengths[len(wavelengths) // 2]], FIRST_BUILDS)
    except ValueError:
        return math.inf
    built, unbuilt = rms_error_waves(found.median_strehl), rms_error_waves(found.design_strehl)
    return math.sqrt(paper**2 + max(built**2 - unbuilt**2, 0.0))


def _same_lenses(one: _RelayCandidate, other: _RelayCandidate) -> bool:
    """True for the same lenses at gaps that are the same as far as a mount holds them."""
    return (one.scan_count, one.parts) == (other.scan_count, other.parts) and all(
        abs(first - second) <= SAME_GAP_MM
        for first, second in zip(one.gaps_mm, other.gaps_mm, strict=True)
    )


def _shortlist(candidates: list[_RelayCandidate], request: RelayRequest) -> list[_RelayCandidate]:
    """The most promising relays that truly differ, for RayCrafter to check."""
    candidates = sorted(candidates, key=lambda each: each.merit_waves)
    chosen = _truly_different(candidates, math.ceil(MEASURED_PER_DESIGN * request.designs))
    for count in range(request.fewest_lenses, request.most_lenses + 1):
        of_count = [each for each in candidates if len(each.parts) == count]
        best = _truly_different(of_count, BEST_OF_EACH_COUNT)
        chosen += [each for each in best if each not in chosen]
    if request.preferred_supplier is not None:
        own = [each for each in candidates if _wholly_of(each.parts, request.preferred_supplier)]
        chosen += [each for each in _truly_different(own, request.designs) if each not in chosen]
    return sorted(with_coated(chosen, candidates, request), key=lambda each: each.merit_waves)


def _to_build(
    designs: list[RelayDesign], together: list[RelayDesign], request: RelayRequest
) -> list[RelayDesign]:
    """Those to be judged as built, of designs sorted by their promise: the best, and with them
    the best of each number of lenses. ``together``: the best with all wavelengths in one focus."""
    preferred = request.preferred_supplier
    most = request.designs + EXTRA_AS_BUILT
    chosen = designs[:most]
    for count in range(request.fewest_lenses, request.most_lenses + 1):
        chosen += [each for each in designs if each.lens_count == count and each not in chosen][
            : int(not any(each.lens_count == count for each in chosen))
        ]
    if preferred is not None:
        own = [each for each in designs if _wholly_of(each.parts, preferred)][: request.designs]
        chosen += [each for each in own if each not in chosen]
    chosen += [each for each in together if not _is_among(each, chosen)]
    return with_coated(chosen, designs, request)


# ------------------------------------------------------------------ the search


class _EarlyBest:
    """Measures the best relay of each step of the search and passes on those that are better
    than all before (``BestSoFar``)."""

    def __init__(
        self,
        task: RelayTask,
        lenses: SearchLenses,
        request: RelayRequest,
        catalog: LensCatalog,
        best_so_far: BestSoFar,
    ) -> None:
        self.task, self.lenses, self.request = task, lenses, request
        self.catalog, self.best_so_far = catalog, best_so_far
        self.least_merit = math.inf

    def __call__(self, relays: Relays) -> None:
        if not len(relays) or float(relays.merit.min()) >= self.least_merit:
            return
        best = _of_relays(self.task, relays.best(1), self.lenses, self.request)
        try:
            design = _measured(best[0], self.request, self.catalog)
        except (ValueError, IndexError):
            return
        if not _why_not(design, self.request):  # else a worse one that is allowed may follow
            self.least_merit = float(relays.merit.min())
            self.best_so_far.add(design)


def _judge_as_built(
    designs: list[RelayDesign],
    compared: list[RelayDesign],
    request: RelayRequest,
    progress: Progress,
    stop: Stop,
    best_so_far: BestSoFar,
) -> bool:
    """Work out the quality as built of the designs, then of those they are compared with. True
    if it was stopped before the end. A design clearly behind the best before it gets fewer builds, so
    one put last changes nothing in the others."""
    jobs = [*designs, *compared]
    best: AsBuilt | None = None
    for number, design in enumerate(jobs):

        def tell(fraction: float, text: str, number: int = number, name: str = design.name) -> None:
            progress(
                (number + fraction) / len(jobs),
                f"As built, relay {number + 1} of {len(jobs)} ({name}): {text}",
            )

        found = number < len(designs)
        few = min(request.as_built_builds, COMPARED_BUILDS)
        asked = (
            replace(request, as_built_builds=few) if design.kind in (BOUGHT, PLOSSLS) else request
        )
        try:
            _add_as_built(design, asked, tell, stop, best if found else None)
        except Stopped:
            return True
        built = design.measures.as_built
        if found and built is not None:
            best_so_far.add(design)
        if built is not None and (best is None or built.median_strehl > best.median_strehl):
            best = built
    return False


def _advice_for_relay(
    design: FoundDesign, request: RelayRequest, progress: Progress, stop: Stop
) -> AdjustmentAdvice:
    assert isinstance(design, RelayDesign) and design.state is not None and design.relay is not None
    wavelengths = as_built_wavelengths(request)
    if request.one_at_a_time:  # each has a focus of its own: the middle one stands for them
        wavelengths = [request.wavelengths_nm[len(request.wavelengths_nm) // 2]]
    return relay_advice(
        request.build_limits.with_source_moved().put_on(design.state),
        wavelengths,
        elements_of_first(design.state, design.scan_count) - 1,
        spacing_per_focus(design.state, design.relay.tube_focal_length_mm),
        progress=progress,
        stop=stop,
        along_y=any(map(is_parabola, design.state.elements)),
    )


def _what_was_searched(request: RelayRequest, lenses: SearchLenses) -> list[str]:
    """The first sentences of ``covered``: what is the user's to check, and what is held."""
    assert request.scan_focal_mm is not None and request.tube_focal_mm is not None
    assert request.beam_diameter_mm is not None
    return [
        *scanner_sentences(request),
        *objective_sentences(request),
        f"{len(lenses.oriented.shapes)} lens shapes of {' and '.join(request.suppliers)} were used: "
        f"round lenses with spherical surfaces, a clear diameter of at least "
        f"{CLEAR_SHARE_NEEDED * request.clear_diameter_needed_mm:.1f} mm and a diameter up to "
        f"{request.largest_diameter_mm:.1f} mm"
        + ("" if request.any_coating else ", sold with a coating made for all the wavelengths")
        + ".",
        left_out_sentence(lenses.left_out),
        f"The scan lens has {request.scan_focal_mm[0]:.3g} to {request.scan_focal_mm[1]:.3g} mm of "
        f"focal length and the tube lens {request.magnification:.3g} times that "
        f"({request.tube_focal_mm[0]:.3g} to {request.tube_focal_mm[1]:.3g} mm), within 1 %. From "
        f"the mirror to {request.arrives_at} is at most {request.longest_mm:.0f} mm.",
        light_sentence(request.beam_diameter_mm, request.beam_profile, request.lit_diameter_mm),
        where_it_stands(request) + f" {focus_sentence(request)}",
        *limit_sentences(request),
    ]


def focus_sentence(request: RelayRequest) -> str:
    """Which wavelengths share a focus."""
    if not request.one_at_a_time:
        return "All angles and colours are judged in ONE focus."
    return (
        "One wavelength is used at a time: the focus is set for each, one for all angles, and the worst "
        "counts. What two or all of them do in ONE focus is said beside (as_built.in_one_focus)."
    )


def _checked_designs(
    shortlist: list[_RelayCandidate],
    request: RelayRequest,
    catalog: LensCatalog,
    progress: Progress,
    stop: Stop,
) -> tuple[list[RelayDesign], list[RelayDesign], Counter]:
    """The shortlist measured by RayCrafter, most promising first; the most promising with all
    wavelengths in one focus, where that is another question; and why any was dropped."""
    designs: list[tuple[tuple[float, float], RelayDesign]] = []
    dropped: Counter = Counter()
    for number, candidate in enumerate(shortlist):
        stopped = stop()
        if stopped and len(designs) >= request.designs:  # enough to answer with
            break
        progress(
            number / len(shortlist),
            f"Checking relay {number + 1} of {len(shortlist)} with RayCrafter's analyses",
        )
        try:
            design = _measured(candidate, request, catalog)
        except ValueError as problem:
            dropped[f"RayCrafter refused it ({problem})"] += 1
            continue
        reason = _why_not(design, request)
        if reason:
            dropped[reason] += 1
            continue
        errors = _expected_errors(design, request) if not stopped else (0.0, 0.0)
        designs.append((errors, design))
    together = []
    if request.one_at_a_time:
        together = sorted(designs, key=lambda each: each[0][1])[:TOGETHER_BUILT]
    designs.sort(key=lambda each: each[0][0])
    return [design for _, design in designs], [design for _, design in together], dropped


def _apart(
    task: RelayTask,
    searched: SearchedRelays,
    lenses: SearchLenses,
    request: RelayRequest,
    catalog: LensCatalog,
) -> tuple[RelayDesign | None, str]:
    """The best two found apart as a design, of all focal lengths gone through the one that is best
    once they are put together; or why there is none."""
    candidates = [
        each for relays in searched.apart for each in _of_relays(task, relays, lenses, request)
    ]
    if not candidates:
        return None, "No scan lens and tube lens found apart could be put together"
    best = min(candidates, key=lambda each: each.merit_waves)
    try:
        design = _measured(best, request, catalog, FOUND_APART)
    except ValueError as reason:
        return None, f"The best two found apart could not be set up for this light: {reason}"
    assert design.space_and_pulse is not None and design.relay is not None
    design.notes += over_the_wander_limit(design.relay, request)
    design.notes += compared_notes(design.space_and_pulse, request)
    return design, ""


def _symmetric(
    task: RelayTask,
    searched: SearchedRelays,
    lenses: SearchLenses,
    request: RelayRequest,
    catalog: LensCatalog,
    counts: list[tuple[int, int]],
) -> tuple[RelayDesign | None, str]:
    """The best mirror pair as a design that keeps all that was asked, or why there is none. Of the
    most promising the one that a fast model of the builds puts first, as for the others."""
    if not any(scan == tube for scan, tube in counts):
        return None, (
            "A symmetric relay needs 4 or 6 lenses, which is not within the numbers asked for"
        )
    candidates = [
        each
        for relays in searched.symmetric
        for each in _of_relays(task, relays.best(SYMMETRIC_MEASURED), lenses, request)
    ]
    candidates.sort(key=lambda each: each.merit_waves)
    designs = []
    for candidate in _truly_different(candidates, SYMMETRIC_MEASURED):
        try:
            design = _measured(candidate, request, catalog)
        except ValueError:
            continue
        if not _why_not(design, request):
            designs.append(design)
    if not designs:
        if not searched.coverage.finished:
            return None, "The search was stopped before it had found the best symmetric relay"
        return None, "No symmetric relay that keeps all that was asked was found"
    return min(designs, key=lambda each: _expected_error(each, request)), ""


def _is_among(design: RelayDesign, designs: list[RelayDesign]) -> bool:
    """True if this very design is one of them."""
    return any(each is design for each in designs)


def _same_relay(symmetric: RelayDesign, designs: list[RelayDesign]) -> RelayDesign | None:
    """The one of the designs that is the symmetric relay too: the same lenses, with every gap within
    a half the same as far as a mount holds it. (The gap between the halves is set for parallel light.)"""

    def in_the_halves(design: RelayDesign) -> list[float]:
        return [
            gap for place, gap in enumerate(design.gaps_mm, start=1) if place != design.scan_count
        ]

    for design in designs:
        if (design.scan_count, design.parts) == (symmetric.scan_count, symmetric.parts) and all(
            abs(one - other) <= SAME_GAP_MM
            for one, other in zip(in_the_halves(design), in_the_halves(symmetric), strict=True)
        ):
            return design
    return None


def _with_symmetric(listed: list[RelayDesign], symmetric: RelayDesign | None) -> list[RelayDesign]:
    """The list with the best symmetric relay at its place, as one more, unless it is there already or
    another symmetric one there is as good."""
    if (
        symmetric is None
        or _is_among(symmetric, listed)
        or any(each.is_mirror_pair and each.score >= symmetric.score for each in listed)
    ):
        return listed
    return sorted([*listed, symmetric], key=lambda design: design.score, reverse=True)


def _plossls(
    task: RelayTask, lenses: SearchLenses, request: RelayRequest, catalog: LensCatalog
) -> tuple[RelayDesign | None, str]:
    """The best relay of two Plossl pairs as a design, or why there is none."""
    relays, note = best_plossls(task, lenses)
    if not len(relays):
        return None, note
    (candidate,) = _of_relays(task, relays, lenses, request)
    try:
        design = _measured(candidate, request, catalog, PLOSSLS)
    except ValueError as reason:
        return None, f"Two Plossl pairs could not be set up for this light: {reason}"
    assert design.space_and_pulse is not None and design.relay is not None
    first, second = (candidate.parts[place].part_number for place in (0, 2))
    which = f"four {first}" if first == second else f"two {first}, then two {second}"
    design.notes = [
        f"Two Plossl pairs, each one achromat twice with the crowns facing: {which}",
        *([note] if note else []),
        *design.notes,
        *over_the_wander_limit(design.relay, request),
        *compared_notes(design.space_and_pulse, request),
    ]
    through = design.measures.light_through
    if through < 0.999:
        design.notes.append(f"Only {100.0 * through:.0f} % of the light at full scan gets through")
    return design, ""


def _not_kept(design: RelayDesign, request: RelayRequest) -> str:
    """Which of the limits a relay to compare with does not keep, in words."""
    assert design.relay is not None and design.space_and_pulse is not None
    said = over_the_wander_limit(design.relay, request)
    return ". ".join([*said, *compared_notes(design.space_and_pulse, request)])


def _listed(designs: list[RelayDesign], request: RelayRequest) -> list[RelayDesign]:
    """The designs to show, best first."""
    kept = designs[: request.designs]
    fewer = (
        [each for each in designs if each.lens_count < min(k.lens_count for k in kept)]
        if kept
        else []
    )
    if fewer and len(kept) > 1:  # a relay of fewer lenses costs less, and may be good enough
        kept[-1] = fewer[0]
    if request.one_at_a_time:  # the best for wavelengths used together are another answer
        together = sorted(designs, key=strehl_together, reverse=True)[:TOGETHER_LISTED]
        kept += [each for each in together if not _is_among(each, kept)]
        kept.sort(key=lambda design: design.score, reverse=True)
    return kept


@between_cores()
def find_scan_relays(
    request: RelayRequest,
    catalog: LensCatalog | None = None,
    progress: Progress | None = None,
    stop: Stop | None = None,
    on_better: Callable[[FoundDesign], None] | None = None,
) -> RelayResult:
    """Search the catalogue for a scan lens and a tube lens together (module docstring).

    Parameters
    ----------
    request : RelayRequest
        What is wanted.
    catalog : LensCatalog, optional
        The packaged catalogue if left out.
    progress : callable, optional
        Called with the fraction done (0 to 1) and what is being done.
    stop : callable, optional
        Asked often; once it returns True the search ends soon with the best of what it has.
    on_better : callable, optional
        As in ``find_tube_lenses``; first while the lists are made, a few minutes after the start.

    Raises
    ------
    ValueError
        If the request makes no sense, or no lens of the catalogue can be used for it. A
        request that the lenses cannot meet is not an error: ``covered`` then says why.
    """
    started = time.monotonic()
    report = progress or (lambda fraction, text: None)
    stop = stop or (lambda: False)
    request = checked_relay(request)
    if catalog is None or catalog is load_catalog():
        catalog, table = load_catalog(), lens_shape_table()  # read once, then shared
    else:
        table = LensShapeTable(catalog)
    report(0.0, "Reading the lenses")
    refuse_unknown_parts(request, catalog)
    lenses = _lenses_for(request, table)
    if not len(lenses.oriented):
        raise ValueError(
            f"No lens of {' or '.join(request.suppliers)} can be used: the light is "
            f"{request.clear_diameter_needed_mm:.1f} mm wide at the first lens. "
            + left_out_sentence(lenses.left_out)
        )
    counts = lens_counts_of(request)
    covered = _what_was_searched(request, lenses)
    adjust_share = adjustments_share(request.as_built, request.adjustments, ADVICE_SHARE)
    build_share = 1.0 - SEARCH_SHARE - CHECK_SHARE - adjust_share if request.as_built else 0.0
    scale = 1.0 / (SEARCH_SHARE + CHECK_SHARE + adjust_share + build_share)

    def part(start: float, share: float) -> Progress:
        return lambda fraction, text: report(scale * (start + share * fraction), text)

    task = _task(request, lenses)
    best_so_far = BestSoFar(on_better)
    early = _EarlyBest(task, lenses, request, catalog, best_so_far) if on_better else None
    assert request.magnification is not None
    same_width = abs(request.magnification - 1.0) <= SAME_MAGNIFICATION
    for_all = replace(task, light=replace(task.light, own_focus=False))
    searched = searched_relays(
        for_all, counts, part(0.0, SEARCH_SHARE), stop, early, same_width, request.one_at_a_time
    )
    covered += relay_coverage_sentences(searched.coverage, counts)
    of_each_use = [
        [each for relays in found.values() for each in _of_relays(by, relays, lenses, request)]
        for found, by in ((searched.each_focused, task), (searched.relays, for_all))
        if found
    ]
    shortlist = in_turn([_shortlist(each, request) for each in of_each_use], _same_lenses)
    if stop():
        shortlist = shortlist[: request.designs]

    checking = part(SEARCH_SHARE, CHECK_SHARE)
    checking(0.0, "Relays to compare with")
    apart, apart_note = _apart(task, searched, lenses, request, catalog)
    symmetric, why_none = None, ""
    if same_width:
        symmetric, why_none = _symmetric(task, searched, lenses, request, catalog, counts)
    bought, notes = _pairs_to_buy(request, catalog, stop)
    plossls, plossl_note = None, ""
    twice: list[RelayDesign] = []
    if not stop():
        plossls, plossl_note = _plossls(task, lenses, request, catalog)
    if same_width:
        twice, twice_notes = scan_lenses_twice(request, catalog, stop)
        notes += twice_notes
    comparison_notes = [note for note in (apart_note, *notes, plossl_note) if note]
    designs, together, dropped = _checked_designs(
        shortlist, request, catalog, lambda f, text: checking(0.2 + 0.8 * f, text), stop
    )
    one_more: list[RelayDesign] = []  # the best symmetric relay, if the designs do not have it
    if symmetric is not None:
        same = _same_relay(symmetric, designs)
        if same is None:
            one_more = [symmetric]
        else:
            symmetric, same.is_mirror_pair = same, True
    for design in [*designs, *one_more]:
        best_so_far.add(design)
    if dropped:
        covered.append(
            "RayCrafter's own check dropped "
            + "; ".join(f"{count} relay(s) where {reason}" for reason, count in dropped.items())
            + "."
        )

    stopped = stop()
    if request.as_built and not stopped:
        chosen = _to_build(designs, together, request)
        if symmetric is not None and not _is_among(symmetric, chosen):
            one_more = [symmetric]
        compared = [each for each in (apart, *bought, plossls, *twice) if each is not None]
        stopped = _judge_as_built(
            [*chosen, *one_more],
            compared,
            request,
            part(SEARCH_SHARE + CHECK_SHARE, build_share),
            stop,
            best_so_far,
        )
        if stopped:
            covered.append(
                "Stopped while the relays' quality as built was worked out: those without it are "
                "ranked behind the others, by their Strehl ratio on paper."
            )
        elif len(chosen) < len(designs):
            covered.append(
                f"The quality as built was worked out for the {len(chosen)} of {len(designs)} "
                "relays that a fast model of the builds put first, and the list is of those."
            )
            designs = chosen
    elif request.as_built:
        covered.append("Stopped before the relays' quality as built was worked out.")

    designs += [each for each in one_more if not _is_among(each, designs)]
    designs.sort(key=lambda design: design.score, reverse=True)
    designs, preference_note = _apply_preference(designs, request)  # type: ignore[arg-type]
    if preference_note:
        covered.append(preference_note)
    if symmetric is not None and not _is_among(symmetric, designs):
        symmetric, why_none = (
            None,
            (
                f"The best symmetric relay is not of {request.preferred_supplier} lenses alone, and not "
                "enough better to be listed"
            ),
        )
    judged = list(designs)
    designs = _listed([each for each in designs if not _is_among(each, one_more)], request)
    designs = _with_symmetric(designs, symmetric)
    if symmetric is not None and any(_is_among(each, designs) for each in one_more):
        covered.append("The best symmetric relay is listed as one more, judged as the others are.")
    give_ranks(designs)  # type: ignore[arg-type]
    if len(designs) > 1:
        covered.append(tie_sentence(designs))  # type: ignore[arg-type]
        covered.append(
            "Of relays that share most of their glass, only the most promising one was looked at."
        )
    if not designs:
        covered.append(no_relay(request, searched.coverage, dropped, stopped))
    else:
        poor = poor_sentence(designs[0])
        if poor:
            covered.insert(0, poor)
    if designs and request.as_built and not stopped:
        covered.append(
            f"Ranked by the median Strehl ratio of {request.as_built_builds} builds, or of fewer for "
            "a relay clearly behind the best. A build counts by its worst scan angle at its worst "
            f"wavelength of {', '.join(f'{w:g}' for w in as_built_wavelengths(request))} nm"
            + (", each in its own focus" if request.one_at_a_time else "")
            + ", and as "
            f"good from {GOOD_STREHL:g}. "
            + tolerance_sentence(request.build_limits, has_image=False)
        )
        covered.append(
            "In a relay that spacing is the distance between scan lens and tube lens"
            + (
                ", or the objective's own focus. The objective itself is taken to be on the axis."
                if request.next_mirror is None
                else ". The next mirror itself is taken to be on the axis."
            )
        )
    if not stopped:
        stopped = advise_designs(
            designs,
            AdviceFor(_advice_for_relay, request),
            (request.as_built, request.adjustments),
            covered,
            part(1.0 / scale - adjust_share, adjust_share),
            stop,
            has_image=False,
        )
    if stopped and request.as_built:  # one not judged would look as good as those that are
        if plossls is not None and plossls.measures.as_built is None:
            plossls = None
        twice = [each for each in twice if each.measures.as_built is not None]
    symmetry = symmetry_sentence(designs, why_none) if same_width else ""
    beside = (apart, *bought, plossls, *twice)
    _put_on_bench([*designs, *(each for each in beside if each is not None)], request)
    as_many, not_kept = None, ""
    if apart is not None:
        not_kept = _not_kept(apart, request)
        as_many = next((each for each in judged if each.lens_count <= apart.lens_count), None)
    bought_twice = ""
    if twice:
        best = designs[0] if designs else None
        bought_twice = twice_sentence(best, twice[0], caveats_of_twice(twice[0], request))
    if symmetry:
        covered.insert(0, symmetry)
    gain = gain_sentence(designs[0] if designs else None, apart, as_many, not_kept)
    if gain:
        covered.insert(0, gain)
    if bought_twice:
        covered.insert(0, bought_twice)
    for each in bought if designs else []:
        covered.append(
            pair_sentence(designs[0], each, ". ".join(not_kept_by_bought(each, request)))
        )
    report(1.0, "Done")
    result = RelayResult(
        request=request,
        designs=designs,  # type: ignore[arg-type]
        single_achromat=None,
        bought_lens=bought[0] if bought else None,
        comparison_notes=comparison_notes,
        coverage=[],
        covered=covered,
        stopped=stopped,
        seconds=time.monotonic() - started,
        apart=apart,
        others_to_buy=bought[1:],
        gain=gain,
        symmetry=symmetry,
        plossls=plossls,
        scan_lens_twice=twice[0] if twice else None,
        other_scan_lenses_twice=twice[1:],
        bought_twice=bought_twice,
    )
    totals = sorted({scan + tube for scan, tube in counts})
    first = designs[0] if designs and designs[0].is_mirror_pair else None
    compare_lens_counts(
        result, judged, [], totals, counts=totals, most_possible=MOST_LENSES, first=first
    )
    return result
