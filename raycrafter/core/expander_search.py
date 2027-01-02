"""Find a beam expander made of two or three catalogue lenses (#593).

``find_beam_expanders`` takes an ``ExpanderRequest`` and returns about ten designs that are truly
different, each an ordinary RayCrafter design measured with RayCrafter's own analyses, beside the
best two simple lenses, and beam expanders to buy if the catalogue holds any.

**How.** ``expander_combinations`` ranks every pair, and the triples, with fast code
(``expander_task``). The best that differ enough are built as benches, their spacing is set for
parallel light, and they are measured (``expander_measures``). Then, as for a tube lens
(``tube_lens_search``), the most promising are judged as built, and ranked by the median Strehl
ratio of their builds.

**Many are as good as perfect** where the beam is narrow and the expander may be long. Which of
them has the smallest error then says nothing, so those near the ratio, then with fewer lenses,
then the shorter ones are taken first (``AS_GOOD_AS_PERFECT_WAVES``), and designs that share a rank are listed so.

**The ratio** is exact with three lenses. Two lenses give what their focal lengths give: of the
steps ``RATIO_STEPS`` up to the tolerance, the narrowest is taken that has enough good pairs, and
each design's notes say how far off it is.

**What is not searched.** Aspheres, cylinders and complete designs; parts without a coating made
for the wavelengths, unless any coating is allowed; light off the axis (a beam expander sees
hardly any: a beam 1 mrad off changes nothing here). It has no Qt code.
"""

from __future__ import annotations

import math
import time
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, replace

import numpy as np

from raycrafter.core import beam_expander_parts
from raycrafter.core.adjustments import expander_advice
from raycrafter.core.expander_combinations import KEPT, Expanders, all_pairs, all_triples
from raycrafter.core.expander_measures import (
    Spacing,
    build_expander,
    expander_as_built,
    measure_expander,
)
from raycrafter.core.expander_request import (
    FOCUS_ALLOWED,
    FOCUS_ONLY,
    MOST_LENSES,
    NO_FOCUS,
    ExpanderRequest,
    checked_expander,
)
from raycrafter.core.expander_result import (
    PARALLEL_SPACE_SENTENCE,
    SIMPLE_PAIR,
    BeamExpanderResult,
    ExpanderDesign,
    expander_coverage_sentence,
    judged_sentence,
    kinds_sentence,
    no_expander,
    simple_pair_sentence,
)
from raycrafter.core.expander_task import CLEARANCE_MM, NO_RESULT, ExpanderTask
from raycrafter.core.lens_search import Coverage, Found
from raycrafter.core.lens_shapes import LensShapeTable, lens_shape_table
from raycrafter.core.oriented_lenses import OrientedLenses, SearchLenses, lenses_for_search
from raycrafter.core.scan_lens_combinations import twins_of
from raycrafter.core.search_finish import (
    BestSoFar,
    StepShares,
    advise_designs,
    compare_lens_counts,
    step_shares,
)
from raycrafter.core.search_limits import (
    compared_notes,
    lenses_within_limits,
    limit_sentences,
    limits_in_the_way,
    nothing_found_sentences,
    space_and_pulse,
    task_limits,
    why_over_limits,
)
from raycrafter.core.searched_design import GOOD_STREHL, AsBuilt, Stopped
from raycrafter.core.state import AnyField, OpticalState
from raycrafter.core.tube_lens_result import (
    FOUND,
    LEFT_OUT_BY_NAME,
    OTHER_SUPPLIER,
    WRONG_SIZE,
    FoundDesign,
    give_ranks,
    left_out_sentence,
    tie_sentence,
    tolerance_sentence,
)
from raycrafter.core.tube_lens_search import (
    BEST_OF_EACH_COUNT,
    CLEAR_SHARE_NEEDED,
    MEASURED_PER_DESIGN,
    SAME_DIAMETER_MM,
    _apply_preference,
    _Candidate,
    _designs_to_build,
    _expected_error,
    _first_with_each_count,
    _is_behind,
    _name,
    _promise,
    _promise_measured,
    _truly_different,
    _wholly_of,
    refuse_unknown_parts,
    with_coated,
)
from raycrafter.core.tube_lens_search import (
    _candidates as _found_candidates,
)
from raycrafter.core.work_sharing import between_cores
from raycrafter.lenscatalog.catalog import SPHERICAL_LENSES, CatalogEntry, LensCatalog
from raycrafter.lenscatalog.vendors import load_catalog

Progress = Callable[[float, str], None]
Stop = Callable[[], bool]

RATIO_STEPS = (0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2)
# A step has enough pairs with this many that differ and are expected to be this good as built
ENOUGH_PAIRS = 4
GOOD_ERROR_WAVES = 1.0 / 14.0  # RMS: a Strehl ratio of 0.8
RATIO_NEAR = 0.01  # nearer than this, as a share, no two ratios are told apart in a tie
BOUGHT_RATIO_TOLERANCE = 0.1  # a bought expander within this share of the ratio is named
RATIO_SHOWN = 3e-3  # a ratio further off than this, as a share, gets a note
# Designs expected to be this good as built (waves RMS, a Strehl ratio of 0.98) are all as good as
# a perfect one for any use: among them fewer lenses, then a shorter design, come first
AS_GOOD_AS_PERFECT_WAVES = 0.02
STAGE_WEIGHTS = {2: 0.05, 3: 0.95}
ONE_LENS_WORDS = "cannot expand a beam"


@dataclass
class _ExpanderCandidate(_Candidate):
    """A combination the search found, before RayCrafter has looked at it.

    Attributes
    ----------
    rim_room : float
        The clear width over the width of the light, at the lens where that is least.
    foci : int
        How many foci there are between the lenses.
    twins : tuple of int
        For each lens the one that stands for it (``twins_of``), as for a scan lens: designs
        whose lenses are alike are not worth listing twice.
    length_mm : float
        From the first vertex to the last.
    ratio_is_near : bool
        Whether the ratio is within ``RATIO_NEAR`` of the one asked for.
    """

    rim_room: float = 0.0
    foci: int = 0
    twins: tuple[int, ...] = ()

    length_mm: float = 0.0
    ratio_is_near: bool = True

    @property
    def glasses(self) -> list[tuple]:
        return [(twin,) for twin in self.twins]

    @property
    def promise(self) -> tuple[float, bool, int, float]:
        """What the candidates are sorted by, the most promising first."""
        return (
            max(_promise(self), AS_GOOD_AS_PERFECT_WAVES),
            not self.ratio_is_near,
            len(self.parts),
            self.length_mm,
        )


def _among_equals(design: FoundDesign, request: ExpanderRequest) -> tuple[bool, int, float]:
    """How measured designs that are equally good are sorted: the ratio, then as
    ``_ExpanderCandidate.promise``."""
    assert isinstance(design, ExpanderDesign) and design.expander is not None
    assert request.ratio is not None
    is_far = abs(design.expander.ratio / request.ratio - 1.0) > RATIO_NEAR
    return is_far, len(design.parts), design.measures.length_mm


def _lenses_for(
    request: ExpanderRequest, table: LensShapeTable, within_limits: bool = True
) -> SearchLenses:
    """The lenses a request allows, as arrays at its wavelengths."""
    needed_mm = CLEAR_SHARE_NEEDED * request.clear_diameter_needed_mm
    leave_out = set(request.leave_out)
    largest_mm = request.largest_diameter_mm
    assert largest_mm is not None

    def reason(entry: CatalogEntry) -> str | None:
        if entry.vendor not in request.suppliers:
            return OTHER_SUPPLIER
        if entry.part_number in leave_out:
            return LEFT_OUT_BY_NAME
        smallest_mm = request.smallest_diameter_mm or 0.0
        if (
            2.0 * entry.semi_aperture < needed_mm
            or not smallest_mm <= entry.glass_diameter_mm <= largest_mm
        ):
            return WRONG_SIZE
        return None

    found = lenses_for_search(
        table,
        request.wavelengths_nm,
        reason,
        needed_mm / 2.0,
        request.any_coating,
        request.preferred_supplier,
        too_narrow=WRONG_SIZE,
    )
    return lenses_within_limits(found, request) if within_limits else found


def _task(request: ExpanderRequest, lenses: OrientedLenses) -> ExpanderTask:
    assert request.ratio is not None and request.longest_mm is not None
    return ExpanderTask(
        lenses=lenses,
        beam_in_mm=request.beam_in_mm,
        ratio=request.ratio,
        ratio_tolerance=request.ratio_tolerance_percent / 100.0,
        longest_mm=request.longest_mm,
        without_focus=request.focus != FOCUS_ONLY,
        with_focus=request.focus != NO_FOCUS,
        one_spacing=request.one_spacing,
        width_factor=request.lens_width_factor,
        lit_share=2.0 * request.light.semi_diameter_mm / request.beam_in_mm,
        fill_factor=request.light.fill_factor,
        limits=task_limits(request, lenses),
    )


def _limits_in_the_way(
    request: ExpanderRequest, table: LensShapeTable, counts: list[int]
) -> list[str]:
    """``limits_in_the_way`` among all the lenses, those left out for a limit too."""
    everything = _lenses_for(request, table, within_limits=False).oriented
    if not len(everything):
        return []

    def complete(task: ExpanderTask, combination: np.ndarray, _gaps_mm: np.ndarray) -> tuple:
        good = np.zeros(len(combination), dtype=bool)
        gaps_mm = np.zeros((len(combination), combination.shape[1] - 1))
        for sign in task.signs:
            these_mm, ratio = task.solved(combination, sign)
            allowed = np.flatnonzero(task.allowed(combination, these_mm, ratio))
            merit = task.sums(combination[allowed], these_mm[allowed]).merit
            possible = allowed[merit < NO_RESULT]
            good[possible] = True
            gaps_mm[possible] = these_mm[possible]
        return good, gaps_mm, np.full(len(combination), np.inf)

    return limits_in_the_way(_task(request, everything), counts, request, complete)


def _candidates(
    task: ExpanderTask, found: Expanders, lenses: SearchLenses, request: ExpanderRequest
) -> list[_ExpanderCandidate]:
    """The search's combinations as parts to buy, best first."""
    if not len(found):
        return []
    rays = task.trace(found.combination, found.gaps_mm)
    # One number for a lens and the same lens turned round: that of its first way round
    _, first_way = np.unique(task.lenses.shape_index, return_index=True)
    twins = twins_of(task.lenses)[first_way][task.lenses.shape_index]
    lengths_mm = task.lenses.length[found.combination].sum(axis=1) + found.gaps_mm.sum(axis=1)
    as_found = Found(
        found.combination,
        found.gaps_mm,
        found.merit,
        np.full(len(found), np.inf),  # the light leaves parallel
        rays.rms_waves,
        found.spherical_sizes_waves,
    )
    return [
        _ExpanderCandidate(
            **vars(candidate),
            rim_room=request.lens_width_factor / float(rim_use),
            foci=int(foci),
            twins=tuple(twins[combination].tolist()),
            length_mm=float(length_mm),
            ratio_is_near=abs(abs(ratio) / task.ratio - 1.0) <= RATIO_NEAR,
        )
        for candidate, rim_use, foci, combination, length_mm, ratio in zip(
            _found_candidates(as_found, lenses, request),
            rays.rim_use,
            found.foci,
            found.combination,
            lengths_mm,
            found.ratio,
            strict=True,
        )
    ]


def _near_the_ratio(pairs: Expanders, task: ExpanderTask) -> tuple[Expanders, float]:
    """The pairs of the narrowest of ``RATIO_STEPS`` that has enough good ones, and that step (as
    a share); all of them if none has."""
    off = np.abs(np.abs(pairs.ratio) / task.ratio - 1.0)
    expected = np.array(
        [
            _expected_error(merit, sizes)
            for merit, sizes in zip(pairs.merit, pairs.spherical_sizes_waves, strict=True)
        ]
    )
    shapes = task.lenses.shape_index
    for step in RATIO_STEPS:
        if step >= task.ratio_tolerance:
            break
        good = np.flatnonzero((off <= step) & (expected <= GOOD_ERROR_WAVES))
        if (
            len({frozenset(shapes[pairs.combination[row]].tolist()) for row in good})
            >= ENOUGH_PAIRS
        ):
            return pairs.take(np.flatnonzero(off <= step)), step
    return pairs, task.ratio_tolerance


def _measured(
    candidate: _ExpanderCandidate,
    request: ExpanderRequest,
    catalog: LensCatalog,
    kind: str = FOUND,
) -> tuple[ExpanderDesign, Spacing]:
    """A candidate as a design, its spacing set and measured by RayCrafter's analyses.

    Raises
    ------
    ValueError
        If RayCrafter cannot place the lenses like this or no light gets through.
    """
    state = build_expander(catalog, candidate.parts, candidate.gaps_mm, request.light)
    gaussian_through = 1.0 - math.exp(-2.0 * candidate.rim_room**2)
    state, measures, expander, spacing = measure_expander(
        state, catalog, request.one_spacing, gaussian_through
    )
    notes = list(candidate.any_coating_notes)
    assert request.ratio is not None
    if abs(expander.ratio / request.ratio - 1.0) > RATIO_SHOWN:
        notes.append(
            f"It makes the beam {expander.ratio:.3f} times as wide, not {request.ratio:g}: two "
            "lenses give what their focal lengths give"
            if len(candidate.parts) == 2
            else f"It makes the beam {expander.ratio:.3f} times as wide, not {request.ratio:g}, "
            "once the spacing is set for real rays"
        )
    diameters = sorted(shape.outer_diameter_mm for shape in candidate.shapes)
    if diameters[-1] - diameters[0] > SAME_DIAMETER_MM:
        notes.append(
            f"Its lenses are {diameters[0]:g} to {diameters[-1]:g} mm wide: each needs a mount "
            "made for its own diameter"
        )
    if expander.inner_focus is not None:
        notes.append(expander.inner_focus.sentence())
    design = ExpanderDesign(
        kind=kind,
        name=_name(candidate.parts),
        parts=candidate.parts,
        part_focal_lengths_mm=candidate.part_focal_lengths_mm,
        coatings=candidate.coatings,
        gaps_mm=[
            float(back.z - front.back_z)
            for front, back in zip(state.elements, state.elements[1:], strict=False)
        ],
        pupil_distance_mm=0.0,
        suppliers=sorted({part.vendor for part in candidate.parts}),
        merit_waves=candidate.merit_waves,
        spherical_sizes_waves=candidate.spherical_sizes_waves,
        measures=measures,
        notes=notes,
        space_and_pulse=space_and_pulse(state, request),
        all_coated=candidate.all_coated,
        state=state,
        expander=expander,
    )
    return design, spacing


def _why_dropped(design: ExpanderDesign, request: ExpanderRequest) -> str:
    """Why RayCrafter's check refuses a design the fast code let through; "" if it does not."""
    measures, expander = design.measures, design.expander
    assert expander is not None and design.space_and_pulse is not None
    assert request.ratio is not None and request.longest_mm is not None
    if measures.light_through < 0.999:
        return "light is lost at a rim"
    if measures.warnings:
        return "light passes outside a clear aperture"
    if measures.smallest_air_mm is not None and measures.smallest_air_mm < 0.9 * CLEARANCE_MM:
        return "two lenses come too close"
    if measures.length_mm > request.longest_mm:
        return "it is longer than allowed"
    tolerance = max(request.ratio_tolerance_percent / 100.0, 0.0) + 5.0 * RATIO_SHOWN
    if not abs(expander.ratio / request.ratio - 1.0) <= tolerance:
        return "the ratio is out of tolerance"
    if request.focus != FOCUS_ALLOWED and bool(expander.inner_focus) != (
        request.focus == FOCUS_ONLY
    ):
        return "it is not of the kind asked for (with or without a focus)"
    return why_over_limits(design.space_and_pulse, request)


def _for_advice(design: FoundDesign) -> tuple[OpticalState, list[AnyField]]:
    """A design, and the wavelengths that its adjustments are advised for: of many, the ends and
    the middle say enough."""
    assert design.state is not None
    lights = list(design.state.fields)
    if len(lights) > 3:
        lights = [lights[0], lights[len(lights) // 2], lights[-1]]
    return design.state, lights


def _add_as_built(
    design: FoundDesign,
    spacing: Spacing,
    request: ExpanderRequest,
    progress: Progress,
    stop: Stop,
    best: AsBuilt | None,
) -> None:
    """Work out a design's quality as built, or note why it cannot be; it is given up once it is
    clearly behind ``best``."""
    assert isinstance(design, ExpanderDesign) and design.expander is not None
    assert design.state is not None
    design.state = request.build_limits.put_on(design.state)
    state = design.state
    lights = list(state.fields)  # all of them: the report says how it does at each
    try:
        built, travel_mm = expander_as_built(
            state,
            lights,
            spacing,
            request.one_spacing,
            request.as_built_builds,
            progress,
            stop,
            lambda so_far: _is_behind(so_far, best),
        )
    except ValueError as reason:
        design.notes.append(f"Not judged as built: {reason}")
        return
    design.measures.as_built = built
    design.expander.spacing_travel_mm = travel_mm


def _simple_lenses(lenses: SearchLenses) -> SearchLenses:
    """The singlets among some lenses."""
    shapes = lenses.oriented.shapes
    kept = [number for number, shape in enumerate(shapes) if shape.kind == SPHERICAL_LENSES]
    return SearchLenses(
        OrientedLenses([shapes[number] for number in kept], tuple(lenses.oriented.wavelengths_nm)),
        [lenses.parts[number] for number in kept],
        Counter(),
    )


def _simple_pair(
    request: ExpanderRequest, table: LensShapeTable, catalog: LensCatalog
) -> tuple[ExpanderDesign | None, Spacing | None, str]:
    """The best two simple lenses for the light, the limits aside; or why there are none."""
    without_limits = replace(
        request, free_space_mm=None, largest_gdd_fs2=None, longest_pulse_fs=None
    )
    lenses = _simple_lenses(_lenses_for(without_limits, table))
    missing = "No two simple lenses give the ratio in this length"
    if not len(lenses.oriented):
        return None, None, missing
    task = _task(without_limits, lenses.oriented)
    ways = len(lenses.oriented)
    pairs = all_pairs(task, Coverage(2, ways, ways**2), lambda fraction, text: None, lambda: False)
    if not len(pairs):
        return None, None, missing
    near, _ = _near_the_ratio(pairs, task)
    candidates = sorted(
        _candidates(task, near.best(50), lenses, request), key=lambda each: each.promise
    )
    for candidate in candidates[:5]:
        try:
            design, spacing = _measured(candidate, request, catalog, SIMPLE_PAIR)
        except ValueError:
            continue
        if not _why_dropped(design, without_limits):
            assert design.space_and_pulse is not None
            design.notes += compared_notes(design.space_and_pulse, request)
            return design, spacing, ""
    return None, None, missing


def _bought_expander_note(request: ExpanderRequest) -> str:
    """Which of the beam expanders to buy whole (#628) suit the ratio and the wavelengths asked for."""
    assert request.ratio is not None  # filled in by ``checked_expander``
    found = [
        part
        for part in beam_expander_parts.parts_for(request.wavelengths_nm)
        if math.isclose(
            beam_expander_parts.nominal_magnification(part),
            request.ratio,
            rel_tol=BOUGHT_RATIO_TOLERANCE,
        )
    ]
    if not found:
        return (
            "No beam expander to buy whole has this ratio at these wavelengths, so none is compared"
        )
    return (
        f"To buy whole: Thorlabs' {' or '.join(found)}, which this search does not measure. To "
        "compare it, put it on the bench and add it as your own design"
    )


def _shortlist(
    candidates: list[_ExpanderCandidate], request: ExpanderRequest, stopped: bool
) -> list[_ExpanderCandidate]:
    """The candidates that RayCrafter measures: the most promising that differ, with the best of
    each number of lenses, of each kind and of the preferred supplier among them."""
    candidates = sorted(candidates, key=lambda candidate: candidate.promise)
    shortlist = _truly_different(candidates, math.ceil(MEASURED_PER_DESIGN * request.designs))

    def add(some: list[_ExpanderCandidate], most: int) -> None:
        for each in _truly_different(some, most):
            if each not in shortlist:
                shortlist.append(each)

    for count in sorted({len(candidate.parts) for candidate in candidates}):
        for foci in (0, 1):
            add(
                [c for c in candidates if len(c.parts) == count and c.foci == foci],
                BEST_OF_EACH_COUNT,
            )
    preferred = request.preferred_supplier
    if preferred is not None:
        add([c for c in candidates if _wholly_of(c.parts, preferred)], request.designs)
    shortlist = with_coated(shortlist, candidates, request)
    shortlist.sort(key=lambda candidate: candidate.promise)
    return shortlist[: request.designs] if stopped else shortlist


def _with_each_kind(chosen: list[FoundDesign], designs: list[FoundDesign]) -> list[FoundDesign]:
    """The designs chosen from all, with the best without a focus and the best with one among
    them where there are any: it takes the place of the last of the other kind."""

    def has_focus(design: FoundDesign) -> bool:
        assert isinstance(design, ExpanderDesign) and design.expander is not None
        return design.expander.inner_focus is not None

    if len(chosen) < 2 or len({has_focus(design) for design in chosen}) > 1:
        return chosen
    others = [design for design in designs if has_focus(design) != has_focus(chosen[0])]
    return [*chosen[:-1], others[0]] if others else chosen


def _what_was_searched(request: ExpanderRequest, lenses: SearchLenses) -> list[str]:
    """The sentences on the lenses and the light, for ``covered``."""
    return [
        f"{len(lenses.oriented.shapes)} lens shapes of {' and '.join(request.suppliers)} were "
        "searched: round lenses with spherical surfaces, a clear diameter of at least "
        f"{request.lens_width_factor:g} times the light on them, and a diameter up to "
        f"{request.largest_diameter_mm:.1f} mm"
        + ("" if request.any_coating else ", sold with a coating made for all the wavelengths")
        + ".",
        left_out_sentence(lenses.left_out),
        kinds_sentence(request),
        judged_sentence(request),
        *limit_sentences(request),
    ]


def shares_of(request: ExpanderRequest) -> StepShares:
    """About what share of the time each step takes."""
    return step_shares(request, built=0.6, searched=0.7, weights=STAGE_WEIGHTS)


@between_cores()
def find_beam_expanders(
    request: ExpanderRequest,
    catalog: LensCatalog | None = None,
    progress: Progress | None = None,
    stop: Stop | None = None,
    on_better: Callable[[FoundDesign], None] | None = None,
) -> BeamExpanderResult:
    """Search the catalogue for beam expanders (module docstring).

    Parameters
    ----------
    request : ExpanderRequest
        What is wanted.
    catalog, progress, stop
        As ``tube_lens_search.find_tube_lenses``.
    on_better : callable, optional
        Called with each design that is the best so far (``FoundDesign.score``) once it has been
        measured, and again once it has been judged as built.

    Raises
    ------
    ValueError
        If the request makes no sense, or no lens of the catalogue can be used for it. A request
        that the lenses cannot meet is not an error: the result then has no designs, and
        ``covered`` says what stood in the way.
    """
    started = time.monotonic()
    report = progress or (lambda fraction, text: None)
    stop = stop or (lambda: False)
    best_so_far = BestSoFar(on_better)
    space_asked_mm = request.free_space_mm
    request = checked_expander(request)
    if catalog is None or catalog is load_catalog():
        catalog, table = load_catalog(), lens_shape_table()  # read once, then shared
    else:
        table = LensShapeTable(catalog)
    report(0.0, "Reading the lenses")
    refuse_unknown_parts(request, catalog)
    lenses = _lenses_for(request, table)
    counts = list(range(request.fewest_lenses, request.most_lenses + 1))
    if not len(lenses.oriented):
        in_the_way = _limits_in_the_way(request, table, counts)
        if in_the_way:
            raise ValueError(" ".join(["No lens can be used.", *in_the_way]))
        raise ValueError(
            f"No lens of {' or '.join(request.suppliers)} can be used. "
            + left_out_sentence(lenses.left_out)
        )
    covered = _what_was_searched(request, lenses)
    if space_asked_mm is not None and request.free_space_mm is None:
        covered.append(PARALLEL_SPACE_SENTENCE)
    shares = shares_of(request)
    task = _task(request, lenses.oriented)
    coverage: list[Coverage] = []
    candidates: list[_ExpanderCandidate] = []
    done = 0.0
    for count in counts:
        share = shares.by_count[count]

        def tell(fraction: float, text: str, base: float = done, share: float = share) -> None:
            report(base + share * fraction, text)

        ways = len(lenses.oriented)
        numbers = Coverage(count, ways, ways**2)
        tried_among = ways
        if count == 2:
            found = all_pairs(task, numbers, tell, stop)
            if len(found):
                found, step = _near_the_ratio(found, task)
                covered.append(
                    f"Two lenses give a ratio within {100.0 * step:.2g} % of the one asked for in "
                    "the designs that were taken; three lenses give it exactly."
                )
        else:
            found, tried_among = all_triples(task, numbers, tell, stop)
        coverage.append(numbers)
        covered.append(
            expander_coverage_sentence(numbers, len(lenses.oriented.shapes), tried_among)
        )
        candidates += _candidates(task, found.best(KEPT), lenses, request)
        done += share
        if stop():
            break
    stopped = stop()

    report(done, "Checking the best with RayCrafter's analyses")
    simple, simple_spacing, simple_note = _simple_pair(request, table, catalog)
    comparison_notes = [each for each in (simple_note, _bought_expander_note(request)) if each]
    shortlist = _shortlist(candidates, request, stopped)
    designs: list[FoundDesign] = []
    spacings: dict[int, Spacing] = {}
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
            design, spacing = _measured(candidate, request, catalog)
        except ValueError as problem:
            dropped[f"RayCrafter refused it ({problem})"] += 1
            continue
        reason = _why_dropped(design, request)
        if reason:
            dropped[reason] += 1
        else:
            designs.append(design)
            spacings[id(design)] = spacing
            best_so_far.add(design)
    if dropped:
        covered.append(
            "RayCrafter's own check dropped "
            + "; ".join(f"{count} design(s) where {reason}" for reason, count in dropped.items())
            + "."
        )
    done += shares.check
    designs.sort(
        key=lambda design: (
            max(_promise_measured(design), AS_GOOD_AS_PERFECT_WAVES),
            *_among_equals(design, request),
        )
    )
    stopped = stopped or (request.as_built and stop())
    if request.as_built and designs and not stopped:
        to_build = _with_each_kind(_designs_to_build(designs, request), designs)
        jobs: list[tuple[FoundDesign, Spacing]] = [
            (design, spacings[id(design)]) for design in to_build
        ]
        if simple is not None and simple_spacing is not None:
            jobs.append((simple, simple_spacing))
        best: AsBuilt | None = None
        for number, (job_design, spacing) in enumerate(jobs):

            def tell_build(
                fraction: float, text: str, number: int = number, name: str = job_design.name
            ) -> None:
                report(
                    done + shares.build * (number + fraction) / len(jobs),
                    f"As built, design {number + 1} of {len(jobs)} ({name}): {text}",
                )

            try:
                _add_as_built(
                    job_design,
                    spacing,
                    request,
                    tell_build,
                    stop,
                    best if number < len(to_build) else None,
                )
            except Stopped:
                stopped = True
                break
            if number < len(to_build):
                best_so_far.add(job_design)
            built = job_design.measures.as_built
            if built is not None and (best is None or built.median_strehl > best.median_strehl):
                best = built
        if not stopped and len(designs) > len(to_build):
            covered.append(
                f"The quality as built was worked out for the {len(to_build)} most promising of "
                f"{len(designs)} designs, and the list is of those."
            )
            designs = to_build
    if stopped:
        covered.append(
            "STOPPED before the end: what had not been looked at is missing, and designs whose "
            "quality as built is not known are ranked behind the others, by their Strehl ratio on "
            "paper."
        )
    designs.sort(key=lambda design: design.score, reverse=True)
    designs, preference_note = _apply_preference(designs, request)
    if preference_note:
        covered.append(preference_note)
    judged = list(designs)
    designs = _with_each_kind(_first_with_each_count(designs, request.designs), designs)
    give_ranks(designs)
    designs.sort(key=lambda design: (design.rank, *_among_equals(design, request)))
    if len(designs) > 1:
        covered.append(tie_sentence(designs))
    if not designs:
        in_the_way = [] if stopped else _limits_in_the_way(request, table, counts)
        reason = no_expander(request, coverage, dropped, stopped)
        covered += nothing_found_sentences(reason, in_the_way, request)
    elif request.as_built and not stopped:
        covered.append(
            f"Ranked by the median Strehl ratio of {request.as_built_builds} builds, or of fewer "
            "for a design clearly behind the best, each at its worst wavelength; good is from "
            f"{GOOD_STREHL:g}. {tolerance_sentence(request.build_limits, has_image=False)}"
        )
    if not stopped:
        stopped = advise_designs(
            designs,
            lambda design, tell, stop: expander_advice(
                *_for_advice(design),
                spacings[id(design)],
                request.one_spacing,
                progress=tell,
                stop=stop,
            ),
            (request.as_built, request.adjustments),
            covered,
            lambda fraction, text: report(1.0 - shares.adjust * (1.0 - fraction), text),
            stop,
            has_image=False,
        )
    if designs and simple is not None:
        covered.append(simple_pair_sentence(designs[0], simple, request))
    report(1.0, "Done")
    result = BeamExpanderResult(
        request=request,
        designs=designs,
        single_achromat=None,
        bought_lens=None,
        comparison_notes=comparison_notes,
        coverage=coverage,
        covered=covered,
        stopped=stopped,
        seconds=time.monotonic() - started,
        simple_pair=simple,
    )
    compare_lens_counts(
        result,
        judged,
        [(simple, "the best two simple lenses")],
        counts,
        {1: ONE_LENS_WORDS},
        most_possible=MOST_LENSES,
    )
    return result
