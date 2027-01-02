"""Find a scan lens made of catalogue lenses (#593, recipe C).

``find_scan_lenses`` takes a ``ScanLensRequest`` (a focal length, and what the scanner gives)
and returns about ten designs that truly differ, each an ordinary RayCrafter design measured
with RayCrafter's own analyses, beside what one would otherwise use: the best single achromat,
the best pair of one achromat facing itself (a Plossl), and the scan lenses to buy near that
focal length, each at its own.

**How.** The parts that a tube lens search has too are shared with it (``tube_lens_search``: which
lenses may be used, which designs are truly different, the quality as built that decides the
rank). What is a scan lens's own: the mirror stands where each design wants it and the field has
to be even (``scan_lens_task``), other lists of combinations (``scan_lens_combinations``), and
what is said of each design (``scan_lens_measures``).

**Four and five lenses** are grown from the best with fewer (``scan_lens_growth``), and pay over a wide
range of colours.

It has no Qt code.
"""

from __future__ import annotations

import math
import time
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, replace

import numpy as np

from raycrafter.core.fast_trace import Light
from raycrafter.core.focal_bow import TOO_CURVED, at_sample_um, is_over, over_the_bow_limit
from raycrafter.core.found_on_bench import in_one_colour, put_on_bench, with_own_focus
from raycrafter.core.lens_counts import COUNT_WORDS
from raycrafter.core.lens_search import Coverage, Found, added_coverage, search
from raycrafter.core.lens_shapes import LensShapeTable, lens_shape_table
from raycrafter.core.mounting_loss import mounting_loss_waves
from raycrafter.core.oriented_lenses import OrientedLenses, SearchLenses
from raycrafter.core.scan_lens_combinations import (
    Designs,
    all_triples,
    few_representatives,
    improved_by_swaps,
    no_designs,
    polished,
    representatives,
    twins_of,
)
from raycrafter.core.scan_lens_growth import (
    BUILT_OF_EACH_COUNT,
    larger_designs,
    with_enough_of_each,
)
from raycrafter.core.scan_lens_measures import (
    field_at_a_glance,
    refocus_evenly,
    scan_measures,
)
from raycrafter.core.scan_lens_request import (
    MOST_LENSES,
    ScanLensRequest,
    checked_scan,
    less_mirror_room,
    mirror_sentence,
    room_sentence,
)
from raycrafter.core.scan_lens_result import (
    ACHROMAT_PAIR,
    AtAngle,
    ScanDesign,
    ScanLensResult,
    nothing_to_scan_with,
    poor_sentence,
    scan_bought_sentence,
    scan_coverage_sentence,
)
from raycrafter.core.scan_lens_task import ScanTask, polish
from raycrafter.core.search_finish import (
    TOGETHER_BUILT,
    TOGETHER_LISTED,
    AdviceFor,
    BestSoFar,
    StepShares,
    advise_designs,
    compare_lens_counts,
    in_turn,
    step_shares,
    strehl_together,
)
from raycrafter.core.search_limits import (
    compared_notes,
    each_place,
    lenses_without_limits,
    limit_sentences,
    limits_in_the_way,
    nothing_found_sentences,
    space_and_pulse,
    task_limits,
)
from raycrafter.core.search_pupil import light_sentence
from raycrafter.core.searched_design import (
    GOOD_STREHL,
    AsBuilt,
    PlacedPart,
    Stopped,
    build_bought_lens,
    build_design,
    measure_as_asked,
)
from raycrafter.core.state import OpticalState
from raycrafter.core.tube_lens_result import (
    BOUGHT,
    FOUND,
    SAME_STREHL,
    SINGLE_ACHROMAT,
    FoundDesign,
    give_ranks,
    left_out_sentence,
    same_optics_note,
    tie_sentence,
    tolerance_sentence,
)
from raycrafter.core.tube_lens_search import (
    ACHROMAT_FOCAL_REACH,
    ACHROMAT_FOCAL_TOLERANCE,
    BEST_OF_EACH_COUNT,
    BOUGHT_FOCAL_REACH,
    CLEAR_SHARE_NEEDED,
    FOCAL_LENGTH_SHOWN,
    MEASURED_PER_DESIGN,
    Progress,
    Stop,
    _add_as_built,
    _apply_preference,
    _Candidate,
    _candidates,
    _designs_to_build,
    _first_with_each_count,
    _lenses_for,
    _light,
    _name,
    _notes_on,
    _truly_different,
    _wholly_of,
    _why_dropped,
    advice_for_image,
    as_built_wavelengths,
    promise_together,
    refuse_unknown_parts,
    rms_error_waves,
    with_coated,
)
from raycrafter.core.work_sharing import between_cores
from raycrafter.lenscatalog import whitebox
from raycrafter.lenscatalog.catalog import (
    ACHROMATIC_TRIPLETS,
    ACHROMATS,
    SCAN_LENSES,
    CatalogEntry,
    LensCatalog,
)
from raycrafter.lenscatalog.vendors import load_catalog

SAME_GAP_MM = 0.1  # gaps this near each other count as the same
OWN_FOCUS_SENTENCE = (
    "One wavelength is used at a time: the focus is set for each, one flat image plane for all "
    "angles, and the worst counts. What two or all of them do on ONE plane is said beside "
    "(as_built.in_one_focus)."
)

PAIRS_KEPT = 400  # the best pairs whose mirror is moved
TRIPLES_TRACED = 20_000  # the best third-order sums that are traced
POLISHED = 1000  # of those, how many have their gaps and mirror moved
POLISH_ROUNDS = 16
SWAP_BEAM, SWAP_SWEEPS = 100, 8
GROWN_ABOVE = 3  # designs with more lenses are grown from the best with fewer
KEPT_OF_EACH_COUNT = 1500  # designs of one number of lenses that go on
CLEARANCE_MM = 1.0  # the least air between two lenses
ROOM_TO_SPARE_MM = 2.0  # a design with less than this beyond the scanner's room says so
# Where a bought lens's mirror is tried, from its maker's place, as shares of what the limit on the
# angle at the image allows
MIRROR_TRIALS = (-0.9, -0.45, 0.0, 0.45, 0.9)
COMPARED_BUILDS = 20  # of each design to compare with: enough for a median to 0.01
# RayCrafter's own angle at the image (degrees) and error of the scan (per cent) may be over the
# limits by this much: it looks at more angles than the fast code's four
LIMIT_SLACK = 0.03
# RMS error as built for each wave of ``mounting_loss_waves``, the two added as squares. More than 1,
# as higher orders and the worst wavelength add to the third order. From 74 designs for 50 and 75 mm,
# 20 builds each (#593, review): with it the rank correlation with the median as built is 0.95 and
# 0.96; by quality on paper alone it is 0.77 and 0.10
MOUNTING_LOSS_WEIGHT = 1.2
OTHERS_TO_BUY_REACH = 0.25  # other scan lenses to buy are shown within this of the focal length
# Progress, in shares of the search before the checks
STAGE_WEIGHTS = {2: 0.05, 3: 1.0, 4: 1.0, 5: 1.2}


@dataclass
class _ScanCandidate(_Candidate):
    """A combination the search found, with its mirror, and for each lens the one that stands
    for it (``twins_of``): the catalogues have many lenses under several numbers, a few per cent
    apart, and designs that differ by no more than that are not worth listing twice.
    ``mirror_to_glass_mm`` is from the mirror to the nearest glass: the vertex of the first lens,
    or its rim if its front is hollow. ``mounting_loss_waves`` is what errors of mounting should
    add at full field (``mounting_loss``)."""

    mirror_mm: float = 0.0
    mirror_to_glass_mm: float = 0.0
    mounting_loss_waves: float = 0.0
    twins: tuple[int, ...] = ()

    @property
    def glasses(self) -> list[tuple]:
        return [(twin,) for twin in self.twins]


def _task(request: ScanLensRequest, lenses: OrientedLenses) -> ScanTask:
    assert request.longest_mm is not None and request.least_room_behind_mm is not None
    assert request.most_mirror_distance_mm is not None
    return ScanTask(
        lenses=lenses,
        light=_light(request),
        focal_length_mm=request.focal_length_mm,
        focal_tolerance=request.focal_tolerance_percent / 100.0,
        pupil_distance_mm=request.least_mirror_room_mm,
        longest_mm=request.longest_mm,
        least_room_behind_mm=request.least_room_behind_mm,
        clearance_mm=CLEARANCE_MM,
        limits=task_limits(request, lenses),
        least_mirror_room_mm=request.least_mirror_room_mm,
        most_mirror_distance_mm=request.most_mirror_distance_mm,
        telecentric_limit_deg=request.telecentric_limit_deg,
        scan_law=request.scan_law,
        scan_error_limit_percent=request.scan_error_limit_percent,
        mounting_loss_weight=MOUNTING_LOSS_WEIGHT if request.as_built else 0.0,
        mount=request.build_limits.mount,
        largest_bow_mm=(
            np.inf if request.largest_bow_um is None else request.largest_bow_um / at_sample_um(1.0)
        ),
    )


def _limits_in_the_way(
    request: ScanLensRequest, table: LensShapeTable, counts: list[int]
) -> list[str]:
    """``limits_in_the_way`` among all the lenses, those left out for a limit too."""
    everything = _lenses_for(request, table, within_limits=False).oriented
    if not len(everything):
        return []
    return limits_in_the_way(_task(request, everything), counts, request)


def _promise(candidate: _ScanCandidate) -> float:
    """How promising a combination of the search is as built; lower is better."""
    return math.hypot(candidate.merit_waves, MOUNTING_LOSS_WEIGHT * candidate.mounting_loss_waves)


def _promise_measured(design: FoundDesign) -> float:
    """The same of a design RayCrafter has measured, from its worst Strehl ratio on paper."""
    assert isinstance(design, ScanDesign)
    loss = MOUNTING_LOSS_WEIGHT * (design.mounting_loss_waves or 0.0)
    return math.hypot(rms_error_waves(min(design.measures.strehl)), loss)


def _of_designs(
    task: ScanTask, designs: Designs, lenses: SearchLenses, request: ScanLensRequest
) -> list[_ScanCandidate]:
    """The search's designs as parts to buy, best first."""
    if not len(designs):
        return []
    traced, merit = replace(task, mounting_loss_weight=0.0).trace_at(
        designs.combination, designs.gaps_mm, designs.mirror_mm
    )
    # One number for a lens and the same lens turned round: that of its first way round
    stands_for_it = twins_of(task.lenses)
    _, first_way = np.unique(task.lenses.shape_index, return_index=True)
    twins = stands_for_it[first_way][task.lenses.shape_index]
    sizes = task.sums(designs.combination, designs.gaps_mm).spherical_sizes_waves
    losses = mounting_loss_waves(
        task.lenses, designs.combination, designs.gaps_mm, designs.mirror_mm, task.light, task.mount
    )
    found = Found(
        designs.combination, designs.gaps_mm, merit, traced.focus_mm, traced.rms_waves, sizes
    )
    return [
        _ScanCandidate(
            **vars(candidate),
            mirror_mm=float(mirror_mm),
            mirror_to_glass_mm=float(mirror_mm - rim_mm),
            mounting_loss_waves=float(loss),
            twins=tuple(twins[combination].tolist()),
        )
        for candidate, mirror_mm, rim_mm, loss, combination in zip(
            _candidates(found, lenses, request),
            designs.mirror_mm,
            task.nearest_mirror(designs.combination[:, 0]) - task.least_mirror_room_mm,
            losses,
            designs.combination,
            strict=True,
        )
    ]


def _measured(
    candidate: _ScanCandidate, request: ScanLensRequest, catalog: LensCatalog, kind: str = FOUND
) -> ScanDesign:
    """A candidate as a design, measured by RayCrafter's analyses at the plane where the worst
    point of its field is best.

    Raises
    ------
    ValueError
        If RayCrafter cannot place the lenses like this.
    """
    light = _light(request)
    state = build_design(
        catalog,
        candidate.parts,
        candidate.gaps_mm,
        candidate.mirror_mm,
        light,
        candidate.focus_mm,
    )
    refocus_evenly(state, light)
    measures = measure_as_asked(state, light, catalog)
    return ScanDesign(
        kind=kind,
        name=_name(candidate.parts),
        parts=candidate.parts,
        part_focal_lengths_mm=candidate.part_focal_lengths_mm,
        coatings=candidate.coatings,
        gaps_mm=candidate.gaps_mm,
        pupil_distance_mm=candidate.mirror_mm,
        suppliers=sorted({part.vendor for part in candidate.parts}),
        merit_waves=candidate.merit_waves,
        spherical_sizes_waves=candidate.spherical_sizes_waves,
        mounting_loss_waves=candidate.mounting_loss_waves,
        measures=measures,
        notes=[
            *candidate.any_coating_notes,
            *_notes_on(candidate, measures, request),
            *_room_note(candidate, request),
        ],
        space_and_pulse=space_and_pulse(state, request),
        all_coated=candidate.all_coated,
        state=state,
        scan=scan_measures(state, light, measures, catalog),
    )


def _room_note(candidate: _ScanCandidate, request: ScanLensRequest) -> list[str]:
    """A word on a design whose mirror stands as near as it may, or almost."""
    if candidate.mirror_to_glass_mm > request.least_mirror_room_mm + ROOM_TO_SPARE_MM:
        return []
    return [
        f"The mirror is {candidate.mirror_to_glass_mm:.1f} mm from the nearest glass, which uses up "
        f"the {request.least_mirror_room_mm:g} mm of room for the scanner: if yours needs more, "
        "search again with that"
    ]


def _why_no_scan_lens(design: ScanDesign, request: ScanLensRequest) -> str:
    """Why RayCrafter's check refuses a design the fast code let through; "" if it does not."""
    reason = _why_dropped(design, request, CLEARANCE_MM)
    if reason:
        return reason
    scan = design.scan
    assert scan is not None

    def over(value: float, limit: float) -> bool:
        return not value <= limit + LIMIT_SLACK

    if over(scan.telecentric_deg, request.telecentric_limit_deg):
        return "it is not telecentric enough"
    error = scan.f_theta_percent if request.scan_law == "f-theta" else scan.f_tan_theta_percent
    if over(error, request.scan_error_limit_percent):
        return f"the spot is too far from {request.scan_law}"
    if is_over(design.bow_um, request.largest_bow_um):
        return TOO_CURVED
    return ""


def _is_achromat(lenses: OrientedLenses) -> np.ndarray:
    """True for each oriented lens that is an achromat."""
    return np.array(
        [
            lenses.shapes[index].kind in (ACHROMATS, ACHROMATIC_TRIPLETS)
            for index in lenses.shape_index
        ],
        dtype=bool,
    )


def _best_of(
    task: ScanTask,
    combination: np.ndarray,
    lenses: SearchLenses,
    request: ScanLensRequest,
    catalog: LensCatalog,
    kind: str,
) -> tuple[ScanDesign | None, str]:
    """The best of a few combinations as a design to compare with, its mirror moved; or why
    there is none."""
    gaps_mm = np.zeros((len(combination), combination.shape[1] - 1))
    allowed, gaps_mm = task.complete(combination, gaps_mm)
    combination, gaps_mm = combination[allowed], gaps_mm[allowed]
    if not len(combination):
        return None, f"No {kind} has the focal length and the room asked for"
    merit, gaps_mm, mirror_mm, _ = polish(task, combination, gaps_mm)
    best = Designs(combination, gaps_mm, mirror_mm, merit).best(1)
    if not len(best):
        return None, f"No {kind} of the focal length passes the light inside its rim"
    (candidate,) = _of_designs(task, best, lenses, request)
    try:
        design = _measured(candidate, request, catalog, kind)
    except ValueError as reason:
        return None, f"{_name(candidate.parts)} could not be set up for this light: {reason}"
    assert design.space_and_pulse is not None
    design.notes += compared_notes(design.space_and_pulse, request)
    return design, ""


def _single_achromat(
    task: ScanTask, lenses: SearchLenses, request: ScanLensRequest, catalog: LensCatalog
) -> tuple[ScanDesign | None, str]:
    """The best single achromat of the focal length, or of the nearest there is."""
    oriented = lenses.oriented
    off = np.abs(1.0 / oriented.power[:, task.light.reference] / task.focal_length_mm - 1.0)
    off = np.where(_is_achromat(oriented), off, np.inf)
    nearest = float(off.min())
    if not nearest <= ACHROMAT_FOCAL_REACH:
        return None, (
            f"No single achromat among the lenses searched has a focal length within "
            f"{100 * ACHROMAT_FOCAL_REACH:.0f} % of {task.focal_length_mm:g} mm"
        )
    reach = max(ACHROMAT_FOCAL_TOLERANCE, 1.02 * nearest)
    return _best_of(
        # What one lens leaves room for is what it is: only the light must pass
        replace(task, focal_tolerance=reach, least_room_behind_mm=0.0),
        np.where(off <= reach)[0][:, None],
        lenses,
        request,
        catalog,
        SINGLE_ACHROMAT,
    )


def _achromat_pair(
    task: ScanTask, lenses: SearchLenses, request: ScanLensRequest, catalog: LensCatalog
) -> tuple[ScanDesign | None, str]:
    """The best pair of one achromat facing itself, either way round."""
    oriented = lenses.oriented
    partner = {
        (int(shape), bool(turned)): lens
        for lens, (shape, turned) in enumerate(
            zip(oriented.shape_index, oriented.reversed, strict=True)
        )
    }
    pairs = [
        (lens, partner[int(oriented.shape_index[lens]), not oriented.reversed[lens]])
        for lens in np.where(_is_achromat(oriented))[0]
        if (int(oriented.shape_index[lens]), not oriented.reversed[lens]) in partner
    ]
    if not pairs:
        return None, "No achromat among the lenses that were searched"
    return _best_of(task, np.array(pairs), lenses, request, catalog, ACHROMAT_PAIR)


def _covers(entry: CatalogEntry, low_nm: float, high_nm: float) -> bool:
    """True if a complete lens is made (or known) for all wavelengths of a range."""
    return (
        entry.coating_range_nm is not None
        and entry.coating_range_nm[0] <= low_nm
        and entry.coating_range_nm[1] >= high_nm
        and not any(gap[0] < high_nm and gap[1] > low_nm for gap in entry.gaps_nm)
    )


def _set_up_bought(
    entry: CatalogEntry, request: ScanLensRequest, catalog: LensCatalog
) -> ScanDesign:
    """A scan lens to buy, for the same light and by the same rules as the designs: its mirror
    too stands where it is best (``_best_mirror``).

    Raises
    ------
    ValueError
        If it cannot be set up for this light.
    """
    light, room = _light(request), request.least_mirror_room_mm
    makers_mm = whitebox.scan_mirror_distance_mm(entry.part_number) or room
    state, mirror_mm, notes = _best_mirror(entry, makers_mm, request, catalog)
    measures = measure_as_asked(state, light, catalog)
    # A black box used beyond what it was fitted for says so, for each field by its number
    notes += dict.fromkeys(each.split(": ", 1)[-1] for each in measures.warnings)
    if measures.light_through < 0.999:
        notes.append(
            f"Only {100.0 * measures.light_through:.0f} % of the light at full scan gets through it"
        )
    if abs(entry.focal_length / request.focal_length_mm - 1.0) > FOCAL_LENGTH_SHOWN:
        notes.append(
            f"Its focal length is {entry.focal_length:.1f} mm, not the "
            f"{request.focal_length_mm:g} mm asked for"
        )
    notes += less_mirror_room(mirror_mm, room)
    made_for = None
    if entry.vendor == whitebox.VENDOR_NAME:
        made_for_deg = whitebox.surrogate(entry.part_number).vendor_field_deg
        assert request.field_deg is not None  # filled in by ``checked_scan``
        if made_for_deg is not None and request.field_deg > made_for_deg:
            own_light = _light(replace(request, field_deg=made_for_deg))
            made_for = _at_angle(
                build_bought_lens(catalog, entry.vendor, entry.part_number, makers_mm, own_light),
                own_light,
                catalog,
            )
    notes.append(
        "As built counts only errors in how the whole lens is mounted. Its maker's own "
        "tolerances and its transmission are not known"
    )
    space = space_and_pulse(state, request)
    notes += compared_notes(space, request)
    bow_um = None if measures.bow_mm is None else at_sample_um(measures.bow_mm)
    notes += over_the_bow_limit(bow_um, request.largest_bow_um)
    return ScanDesign(
        kind=BOUGHT,
        name=entry.part_number,
        parts=[PlacedPart(entry.vendor, entry.part_number)],
        part_focal_lengths_mm=[float(entry.focal_length)],
        coatings=[entry.coating],
        gaps_mm=[],
        pupil_distance_mm=mirror_mm,
        suppliers=[entry.vendor],
        merit_waves=None,
        spherical_sizes_waves=None,
        measures=measures,
        notes=notes,
        space_and_pulse=space,
        state=state,
        scan=scan_measures(state, light, measures, catalog),
        made_for=made_for,
    )


def _best_mirror(
    entry: CatalogEntry, makers_mm: float, request: ScanLensRequest, catalog: LensCatalog
) -> tuple[OpticalState, float, list[str]]:
    """A bought lens with its mirror where it is best for this light: the lowest Strehl ratio of
    the field times the light that gets through. The mirror may be as far from its maker's place
    as keeps the light within the limit on the angle at the image, and no nearer than the room
    asked for or its maker's place, whichever is less. With the bench: the distance, and a note."""
    light = _light(request)
    slack_mm = entry.focal_length * math.tan(math.radians(request.telecentric_limit_deg))
    slack_mm /= math.tan(math.radians(light.field_deg))
    nearest_mm = min(makers_mm, request.least_mirror_room_mm)
    trials: list[tuple[float, float, float, OpticalState]] = []
    makers = None
    for share in MIRROR_TRIALS:
        mirror_mm = makers_mm + share * slack_mm
        if mirror_mm < nearest_mm:
            continue
        state = build_bought_lens(catalog, entry.vendor, entry.part_number, mirror_mm, light)
        refocus_evenly(state, light)
        lowest, through, angle_deg = field_at_a_glance(state, light)
        if share == 0.0:
            makers = (lowest, through, mirror_mm, state)
        elif angle_deg <= request.telecentric_limit_deg:
            trials.append((lowest, through, mirror_mm, state))
    assert makers is not None
    lowest, through, mirror_mm, state = max([makers, *trials], key=lambda each: each[0] * each[1])
    if lowest * through <= makers[0] * makers[1] + SAME_STREHL:  # no gain worth the move
        return makers[3], makers_mm, [f"The mirror is at its maker's distance, {makers_mm:.1f} mm"]
    note = (
        f"The mirror is {mirror_mm:.1f} mm in front of it, where it does best at "
        f"{light.field_deg:g} deg. At its maker's distance, {makers_mm:.1f} mm, its lowest Strehl "
        f"ratio is {makers[0]:.2f} and {100.0 * makers[1]:.0f} % of the light at full scan gets "
        "through"
    )
    return state, mirror_mm, [note]


def _at_angle(state: OpticalState, light: Light, catalog: LensCatalog) -> AtAngle:
    """A design set up for ``light``, on the flat plane that is best for it, in brief."""
    refocus_evenly(state, light)
    measures = measure_as_asked(state, light, catalog)
    return AtAngle(light.field_deg, measures.strehl, measures.light_through)


def _compared_with(
    best: FoundDesign, bought: ScanDesign, request: ScanLensRequest, catalog: LensCatalog
) -> str:
    """The first design against a bought lens, in words; at the bought lens's own angle too
    where it was made for less than is asked."""
    there = None
    if bought.made_for is not None:
        light = _light(replace(request, field_deg=bought.made_for.field_deg))
        state = build_design(
            catalog,
            best.parts,
            best.gaps_mm,
            best.pupil_distance_mm,
            light,
            best.measures.room_behind_mm,
        )
        there = _at_angle(state, light, catalog)
    assert bought.space_and_pulse is not None
    less_room = less_mirror_room(bought.pupil_distance_mm, request.least_mirror_room_mm)
    limits = ". ".join([*less_room, *compared_notes(bought.space_and_pulse, request)])
    return scan_bought_sentence(best, bought, there, limits)


def _lenses_to_buy(
    request: ScanLensRequest, catalog: LensCatalog
) -> tuple[ScanDesign | None, list[ScanDesign], list[str]]:
    """The catalogue's scan lens nearest in focal length that covers the wavelengths, the others
    near it, each at its own focal length, and why any is missing."""
    low, high = min(request.wavelengths_nm), max(request.wavelengths_nm)
    span = f"{low:g} nm" if low == high else f"{low:g} to {high:g} nm"
    focal = request.focal_length_mm

    def off(entry: CatalogEntry) -> float:
        return abs(entry.focal_length / focal - 1.0)

    covering = sorted(
        (
            entry
            for entry in catalog.values()
            if entry.category == SCAN_LENSES and _covers(entry, low, high)
        ),
        key=lambda entry: (off(entry), entry.part_number),
    )
    if not covering or off(covering[0]) > BOUGHT_FOCAL_REACH:
        return (
            None,
            [],
            [
                f"No scan lens of the catalogue that covers {span} has a focal length near {focal:g} mm"
            ],
        )
    near = covering[:1] + [entry for entry in covering[1:] if off(entry) <= OTHERS_TO_BUY_REACH]
    said, bought = [], []
    for entry, same in whitebox.one_of_each(near, 0.5 * (low + high)):
        try:
            design = _set_up_bought(entry, request, catalog)
            if same:
                design.same_optics = same
                design.name = f"{entry.part_number} or {same}"
                design.notes.insert(0, same_optics_note(entry.part_number, same))
            bought.append(design)
        except ValueError as reason:
            said.append(f"{entry.part_number} could not be set up for this light: {reason}")
    return (bought[0], bought[1:], said) if bought else (None, [], said)


def _searched(
    task: ScanTask, lens_count: int, progress: Progress, stop: Stop
) -> tuple[Designs, Coverage, int]:
    """The best designs of one number of lenses, how much was looked at, and among how many
    oriented lenses the combinations were formed."""
    lenses = task.lenses
    everyone = np.arange(len(lenses))
    name = {2: "Two lenses", 3: "Three lenses"}[lens_count]

    def tell(low: float, high: float) -> Progress:
        return lambda fraction, text: progress(low + (high - low) * fraction, f"{name}: {text}")

    if lens_count == 2:
        found, coverage = search(
            task, 2, lambda fraction, text: progress(0.6 * fraction, text), stop
        )
        mirror_mm = task.pupil_distances(found.combination, found.gaps_mm)
        designs = Designs(found.combination, found.gaps_mm, mirror_mm, found.merit)
        designs = polished(task, designs.best(PAIRS_KEPT), POLISH_ROUNDS, stop)
        return designs, coverage, len(lenses)

    pool = few_representatives(lenses)
    coverage = Coverage(lens_count, len(lenses), len(pool) ** lens_count)
    designs, sums = all_triples(task, pool, TRIPLES_TRACED, tell(0.0, 0.8), stop)
    coverage.looked_at, coverage.allowed = sums.looked_at, sums.allowed
    coverage.summed, coverage.traced = sums.allowed, sums.traced
    progress(0.8, f"{name}: moving the gaps and the mirror of the best")
    designs = designs.best(POLISHED)
    coverage.refined = len(designs)
    designs = polished(task, designs, POLISH_ROUNDS, stop)
    if len(designs) and not stop():
        designs, _ = improved_by_swaps(
            task, designs, everyone, SWAP_BEAM, SWAP_SWEEPS, tell(0.88, 1.0), stop
        )
    coverage.finished = not stop()
    return designs, coverage, len(pool)


def _grown(
    task: ScanTask, smaller: Designs, lens_count: int, progress: Progress, stop: Stop
) -> tuple[Designs, Coverage, int]:
    """``_searched`` for more than three lenses (``scan_lens_growth``), from the best designs with
    one fewer."""
    pool = representatives(task.lenses)
    name = COUNT_WORDS[lens_count].capitalize()
    designs, counts = larger_designs(
        task,
        smaller,
        pool,
        _is_achromat(task.lenses),
        lambda fraction, text: progress(fraction, f"{name}: {text}"),
        stop,
    )
    coverage = Coverage(lens_count, len(task.lenses), len(pool) ** lens_count, finished=not stop())
    for what, number in counts.items():
        setattr(coverage, what, number)
    return designs, coverage, len(pool)


def _searched_each_place(
    task: ScanTask,
    lens_count: int,
    progress: Progress,
    stop: Stop,
    smaller: Designs | None = None,
) -> tuple[Designs, Coverage, int]:
    """``_searched``, with three lenses and more and a space that may be in any gap once for each.
    ``smaller``: the best with one lens fewer, needed for more than three."""
    tasks = each_place(task, lens_count) if lens_count > 2 else [task]  # ``search`` does pairs
    designs, tried_among = no_designs(lens_count), 0
    coverages: list[Coverage] = []
    for number, one in enumerate(tasks):

        def tell(fraction: float, text: str, number: int = number) -> None:
            progress((number + fraction) / len(tasks), text)

        if lens_count > GROWN_ABOVE:
            assert smaller is not None
            found, counted, tried_among = _grown(one, smaller, lens_count, tell, stop)
        else:
            found, counted, tried_among = _searched(one, lens_count, tell, stop)
        designs = designs.joined(found).best(len(designs) + len(found))
        coverages.append(counted)
    return designs, added_coverage(coverages), tried_among


def _shortlist(
    candidates: list[_ScanCandidate], request: ScanLensRequest, stopped: bool
) -> list[_ScanCandidate]:
    """The most promising candidates that truly differ, for RayCrafter to check."""
    candidates = sorted(candidates, key=_promise)
    chosen = _truly_different(candidates, math.ceil(MEASURED_PER_DESIGN * request.designs))
    for count in range(request.fewest_lenses, request.most_lenses + 1):
        of_count = [each for each in candidates if len(each.parts) == count]
        fewest = (
            BUILT_OF_EACH_COUNT + 1 if request.most_lenses > GROWN_ABOVE else BEST_OF_EACH_COUNT
        )
        best_of_count = _truly_different(of_count, fewest)
        chosen += [each for each in best_of_count if each not in chosen]
    preferred = request.preferred_supplier
    if preferred is not None:  # the preferred supplier's own best must be among them
        own = [each for each in candidates if _wholly_of(each.parts, preferred)]
        chosen += [each for each in _truly_different(own, request.designs) if each not in chosen]
    chosen = with_coated(chosen, candidates, request)
    chosen.sort(key=_promise)
    return chosen[: request.designs] if stopped else chosen


def _judge_as_built(
    designs: list[FoundDesign],
    compared: list[FoundDesign],
    request: ScanLensRequest,
    progress: Progress,
    stop: Stop,
    best_so_far: BestSoFar,
) -> bool:
    """Work out the quality as built of the designs, then of those they are compared with.
    True if it was stopped before the end."""
    jobs = designs + compared
    best: AsBuilt | None = None
    for number, design in enumerate(jobs):

        def tell(fraction: float, text: str, number: int = number, name: str = design.name) -> None:
            progress(
                (number + fraction) / len(jobs),
                f"As built, design {number + 1} of {len(jobs)} ({name}): {text}",
            )

        found = number < len(designs)
        asked = (
            request
            if found
            else replace(request, as_built_builds=min(request.as_built_builds, COMPARED_BUILDS))
        )
        try:
            _add_as_built(design, asked, tell, stop, best if found else None)
        except Stopped:
            return True
        if found:
            best_so_far.add(design)
        built = design.measures.as_built
        if built is not None and (best is None or built.median_strehl > best.median_strehl):
            best = built
    return False


def put_scan_lens_on_bench(design: FoundDesign, request: ScanLensRequest) -> None:
    """``put_on_bench``. Where the focus is set for each wavelength, the bench that opens has the
    middle one, and its focus; the fixed beams beside it have them all, on one image plane."""
    light = _light(request)
    put_on_bench(design, light, request.scanner, mirror_width_mm=request.mirror_width_mm)
    if not request.one_at_a_time or design.state is None:
        return
    judged, every_colour = design.state, design.on_bench
    design.state, middle_nm = in_one_colour(judged, light)
    try:
        in_middle = _light(replace(request, wavelengths_nm=(middle_nm,)))
        refocus_evenly(design.state, in_middle)
        put_on_bench(design, in_middle, request.scanner, mirror_width_mm=request.mirror_width_mm)
    finally:
        design.state = judged
    if len(design.on_bench) > 1:  # else the scanner cannot be shown, and all are in one focus
        opens = with_own_focus(design.on_bench[0], middle_nm)
        design.on_bench = [opens, *every_colour[1:]]
    else:
        design.on_bench = every_colour


def _same_lenses(one: _ScanCandidate, other: _ScanCandidate) -> bool:
    """True for the same lenses with the mirror and the gaps the same as far as a mount holds them."""
    return one.parts == other.parts and all(
        abs(first - second) <= SAME_GAP_MM
        for first, second in zip(
            (one.mirror_mm, *one.gaps_mm), (other.mirror_mm, *other.gaps_mm), strict=True
        )
    )


def _with_the_best_together(
    chosen: list[FoundDesign], designs: list[FoundDesign], request: ScanLensRequest
) -> list[FoundDesign]:
    """The designs to list, and the best with all wavelengths in one focus: where one is used at a
    time, they are another answer."""
    if not request.one_at_a_time:
        return chosen
    together = sorted(designs, key=strehl_together, reverse=True)[:TOGETHER_LISTED]
    chosen = chosen + [each for each in together if not any(each is other for other in chosen)]
    return sorted(chosen, key=lambda design: design.score, reverse=True)


def _what_was_searched(request: ScanLensRequest, lenses: SearchLenses, light: Light) -> list[str]:
    """The first sentences of ``covered``: the lenses, and what is held."""
    law = "f-theta" if request.scan_law == "f-theta" else "f-tan-theta"
    return [
        room_sentence(request),
        f"{len(lenses.oriented.shapes)} lens shapes of {' and '.join(request.suppliers)} were "
        f"searched: round lenses with spherical surfaces, a clear diameter of at least "
        f"{CLEAR_SHARE_NEEDED * request.clear_diameter_needed_mm:.1f} mm (the light at the first "
        f"lens, with the mirror {request.least_mirror_room_mm:g} mm in front of it) and a diameter "
        f"up to {request.largest_diameter_mm:.1f} mm"
        + ("" if request.any_coating else ", sold with a coating made for all the wavelengths")
        + ".",
        left_out_sentence(lenses.left_out),
        f"The focal length is held at {request.focal_length_mm:g} mm wherever a gap can give it. "
        f"The mirror stands where each design is best, from {request.least_mirror_room_mm:g} to "
        f"{request.most_mirror_distance_mm:g} mm in front of the first glass; that of a "
        "bought lens is moved from its maker's place only where that helps.",
        f"Telecentric to within {request.telecentric_limit_deg:g} deg (the middle of the beam at "
        f"every scan angle), and the spot is within {request.scan_error_limit_percent:g} % of {law}: designs "
        "over these limits are left out.",
        light_sentence(request.beam_diameter_mm, request.beam_profile, request.lit_diameter_mm),
        *([OWN_FOCUS_SENTENCE] if request.one_at_a_time else []),
        *filter(None, [mirror_sentence(request)]),
        *limit_sentences(request),
    ]


def shares_of(request: ScanLensRequest) -> StepShares:
    """About what share of the time each step takes."""
    return step_shares(request, built=0.3, searched=0.8, weights=STAGE_WEIGHTS, adjust=0.12)


@between_cores()
def find_scan_lenses(
    request: ScanLensRequest,
    catalog: LensCatalog | None = None,
    progress: Progress | None = None,
    stop: Stop | None = None,
    on_better: Callable[[FoundDesign], None] | None = None,
) -> ScanLensResult:
    """Search the catalogue for scan lenses (module docstring).

    Parameters
    ----------
    request : ScanLensRequest
        What is wanted.
    catalog : LensCatalog, optional
        The packaged catalogue if left out.
    progress : callable, optional
        Called with the fraction done (0 to 1) and what is being done.
    stop : callable, optional
        Asked often; once it returns True the search ends soon with the best of what it has
        (designs then lack their quality as built, and ``covered`` says how far it got).
    on_better : callable, optional
        Called with each design that is the best so far (``FoundDesign.score``) once it has been
        measured, and again once it has been judged as built.

    Raises
    ------
    ValueError
        If the request makes no sense, or no lens of the catalogue can be used for it. A
        request that the lenses cannot meet is not an error: the result then has no designs,
        and ``covered`` says what stood in the way.
    """
    started = time.monotonic()
    report = progress or (lambda fraction, text: None)
    stop = stop or (lambda: False)
    best_so_far = BestSoFar(on_better)
    request = checked_scan(request)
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
            f"No lens of {' or '.join(request.suppliers)} can be used: with the mirror "
            f"{request.least_mirror_room_mm:g} mm in front, the light is "
            f"{request.clear_diameter_needed_mm:.1f} mm wide at the first lens, and lenses up to "
            f"{request.largest_diameter_mm:.1f} mm were looked at. "
            + left_out_sentence(lenses.left_out)
            + " Less room for the scanner, a smaller scan angle or a narrower beam needs narrower "
            "lenses."
        )
    task = _task(request, lenses.oriented)
    covered = _what_was_searched(request, lenses, task.light)
    # Those that are best with a focus for each wavelength are not those that are best with one
    # focus for all: both are looked for
    tasks = [task]
    if request.one_at_a_time:
        tasks.append(replace(task, light=replace(task.light, own_focus=False)))

    shares = shares_of(request)
    coverage: list[Coverage] = []
    of_each_use: list[list[_ScanCandidate]] = [[] for _ in tasks]
    done = 0.0
    smaller: list[Designs | None] = [None for _ in tasks]
    # Four and five are grown from three: those are searched even if only larger ones are wanted
    for count in range(min(GROWN_ABOVE, request.fewest_lenses), request.most_lenses + 1):
        share = shares.by_count.get(count, 0.0)
        for use, by in enumerate(tasks):

            def tell(
                fraction: float, text: str, base: float = done, share: float = share, use: int = use
            ) -> None:
                report(base + share * (use + fraction) / len(tasks), text)

            designs_found, numbers, tried_among = _searched_each_place(
                by, count, tell, stop, smaller[use]
            )
            smaller[use] = designs_found
            if count not in counts:
                continue
            if by is task:  # the others are looked for among the same
                coverage.append(numbers)
                covered.append(
                    scan_coverage_sentence(numbers, len(lenses.oriented.shapes), tried_among)
                )
            best = (
                designs_found.best(KEPT_OF_EACH_COUNT) if len(designs_found) else no_designs(count)
            )
            of_each_use[use] += _of_designs(by, best, lenses, request)
        if count in counts:
            done += share
        if stop():
            break
    stopped = stop()

    report(done, "Checking the best with RayCrafter's analyses")
    # What the designs are compared with need not keep the limits
    everything = lenses_without_limits(lenses, request, lambda: _lenses_for(request, table, False))
    free_task = replace(_task(request, everything.oriented), limits=None)
    achromat, achromat_note = _single_achromat(free_task, everything, request, catalog)
    pair, pair_note = _achromat_pair(free_task, everything, request, catalog)
    bought, others_to_buy, bought_notes = _lenses_to_buy(request, catalog)
    comparison_notes = [note for note in (achromat_note, pair_note, *bought_notes) if note]

    shortlist = in_turn([_shortlist(each, request, stopped) for each in of_each_use], _same_lenses)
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
            design = _measured(candidate, request, catalog)
        except ValueError as problem:
            dropped[f"RayCrafter refused it ({problem})"] += 1
            continue
        reason = _why_no_scan_lens(design, request)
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
    designs.sort(key=_promise_measured)  # the tolerance analysis takes these in this order
    stopped = stopped or (request.as_built and stop())
    if request.as_built and designs and not stopped:
        to_build = _designs_to_build(designs, request, _promise_measured)
        if request.most_lenses > GROWN_ABOVE:
            to_build = with_enough_of_each(to_build, designs)
        if request.one_at_a_time:
            together = sorted(designs, key=promise_together)[:TOGETHER_BUILT]
            to_build += [each for each in together if not any(each is other for other in to_build)]
        compared: list[FoundDesign] = [
            design for design in (achromat, pair, bought, *others_to_buy) if design is not None
        ]
        stopped = _judge_as_built(
            to_build,
            compared,
            request,
            lambda fraction, text: report(done + shares.build * fraction, text),
            stop,
            best_so_far,
        )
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
    designs = _with_the_best_together(
        _first_with_each_count(designs, request.designs), judged, request
    )
    give_ranks(designs)
    if len(designs) > 1:
        covered.append(tie_sentence(designs))
    if not designs:
        in_the_way = [] if stopped else _limits_in_the_way(request, table, counts)
        no_design = nothing_to_scan_with(request, coverage, dropped, stopped)
        covered += nothing_found_sentences(no_design, in_the_way, request)
    elif request.as_built and not stopped:
        covered.append(
            f"Ranked by the median Strehl ratio of {request.as_built_builds} builds, or of fewer "
            f"for a design clearly behind the best. A build counts by its worst point of the "
            f"field at its worst wavelength of "
            f"{', '.join(f'{w:g}' for w in as_built_wavelengths(request))} nm"
            + (", each in its own focus" if request.one_at_a_time else "")
            + ", and as good from "
            f"{GOOD_STREHL:g}. " + tolerance_sentence(request.build_limits)
        )
    if not stopped:
        stopped = advise_designs(
            designs,
            AdviceFor(advice_for_image, request),
            (request.as_built, request.adjustments),
            covered,
            lambda fraction, text: report(1.0 - shares.adjust * (1.0 - fraction), text),
            stop,
        )
    if designs:
        covered += filter(None, [poor_sentence(designs[0])])
        covered += [
            _compared_with(designs[0], design, request, catalog)
            for design in (bought, *others_to_buy)
            if design is not None
        ]
    for each in (*designs, achromat, pair, bought, *others_to_buy):
        if each is not None:
            put_scan_lens_on_bench(each, request)
    report(1.0, "Done")
    result = ScanLensResult(
        request=request,
        designs=designs,
        single_achromat=achromat,
        bought_lens=bought,
        comparison_notes=comparison_notes,
        coverage=coverage,
        covered=covered,
        stopped=stopped,
        seconds=time.monotonic() - started,
        achromat_pair=pair,
        others_to_buy=others_to_buy,
    )
    beside = [(achromat, "the best single achromat"), (pair, "the best pair of one achromat")]
    compare_lens_counts(
        result,
        judged,
        beside,
        counts,
        counts=range(1, request.most_lenses + 1),
        most_possible=MOST_LENSES,
    )
    return result
