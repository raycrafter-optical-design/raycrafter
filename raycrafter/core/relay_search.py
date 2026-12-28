"""Find a scan lens and a tube lens TOGETHER, both made of catalogue lenses (#593).

``find_scan_relays`` takes a ``RelayRequest`` (the objective's back aperture, the scanner and its
beam) and returns relays that truly differ, each an ordinary RayCrafter design measured with
RayCrafter's own analyses. Beside them stand the best scan lens and the best tube lens found APART
and put together, and pairs that can be bought. Only the light that arrives at the objective
counts: what one lens does wrong the other may undo.

**How.** ``relay_lists`` finds the promising relays with its own fast rays. The best that truly
differ are built (``relay_measures.build_relay``) and measured here; the most promising of those are
judged as built, by the same tolerance analysis as in the other searches, and that decides the rank.
Of the relays measured, which are the most promising is asked of a fast model of the builds
(``build_model``), as the third-order guess that the lists use says too little about them.

It has no Qt code.
"""

from __future__ import annotations

import math
import time
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, replace

import numpy as np
from scipy.optimize import minimize_scalar

from raycrafter.core import focusing
from raycrafter.core.adjustments import AdjustmentAdvice, relay_advice
from raycrafter.core.build_model import imaging_model
from raycrafter.core.fast_trace import Light
from raycrafter.core.found_on_bench import objective_for, put_on_bench
from raycrafter.core.lens_search import Found
from raycrafter.core.lens_shapes import LensShapeTable, lens_shape_table
from raycrafter.core.mounting_loss import mounting_loss_waves
from raycrafter.core.oriented_lenses import SearchLenses
from raycrafter.core.relay_lists import SearchedRelays, searched_relays
from raycrafter.core.relay_measures import (
    PERFECT_OBJECTIVE_F_NUMBER,
    RelayMeasures,
    beam_wander,
    build_relay,
    focus_relay,
    measure_relay,
    spacing_per_focus,
    without_objective,
)
from raycrafter.core.relay_request import (
    FEWEST_OF_SCAN_LENS,
    MOST_LENSES,
    MOST_OF_EACH,
    RelayRequest,
    checked_relay,
    objective_sentences,
    scanner_sentences,
)
from raycrafter.core.relay_result import (
    BETWEEN_PARTS,
    FOUND_APART,
    RelayDesign,
    RelayResult,
    gain_sentence,
    no_relay,
    pair_sentence,
    relay_coverage_sentences,
)
from raycrafter.core.relay_task import Relays, RelayTask
from raycrafter.core.scan_lens_combinations import twins_of
from raycrafter.core.scan_lens_measures import field_at_a_glance
from raycrafter.core.scan_lens_request import less_mirror_room
from raycrafter.core.scan_lens_result import poor_sentence
from raycrafter.core.scan_lens_search import _covers
from raycrafter.core.search_finish import (
    BestSoFar,
    adjustments_share,
    advise_designs,
    compare_lens_counts,
)
from raycrafter.core.search_limits import (
    compared_notes,
    gdd_of_lenses,
    limit_sentences,
    space_and_pulse,
    why_over_limits,
)
from raycrafter.core.searched_design import (
    GOOD_STREHL,
    AsBuilt,
    PlacedPart,
    Stopped,
)
from raycrafter.core.state import OpticalState
from raycrafter.core.tolerance_analyses import error_terms
from raycrafter.core.tolerancing import field_grid
from raycrafter.core.tube_lens_result import (
    BOUGHT,
    FOUND,
    FoundDesign,
    give_ranks,
    left_out_sentence,
    same_optics_note,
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
    _name,
    _truly_different,
    _wholly_of,
    as_built_wavelengths,
    refuse_unknown_parts,
    rms_error_waves,
    with_coated,
)
from raycrafter.lenscatalog import whitebox
from raycrafter.lenscatalog.catalog import (
    SCAN_LENSES,
    TUBE_LENSES,
    CatalogEntry,
    LensCatalog,
)
from raycrafter.lenscatalog.vendors import load_catalog

MOUNTING_LOSS_WEIGHT = 1.2
MEASURED_PER_DESIGN = 2.0  # relays that RayCrafter measures, for each that is wanted
EXTRA_AS_BUILT = 0
MODEL_BUILDS = 300
COMPARED_BUILDS = 20  # of each pair to buy, as in the scan lens search
PAIRS_TO_BUY = 3
WANDER_ROUNDING_PERCENT = 0.2  # more than asked that RayCrafter's own numbers may give
NEAR_THE_LIMIT = 0.85  # from this share of the limit on wander, a design says that it is on it
MAGNIFICATION_REACH = 0.3  # a pair to buy magnifies within this of what is asked
SAME_MAGNIFICATION = 0.02
COLLIMATING_STEPS = 8
MOST_COLLIMATING_STEP_MM = 40.0
# How far from the image of the mirror the objective may stand, as a share of its distance
OBJECTIVE_REACH = 0.25
# Where a bought scan lens's mirror is tried, from its maker's place, in its focal lengths
MIRROR_TRIALS = (-0.1, 0.0, 0.1)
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

    @property
    def glasses(self) -> list[tuple]:
        return [(twin,) for twin in self.twins]


def _light(request: RelayRequest) -> Light:
    assert request.beam_diameter_mm is not None and request.field_deg is not None
    return Light(
        request.beam_diameter_mm / 2.0,
        request.field_deg,
        request.wavelengths_nm,
        request.colours_together,
    )


def _task(request: RelayRequest, lenses: SearchLenses) -> RelayTask:
    assert request.magnification is not None and request.scan_focal_mm is not None
    assert request.most_mirror_distance_mm is not None and request.longest_mm is not None
    assert request.free_space_mm is not None and request.pulse_wavelength_nm is not None
    largest = request.gdd_limit_fs2
    assert request.back_aperture_mm is not None
    return RelayTask(
        lenses=lenses.oriented,
        light=_light(request),
        magnification=request.magnification,
        scan_focal_mm=request.scan_focal_mm,
        mirror_range_mm=(request.least_mirror_room_mm, request.most_mirror_distance_mm),
        objective_range_mm=(request.free_space_mm, request.longest_mm),
        longest_mm=request.longest_mm,
        wander_limit=request.wander_limit_percent / 100.0,
        back_aperture_mm=request.back_aperture_mm,
        mounting_loss_weight=MOUNTING_LOSS_WEIGHT if request.as_built else 0.0,
        gdd_fs2=(
            None if largest is None else gdd_of_lenses(lenses.oriented, request.pulse_wavelength_nm)
        ),
        largest_gdd_fs2=np.inf if largest is None else largest,
    )


def lens_counts_of(request: RelayRequest) -> list[tuple[int, int]]:
    """The numbers of lenses of scan lens and tube lens that a request allows."""
    return [
        (scan, tube)
        for scan in range(FEWEST_OF_SCAN_LENS, MOST_OF_EACH + 1)
        for tube in range(1, MOST_OF_EACH + 1)
        if request.fewest_lenses <= scan + tube <= request.most_lenses
    ]


def relay_name(parts: list[PlacedPart], scan_count: int) -> str:
    """The parts from the mirror to the objective: scan lens / tube lens."""
    return _name(parts[:scan_count]) + BETWEEN_PARTS + _name(parts[scan_count:])


def _of_relays(
    task: RelayTask, relays: Relays, lenses: SearchLenses, request: RelayRequest
) -> list[_RelayCandidate]:
    """The search's relays as parts to buy, best first."""
    if not len(relays):
        return []
    count = relays.scan_count
    traced, _, _, _ = task.trace_at(relays.combination, relays.gaps_mm, relays.mirror_mm)
    losses = mounting_loss_waves(
        task.lenses, relays.combination, relays.gaps_mm, relays.mirror_mm, task.light
    )
    focal = task.focal_length(relays.combination[:, :count], relays.gaps_mm[:, : count - 1])
    tube = task.focal_length(relays.combination[:, count:], relays.gaps_mm[:, count:])
    stands_for_it = twins_of(task.lenses)
    _, first_way = np.unique(task.lenses.shape_index, return_index=True)
    twins = stands_for_it[first_way][task.lenses.shape_index]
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
    light = _light(request)
    state = build_relay(
        catalog,
        candidate.parts,
        candidate.gaps_mm,
        candidate.mirror_mm,
        candidate.objective_mm,
        light,
        request.back_aperture_mm,
        candidate.focal_lengths_mm[1] / candidate.focal_lengths_mm[0],
    )
    focus_relay(state, light)
    measures, relay = measure_relay(
        state, light, catalog, request.back_aperture_mm, candidate.focal_lengths_mm
    )
    return RelayDesign(
        kind=kind,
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
            *(_on_the_wander_limit(relay, request) if kind == FOUND else []),
        ],
        space_and_pulse=space_and_pulse(without_objective(state), request),
        all_coated=candidate.all_coated,
        state=state,
        scan_count=candidate.scan_count,
        objective_distance_mm=candidate.objective_mm,
        relay=relay,
        mounting_loss_waves=candidate.mounting_loss_waves,
    )


def _on_the_wander_limit(relay: RelayMeasures, request: RelayRequest) -> list[str]:
    """Says so if the beam moves about as far as it may, as then the limit decided the design."""
    moves_percent, most_percent = 100.0 * relay.wander_share, request.wander_limit_percent
    if not NEAR_THE_LIMIT * most_percent <= moves_percent <= most_percent + WANDER_ROUNDING_PERCENT:
        return []
    return [
        f"The beam moves by {moves_percent:.1f} % of the back aperture over the scan, about as far as "
        f"the limit of {most_percent:g} % lets it: a lower limit gives another design, a higher one "
        "may give a sharper one"
    ]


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
        return "the beam wanders too far on the back aperture"
    return why_over_limits(design.space_and_pulse, request)


def _put_on_bench(designs: list[RelayDesign], request: RelayRequest) -> None:
    """Give each design its scan mirror and an objective of a real one's size, for the bench."""
    light = _light(request)
    assert request.back_aperture_mm is not None
    for design in designs:
        assert design.relay is not None
        width_mm = max(request.back_aperture_mm, design.relay.beam_mm)
        design.objective = objective_for(
            width_mm, request.objective_focal_mm, design.relay.objective_angle_deg
        )
        put_on_bench(design, light, request.scanner, design.objective, design.scan_count)


def _expected_error(design: RelayDesign, request: RelayRequest) -> float:
    """The RMS wavefront error (waves) of a relay as built at its worst point, as far as a few
    seconds tell; it chooses which relays are built in full. What errors of mounting add comes from
    the fast model of the builds (``build_model``) at the middle wavelength alone, and the design's
    own error from RayCrafter at all of them. Infinite if the design cannot be toleranced."""
    assert design.state is not None
    paper = rms_error_waves(min(design.measures.strehl))
    if not request.as_built:
        return paper
    wavelengths = request.wavelengths_nm
    try:
        grid = field_grid(design.state, [wavelengths[len(wavelengths) // 2]])
        model = imaging_model(design.state, grid, error_terms(design.state, []), [])
    except ValueError:
        return math.inf
    errors = model.draw(MODEL_BUILDS, np.random.default_rng(0))
    built = rms_error_waves(float(np.median(model.worst_strehl(errors)[0])))
    unbuilt = rms_error_waves(float(model.worst_strehl(0.0 * errors[:1])[0][0]))
    return math.sqrt(paper**2 + max(built**2 - unbuilt**2, 0.0))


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


def _to_build(designs: list[RelayDesign], request: RelayRequest) -> list[RelayDesign]:
    """Those to be judged as built, of designs sorted by their promise: the best, and with them
    the best of each number of lenses."""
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
    return with_coated(chosen, designs, request)


# ------------------------------------------------------------------ to buy


def _collimated(
    catalog: LensCatalog,
    parts: list[PlacedPart],
    gap_mm: float,
    mirror_mm: float,
    request: RelayRequest,
    scan_focal_mm: float,
    tube_focal_mm: float,
) -> tuple[OpticalState, float, float]:
    """A pair of lenses with the distance between them set for parallel light on the axis, and the
    objective where the mirror is imaged: the bench, that distance and the objective's.

    Raises
    ------
    ValueError
        If no distance makes the light parallel.
    """
    assert request.back_aperture_mm is not None and request.free_space_mm is not None
    light = _light(request)
    ideal_mm = PERFECT_OBJECTIVE_F_NUMBER * request.back_aperture_mm
    objective_mm = tube_focal_mm
    magnification = tube_focal_mm / scan_focal_mm
    for _ in range(COLLIMATING_STEPS):
        state = build_relay(
            catalog,
            parts,
            [gap_mm],
            mirror_mm,
            objective_mm,
            light,
            request.back_aperture_mm,
            magnification,
        )
        state.image_z = focusing.focus_z(state, focusing.FOCUS_ON_WAVEFRONT)
        behind_mm = state.image_z - state.elements[-1].z
        # The curvature of the light in front of the ideal lens, and what takes it out
        step_mm = -(1.0 / behind_mm - 1.0 / ideal_mm) * tube_focal_mm**2
        pupil_z = focusing.source_image_z(without_objective(state))
        built_mm = objective_mm  # where it stands in ``state``
        if pupil_z is not None:
            objective_mm = max(pupil_z - state.elements[-2].back_z, request.free_space_mm)
        if abs(step_mm) < 0.01 and abs(objective_mm - built_mm) < 0.1:
            return state, gap_mm, built_mm
        gap_mm += float(np.clip(step_mm, -MOST_COLLIMATING_STEP_MM, MOST_COLLIMATING_STEP_MM))
    raise ValueError("no distance between the two makes the light parallel")


def _where_the_beam_stays(
    catalog: LensCatalog,
    parts: list[PlacedPart],
    gap_mm: float,
    mirror_mm: float,
    objective_mm: float,
    request: RelayRequest,
    magnification: float,
) -> tuple[OpticalState, float]:
    """The relay with the objective where the beam wanders least, near ``objective_mm``, and that
    distance: found relays have it there too, and a user can put it there."""
    assert request.back_aperture_mm is not None and request.free_space_mm is not None
    light, back_aperture_mm = _light(request), request.back_aperture_mm

    def built(distance_mm: float) -> OpticalState:
        return build_relay(
            catalog,
            parts,
            [gap_mm],
            mirror_mm,
            float(distance_mm),
            light,
            back_aperture_mm,
            magnification,
        )

    nearest = max(request.free_space_mm, (1.0 - OBJECTIVE_REACH) * objective_mm)
    found = minimize_scalar(
        lambda distance_mm: beam_wander(built(distance_mm), light)[1],
        bounds=(nearest, max(nearest + 1.0, (1.0 + OBJECTIVE_REACH) * objective_mm)),
        method="bounded",
        options={"xatol": 0.5},
    )
    state = built(found.x)
    focus_relay(state, light)
    return state, float(found.x)


def _pair_to_buy(
    scan: CatalogEntry, tube: CatalogEntry, request: RelayRequest, catalog: LensCatalog
) -> RelayDesign:
    """A scan lens and a tube lens to buy, for the same light, the mirror near its maker's place
    where the image is best.

    Raises
    ------
    ValueError
        If they cannot be set up for this light.
    """
    assert request.back_aperture_mm is not None and request.magnification is not None
    light = _light(request)
    parts = [PlacedPart(each.vendor, each.part_number) for each in (scan, tube)]
    makers_mm = whitebox.scan_mirror_distance_mm(scan.part_number) or request.least_mirror_room_mm
    best = None
    focal_lengths_mm = float(scan.focal_length), float(tube.focal_length)
    gap_mm = sum(focal_lengths_mm)
    for share in MIRROR_TRIALS:
        mirror_mm = makers_mm + share * scan.focal_length
        if mirror_mm < min(makers_mm, request.least_mirror_room_mm):
            continue
        state, gap_mm, objective_mm = _collimated(
            catalog, parts, gap_mm, mirror_mm, request, *focal_lengths_mm
        )
        focus_relay(state, light)
        lowest, through, _ = field_at_a_glance(state)
        if best is None or lowest * through > best[0]:
            best = (lowest * through, state, gap_mm, mirror_mm, objective_mm)
    assert best is not None
    _, _, gap_mm, mirror_mm, objective_mm = best
    state, objective_mm = _where_the_beam_stays(
        catalog,
        parts,
        gap_mm,
        mirror_mm,
        objective_mm,
        request,
        focal_lengths_mm[1] / focal_lengths_mm[0],
    )
    measures, relay = measure_relay(
        state, light, catalog, request.back_aperture_mm, focal_lengths_mm
    )
    notes = [
        f"The mirror is {mirror_mm:.1f} mm in front of it; its maker's distance is {makers_mm:.1f} mm"
    ]
    notes += dict.fromkeys(each.split(": ", 1)[-1] for each in measures.warnings)
    if abs(relay.magnification / request.magnification - 1.0) > SAME_MAGNIFICATION:
        notes.append(
            f"It magnifies {relay.magnification:.2f} x, not {request.magnification:.2f} x: the same "
            f"beam at the mirror arrives {relay.beam_mm:.1f} mm wide and fills "
            f"{100.0 * relay.fills:.0f} % of the back aperture's diameter"
        )
    if measures.light_through < 0.999:
        notes.append(
            f"Only {100.0 * measures.light_through:.0f} % of the light at full scan gets through it"
        )
    for each in (scan, tube):
        if each.vendor == whitebox.VENDOR_NAME:
            made_for = whitebox.surrogate(each.part_number).vendor_field_deg
            if each is scan and made_for is not None and light.field_deg > made_for:
                notes.append(f"{each.part_number} is made for {made_for:g} deg")
    notes.append(
        "As built counts only errors in how each whole lens is mounted. Its maker's own tolerances "
        "and its transmission are not known"
    )
    space = space_and_pulse(without_objective(state), request)
    notes += less_mirror_room(mirror_mm, request.least_mirror_room_mm)
    notes += compared_notes(space, request)
    return RelayDesign(
        kind=BOUGHT,
        name=relay_name(parts, 1),
        parts=parts,
        part_focal_lengths_mm=list(focal_lengths_mm),
        coatings=[scan.coating, tube.coating],
        gaps_mm=[gap_mm],
        pupil_distance_mm=mirror_mm,
        suppliers=sorted({scan.vendor, tube.vendor}),
        merit_waves=None,
        spherical_sizes_waves=None,
        measures=measures,
        notes=notes,
        space_and_pulse=space,
        state=state,
        scan_count=1,
        objective_distance_mm=objective_mm,
        relay=relay,
    )


def _pairs_to_buy(
    request: RelayRequest, catalog: LensCatalog, stop: Stop
) -> tuple[list[RelayDesign], list[str]]:
    """Pairs of the catalogue's scan lenses and tube lenses that cover the wavelengths and magnify
    about as asked, each scan lens once, nearest first; and why any is missing."""
    low, high = min(request.wavelengths_nm), max(request.wavelengths_nm)
    span = f"{low:g} nm" if low == high else f"{low:g} to {high:g} nm"

    magnification = request.magnification
    assert magnification is not None

    def off(scan: CatalogEntry, tube: CatalogEntry) -> float:
        return abs(math.log(tube.focal_length / scan.focal_length / magnification))

    known = [entry for entry in catalog.values() if _covers(entry, low, high)]
    tubes = [entry for entry in known if entry.category == TUBE_LENSES]
    scans = whitebox.one_of_each(
        [entry for entry in known if entry.category == SCAN_LENSES], 0.5 * (low + high)
    )
    same_optics = {scan.part_number: same for scan, same in scans if same}
    pairs = [
        min(((scan, tube) for tube in tubes), key=lambda pair: (off(*pair), pair[1].part_number))
        for scan, _same in scans
        if tubes
    ]
    pairs = sorted(pairs, key=lambda pair: (off(*pair), pair[0].part_number))
    pairs = [pair for pair in pairs if off(*pair) <= MAGNIFICATION_REACH]
    if not pairs:
        return [], [
            f"No scan lens and tube lens of the catalogue that cover {span} magnify by about "
            f"{request.magnification:.3g}"
        ]
    bought: list[RelayDesign] = []
    said = []
    for scan, tube in pairs:
        if len(bought) == PAIRS_TO_BUY or stop():
            break
        try:
            design = _pair_to_buy(scan, tube, request, catalog)
            if scan.part_number in same_optics:
                design.same_optics = same_optics[scan.part_number]
                scans_named = f"{scan.part_number} or {design.same_optics}"
                design.name = f"{scans_named}{BETWEEN_PARTS}{tube.part_number}"
                design.notes.insert(0, same_optics_note(scan.part_number, design.same_optics))
            bought.append(design)
        except ValueError as reason:
            said.append(
                f"{scan.part_number} with {tube.part_number} could not be set up for this light: "
                f"{reason}"
            )
    return bought, said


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
    if it was stopped before the end."""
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
        asked = replace(request, as_built_builds=few) if design.kind == BOUGHT else request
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
    return relay_advice(
        design.state,
        as_built_wavelengths(request),
        design.scan_count - 1,
        spacing_per_focus(design.state, design.relay.tube_focal_length_mm),
        progress=progress,
        stop=stop,
    )


def _what_was_searched(request: RelayRequest, lenses: SearchLenses) -> list[str]:
    """The first sentences of ``covered``: what is the user's to check, and what is held."""
    assert request.scan_focal_mm is not None and request.tube_focal_mm is not None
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
        f"the mirror to the back aperture is at most {request.longest_mm:.0f} mm.",
        "The objective is taken as perfect, and stands where the beam moves least: within "
        f"{request.wander_limit_percent:g} % of its back aperture over the scan. All angles and "
        "colours are judged in ONE focus.",
        *limit_sentences(request),
    ]


def _checked_designs(
    shortlist: list[_RelayCandidate],
    request: RelayRequest,
    catalog: LensCatalog,
    progress: Progress,
    stop: Stop,
) -> tuple[list[RelayDesign], Counter]:
    """The shortlist measured by RayCrafter, most promising first, and why any was dropped."""
    designs: list[tuple[float, RelayDesign]] = []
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
        designs.append((_expected_error(design, request) if not stopped else 0.0, design))
    designs.sort(key=lambda each: each[0])
    return [design for _, design in designs], dropped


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
    design.notes += _over_the_wander_limit(design.relay, request)
    design.notes += compared_notes(design.space_and_pulse, request)
    return design, ""


def _not_kept(design: RelayDesign, request: RelayRequest) -> str:
    """Which of the limits a relay to compare with does not keep, in words."""
    assert design.relay is not None and design.space_and_pulse is not None
    said = _over_the_wander_limit(design.relay, request)
    return ". ".join([*said, *compared_notes(design.space_and_pulse, request)])


def _over_the_wander_limit(relay: RelayMeasures, request: RelayRequest) -> list[str]:
    if 100.0 * relay.wander_share <= request.wander_limit_percent + WANDER_ROUNDING_PERCENT:
        return []
    return [
        f"The beam moves by {100.0 * relay.wander_share:.1f} % of the back aperture over the scan, "
        f"more than the {request.wander_limit_percent:g} % asked for"
    ]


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
    return kept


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
    searched = searched_relays(task, counts, part(0.0, SEARCH_SHARE), stop, early)
    covered += relay_coverage_sentences(searched.coverage, counts)
    candidates = [
        each
        for relays in searched.relays.values()
        for each in _of_relays(task, relays, lenses, request)
    ]
    shortlist = _shortlist(candidates, request)
    if stop():
        shortlist = shortlist[: request.designs]

    checking = part(SEARCH_SHARE, CHECK_SHARE)
    checking(0.0, "Relays to compare with")
    apart, apart_note = _apart(task, searched, lenses, request, catalog)
    bought, notes = _pairs_to_buy(request, catalog, stop)
    comparison_notes = [note for note in (apart_note, *notes) if note]
    designs, dropped = _checked_designs(
        shortlist, request, catalog, lambda f, text: checking(0.2 + 0.8 * f, text), stop
    )
    for design in designs:
        best_so_far.add(design)
    if dropped:
        covered.append(
            "RayCrafter's own check dropped "
            + "; ".join(f"{count} relay(s) where {reason}" for reason, count in dropped.items())
            + "."
        )

    stopped = stop()
    if request.as_built and not stopped:
        chosen = _to_build(designs, request)
        compared = [each for each in (apart, *bought) if each is not None]
        stopped = _judge_as_built(
            chosen,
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

    designs.sort(key=lambda design: design.score, reverse=True)
    designs, preference_note = _apply_preference(designs, request)  # type: ignore[arg-type]
    if preference_note:
        covered.append(preference_note)
    judged = list(designs)
    designs = _listed(designs, request)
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
            f"wavelength of {', '.join(f'{w:g}' for w in as_built_wavelengths(request))} nm, and as "
            f"good from {GOOD_STREHL:g}. " + tolerance_sentence(has_image=False)
        )
        covered.append(
            "In a relay that spacing is the distance between scan lens and tube lens, or the "
            "objective's own focus. The objective itself is taken to be on the axis."
        )
    if not stopped:
        stopped = advise_designs(
            designs,
            lambda design, tell, stop: _advice_for_relay(design, request, tell, stop),
            (request.as_built, request.adjustments),
            covered,
            part(1.0 / scale - adjust_share, adjust_share),
            stop,
            has_image=False,
        )
    _put_on_bench([*designs, *(each for each in (apart, *bought) if each is not None)], request)
    as_many, not_kept = None, ""
    if apart is not None:
        not_kept = _not_kept(apart, request)
        as_many = next((each for each in judged if each.lens_count <= apart.lens_count), None)
    gain = gain_sentence(designs[0] if designs else None, apart, as_many, not_kept)
    if gain:
        covered.insert(0, gain)
    for each in bought if designs else []:
        assert each.space_and_pulse is not None
        less_room = less_mirror_room(each.pupil_distance_mm, request.least_mirror_room_mm)
        limits = ". ".join([*less_room, *compared_notes(each.space_and_pulse, request)])
        covered.append(pair_sentence(designs[0], each, limits))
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
    )
    totals = sorted({scan + tube for scan, tube in counts})
    compare_lens_counts(result, judged, [], totals, counts=totals, most_possible=MOST_LENSES)
    return result
