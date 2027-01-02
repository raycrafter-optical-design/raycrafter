"""Find a tube lens made of catalogue lenses that is better than one achromat (#593, recipe E).

``find_tube_lenses`` takes a ``TubeLensRequest`` and returns about ten designs that are truly
different from each other, each an ordinary RayCrafter design measured with RayCrafter's own
analyses, beside the two things one would otherwise buy: the best single achromat, and the
catalogue's tube lens nearest in focal length that covers the wavelengths (or a plain statement
that none does).

**How.** ``lens_search`` ranks every pair, and every triple among the lenses, with fast code. The
best of each number of lenses that differ enough (``are_alike``) are built as benches and
measured (``searched_design``); a design that RayCrafter finds light lost in, light outside a
clear aperture in, or glass too close in, is dropped. Then comes the quality AS BUILT: a design
that is excellent on paper may be impossible to build (the best triple for the visible has a
Strehl ratio of 0.98 on paper and a median of 0.40 built with the default tolerances), so the
designs are ranked by the median Strehl ratio of the tolerance analysis's builds, not by the
paper value. That analysis takes most of the time, so it is run on the most promising only
(``_promise``), and one that is clearly behind the best after a few builds gets no more
(``_is_behind``). Designs too close to call share a rank (``tube_lens_result.give_ranks``).

**The focal length** is the one asked for wherever a gap can give it (``lens_search``), so that the
designs, the achromat and the bought lens are compared at the same speed of beam. The tolerance is
used only for a design that cannot reach it, and that design's notes say so.

**What is not searched.** Lenses narrower than the whole light at the first lens (one further
back could be narrower); aspheres, cylinders and complete designs; parts without a coating made
for the wavelengths, unless any coating is allowed; with very many lenses, triples with the
widest of them (only the ``MOST_LENSES_FOR_TRIPLES`` narrowest are tried). A triple's first gap
starts at a few lengths (``lens_search.FIRST_GAP_SHARES``) and only the best have their gaps
moved, so a design that is poor at all of those and good in between is missed. The result says
what was covered in ``covered``.

It has no Qt code.
"""

from __future__ import annotations

import math
import re
import time
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from typing import TypeVar

import numpy as np

from raycrafter.core import fast_trace
from raycrafter.core.adjustments import AdjustmentAdvice, imaging_advice
from raycrafter.core.build_limits import FIXED_THERE, FROM_SOURCE, IN_XY
from raycrafter.core.fast_trace import Light
from raycrafter.core.imaging_request import ImagingRequest
from raycrafter.core.lens_search import Coverage, Found, SearchTask, search
from raycrafter.core.lens_shapes import LensShape, LensShapeTable, lens_shape_table
from raycrafter.core.oriented_lenses import (
    OrientedLenses,
    SearchLenses,
    glass_key,
    has_coating_for,
    lenses_for_search,
)
from raycrafter.core.own_design_parabolas import is_parabola
from raycrafter.core.relay_request import RelayRequest, light_of
from raycrafter.core.scanner_setting import ScannerSetter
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
    lenses_without_limits,
    limit_sentences,
    limits_in_the_way,
    nothing_found_sentences,
    space_and_pulse,
    task_limits,
    why_over_limits,
)
from raycrafter.core.search_pupil import fill_factor
from raycrafter.core.searched_design import (
    GOOD_STREHL,
    AsBuilt,
    DesignMeasures,
    PlacedPart,
    Stopped,
    as_built,
    build_bought_lens,
    build_design,
    measure_as_asked,
    refocus,
)
from raycrafter.core.state import OpticalState
from raycrafter.core.tolerance_terms import error_terms, fine_terms_of
from raycrafter.core.tube_lens_distance import best_distance, good_range_mm
from raycrafter.core.tube_lens_request import (
    MOST_LENSES,
    LensChoice,
    TubeLensRequest,
    checked,
)
from raycrafter.core.tube_lens_result import (
    BOUGHT,
    FOUND,
    LEFT_OUT_BY_NAME,
    OTHER_SUPPLIER,
    SINGLE_ACHROMAT,
    WRONG_SIZE,
    FoundDesign,
    TubeLensResult,
    bought_sentence,
    coverage_sentence,
    give_ranks,
    left_out_sentence,
    nothing_found,
    tie_sentence,
    tolerance_sentence,
)
from raycrafter.core.wavelength_uses import Use, judged_wavelengths, uses_of
from raycrafter.core.work_sharing import between_cores
from raycrafter.lenscatalog.catalog import (
    ACHROMATIC_TRIPLETS,
    ACHROMATS,
    TUBE_LENSES,
    UNCOATED,
    CatalogEntry,
    LensCatalog,
)
from raycrafter.lenscatalog.vendors import load_catalog

Progress = Callable[[float, str], None]
Stop = Callable[[], bool]

# Lenses (each way round counted) among which every triple is tried. The time goes with the
# cube: 330 take about two minutes on a slow computer. With clearly more, the narrowest are
# taken.
MOST_LENSES_FOR_TRIPLES = 330
CLEAR_SHARE_NEEDED = 0.995  # of the light's width at the first lens: allows for rounding
# How many designs RayCrafter measures, and how many more than are returned get the tolerance
# analysis, so that its ranking has something to choose from
MEASURED_PER_DESIGN = 2.4
EXTRA_AS_BUILT = 2
COATED_JUDGED = 2  # with any coating: designs whose lenses all have one for the wavelengths
OTHERS_AS_BUILT = 4  # with a preferred supplier: designs with another's lens, beside its own
BEST_OF_EACH_COUNT = 2  # designs of each number of lenses that are always checked
# The single achromat to beat may be this far from the focal length (the catalogue's 200 mm
# achromats are 199 to 202 mm at other wavelengths) ...
ACHROMAT_FOCAL_TOLERANCE = 0.025
ACHROMAT_FOCAL_REACH = 0.25  # the nearest achromat is shown if it is no further off than this
# ... and a bought lens is "nearest" only within this much of it
BOUGHT_FOCAL_REACH = 0.5
# Waves of RMS error as built for each wave of spherical aberration that the surfaces cancel
# among themselves (``Sums.spherical_sizes_waves``). Measured on 55 pairs and triples for
# f = 200 mm in two bands, 60 builds each (#593): the weight that explains each design's loss
# has a median of 0.037 (quartiles 0.029 and 0.049). It is a warning sign and no more: alone it
# does not rank the designs (rank correlation with the built median -0.06); added to the error
# on paper it raises that from 0.71 to 0.76. So it only chooses which designs are analysed.
SPHERICAL_SIZE_WEIGHT = 0.03
STAGE_WEIGHTS = {1: 0.01, 2: 0.05, 3: 0.94}
COATED_FOR_OTHERS = (
    ": outside its range a coating can reflect more than bare glass, and is counted here as bare"
)
# A design gets no more builds once its median is behind the best one's by more than this, and by
# more than this many standard errors
CLEARLY_BEHIND_STREHL = 0.03
CLEARLY_BEHIND_ERRORS = 3.0
FOCAL_LENGTH_SHOWN = 1e-3  # a focal length further off than this, as a share, gets a note
SAME_DIAMETER_MM = 0.3  # lenses whose diameters differ by less fit the same mount


# The requests whose searches share the functions below
AnyRequest = TubeLensRequest | RelayRequest | ImagingRequest


def _wanted(request: AnyRequest) -> Callable[[CatalogEntry], str | None]:
    """What a request says of a catalogue part: None to take it, or why not."""
    needed = CLEAR_SHARE_NEEDED * request.clear_diameter_needed_mm
    leave_out = set(request.leave_out)

    def reason(entry: CatalogEntry) -> str | None:
        if entry.vendor not in request.suppliers:
            return OTHER_SUPPLIER
        if entry.part_number in leave_out:
            return LEFT_OUT_BY_NAME
        diameter = entry.glass_diameter_mm
        too_small = (
            request.smallest_diameter_mm is not None and diameter < request.smallest_diameter_mm
        )
        assert request.largest_diameter_mm is not None
        if (
            2.0 * entry.semi_aperture < needed
            or too_small
            or diameter > request.largest_diameter_mm
        ):
            return WRONG_SIZE
        return None

    return reason


def refuse_unknown_parts(request: LensChoice, catalog: LensCatalog) -> None:
    """``ValueError`` if a part to leave out is not in the catalogue: a slip of the pen, or the
    part would be used after all."""
    in_catalogue = {entry.part_number for entry in catalog.values()}
    unknown = [part for part in request.leave_out if part not in in_catalogue]
    if unknown:
        raise ValueError(f"Not in the catalogue, so it cannot be left out: {', '.join(unknown)}")


def _lenses_for(
    request: AnyRequest, table: LensShapeTable, within_limits: bool = True
) -> SearchLenses:
    """The lenses a request allows, as arrays at its wavelengths; ``within_limits`` False for
    those too that stretch a pulse too much."""
    found = lenses_for_search(
        table,
        request.wavelengths_nm,
        _wanted(request),
        CLEAR_SHARE_NEEDED * request.clear_diameter_needed_mm / 2.0,
        request.any_coating,
        request.preferred_supplier,
        too_narrow=WRONG_SIZE,
    )
    return lenses_within_limits(found, request) if within_limits else found


def _light_at(request: TubeLensRequest, focal_mm: float) -> Light:
    """The light of a design of this focal length: the request's, or with ``fixed_na`` a beam and an
    angle that give the same NA and the same width at its focus."""
    light = _light(request)
    if not request.fixed_na:
        return light
    times = focal_mm / request.focal_length_mm
    return replace(
        light,
        semi_diameter_mm=times * light.semi_diameter_mm,
        field_deg=math.degrees(math.atan(math.tan(math.radians(light.field_deg)) / times)),
    )


def _light(request: TubeLensRequest) -> Light:
    return Light(
        request.lit_diameter_mm / 2.0,
        request.field_deg,
        request.wavelengths_nm,
        request.colours_together,
        own_focus=one_at_a_time(request),
        flat_field=getattr(request, "flat_field", True),
        fill_factor=fill_factor(
            request.beam_diameter_mm, request.beam_profile, request.lit_diameter_mm
        ),
    )


def _task(request: TubeLensRequest, lenses: OrientedLenses) -> SearchTask:
    assert request.pupil_distance_mm is not None and request.longest_mm is not None
    assert request.least_room_behind_mm is not None
    return SearchTask(
        lenses=lenses,
        light=_light(request),
        focal_length_mm=request.focal_length_mm,
        focal_tolerance=request.focal_tolerance_percent / 100.0,
        pupil_distance_mm=request.pupil_distance_mm,
        longest_mm=request.longest_mm,
        least_room_behind_mm=request.least_room_behind_mm,
        limits=task_limits(request, lenses, request.pupil_distance_mm),
    )


def _simple_merit(request: TubeLensRequest, table: LensShapeTable, stop: Stop) -> float:
    """The merit (waves) of the best single lens or pair for a request; infinite if none."""
    lenses = _lenses_for(request, table).oriented
    if not len(lenses):
        return math.inf
    task = _task(request, lenses)
    merits = []
    for count in range(1, min(2, request.most_lenses) + 1):
        found, _coverage = search(task, count, lambda fraction, text: None, stop)
        merits += [float(found.merit[0])] if len(found) else []
    return min(merits, default=math.inf)


def _limits_in_the_way(
    request: TubeLensRequest, table: LensShapeTable, counts: list[int]
) -> list[str]:
    """``limits_in_the_way`` among all the lenses, those left out for a limit too."""
    everything = _lenses_for(request, table, within_limits=False).oriented
    if not len(everything):
        return []
    return limits_in_the_way(_task(request, everything), counts, request)


@dataclass
class _Candidate:
    """A combination the search found, before RayCrafter has looked at it."""

    parts: list[PlacedPart]
    shapes: list[LensShape]
    part_focal_lengths_mm: list[float]
    coatings: list[str]
    gaps_mm: list[float]
    focus_mm: float
    merit_waves: float
    spherical_sizes_waves: float
    any_coating_notes: list[str]

    @property
    def all_coated(self) -> bool:
        """True if every lens has a coating made for the wavelengths."""
        return not self.any_coating_notes

    @property
    def glasses(self) -> list[tuple]:
        return [glass_key(shape) for shape in self.shapes]


_AnyCandidate = TypeVar("_AnyCandidate", bound=_Candidate)  # a scan lens's has more to it
_AnyDesign = TypeVar("_AnyDesign", bound=_Candidate | FoundDesign)


def _candidates(found: Found, lenses: SearchLenses, request: LensChoice) -> list[_Candidate]:
    """The search's combinations as parts to buy, best first."""
    oriented = lenses.oriented
    candidates = []
    for row in range(len(found)):
        indices = [int(index) for index in found.combination[row]]
        shape_indices = [int(oriented.shape_index[index]) for index in indices]
        bought = [lenses.parts[index] for index in shape_indices]
        notes = [
            f"{part.part_number} has no coating made for these wavelengths ({part.coating})"
            + ("" if part.coating == UNCOATED else COATED_FOR_OTHERS)
            for part in {id(each): each for each in bought}.values()
            if not has_coating_for(part, request.wavelengths_nm)
        ]
        candidates.append(
            _Candidate(
                parts=[
                    PlacedPart(part.vendor, part.part_number, bool(oriented.reversed[index]))
                    for part, index in zip(bought, indices, strict=True)
                ],
                shapes=[oriented.shapes[index] for index in shape_indices],
                # The part's own: one shape's parts are listed with focal lengths up to 4 % apart
                part_focal_lengths_mm=[float(part.focal_length) for part in bought],
                coatings=[part.coating for part in bought],
                gaps_mm=[float(gap) for gap in found.gaps_mm[row]],
                focus_mm=float(found.focus_mm[row]),
                merit_waves=float(found.merit[row]),
                spherical_sizes_waves=float(found.spherical_sizes_waves[row]),
                any_coating_notes=notes,
            )
        )
    return candidates


def are_alike(one: list[tuple], other: list[tuple]) -> bool:
    """True if two designs, given as the glass of each of their lenses
    (``oriented_lenses.glass_key``), are too alike to list both: the same number of lenses, and
    fewer than half of them (one of two, two of three) of another glass, in whatever order. The
    same lens turned round, with another coating or of another diameter is the same glass, so a
    design and its mirror image are alike."""
    if len(one) != len(other):
        return False
    shared = sum((Counter(one) & Counter(other)).values())
    return len(one) - shared < math.ceil(len(one) / 2)


def _truly_different(candidates: Sequence[_AnyCandidate], most: int) -> list[_AnyCandidate]:
    """The first ``most`` candidates that are not alike any taken before them."""
    taken: list[_AnyCandidate] = []
    for candidate in candidates:
        if len(taken) >= most:
            break
        if not any(are_alike(candidate.glasses, other.glasses) for other in taken):
            taken.append(candidate)
    return taken


def _first_with_each_count(
    designs: list[FoundDesign], most: int, fewest: int = 2
) -> list[FoundDesign]:
    """The first ``most`` designs, but with the best design of ``fewest`` lenses and of more among
    them where there is one: it takes the place of the last design whose number of lenses is
    there more than once."""
    kept = designs[:most]
    for design in designs[most:]:
        count = len(design.parts)
        if count < fewest or any(len(other.parts) == count for other in kept):
            continue
        for position in reversed(range(len(kept))):
            same = sum(len(other.parts) == len(kept[position].parts) for other in kept)
            if same > 1:
                del kept[position]
                kept.append(design)
                break
    return kept


def _designs_to_build(
    designs: list[FoundDesign],
    request: LensChoice,
    promise: Callable[[FoundDesign], float] | None = None,
) -> list[FoundDesign]:
    """The most promising of the measured designs (given in that order), to be judged as built.
    With a preferred supplier those of its lenses alone fill the list, and only the most
    promising of the others are tried against them. ``promise`` is what they were sorted by, if
    not ``_promise_measured``."""
    most = request.designs + EXTRA_AS_BUILT
    preferred = request.preferred_supplier
    by_promise = promise or _promise_measured
    if preferred is None:
        chosen = _first_with_each_count(designs, most)
        more = with_coated(chosen, designs, request)
        return chosen if len(more) == len(chosen) else sorted(more, key=by_promise)
    own = [design for design in designs if _wholly_of(design.parts, preferred)]
    others = [design for design in designs if not _wholly_of(design.parts, preferred)]
    chosen = _first_with_each_count(own, most)
    chosen += _first_with_each_count(others, max(OTHERS_AS_BUILT, most - len(chosen)))
    return sorted(with_coated(chosen, designs, request), key=by_promise)


def with_coated(
    chosen: list[_AnyDesign], everyone: Sequence[_AnyDesign], request: LensChoice
) -> list[_AnyDesign]:
    """The chosen designs and, with any coating allowed, the first ``COATED_JUDGED`` of everyone's
    whose lenses all have a coating for the wavelengths: the result says what the others gain."""
    if not request.any_coating:
        return chosen
    coated = [design for design in everyone if design.all_coated][:COATED_JUDGED]
    return chosen + [design for design in coated if design not in chosen]


def _name(parts: list[PlacedPart]) -> str:
    return " + ".join(
        part.part_number + (" (turned round)" if part.reversed else "") for part in parts
    )


def _wholly_of(parts: list[PlacedPart], supplier: str) -> bool:
    return all(part.vendor == supplier for part in parts)


def _measured(
    candidate: _Candidate, request: TubeLensRequest, catalog: LensCatalog, kind: str = FOUND
) -> FoundDesign:
    """A candidate as a design, measured by RayCrafter's analyses at its best image plane.

    Raises
    ------
    ValueError
        If RayCrafter cannot place the lenses like this.
    """
    assert request.pupil_distance_mm is not None

    def set_up(light: Light) -> tuple[OpticalState, DesignMeasures]:
        assert request.pupil_distance_mm is not None
        state = build_design(
            catalog,
            candidate.parts,
            candidate.gaps_mm,
            request.pupil_distance_mm,
            light,
            candidate.focus_mm,
        )
        refocus(state, light)
        return state, measure_as_asked(state, light, catalog)

    state, measures = set_up(_light(request))
    focal_mm = measures.focal_length_mm
    if request.fixed_na and abs(focal_mm / request.focal_length_mm - 1.0) > FOCAL_LENGTH_SHOWN:
        state, measures = set_up(_light_at(request, focal_mm))
    return FoundDesign(
        kind=kind,
        name=_name(candidate.parts),
        parts=candidate.parts,
        part_focal_lengths_mm=candidate.part_focal_lengths_mm,
        coatings=candidate.coatings,
        gaps_mm=candidate.gaps_mm,
        pupil_distance_mm=request.pupil_distance_mm,
        suppliers=sorted({part.vendor for part in candidate.parts}),
        merit_waves=candidate.merit_waves,
        spherical_sizes_waves=candidate.spherical_sizes_waves,
        measures=measures,
        notes=[*candidate.any_coating_notes, *_notes_on(candidate, measures, request)],
        space_and_pulse=space_and_pulse(state, request),
        all_coated=candidate.all_coated,
        state=state,
    )


def _notes_on(
    candidate: _Candidate, measures: DesignMeasures, request: TubeLensRequest
) -> list[str]:
    """What to know of a design beyond its numbers."""
    notes = []
    if abs(measures.focal_length_mm / request.focal_length_mm - 1.0) > FOCAL_LENGTH_SHOWN:
        why = (
            "one lens has no gap to set it by"
            if len(candidate.parts) == 1
            else "no gaps between these lenses that were found, within the other limits, give that"
        )
        notes.append(
            f"Its focal length is {measures.focal_length_mm:.1f} mm, not "
            f"{request.focal_length_mm:g} mm: {why}"
        )
    if request.colours_together and measures.lateral_colour_um > measures.airy_radius_um:
        notes.append(
            f"The wavelengths land {measures.lateral_colour_um:.1f} um apart at full field, more "
            f"than the Airy radius ({measures.airy_radius_um:.1f} um): the Strehl ratios, of one "
            "wavelength at a time, do not show that"
        )
    diameters = sorted(shape.outer_diameter_mm for shape in candidate.shapes)
    if diameters[-1] - diameters[0] > SAME_DIAMETER_MM:
        notes.append(
            f"Its lenses are {diameters[0]:g} to {diameters[-1]:g} mm wide: each needs a mount "
            "made for its own diameter"
        )
    return notes


def _why_dropped(design: FoundDesign, request: TubeLensRequest, clearance_mm: float) -> str:
    """Why RayCrafter's check refuses a design the fast code let through; "" if it does not."""
    measures = design.measures
    if measures.light_through < 0.999:
        return "light is lost at a rim"
    if measures.warnings:
        return "light passes outside a clear aperture"
    if measures.smallest_air_mm is not None and measures.smallest_air_mm < 0.9 * clearance_mm:
        return "two lenses come too close"
    off = abs(measures.focal_length_mm / request.focal_length_mm - 1.0)
    if not off <= 1.05 * request.focal_tolerance_percent / 100.0 + FOCAL_LENGTH_SHOWN:
        return "the focal length is out of tolerance"
    assert design.space_and_pulse is not None
    return why_over_limits(design.space_and_pulse, request)


def as_built_wavelengths(request: AnyRequest) -> list[float]:
    """The wavelengths a design is judged at as built: those of the design itself. With fewer the
    builds could seem better than the design (#593: in the visible, three wavelengths gave a
    worst Strehl ratio up to 0.08 above that of seventeen). Where one is used at a time, those of
    ``wavelength_uses``."""
    if one_at_a_time(request):
        return judged_wavelengths(request.wavelengths_nm)
    return list(request.wavelengths_nm)


def one_at_a_time(request: AnyRequest) -> bool:
    """True if the focus is set again for each wavelength of the light (#636)."""
    return bool(getattr(request, "one_at_a_time", False))


def advice_for_image(
    design: FoundDesign, request: AnyRequest, progress: Progress, stop: Stop
) -> AdjustmentAdvice:
    """What to make adjustable in a design with an image, judged as its builds are: a collimator with
    its source where the errors put it, not with the parallel beam moved instead (#611)."""
    assert design.state is not None
    state = design.state
    if request.build_limits.can_set_source:  # the scanner is set before anything else is
        state = request.build_limits.with_source_moved().put_on(state)
    if request.build_limits.source_name == FROM_SOURCE:
        from raycrafter.core.turned_design import advice_for_collimator

        assert isinstance(request, TubeLensRequest)
        return advice_for_collimator(design.state, request, progress, stop)
    wavelengths = as_built_wavelengths(request)
    if one_at_a_time(request):  # each has a focus of its own: the middle one stands for them
        wavelengths = [request.wavelengths_nm[len(request.wavelengths_nm) // 2]]
    return imaging_advice(state, wavelengths, progress=progress, stop=stop)


def _is_behind(so_far: AsBuilt, best: AsBuilt | None) -> bool:
    """True if a design's builds so far put it clearly behind the best design yet."""
    if best is None:
        return False
    behind = best.median_strehl - so_far.median_strehl
    error = math.hypot(best.median_error, so_far.median_error)
    return behind > max(CLEARLY_BEHIND_STREHL, CLEARLY_BEHIND_ERRORS * error)


def _add_as_built(
    design: FoundDesign,
    request: AnyRequest,
    progress: Progress,
    stop: Stop,
    best: AsBuilt | None = None,
) -> None:
    """Work out a design's quality as built; one that cannot be toleranced gets a note. With
    ``best``, the best of the designs so far, it is given up once it is clearly behind that.

    Raises
    ------
    searched_design.Stopped
        If the search was stopped meanwhile: the design then has no quality as built.
    """
    assert design.state is not None
    limits = request.build_limits
    design.state = limits.put_on(design.state)
    setter = _scanner_setter(design, request) if limits.can_set_source else None
    both = 0.5 if setter is not None else 1.0
    is_moved = limits.source_moves != FIXED_THERE
    along_y = any(map(is_parabola, design.state.elements))  # judged in one direction (#631)
    wavelengths = as_built_wavelengths(request)
    alone: list[Use] = [(each,) for each in wavelengths] if one_at_a_time(request) else []
    uses = uses_of(wavelengths) if alone else []
    try:
        judged = design.state
        if limits.source_name == FROM_SOURCE:  # a collimator, looked for the other way round
            from raycrafter.core.turned_design import to_judge

            assert isinstance(request, TubeLensRequest)
            judged = to_judge(judged, request)
        built = as_built(
            judged,
            wavelengths,
            request.as_built_builds,
            lambda fraction, text: progress(both * fraction, text),
            stop,
            lambda so_far: _is_behind(so_far, best),
            setter if is_moved else None,
            along_y,
            uses,
        )
        if setter is not None:  # the same builds, as the random numbers are the same
            other = as_built(
                judged,
                wavelengths,
                built.builds,
                lambda fraction, text: progress(both * (1.0 + fraction), text),
                stop,
                setter=None if is_moved else setter,
                along_y=along_y,
                uses=alone,
            ).each
            unset, as_set = (other, built.each) if is_moved else (built.each, other)
            built.each_unset = unset if is_moved else []
            built.scanner = setter.figures(limits.source_moves, unset, as_set)
        if fine_terms_of(error_terms(judged, [])):  # of mirrors: the same builds, better aligned
            fine_deg = judged.tolerances.mirror_fine_tilt_deg
            aligned = replace(
                judged, tolerances=replace(judged.tolerances, mirror_coarse_tilt_deg=fine_deg)
            )
            built.fine = as_built(
                aligned,
                wavelengths,
                built.builds,
                lambda fraction, text: progress(1.0, f"after fine alignment, {text}"),
                stop,
                setter=setter if is_moved else None,
                along_y=along_y,
                uses=uses,
            )
        if judged is not design.state and built.adjusted_gap is not None:
            number = len(design.parts) - built.adjusted_gap  # counted from the other end
            built = replace(built, adjusted_gap=number or None)
        design.measures.as_built = built
    except ValueError as reason:
        design.notes.append(f"Not judged as built: {reason}")


def _scanner_setter(design: FoundDesign, request: AnyRequest) -> ScannerSetter:
    """What sets the scanner in the builds of a design; one that cannot be moved is centred too, to see what
    that would be worth."""
    assert design.state is not None
    limits = request.build_limits
    moves = IN_XY if limits.source_moves == FIXED_THERE else limits.source_moves
    relay = getattr(design, "relay", None)
    if relay is None or not isinstance(request, RelayRequest):
        return ScannerSetter(design.state, limits, moves)
    return ScannerSetter(
        design.state,
        limits,
        moves,
        True,
        request.takes_beam_mm,
        float(relay.lit_mm),
        light_of(request).fill_factor,
    )


def _expected_error(error_waves: float, spherical_sizes_waves: float) -> float:
    """A guess of the RMS wavefront error of a design as built, in waves: its error on paper,
    with ``SPHERICAL_SIZE_WEIGHT`` waves for each wave of spherical aberration that its
    surfaces cancel among themselves (a design that balances several waves is spoilt by a small
    decentre). It only decides which designs are looked at more closely: see the constant."""
    return math.hypot(error_waves, SPHERICAL_SIZE_WEIGHT * spherical_sizes_waves)


def rms_error_waves(strehl: float) -> float:
    """The RMS wavefront error that gives a Strehl ratio, by Marechal's rule, in waves."""
    return math.sqrt(-math.log(max(strehl, 1e-6))) / (2.0 * math.pi)


def _promise(candidate: _Candidate) -> float:
    """How promising a combination of the search is as built; lower is better."""
    return _expected_error(candidate.merit_waves, candidate.spherical_sizes_waves)


def _promise_measured(design: FoundDesign) -> float:
    """The same of a design RayCrafter has measured, from its worst Strehl ratio on paper."""
    return _promise_at(min(design.measures.strehl), design)


def promise_together(design: FoundDesign) -> float:
    """``_promise_measured`` with all wavelengths in one focus."""
    return _promise_at(min(design.measures.strehl_in_one_focus or design.measures.strehl), design)


def _promise_at(strehl: float, design: FoundDesign) -> float:
    return _expected_error(rms_error_waves(strehl), design.spherical_sizes_waves or 0.0)


def _single_achromat(
    request: TubeLensRequest, lenses: SearchLenses, catalog: LensCatalog
) -> tuple[FoundDesign | None, str]:
    """The best single achromat for the light, and what to say if there is none or it is not
    of the focal length asked for."""
    oriented = lenses.oriented
    light = _light(request)
    focal = 1.0 / oriented.power[:, light.reference]
    is_achromat = np.array(
        [
            oriented.shapes[index].kind in (ACHROMATS, ACHROMATIC_TRIPLETS)
            for index in oriented.shape_index
        ],
        dtype=bool,
    )
    if not is_achromat.any():
        return None, "No achromat among the lenses that were searched"
    off = np.where(is_achromat, np.abs(focal / request.focal_length_mm - 1.0), np.inf)
    reach = max(ACHROMAT_FOCAL_TOLERANCE, request.focal_tolerance_percent / 100.0)
    note = ""
    if off.min() > ACHROMAT_FOCAL_REACH:
        return None, (
            f"No single achromat among the lenses searched has a focal length within "
            f"{100 * ACHROMAT_FOCAL_REACH:.0f} % of {request.focal_length_mm:g} mm"
        )
    if off.min() > reach:
        nearest = float(focal[int(np.argmin(off))])
        note = (
            f"No single achromat among the lenses searched has a focal length of "
            f"{request.focal_length_mm:g} mm: the nearest, {nearest:.0f} mm, is shown"
        )
        reach = off.min() * 1.02
    chosen = np.where(off <= reach)[0]
    assert request.pupil_distance_mm is not None
    traced = fast_trace.trace(
        oriented, chosen[:, None], np.zeros((len(chosen), 0)), request.pupil_distance_mm, light
    )
    merit = np.where(traced.rim_use <= 1.0, traced.merit, np.inf)
    if not np.isfinite(merit).any():
        return None, "No single achromat of the focal length passes the light inside its rim"
    best = int(np.argmin(merit))
    found = Found(
        chosen[best : best + 1, None],
        np.zeros((1, 0)),
        merit[best : best + 1],
        traced.focus_mm[best : best + 1],
        traced.rms_waves[best : best + 1],
        np.zeros(1),
    )
    (candidate,) = _candidates(found, lenses, request)
    try:
        design = _measured(candidate, request, catalog, SINGLE_ACHROMAT)
    except ValueError as reason:
        return None, f"{_name(candidate.parts)} could not be set up for this light: {reason}"
    if request.fixed_na and design.measures.light_through < 0.999:
        return None, f"{design.name} is too small for the beam that it makes of this light"
    if note:
        design.notes = [note]  # it says more than the note on a focal length that is off
    assert design.space_and_pulse is not None
    design.notes += compared_notes(design.space_and_pulse, request)
    return design, ""


def _bought_lens(request: TubeLensRequest, catalog: LensCatalog) -> tuple[FoundDesign | None, str]:
    """The catalogue's tube lens nearest in focal length that covers the wavelengths, set up
    for the same light; or why there is none."""
    low, high = min(request.wavelengths_nm), max(request.wavelengths_nm)
    tube_lenses = [entry for entry in catalog.values() if entry.category == TUBE_LENSES]
    covering = [
        entry
        for entry in tube_lenses
        if entry.coating_range_nm is not None
        and entry.coating_range_nm[0] <= low
        and entry.coating_range_nm[1] >= high
        and not any(gap[0] < high and gap[1] > low for gap in entry.gaps_nm)
    ]
    span = f"{low:g} nm" if low == high else f"{low:g} to {high:g} nm"
    if not covering:
        return None, f"No tube lens of the catalogue covers {span}"
    covering.sort(
        key=lambda entry: (abs(entry.focal_length - request.focal_length_mm), entry.part_number)
    )
    entry = covering[0]
    off = abs(entry.focal_length / request.focal_length_mm - 1.0)
    if off > BOUGHT_FOCAL_REACH:
        return None, (
            f"No tube lens of the catalogue that covers {span} has a focal length near "
            f"{request.focal_length_mm:g} mm (the nearest: {entry.part_number}, "
            f"{entry.focal_length:.0f} mm)"
        )
    assert request.pupil_distance_mm is not None
    light = _light(request)
    try:
        state = build_bought_lens(
            catalog, entry.vendor, entry.part_number, request.pupil_distance_mm, light
        )
        refocus(state, light)
        measures = measure_as_asked(state, light, catalog)
    except ValueError as reason:
        return None, f"{entry.part_number} could not be set up for this light: {reason}"
    # A black box used beyond what it was fitted for says so, for each field by its number
    notes = list(dict.fromkeys(re.sub(r"^Field \d+: ", "", each) for each in measures.warnings))
    if measures.light_through < 0.999:
        notes.append(f"Only {100.0 * measures.light_through:.0f} % of the light gets through it")
    if off > max(request.focal_tolerance_percent / 100.0, FOCAL_LENGTH_SHOWN):
        notes.append(
            f"Its focal length is {entry.focal_length:.1f} mm, not the "
            f"{request.focal_length_mm:g} mm asked for"
        )
    notes.append(
        f"Set up with the pupil {request.pupil_distance_mm:g} mm in front of it, as the other "
        "designs: its maker may mean it for another distance"
    )
    notes.append(
        "As built counts only errors in how the whole lens is mounted. Its maker's own "
        "tolerances and its transmission are not known"
    )
    space = space_and_pulse(state, request)
    notes += compared_notes(space, request)
    design = FoundDesign(
        kind=BOUGHT,
        name=entry.part_number,
        parts=[PlacedPart(entry.vendor, entry.part_number)],
        part_focal_lengths_mm=[float(entry.focal_length)],
        coatings=[entry.coating],
        gaps_mm=[],
        pupil_distance_mm=request.pupil_distance_mm,
        suppliers=[entry.vendor],
        merit_waves=None,
        spherical_sizes_waves=None,
        measures=measures,
        notes=notes,
        space_and_pulse=space,
        state=state,
    )
    return design, ""


def _apply_preference(designs: list[FoundDesign], request: LensChoice) -> tuple[list, str]:
    """With a preferred supplier: drop the designs with a lens of another supplier that do not
    beat the best design of the preferred one alone by the margin."""
    preferred = request.preferred_supplier
    if preferred is None:
        return designs, ""
    own = [design for design in designs if _wholly_of(design.parts, preferred)]
    if not own:
        return designs, f"No design of {preferred} lenses alone was found, so none is preferred."
    best = max(design.score for design in own)
    margin = 1.0 + request.preference_margin_percent / 100.0
    kept = [
        design
        for design in designs
        if _wholly_of(design.parts, preferred)
        or (design.score[0] >= best[0] and design.score[1] > best[1] * margin)
    ]
    dropped = len(designs) - len(kept)
    return kept, (
        f"{preferred} is preferred: {dropped} design(s) with a lens of another supplier were "
        f"left out, as none is better than the best of {preferred} alone by more than "
        f"{request.preference_margin_percent:g} % (Strehl ratio "
        f"{'as built' if best[0] else 'on paper'} {best[1]:.2f})."
        if dropped
        else f"{preferred} is preferred: every design listed with another supplier's lens "
        f"beats the best of {preferred} alone by more than "
        f"{request.preference_margin_percent:g} %."
    )


def shares_of(request: TubeLensRequest) -> StepShares:
    """About what share of the time each step takes."""
    return step_shares(request, built=0.45, searched=0.8, weights=STAGE_WEIGHTS, adjust=0.25)


@between_cores()
def find_tube_lenses(
    request: TubeLensRequest,
    catalog: LensCatalog | None = None,
    progress: Progress | None = None,
    stop: Stop | None = None,
    on_better: Callable[[FoundDesign], None] | None = None,
) -> TubeLensResult:
    """Search the catalogue for tube lenses (module docstring).

    Parameters
    ----------
    request : TubeLensRequest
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
    asked, request = request, checked(request)
    best_so_far = BestSoFar(on_better)

    if catalog is None or catalog is load_catalog():
        catalog, table = load_catalog(), lens_shape_table()  # read once, then shared
    else:
        table = LensShapeTable(catalog)
    report(0.0, "Reading the lenses")
    refuse_unknown_parts(request, catalog)
    nearest_mm, distance_sentence = request.pupil_distance_mm, ""
    assert nearest_mm is not None
    if request.farthest_pupil_distance_mm is not None:
        request, distance_sentence = best_distance(
            asked,
            lambda one: _simple_merit(one, table, stop),
            lambda number, count: report(0.0, f"Reading: distance {number} of {count}"),
            stop,
        )
    lenses = _lenses_for(request, table)
    shape_count = len(lenses.oriented.shapes)
    counts = list(range(request.fewest_lenses, request.most_lenses + 1))
    if not len(lenses.oriented):
        in_the_way = _limits_in_the_way(request, table, counts)
        if in_the_way:
            raise ValueError(" ".join(["No lens can be used.", *in_the_way]))
        raise ValueError(
            f"No lens of {' or '.join(request.suppliers)} can be used: the light is "
            f"{request.clear_diameter_needed_mm:.1f} mm wide at the first lens, and lenses up to "
            f"{request.largest_diameter_mm:.1f} mm were looked at. "
            + left_out_sentence(lenses.left_out)
            + " A narrower beam, a smaller field or a shorter distance from the pupil needs "
            "narrower lenses."
        )
    covered = [
        f"{shape_count} lens shapes of {' and '.join(request.suppliers)} were searched: round "
        f"lenses with spherical surfaces, a clear diameter of at least "
        f"{CLEAR_SHARE_NEEDED * request.clear_diameter_needed_mm:.1f} mm (the light at the first "
        f"lens) and a diameter up to {request.largest_diameter_mm:.1f} mm"
        + ("" if request.any_coating else ", sold with a coating made for all the wavelengths")
        + ".",
        left_out_sentence(lenses.left_out),
        f"The focal length is held at {request.focal_length_mm:g} mm wherever a gap can give it. "
        + (
            f"Where none can, up to {request.focal_tolerance_percent:g} % off is taken, and the "
            "design's notes say so."
            if request.focal_tolerance_percent
            else "No design with another focal length is taken."
        ),
        *limit_sentences(request),
        *([distance_sentence] if distance_sentence else []),
    ]

    shares = shares_of(request)
    coverage: list[Coverage] = []
    candidates: list[_Candidate] = []
    done = 0.0
    for count in counts:
        share = shares.by_count[count]
        used = lenses
        if count == 3 and len(lenses.oriented) > 1.05 * MOST_LENSES_FOR_TRIPLES:
            used = lenses.narrowest(MOST_LENSES_FOR_TRIPLES)
            widest = max(shape.outer_diameter_mm for shape in used.oriented.shapes)
            covered.append(
                f"Triples were tried among the {len(used.oriented.shapes)} narrowest shapes "
                f"only (up to {widest:.1f} mm diameter), as all {shape_count} would take "
                f"{(len(lenses.oriented) / len(used.oriented)) ** 3:.1f} times as long."
            )

        def tell(fraction: float, text: str, base: float = done, share: float = share) -> None:
            report(base + share * fraction, text)

        found, numbers = search(_task(request, used.oriented), count, tell, stop)
        coverage.append(numbers)
        covered.append(coverage_sentence(numbers, len(used.oriented.shapes)))
        candidates += _candidates(found, used, request)
        done += share
        if stop():
            break
    stopped = stop()
    if stopped:
        missing = [count for count in counts if count not in [c.lens_count for c in coverage]]
        if missing:
            covered.append(
                "Stopped before designs of "
                + " and ".join(str(count) for count in missing)
                + " lenses were looked at."
            )

    report(done, "Checking the best with RayCrafter's analyses")
    # What the designs are compared with need not keep the limits
    everything = lenses_without_limits(lenses, request, lambda: _lenses_for(request, table, False))
    achromat, achromat_note = _single_achromat(request, everything, catalog)
    # Bought tube lenses are not made for the light of a source
    bought, bought_note = (None, "") if request.fixed_na else _bought_lens(request, catalog)
    comparison_notes = [note for note in (achromat_note, bought_note) if note]

    candidates.sort(key=_promise)
    wanted = math.ceil(MEASURED_PER_DESIGN * request.designs)
    shortlist = _truly_different(candidates, wanted)
    # The best of each number of lenses is wanted too: two lenses cost less than three
    for count in counts:
        of_count = [c for c in candidates if len(c.parts) == count and count > 1]
        best_of_count = _truly_different(of_count, BEST_OF_EACH_COUNT)
        shortlist += [c for c in best_of_count if c not in shortlist]
    preferred = request.preferred_supplier
    if preferred is not None:  # the preferred supplier's own best must be among them
        own = [c for c in candidates if _wholly_of(c.parts, preferred)]
        shortlist += [c for c in _truly_different(own, request.designs) if c not in shortlist]
    shortlist = with_coated(shortlist, sorted(candidates, key=_promise), request)
    shortlist.sort(key=_promise)
    if stopped:
        shortlist = shortlist[: request.designs]
    designs: list[FoundDesign] = []
    dropped: Counter = Counter()
    clearance_mm = 1.0
    for number, candidate in enumerate(shortlist):
        if len(designs) >= request.designs and stop():  # enough to answer with
            stopped = True
            break
        report(
            done + shares.check * number / max(len(shortlist), 1),
            f"Checking design {number + 1} of {len(shortlist)} with RayCrafter's analyses",
        )
        try:
            design = _measured(candidate, request, catalog)
        except ValueError as problem:
            dropped[f"RayCrafter refused it ({problem})"] += 1
            continue
        reason = _why_dropped(design, request, clearance_mm)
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
    if request.as_built:
        stopped = stopped or stop()

    if request.as_built and designs and not stopped:
        to_build = _designs_to_build(designs, request)
        compared = [design for design in (achromat, bought) if design is not None]
        jobs = to_build + compared
        best: AsBuilt | None = None
        for number, design in enumerate(jobs):

            def tell_build(
                fraction: float, text: str, number: int = number, design: FoundDesign = design
            ) -> None:
                report(
                    done + shares.build * (number + fraction) / len(jobs),
                    f"As built, design {number + 1} of {len(jobs)} ({design.name}): {text}",
                )

            try:  # the two to compare with always get every build
                _add_as_built(
                    design, request, tell_build, stop, best if number < len(to_build) else None
                )
            except Stopped:
                stopped = True
                break
            built = design.measures.as_built
            if number < len(to_build):
                best_so_far.add(design)
            if built is not None and (best is None or built.median_strehl > best.median_strehl):
                best = built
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
    elif request.as_built and stopped:
        covered.append("Stopped before the designs' quality as built was worked out.")

    designs.sort(key=lambda design: design.score, reverse=True)
    designs, preference_note = _apply_preference(designs, request)
    if preference_note:
        covered.append(preference_note)
    judged = list(designs)
    in_order = {design.name for design in designs[: request.designs]}
    designs = _first_with_each_count(designs, request.designs)
    if any(design.name not in in_order for design in designs):
        covered.append(
            "The best design of two lenses and the best of three are always listed, in place of "
            "better ones of the other number of lenses."
        )
    give_ranks(designs)
    if len(designs) > 1:
        covered.append(tie_sentence(designs))
        covered.append(
            "Of designs that share most of their glass (both lenses of two, two of three), only the "
            "most promising one was looked at."
        )
    if not designs:
        in_the_way = [] if stopped else _limits_in_the_way(request, table, counts)
        reason = nothing_found(request, coverage, dropped, stopped)
        covered += nothing_found_sentences(reason, in_the_way, request)
    elif request.as_built and not stopped:
        covered.append(
            f"Ranked by the median Strehl ratio of {request.as_built_builds} builds, or of fewer "
            f"for a design clearly behind the best. A build counts by its worst point of the "
            f"field at its worst wavelength of "
            f"{', '.join(f'{w:g}' for w in as_built_wavelengths(request))} nm, and as good from "
            f"{GOOD_STREHL:g}. " + tolerance_sentence(request.build_limits)
        )

    def advise(
        design: FoundDesign, tell: Callable[[float, str], None], stop: Stop
    ) -> AdjustmentAdvice:
        if request.farthest_pupil_distance_mm is not None:
            assert design.state is not None
            design.good_pupil_range_mm = good_range_mm(
                design.state, _light(request), request, nearest_mm, catalog, stop
            )
        return advice_for_image(design, request, tell, stop)

    if not stopped:
        stopped = advise_designs(
            designs,
            advise,
            (request.as_built, request.adjustments),
            covered,
            lambda fraction, text: report(1.0 - shares.adjust * (1.0 - fraction), text),
            stop,
        )
    if designs and bought is not None:
        assert bought.space_and_pulse is not None
        limits = " ".join(compared_notes(bought.space_and_pulse, request))
        covered.append(bought_sentence(designs[0], bought, limits=limits))
    report(1.0, "Done")
    result = TubeLensResult(
        request=request,
        designs=designs,
        single_achromat=achromat,
        bought_lens=bought,
        comparison_notes=comparison_notes,
        coverage=coverage,
        covered=covered,
        stopped=stopped,
        seconds=time.monotonic() - started,
    )
    compare_lens_counts(
        result,
        judged,
        [(achromat, "the best single achromat")],
        counts,
        most_possible=MOST_LENSES,
    )
    return result
