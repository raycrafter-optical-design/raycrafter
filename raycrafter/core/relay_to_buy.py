"""Lenses to buy that do what a found relay does (#593): complete scan lenses and tube lenses of the
catalogue, set up for the same light, to compare the found designs with. ``relay_search`` has them
judged as built and says how the designs compare. It has no Qt code.
"""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
from scipy.optimize import minimize_scalar

from raycrafter.core import focusing
from raycrafter.core.black_box_notes import past_vendor_field
from raycrafter.core.relay_measures import (
    PERFECT_OBJECTIVE_F_NUMBER,
    beam_wander,
    build_relay,
    focus_relay,
    ideal_lens_label,
    measure_relay,
    without_objective,
)
from raycrafter.core.relay_request import RelayRequest, light_of
from raycrafter.core.relay_result import (
    BETWEEN_PARTS,
    RelayDesign,
    over_the_wander_limit,
    relay_name,
)
from raycrafter.core.scan_lens_measures import field_at_a_glance
from raycrafter.core.scan_lens_request import less_mirror_room
from raycrafter.core.scan_lens_search import _covers
from raycrafter.core.search_limits import compared_notes, space_and_pulse
from raycrafter.core.searched_design import PlacedPart
from raycrafter.core.state import OpticalState
from raycrafter.core.tube_lens_result import BOUGHT, same_optics_note
from raycrafter.core.tube_lens_search import Stop
from raycrafter.lenscatalog import whitebox
from raycrafter.lenscatalog.catalog import SCAN_LENSES, TUBE_LENSES, CatalogEntry, LensCatalog

PAIRS_TO_BUY = 3
MAGNIFICATION_REACH = 0.3  # a pair to buy magnifies within this of what is asked
SAME_MAGNIFICATION = 0.02
COLLIMATING_STEPS = 8
MOST_COLLIMATING_STEP_MM = 40.0
# How far from the image of the mirror the objective may stand, as a share of its distance
OBJECTIVE_REACH = 0.25
# Where a bought scan lens's mirror is tried, from its maker's place, in its focal lengths
MIRROR_TRIALS = (-0.1, 0.0, 0.1)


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
    light = light_of(request)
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
    light, back_aperture_mm = light_of(request), request.back_aperture_mm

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
            ideal_lens_label(request.next_mirror),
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
    light = light_of(request)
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
    where = f"The mirror is {mirror_mm:.1f} mm in front of it; its maker's distance is {makers_mm:.1f} mm"
    return _as_bought(
        scan, tube, parts, state, (mirror_mm, gap_mm, objective_mm), where, request, catalog
    )


def _as_bought(
    scan: CatalogEntry,
    tube: CatalogEntry,
    parts: list[PlacedPart],
    state: OpticalState,
    distances_mm: tuple[float, float, float],
    where: str,
    request: RelayRequest,
    catalog: LensCatalog,
) -> RelayDesign:
    """Two lenses to buy, set up as the bench ``state``, as a design with what there is to know of
    it. ``distances_mm``: from the mirror to the first, between the two, and from the second to the
    objective; ``where``: the first note, on where the mirror stands."""
    assert request.back_aperture_mm is not None and request.magnification is not None
    light, focal_lengths_mm = (
        light_of(request),
        (float(scan.focal_length), float(tube.focal_length)),
    )
    mirror_mm, gap_mm, objective_mm = distances_mm
    measures, relay = measure_relay(
        state, light, catalog, request.back_aperture_mm, focal_lengths_mm
    )
    notes = [where]
    notes += dict.fromkeys(each.split(": ", 1)[-1] for each in measures.warnings)
    if abs(relay.magnification / request.magnification - 1.0) > SAME_MAGNIFICATION:
        notes.append(
            f"It magnifies {relay.magnification:.2f} x, not {request.magnification:.2f} x: the same "
            f"beam at the mirror arrives {relay.beam_mm:.1f} mm wide and fills "
            f"{100.0 * relay.fills:.0f} % of "
            + (
                "the back aperture's diameter"
                if request.next_mirror is None
                else "the width asked for on the next mirror"
            )
        )
    if measures.light_through < 0.999:
        notes.append(
            f"Only {100.0 * measures.light_through:.0f} % of the light at full scan gets through it"
        )
    if scan.vendor == whitebox.VENDOR_NAME:
        made_for = whitebox.surrogate(scan.part_number).vendor_field_deg
        if made_for is not None and light.field_deg > made_for:
            notes.append(f"{scan.part_number} is made for {made_for:g} deg")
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


def _span(request: RelayRequest) -> str:
    """The wavelengths, in words."""
    low, high = min(request.wavelengths_nm), max(request.wavelengths_nm)
    return f"{low:g} nm" if low == high else f"{low:g} to {high:g} nm"


def _covering(category: str, request: RelayRequest, catalog: LensCatalog) -> list[CatalogEntry]:
    """The catalogue's complete lenses of a category that cover the wavelengths."""
    low, high = min(request.wavelengths_nm), max(request.wavelengths_nm)
    known = [entry for entry in catalog.values() if _covers(entry, low, high)]
    return [entry for entry in known if entry.category == category]


def _scan_lenses(request: RelayRequest, catalog: LensCatalog) -> list[tuple[CatalogEntry, str]]:
    """The scan lenses that cover the wavelengths, each optics once (``whitebox.one_of_each``)."""
    middle_nm = 0.5 * (min(request.wavelengths_nm) + max(request.wavelengths_nm))
    return whitebox.one_of_each(_covering(SCAN_LENSES, request, catalog), middle_nm)


def _pairs_to_buy(
    request: RelayRequest, catalog: LensCatalog, stop: Stop
) -> tuple[list[RelayDesign], list[str]]:
    """Pairs of the catalogue's scan lenses and tube lenses that cover the wavelengths and magnify
    about as asked, each scan lens once, nearest first; and why any is missing."""
    magnification = request.magnification
    assert magnification is not None

    def off(scan: CatalogEntry, tube: CatalogEntry) -> float:
        return abs(math.log(tube.focal_length / scan.focal_length / magnification))

    tubes = _covering(TUBE_LENSES, request, catalog)
    scans = _scan_lenses(request, catalog)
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
            f"No scan lens and tube lens of the catalogue that cover {_span(request)} magnify by about "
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


def _twice(scan: CatalogEntry, request: RelayRequest, catalog: LensCatalog) -> RelayDesign:
    """One scan lens to buy, and the same turned round behind it: a relay that keeps the beam's width.

    The two mirrors stand equally far from the glass, where the first is imaged on the second. That is
    not quite the maker's distance: at full scan the light through two of them crosses the axis a
    little further out. (For a LSM54-850 at 13 degrees: 19.9 mm, not 17.8. With 17.8 on both sides the
    beam moves by 23 % of its width on the second mirror, and part of it misses a mirror not much wider
    than the beam. With 17.8 in front the second mirror would have to stand at 21.9.)

    Raises
    ------
    ValueError
        If it cannot be set up for this light.
    """
    assert request.back_aperture_mm is not None and request.free_space_mm is not None
    light, focal_mm = light_of(request), float(scan.focal_length)
    parts = [
        PlacedPart(scan.vendor, scan.part_number, turned_round) for turned_round in (False, True)
    ]
    makers_mm = whitebox.scan_mirror_distance_mm(scan.part_number) or request.least_mirror_room_mm
    # The second mirror may have to stand nearer than the room asked for, as the first: it is said
    near = replace(request, free_space_mm=min(request.free_space_mm, 0.5 * makers_mm))
    _, gap_mm, behind_mm = _collimated(
        catalog, parts, 2.0 * focal_mm, makers_mm, near, focal_mm, focal_mm
    )
    _, behind_mm = _where_the_beam_stays(catalog, parts, gap_mm, makers_mm, behind_mm, near, 1.0)
    mirror_mm = 0.5 * (makers_mm + behind_mm)
    state = build_relay(
        catalog,
        parts,
        [gap_mm],
        mirror_mm,
        mirror_mm,
        light,
        request.back_aperture_mm,
        1.0,
        ideal_lens_label(request.next_mirror),
    )
    focus_relay(state, light)
    where = (
        f"Each mirror is {mirror_mm:.1f} mm from the glass; the maker's distance for one lens is "
        f"{makers_mm:.1f} mm"
    )
    design = _as_bought(
        scan, scan, parts, state, (mirror_mm, gap_mm, mirror_mm), where, request, catalog
    )
    # Both are past the maker's angle, at more than one of the angles traced: it is said once
    past = [note for note in design.notes if "beyond the vendor file's" in note]
    design.notes = [note for note in design.notes if note not in past[1:]]
    assert design.relay is not None
    design.notes += over_the_wander_limit(design.relay, request)
    return design


def _worth(design: RelayDesign) -> float:
    """What two of one scan lens are chosen by: the lowest Strehl ratio of the light that gets
    through, and stays on the next mirror."""
    assert design.relay is not None
    through = design.measures.light_through * design.relay.edge_share
    return min(design.measures.strehl) * through


def not_kept_by_twice(design: RelayDesign, request: RelayRequest) -> list[str]:
    """What a scan lens bought twice does not keep of what was asked, which every design found does:
    the room for the mirrors, how far the beam may move, and the limits on space and pulses."""
    assert design.relay is not None and design.space_and_pulse is not None
    return [
        *less_mirror_room(design.pupil_distance_mm, request.least_mirror_room_mm),
        *over_the_wander_limit(design.relay, request),
        *compared_notes(design.space_and_pulse, request),
    ]


def caveats_of_twice(design: RelayDesign, request: RelayRequest) -> str:
    """What must be said wherever the figures of a scan lens bought twice are, in sentences without the
    last full stop: light beyond its maker's data, and what it does not keep of what was asked."""
    assert design.state is not None
    past = past_vendor_field(design.state)
    said = [] if past is None else [f"These figures are beyond the maker's data ({past[1]:g} deg)"]
    return ". ".join(said + not_kept_by_twice(design, request))


def scan_lenses_twice(
    request: RelayRequest, catalog: LensCatalog, stop: Stop
) -> tuple[list[RelayDesign], list[str]]:
    """Each scan lens of the catalogue that covers the wavelengths, bought twice (#608), best first,
    whatever its focal length, as only the beam's width counts; and why any is missing."""
    scans = _scan_lenses(request, catalog)
    if not scans:
        return [], [f"No scan lens of the catalogue covers {_span(request)}, to be bought twice"]
    bought, said = [], []
    for scan, same in scans:
        if stop():
            break
        try:
            design = _twice(scan, request, catalog)
        except ValueError as reason:
            said.append(f"Two {scan.part_number} could not be set up for this light: {reason}")
            continue
        if same:
            design.same_optics = same
            design.notes.insert(0, same_optics_note(scan.part_number, same))
        bought.append(design)
    return sorted(bought, key=_worth, reverse=True), said
