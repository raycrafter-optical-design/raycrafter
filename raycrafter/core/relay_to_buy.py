"""Lenses to buy that do what a found relay does (#593): complete scan lenses and tube lenses of the
catalogue, set up for the same light, to compare the found designs with. ``relay_search`` has them
judged as built and says how the designs compare. It has no Qt code.
"""

from __future__ import annotations

import math

import numpy as np
from scipy.optimize import minimize_scalar

from raycrafter.core import focusing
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
from raycrafter.core.relay_result import BETWEEN_PARTS, RelayDesign, relay_name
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
