"""The user's own designs judged as those that the lens searches find (#609): tube lens, scan lens, beam
expander, relay, collimator and imaging lenses.

Each ``..._judged`` takes the lenses of a bench (``own_design.own_lenses``) and a search's request, and
gives the design that the search itself would have made of these lenses: the same light, the same
analyses, the same errors in the same simulated builds, by the same functions. The lenses and the
distances between them stay as they are; only the focus is set or, where the light leaves parallel,
the one gap that makes it so. A design that misses what was asked is judged all the same, and its
notes say what differs. It has no Qt code.
"""

from __future__ import annotations

import copy
import math
import re
from collections.abc import Callable, Sequence
from dataclasses import replace
from typing import Any

import numpy as np

from raycrafter.core import expander_search, relay_search, tube_lens_search
from raycrafter.core.adjustments import AdjustmentAdvice, Progress, Stop, expander_advice
from raycrafter.core.expander_measures import PLANE_BEHIND_MM, Spacing, measure_expander
from raycrafter.core.expander_request import ExpanderRequest
from raycrafter.core.expander_result import ExpanderDesign
from raycrafter.core.expander_search import RATIO_SHOWN
from raycrafter.core.fast_trace import Light
from raycrafter.core.focal_bow import over_the_bow_limit
from raycrafter.core.focusing import FOCUS_ON_WAVEFRONT, comes_to_a_focus
from raycrafter.core.found_on_bench import parallel_on_the_whole
from raycrafter.core.imaging_request import ImagingRequest
from raycrafter.core.imaging_search import advice_for_object, imaging_light, with_object_points
from raycrafter.core.optic_builder import build_optic
from raycrafter.core.own_design import IDEAL_BEHIND, OwnLenses, has_power, in_light, on_a_bench
from raycrafter.core.own_design_parabolas import catalogue_entry
from raycrafter.core.relay_measures import (
    focus_relay,
    ideal_lens_label,
    measure_relay,
    spacing_per_focus,
    with_ideal_objective,
    without_objective,
)
from raycrafter.core.relay_request import RelayRequest, light_of
from raycrafter.core.relay_result import RelayDesign, over_the_wander_limit, relay_name
from raycrafter.core.scan_lens_measures import refocus_evenly, scan_measures
from raycrafter.core.scan_lens_request import ScanLensRequest, less_mirror_room
from raycrafter.core.scan_lens_result import ScanDesign
from raycrafter.core.scan_lens_search import put_scan_lens_on_bench
from raycrafter.core.sealed_parts import is_gap_fixed, with_focus_as_set
from raycrafter.core.search_finish import advise_designs
from raycrafter.core.search_limits import compared_notes, space_and_pulse
from raycrafter.core.search_report import OWN
from raycrafter.core.searched_design import DesignMeasures, measure, measure_as_asked, refocus
from raycrafter.core.state import AnyElement, OpticalState, PlacedLens, PlacedMirror
from raycrafter.core.tube_lens_request import TubeLensRequest
from raycrafter.core.tube_lens_result import FoundDesign
from raycrafter.core.tube_lens_search import FOCAL_LENGTH_SHOWN, advice_for_image
from raycrafter.core.turned_design import mirrored
from raycrafter.lenscatalog.catalog import LensCatalog
from raycrafter.lenscatalog.vendors import load_catalog

SAME_DISTANCE_MM = 0.5  # a distance to the first lens that differs by less is the one asked for
LONGER_MM = 0.5  # a design longer by less than this is not said to be longer
# A relay whose gap is further off than this is set by first-order optics before the rays are asked;
# one that is nearer than ``FOCUSED_WITHIN_MM`` stays, as the designs found do
FAR_OFF_MM, FOCUSED_WITHIN_MM = 5.0, 1.5
LEAST_BEHIND_MM = 1.0
NO_FOCUS = "Its light does not come to a focus behind the lenses"
NOT_PARALLEL = "No distance between its lenses makes the light parallel"
TWO_LENSES = "It takes two lenses or more to do this, and the design has one"


# ------------------------------------------------------------------------- the searches


def tube_lens_judged(
    own: OwnLenses, request: TubeLensRequest, catalog: LensCatalog | None = None
) -> FoundDesign:
    """These lenses as a tube lens, not yet as built (``finished``). ``request`` is complete
    (``tube_lens_request.checked``).

    Raises
    ------
    ValueError
        If they cannot be judged, with the reason in words for the user.
    """
    assert request.pupil_distance_mm is not None
    catalog = load_catalog() if catalog is None else catalog
    light = tube_lens_search._light(request)
    if request.fixed_na:
        focal_mm = _foci(own.elements, float(light.wavelengths_nm[light.reference])).focal_mm
        if focal_mm > 0.0 and math.isfinite(focal_mm):
            light = tube_lens_search._light_at(request, focal_mm)
    pupil_mm, notes = _distance_in_front(
        own, request.pupil_distance_mm, "The objective", request.farthest_pupil_distance_mm
    )
    notes += _nothing_behind(own)
    state = _focused(own, light, pupil_mm)
    refocus(state, light)
    measures = measure_as_asked(state, light, catalog)
    notes += _focal_length_note(measures, request)
    notes += _image_notes(measures, request)
    return FoundDesign(
        **_common(own, state, measures, pupil_mm, [*notes, *_light_notes(measures)], request)
    )


def scan_lens_judged(
    own: OwnLenses, request: ScanLensRequest, catalog: LensCatalog | None = None
) -> ScanDesign:
    """These lenses as a scan lens; ``request`` is from ``checked_scan``. Otherwise as
    ``tube_lens_judged``."""
    catalog = load_catalog() if catalog is None else catalog
    light = tube_lens_search._light(request)
    room_mm = request.least_mirror_room_mm
    mirror_mm, notes = _distance_in_front(own, room_mm, "The scan mirror", math.inf)
    if not notes:
        notes += less_mirror_room(mirror_mm, room_mm)
    notes += _nothing_behind(own)
    state = _focused(own, light, mirror_mm)
    refocus_evenly(state, light)
    measures = measure_as_asked(state, light, catalog)
    notes += _focal_length_note(measures, request)
    notes += _image_notes(measures, request)
    scan = scan_measures(state, light, measures, catalog)
    f_theta = request.scan_law == "f-theta"
    error = scan.f_theta_percent if f_theta else scan.f_tan_theta_percent
    if not scan.telecentric_deg <= request.telecentric_limit_deg:
        notes.append(
            f"It is telecentric to within {scan.telecentric_deg:.1f} deg only, not the "
            f"{request.telecentric_limit_deg:g} deg that the designs found keep to"
        )
    if not error <= request.scan_error_limit_percent:
        notes.append(
            f"The spot is up to {error:.1f} % out of place, more than the "
            f"{request.scan_error_limit_percent:g} % that the designs found keep to"
        )
    common = _common(own, state, measures, mirror_mm, [*notes, *_light_notes(measures)], request)
    design = ScanDesign(**common, scan=scan)
    design.notes += over_the_bow_limit(design.bow_um, request.largest_bow_um)
    return design


def expander_judged(
    own: OwnLenses, request: ExpanderRequest, catalog: LensCatalog | None = None
) -> tuple[ExpanderDesign, Spacing]:
    """These lenses as a beam expander, and the gap of it that is set; ``request`` is from
    ``checked_expander``. Otherwise as ``tube_lens_judged``."""
    catalog = load_catalog() if catalog is None else catalog
    _check_two_lenses(own)
    assert request.ratio is not None and request.longest_mm is not None
    light = request.light
    start = in_light(own, light, 0.0, PLANE_BEHIND_MM)
    start, _moved = _parallel_to_first_order(start, light, None)
    try:
        # What a lens cuts off a Gaussian beam is not worked out: the window does not show it
        state, measures, expander, spacing = measure_expander(
            start, catalog, request.one_spacing, float("nan")
        )
        state = with_focus_as_set(state, spacing.gap)
    except (ValueError, IndexError) as reason:
        raise ValueError(f"It cannot be judged: {reason}") from reason
    set_gap_mm = state.elements[spacing.gap + 1].z - state.elements[spacing.gap].back_z
    if not (
        set_gap_mm > 0.0
        and math.isfinite(expander.ratio)
        and np.isfinite(expander.strehl).all()
        and max(expander.strehl) > 0.0
    ):
        raise ValueError(NOT_PARALLEL)
    notes = _moved_notes(own, state, spacing.gap)
    if abs(expander.ratio / request.ratio - 1.0) > RATIO_SHOWN:
        notes.append(
            f"It makes the beam {expander.ratio:.3f} times as wide, not {request.ratio:g} times"
        )
    if measures.length_mm > request.longest_mm + LONGER_MM:
        notes.append(_longer(measures.length_mm, request.longest_mm))
    notes += _light_notes(measures)
    if expander.inner_focus is not None:
        notes.append(expander.inner_focus.sentence())
    common = _common(own, state, measures, 0.0, notes, request)
    return ExpanderDesign(**common, expander=expander), spacing


def relay_judged(
    own: OwnLenses, request: RelayRequest, catalog: LensCatalog | None = None
) -> RelayDesign:
    """These lenses as a scan lens and a tube lens, onto an objective or a next mirror; ``request`` is
    from ``checked_relay``. Otherwise as ``tube_lens_judged``. Where one ends and the other begins
    is not said on a bench: the scan lens is the lenses in front of the focus between them."""
    catalog = load_catalog() if catalog is None else catalog
    _check_two_lenses(own)
    assert request.back_aperture_mm is not None and request.longest_mm is not None
    light = light_of(request)
    wavelength_nm = float(light.wavelengths_nm[light.reference])
    elements = list(own.elements)
    scan_count = _where_it_focuses(elements, wavelength_nm)
    scan, tube = (
        _foci(part, wavelength_nm) for part in (elements[:scan_count], elements[scan_count:])
    )
    if not (tube.focal_mm > 0.0 and math.isfinite(tube.focal_mm)):
        raise ValueError(NOT_PARALLEL)
    between = (elements[scan_count - 1].assembly_id, elements[scan_count].assembly_id)
    if between[0] == between[1] and between[0] in own.instruments:
        raise ValueError(
            "The focus between its scan lens and its tube lens is inside one part, whose lenses are at "
            "a fixed distance"
        )
    gap_mm = elements[scan_count].z - elements[scan_count - 1].back_z
    off_mm = gap_mm - scan.behind_mm - tube.in_front_mm
    if abs(off_mm) > FAR_OFF_MM:
        elements = _with_gap_longer(elements, scan_count, -off_mm)
    spaced = replace(own, elements=tuple(elements))
    notes: list[str] = []
    mirror_mm = scan.in_front_mm if own.mirror_mm is None else own.mirror_mm
    if own.mirror_mm is None:
        notes = [
            f"The scan mirror is not on its bench: it is taken to stand {mirror_mm:.0f} mm in front "
            "of the first lens, in the focus of the scan lens"
        ]
    if mirror_mm < request.least_mirror_room_mm - SAME_DISTANCE_MM:
        notes += less_mirror_room(mirror_mm, request.least_mirror_room_mm)
    times = tube.focal_mm / scan.focal_mm
    onward_mm = own.onward_mm
    if request.next_mirror is not None and own.next_mirror_mm is not None:
        onward_mm = own.next_mirror_mm
        if own.next_is_plain:
            notes.append(
                f"The flat mirror {onward_mm:.0f} mm behind its last lens is taken as the next mirror"
            )
    if onward_mm is None:
        # Where the scan mirror is imaged: there the beam stands still
        onward_mm = tube.behind_mm - times**2 * (mirror_mm - scan.in_front_mm)
        goal = "The next mirror" if request.next_mirror is not None else "The objective"
        onward_mm = max(onward_mm, LEAST_BEHIND_MM)
        notes.append(
            f"{goal} is not on its bench: it is taken to stand {onward_mm:.0f} mm behind the last "
            "lens, where the scanner is imaged"
        )

    model = with_ideal_objective(
        on_a_bench(spaced, catalog, wavelength_nm),
        mirror_mm,
        onward_mm,
        light,
        request.back_aperture_mm,
        times,
        ideal_lens_label(request.next_mirror),
    )
    state = _relay_focused(model, light, scan_count, tube.focal_mm)
    notes += _moved_notes(own, state, scan_count - 1)
    measures, relay = measure_relay(
        state, light, catalog, request.back_aperture_mm, (scan.focal_mm, tube.focal_mm)
    )
    if math.isfinite(relay.wander_share):  # NaN with no light there, which the notes say anyway
        notes += over_the_wander_limit(relay, request)
    if relay.relay_length_mm > request.longest_mm + LONGER_MM:
        notes.append(_longer(relay.relay_length_mm, request.longest_mm))
    notes += _light_notes(measures)
    common = _common(own, state, measures, mirror_mm, notes, request, without_objective(state))
    scan_parts = sum(group[0] < scan_count for group in own.groups)
    common["name"] = relay_name(own.parts, scan_parts)
    design = RelayDesign(
        **common,
        next_mirror=request.next_mirror,
        scan_count=scan_parts,
        objective_distance_mm=onward_mm,
        relay=relay,
    )
    bow_um = design.bow_um_with(request.objective_focal_mm)
    design.notes += over_the_bow_limit(bow_um, request.largest_bow_um)
    return design


def _check_two_lenses(own: OwnLenses) -> None:
    if sum(has_power(each) or isinstance(each, PlacedMirror) for each in own.lenses) < 2:
        raise ValueError(TWO_LENSES)


def _nothing_behind(own: OwnLenses) -> list[str]:
    return [IDEAL_BEHIND] if own.ideal_behind else []


def collimator_judged(
    own: OwnLenses, request: TubeLensRequest, catalog: LensCatalog | None = None
) -> FoundDesign:
    """These lenses as they collimate a source, turned round: as lenses that focus onto it, which is what
    the search looks for (``collimator_adapter``). Otherwise as ``tube_lens_judged``."""
    turned = replace(
        own,
        elements=tuple(mirrored(own.elements)),
        # Where the beam turns is the search's own, and what is behind them is left out
        mirror_mm=request.pupil_distance_mm,
        ideal_behind=False,
    )
    asked = replace(request, least_room_behind_mm=None)  # said here in the words of a source
    try:
        design = tube_lens_judged(turned, asked, catalog)
    except ValueError as reason:
        if str(reason) == NO_FOCUS:
            raise ValueError("They cannot make the light of a source parallel") from reason
        raise
    # The focal length is the beam's width over the NA, and what was asked for is the width
    design.notes = [each for each in design.notes if not each.startswith("Its focal length is")]
    times = design.measures.focal_length_mm / request.focal_length_mm
    if abs(times - 1.0) > request.focal_tolerance_percent / 100.0 + FOCAL_LENGTH_SHOWN:
        design.notes.append(
            f"It makes a beam {times * request.beam_diameter_mm:.1f} mm wide, not the "
            f"{request.beam_diameter_mm:g} mm asked for"
        )
    design.notes += _nothing_behind(own)
    assert request.least_room_behind_mm is not None
    room_mm = design.measures.room_behind_mm
    if room_mm < request.least_room_behind_mm - LONGER_MM:
        design.notes.append(
            f"The source is {room_mm:.1f} mm from its first lens, less than the "
            f"{request.least_room_behind_mm:g} mm asked for"
        )
    return design


def imaging_judged(
    own: OwnLenses, request: ImagingRequest, catalog: LensCatalog | None = None
) -> FoundDesign:
    """These lenses as they image an object at the request's magnification, which sets how far in front
    of them the object is; ``request`` is from ``checked_imaging``. Otherwise as
    ``tube_lens_judged``."""
    catalog = load_catalog() if catalog is None else catalog
    light = imaging_light(request)
    foci = _foci(own.elements, float(light.wavelengths_nm[light.reference]))
    if not (foci.focal_mm > 0.0 and math.isfinite(foci.focal_mm)):
        raise ValueError("Its lenses make no image: together they do not focus parallel light")
    object_mm = foci.in_front_mm + foci.focal_mm / request.magnification
    image_mm = foci.behind_mm + foci.focal_mm * request.magnification
    if object_mm <= 0.0 or image_mm <= 0.0:
        raise ValueError(
            f"At {request.magnification:g} times its object or its image would be inside the lenses"
        )
    state = with_object_points(in_light(own, light, object_mm, image_mm), light)
    refocus(state, light)
    measures = measure(state, light, catalog)
    notes = _nothing_behind(own)
    for what, is_mm, least_mm in (
        ("object", object_mm, request.least_room_object_mm),
        ("image", measures.room_behind_mm, request.least_room_image_mm),
    ):
        if is_mm < least_mm - LONGER_MM:
            notes.append(
                f"At the {what} there are {is_mm:.0f} mm, less than the {least_mm:g} mm asked for"
            )
    if object_mm + measures.length_mm > request.longest_mm + LONGER_MM:
        notes.append(_longer(object_mm + measures.length_mm, request.longest_mm))
    notes += [*_colour_notes(measures), *_light_notes(measures)]
    return FoundDesign(**_common(own, state, measures, object_mm, notes, request))


# ------------------------------------------------------------------------- as built


def finished(
    design: FoundDesign,
    request: Any,
    progress: Progress,
    stop: Stop,
    spacing: Spacing | None = None,
) -> None:
    """Add what the search adds to the designs it lists: the quality as built, with every build the
    request asks for, what to make adjustable, and the design as it goes on the user's bench.
    ``spacing`` is that of a beam expander.

    Raises
    ------
    searched_design.Stopped
        If it was stopped.
    """
    builds_share = 0.6

    def building(fraction: float, text: str) -> None:
        progress(builds_share * fraction, text)

    def advising(fraction: float, text: str) -> None:
        progress(builds_share + (1.0 - builds_share) * fraction, text)

    advise: Callable[[FoundDesign, Progress, Stop], AdjustmentAdvice]
    if spacing is not None:
        if request.as_built:
            expander_search._add_as_built(design, spacing, request, building, stop, None)

        def advise(design: FoundDesign, tell: Progress, stop: Stop) -> AdjustmentAdvice:
            return expander_advice(
                *expander_search._for_advice(design),
                spacing,
                request.one_spacing,
                progress=tell,
                stop=stop,
            )
    else:
        if request.as_built:
            tube_lens_search._add_as_built(design, request, building, stop)
        advice: Callable[..., AdjustmentAdvice] = advice_for_image
        if isinstance(design, RelayDesign):
            advice = relay_search._advice_for_relay
        elif isinstance(request, ImagingRequest):
            advice = advice_for_object

        def advise(design: FoundDesign, tell: Progress, stop: Stop) -> AdjustmentAdvice:
            return advice(design, request, tell, stop)

    has_image = spacing is None and not isinstance(design, RelayDesign)
    asked = (request.as_built, request.adjustments)
    advise_designs([design], advise, asked, [], advising, stop, has_image)
    if isinstance(design, RelayDesign):
        relay_search._put_on_bench([design], request)
    elif isinstance(design, ScanDesign):
        put_scan_lens_on_bench(design, request)


# ------------------------------------------------------------------------- to first order


class _Foci:
    """The focal length of some lenses, and how far their foci are from their outer vertices."""

    def __init__(self, focal_mm: float, in_front_mm: float, behind_mm: float) -> None:
        self.focal_mm, self.in_front_mm, self.behind_mm = focal_mm, in_front_mm, behind_mm


def _foci(elements: Sequence[AnyElement], wavelength_nm: float) -> _Foci:
    alone = OpticalState()
    alone.elements = [copy.deepcopy(each) for each in elements]
    alone.fields = [replace(alone.fields[0], wavelength_nm=wavelength_nm)]
    alone.selected_field_index = 0
    alone.image_z = float(elements[-1].back_z) + 1.0
    with np.errstate(divide="ignore", invalid="ignore"):
        paraxial = build_optic(alone).paraxial
        in_front, behind, focal = (
            float(np.squeeze(each())) for each in (paraxial.F1, paraxial.F2, paraxial.f2)
        )
    return _Foci(focal, -in_front, behind + 1.0)


def _where_it_focuses(elements: Sequence[AnyElement], wavelength_nm: float) -> int:
    """How many lenses are in front of the focus between them: the last place where parallel light
    comes to one before the next lens; with none, those in front of the longest gap that make light
    converge."""
    converging = []
    inside = 0
    for count in range(1, len(elements)):
        foci = _foci(elements[:count], wavelength_nm)
        gap_mm = float(elements[count].z - elements[count - 1].back_z)
        if foci.focal_mm > 0.0 and math.isfinite(foci.focal_mm):
            converging.append((gap_mm, count))
            if 0.0 < foci.behind_mm < gap_mm:
                inside = count
    if inside:
        return inside
    if not converging:
        raise ValueError(NOT_PARALLEL)
    return max(converging)[1]


def _with_gap_longer(
    elements: Sequence[AnyElement], from_index: int, change_mm: float
) -> list[AnyElement]:
    """Copies, with all from that one on moved.

    Raises
    ------
    ValueError
        If the gap would close.
    """
    gap_mm = elements[from_index].z - elements[from_index - 1].back_z
    if not gap_mm + change_mm > 0.0:
        raise ValueError(NOT_PARALLEL)
    return [
        each if place < from_index else replace(each, z=each.z + change_mm)
        for place, each in enumerate(elements)
    ]


def _parallel_to_first_order(
    state: OpticalState, light: Light, gap: int | None
) -> tuple[OpticalState, float]:
    """The design with the gap in front of its last lens that is no window (or ``gap``) set so that
    parallel light leaves parallel, where it is far from that, and how much longer the gap became
    (mm)."""
    last_lens = max(place for place, each in enumerate(state.elements) if has_power(each))
    count = last_lens if gap is None else gap + 1
    while count > 0 and is_gap_fixed(state, count - 1):  # inside a part: the gap in front of that
        count -= 1
    if count == 0:
        return state, 0.0
    wavelength_nm = float(light.wavelengths_nm[light.reference])
    first = _foci(state.elements[:count], wavelength_nm)
    last = _foci(state.elements[count:], wavelength_nm)
    gap_mm = float(state.elements[count].z - state.elements[count - 1].back_z)
    change_mm = first.behind_mm + last.in_front_mm - gap_mm
    if not math.isfinite(change_mm) or abs(change_mm) <= FAR_OFF_MM:
        return state, 0.0
    if gap_mm + change_mm <= 0.0:  # another gap may do it, which ``measure_expander`` finds
        return state, 0.0
    elements = _with_gap_longer(state.elements, count, change_mm)
    return replace(state, elements=elements, image_z=state.image_z + change_mm), change_mm


# ------------------------------------------------------------------------- the focus


def _focused(own: OwnLenses, light: Light, in_front_mm: float) -> OpticalState:
    """The lenses in the light of the search, with the image plane in the focus on the axis."""
    model = on_a_bench(own, wavelength_nm=float(light.wavelengths_nm[light.reference]))
    model.state = in_light(own, light, in_front_mm, LEAST_BEHIND_MM)
    try:
        model.autofocus(move_source=False, criterion=FOCUS_ON_WAVEFRONT)
    except ValueError as reason:
        raise ValueError(NO_FOCUS) from reason
    if not comes_to_a_focus(model.state):
        raise ValueError(NO_FOCUS)
    return model.state


def _relay_focused(
    state: OpticalState, light: Light, scan_count: int, tube_focal_mm: float
) -> OpticalState:
    """The relay with the image behind its ideal lens in focus; where that is clearly off the focal
    plane, with the gap between its halves set first, as the light is to leave parallel."""
    trial = copy.deepcopy(state)
    every_field, selected = trial.fields, trial.selected_field_index
    if not light.flat_field:  # then it need only be parallel straight on
        trial.fields, trial.selected_field_index = every_field[: len(light.wavelengths_nm)], 0
    focus_relay(trial, light)
    trial.fields, trial.selected_field_index = every_field, selected
    ideal = trial.elements[-1]
    assert isinstance(ideal, PlacedLens) and ideal.paraxial_focal_length_mm is not None
    off_mm = trial.image_z - ideal.z - ideal.paraxial_focal_length_mm
    if abs(off_mm * spacing_per_focus(trial, tube_focal_mm)) <= FOCUSED_WITHIN_MM:
        focus_relay(trial, light)
        return trial
    found, apart_mm = parallel_on_the_whole(state, light, scan_count)
    if apart_mm == 0.0:
        raise ValueError(NOT_PARALLEL)
    focus_relay(found, light)
    return found


# ------------------------------------------------------------------------- in words


def _distance_in_front(
    own: OwnLenses,
    asked_mm: float,
    what: str,
    farthest_mm: float | None = None,
) -> tuple[float, list[str]]:
    """How far in front of the first lens the light turns, and what to say of it: as on its bench,
    or ``asked_mm`` if the bench does not say. Up to ``farthest_mm`` any distance is as asked."""
    if own.mirror_mm is None:
        return asked_mm, [
            f"{what} is not on its bench: it is taken to stand {asked_mm:.0f} mm in front of the "
            "first lens, as asked for"
        ]
    mirror_mm = own.mirror_mm
    farthest_mm = asked_mm if farthest_mm is None else farthest_mm
    if asked_mm - SAME_DISTANCE_MM <= mirror_mm <= farthest_mm + SAME_DISTANCE_MM:
        return mirror_mm, []
    return mirror_mm, [
        f"{what} stands {mirror_mm:.0f} mm in front of its first lens, as on its bench, not the "
        f"{asked_mm:.0f} mm asked for"
    ]


def _focal_length_note(measures: DesignMeasures, request: Any) -> list[str]:
    if abs(measures.focal_length_mm / request.focal_length_mm - 1.0) <= FOCAL_LENGTH_SHOWN:
        return []
    return [
        f"Its focal length is {measures.focal_length_mm:.1f} mm, not the "
        f"{request.focal_length_mm:g} mm asked for"
    ]


def _image_notes(measures: DesignMeasures, request: Any) -> list[str]:
    """What the lengths of a design with an image are, where they are not as asked."""
    notes = []
    longest_mm, room_mm = request.longest_mm, getattr(request, "least_room_behind_mm", None)
    if longest_mm is not None and measures.length_mm > longest_mm + LONGER_MM:
        notes.append(_longer(measures.length_mm, longest_mm))
    if room_mm is not None and measures.room_behind_mm < room_mm - LONGER_MM:
        notes.append(
            f"Behind its last lens there are {measures.room_behind_mm:.0f} mm, less than the "
            f"{room_mm:.0f} mm asked for"
        )
    return notes + (_colour_notes(measures) if request.colours_together else [])


def _colour_notes(measures: DesignMeasures) -> list[str]:
    if measures.lateral_colour_um <= measures.airy_radius_um:
        return []
    return [
        f"The wavelengths land {measures.lateral_colour_um:.1f} um apart at full field, more "
        f"than the Airy radius ({measures.airy_radius_um:.1f} um): the Strehl ratios, of one "
        "wavelength at a time, do not show that"
    ]


def _longer(length_mm: float, longest_mm: float) -> str:
    return f"It is {length_mm:.0f} mm long, more than the {longest_mm:.0f} mm asked for"


def _light_notes(measures: DesignMeasures) -> list[str]:
    """What is cut off, and what the analyses warn of (each field by its number: not named here)."""
    notes = list(dict.fromkeys(re.sub(r"^Field \d+: ", "", each) for each in measures.warnings))
    if measures.light_through < 0.999:
        notes.insert(
            0,
            f"Only {100.0 * measures.light_through:.0f} % of the light gets through at the worst "
            "place: a lens is too small for it",
        )
    return notes


def _moved_notes(own: OwnLenses, state: OpticalState, gap: int) -> list[str]:
    """How the gap that makes the light parallel was changed from what it is on the user's bench."""
    was_mm = own.elements[gap + 1].z - own.elements[gap].back_z
    is_mm = state.elements[gap + 1].z - state.elements[gap].back_z
    if abs(is_mm - was_mm) < 0.05:
        return []
    part = next(number for number, group in enumerate(own.groups) if gap in group)
    name = own.parts[part].part_number
    if gap != own.groups[part][-1]:
        return [
            f"The {name} is focused {is_mm - was_mm:+.2f} mm from where it is on its bench: so the light "
            "leaves parallel"
        ]
    return [
        f"The distance behind {name} is {is_mm:.2f} mm here, not {was_mm:.2f} mm as on its "
        "bench: so the light leaves parallel"
    ]


def _common(
    own: OwnLenses,
    state: OpticalState,
    measures: DesignMeasures,
    in_front_mm: float,
    notes: Sequence[str],
    request: Any,
    measured_on: OpticalState | None = None,
) -> dict[str, Any]:
    """What every kind of design has. ``measured_on`` is where to take free lengths and glass from,
    if not from ``state``."""
    space = space_and_pulse(state if measured_on is None else measured_on, request)
    catalog = load_catalog()
    parts = own.parts
    # None for the user's own lens, or one that is no longer sold
    entries = [
        None
        if len(group) > 1  # a part in one housing: no lens of the catalogue
        else catalogue_entry(lens)
        if isinstance(lens := own.lenses[group[0]], PlacedMirror)
        else catalog.get(lens.part_number, lens.vendor or None)
        for group in own.groups
    ]
    ends = [(state.elements[group[0]], state.elements[group[-1]]) for group in own.groups]
    return {
        "kind": OWN,
        "name": own.name,
        "parts": parts,
        "part_focal_lengths_mm": [
            math.nan if entry is None else float(entry.focal_length) for entry in entries
        ],
        "coatings": ["" if entry is None else entry.coating for entry in entries],
        "gaps_mm": [
            float(behind.z - front.back_z) for (_, front), (behind, _) in zip(ends, ends[1:])
        ],
        "pupil_distance_mm": in_front_mm,
        "suppliers": sorted({part.vendor for part in parts if part.vendor}),
        "merit_waves": None,
        "spherical_sizes_waves": None,
        "measures": measures,
        "notes": [*own.notes, *notes, *compared_notes(space, request)],
        "space_and_pulse": space,
        "state": state,
    }
