"""The user's own designs judged for two more searches (#609): the light that arrives on a detector or in a
light guide, and the design of which one lens is swapped.

``collection_judged`` traces a bench's lenses and cage cubes with the rays that score the designs of
``collection_results``. The distances stay as they are on the bench. Only where it has no detector is
one of them set: that to the detector. ``swap_judged`` measures a whole bench, with the light of
the design that the search began with, as ``design_check`` measures that search's designs. It has no
Qt code.
"""

from __future__ import annotations

import copy
import math
from collections.abc import Callable
from dataclasses import dataclass, replace

import numpy as np

from raycrafter.core import cage_cubes, focusing
from raycrafter.core.collection_phantom import PhantomSource, start_z_mm
from raycrafter.core.collection_problem import Prepared, least_gaps, prepare
from raycrafter.core.collection_results import FoundDesign, _check, build, scored_designs
from raycrafter.core.collection_scene import (
    BEFORE_CUBES,
    BEFORE_DETECTOR,
    MOST_LENS_SLOTS,
    REFLECTED,
    STRAIGHT,
    CageCube,
    CollectionScene,
    GuideSource,
    LensSlot,
    _check_cube,
)
from raycrafter.core.design_check import DesignCheck, check_design
from raycrafter.core.design_request import FOCUS
from raycrafter.core.detector_parts import is_own_window
from raycrafter.core.face_reflection import ASSUMED
from raycrafter.core.gap_optimisation import COLLIMATE, apply_gap, optimise_gap
from raycrafter.core.gaps import SOURCE_GAP_INDEX
from raycrafter.core.lens_swap_builds import SwapBuilds, builds_of_designs
from raycrafter.core.lens_swap_limits import free_space_gaps
from raycrafter.core.lens_swap_request import LensSwapRequest
from raycrafter.core.own_design import (
    AT_OBJECTIVE,
    IDEAL_BEHIND,
    NO_LENS,
    RETURNS,
    OwnLenses,
    is_real,
    is_turned,
)
from raycrafter.core.search_limits import SpaceAndPulse, compared_notes, space_and_pulse
from raycrafter.core.state import (
    AXIS_START_Z,
    ObjectPoint,
    OpticalState,
    PlacedCubeSection,
    PlacedLens,
)
from raycrafter.lenscatalog.vendors import load_catalog

LONGER_MM = 0.5  # a design longer by less than this is not said to be longer
# How far the detector may stand behind the last lens where the bench has none, and how finely
MOST_TO_DETECTOR_MM, DETECTOR_STEPS_MM = 200.0, (4.0, 0.5, 0.1)
SHARPER = 0.999  # a focus that is better by less is no other: the one on the bench is kept
NO_FOCUS = "Its light does not come to a focus"
NO_SOURCE = (
    "Where its light starts is not known: the design needs a light guide or another source at a "
    "distance in front of its first lens"
)


# ---------------------------------------------------------------- light onto a detector


def collection_judged(own: OwnLenses, scene: CollectionScene, to_lens_mm: float) -> FoundDesign:
    """These lenses and cage cubes (``own_lenses`` with ``with_cubes``) as a collection path.

    Parameters
    ----------
    own : OwnLenses
    scene : CollectionScene
        What the search was asked for; it has the light and the detector.
    to_lens_mm : float
        From the objective's back to the first lens, where the bench has no objective.

    Raises
    ------
    ValueError
        If they cannot be judged, with the reason in words for the user.
    """
    if own.elements and is_own_window(own.elements[-1], scene.detector.part, own.bench.image_z):
        own = replace(own, elements=own.elements[:-1])  # it is part of the detector
    if len(own.lenses) > MOST_LENS_SLOTS:
        raise ValueError(f"It has {len(own.lenses)} lenses, and the search takes {MOST_LENS_SLOTS}")
    parts, gaps_mm = _chain(own)
    first_mm, notes = _to_first_lens_mm(own, scene, to_lens_mm)
    last_mm = _to_detector_mm(own)
    prepared, chosen = _prepared(scene, parts)
    gaps = np.array([[first_mm, *gaps_mm, 0.0 if last_mm is None else last_mm]])
    if last_mm is None:
        gaps = _with_best_last_gap(prepared, chosen, gaps)
        notes.append(
            f"It has no detector on its bench: it is set {gaps[0, -1]:.1f} mm behind the last lens, "
            "where most light arrives"
        )
    notes += _too_little_free(prepared, chosen, gaps)
    design = scored_designs(prepared, chosen, gaps)[0]
    if scene.longest_mm is not None and design.length_mm > scene.longest_mm + LONGER_MM:
        notes.append(
            f"It is {design.length_mm:.0f} mm long, more than the {scene.longest_mm:g} mm asked for"
        )
    notes += cubes_note(scene, sum(isinstance(each, CageCube) for each in parts))
    if own.ideal_behind:
        notes.append(IDEAL_BEHIND)
    design.notes = [*own.notes, *notes, *design.notes]
    _check(design)
    build(design, scene)
    return design


def cubes_note(scene: CollectionScene, has: int) -> list[str]:
    """What to say of a design with ``has`` cage cubes, if the search was asked for more or fewer."""
    asked = sum(isinstance(each, CageCube) for each in scene.parts)
    if asked == has:
        return []
    return [f"Between its lenses it has {_cubes(has)}, not the {_cubes(asked, 'none')} asked for"]


def _cubes(count: int, none: str = "no cage cube") -> str:
    return none if not count else f"{count} cage cube{'' if count == 1 else 's'}"


def _chain(own: OwnLenses) -> tuple[list[LensSlot | CageCube], list[float]]:
    """The parts in order, and the gaps between the first and the last lens: two for each pair of
    lenses, in front of and behind what stands between them."""
    parts: list[LensSlot | CageCube] = []
    gaps_mm: list[float] = []
    end_z, seen = 0.0, set()
    behind_cube = False
    for element in own.elements:
        if isinstance(element, PlacedCubeSection):
            if element.assembly_id in seen:  # one more section of the same cube
                end_z = float(element.back_z)
                continue
            seen.add(element.assembly_id)
            cube = _cube_of(own.bench, element)
            if behind_cube:
                last = parts[-1]
                assert isinstance(last, CageCube)
                parts[-1] = replace(last, gap_after_mm=float(element.z - end_z))
            else:
                gaps_mm.append(float(element.z - end_z))
            parts.append(cube)
            behind_cube = True
        else:
            assert isinstance(element, PlacedLens)
            if parts:
                gaps_mm.append(float(element.z - end_z))
                if not behind_cube:  # all the air is in front of what is not there
                    gaps_mm.append(0.0)
            if not element.part_number or load_catalog().get(element.part_number) is None:
                raise ValueError(
                    f"{element.name} is not a lens of the catalogue, and the search needs its data"
                )
            parts.append(LensSlot(element.part_number, is_turned(element)))
            behind_cube = False
        end_z = float(element.back_z)
    return parts, gaps_mm


def _cube_of(bench: OpticalState, section: PlacedCubeSection) -> CageCube:
    """The cage cube that this section is of."""
    instrument = None
    if section.assembly_id is not None:
        instrument = bench.instruments.get(section.assembly_id)
    if instrument is None or instrument.kind != cage_cubes.KIND_NAME:
        raise ValueError("A cage cube of it was taken apart: put it in anew")
    inputs = instrument.inputs
    insert = str(inputs["insert"])
    turns = insert in (cage_cubes.MIRROR, cage_cubes.DICHROIC_REFLECTS)
    cube = CageCube(str(inputs["part"]), REFLECTED if turns else STRAIGHT, insert)
    _check_cube(cube)
    return cube


def _to_first_lens_mm(
    own: OwnLenses, scene: CollectionScene, to_lens_mm: float
) -> tuple[float, list[str]]:
    """How far the first lens is from where the light starts, and what to say of it."""
    bench, first_z = own.bench, float(own.elements[0].z)
    if isinstance(scene.source, PhantomSource):
        if own.mirror_mm is None or own.turns_at != AT_OBJECTIVE:
            return to_lens_mm, [
                "The objective is not on its bench: the first lens is taken to stand "
                f"{to_lens_mm:g} mm behind it, as asked for"
            ]
        found_mm = own.mirror_mm if bench.tissue_phantom is None else first_z - start_z_mm(bench)
        asked_mm = scene.source.to_first_lens_mm
        if asked_mm is None or abs(found_mm - asked_mm) <= LONGER_MM:
            return found_mm, []
        return found_mm, [
            f"The first lens stands {found_mm:.0f} mm behind the objective, as on its bench, not the "
            f"{asked_mm:g} mm asked for"
        ]
    if not isinstance(bench.fields[0], ObjectPoint) or not bench.source_z < first_z:
        raise ValueError(NO_SOURCE)
    return first_z - float(bench.source_z), []


def _to_detector_mm(own: OwnLenses) -> float | None:
    """From the last lens to the detector's active area; None if the bench has none."""
    if own.bench.detector is None:
        return None
    return float(own.bench.image_z - own.elements[-1].back_z)


def _prepared(
    scene: CollectionScene, parts: list[LensSlot | CageCube]
) -> tuple[Prepared, np.ndarray]:
    """The scene of these parts alone, ready to be traced, and the rows of its lenses."""
    source: GuideSource | PhantomSource = scene.source
    if isinstance(source, PhantomSource):  # else a lens nearer than asked for would be refused
        source = replace(source, to_first_lens_mm=None)
    keeps_free = scene.free_space_at == BEFORE_DETECTOR or any(
        isinstance(each, CageCube) for each in parts
    )
    alone = replace(
        scene,
        # A place next to a cube that this design does not have: that it has none is said
        free_space_mm=scene.free_space_mm if keeps_free else 0.0,
        source=source,
        parts=tuple(parts),
        longest_mm=None,
        any_placing=False,
        images_back=False,
        preferred_supplier=None,
    )
    try:
        prepared = prepare(alone)
    except ValueError as reason:
        raise ValueError(f"It cannot be judged: {reason}") from reason
    return prepared, np.array([[int(rows[0]) for rows in prepared.slot_rows]])


def _too_little_free(prepared: Prepared, chosen: np.ndarray, gaps: np.ndarray) -> list[str]:
    """What to say where the space that was to stay free is not there."""
    scene = prepared.scene
    if not scene.free_space_mm:
        return []
    with_cubes = [number for number, cubes in enumerate(scene.spacers) if cubes]
    if scene.free_space_at == BEFORE_DETECTOR:
        place = -1
    elif scene.free_space_at == BEFORE_CUBES:
        place = 2 * with_cubes[0] + 1
    else:
        place = 2 * with_cubes[-1] + 2
    missing_mm = float((least_gaps(prepared, chosen) - gaps)[0, place])
    if missing_mm <= LONGER_MM:
        return []
    free_mm = max(scene.free_space_mm - missing_mm, 0.0)
    return [f"{free_mm:.0f} mm are free where {scene.free_space_mm:g} mm were to stay free"]


def _with_best_last_gap(prepared: Prepared, chosen: np.ndarray, gaps: np.ndarray) -> np.ndarray:
    """The gaps with the detector where most light arrives on it."""
    from raycrafter.core.collection_trace import scores

    least_mm = float(least_gaps(prepared, chosen)[0, -1])
    low, high = least_mm, least_mm + MOST_TO_DETECTOR_MM
    best_mm = least_mm
    for step_mm in DETECTOR_STEPS_MM:
        tried = np.arange(low, high + 0.5 * step_mm, step_mm)
        many = np.repeat(gaps, len(tried), axis=0)
        many[:, -1] = tried
        found = scores(
            prepared.lenses,
            prepared.path,
            prepared.ranking_rays,
            np.repeat(chosen, len(tried), axis=0),
            many,
            ASSUMED,
        )
        best_mm = float(tried[int(np.argmax(found))])
        low, high = max(least_mm, best_mm - step_mm), best_mm + step_mm
    best = gaps.copy()
    best[0, -1] = best_mm
    return best


# ---------------------------------------------------------------- one lens swapped


class NotFocused(ValueError):
    """The light of a design that was to focus it leaves parallel."""


@dataclass(frozen=True)
class OwnSwap:
    """A bench of the user's, measured as the designs of the search for a better lens.

    Attributes
    ----------
    bench : OpticalState
        With the light it was measured in.
    check : DesignCheck
    space_and_pulse : SpaceAndPulse
    notes : tuple of str
    builds : SwapBuilds or None
        If the search listed its designs by them.
    """

    bench: OpticalState
    check: DesignCheck
    space_and_pulse: SpaceAndPulse
    notes: tuple[str, ...]
    builds: SwapBuilds | None = None


def swap_judged(bench: OpticalState, start: OpticalState, request: LensSwapRequest) -> OwnSwap:
    """A whole bench, in the light of the design whose lens was to be swapped (``start``), for the
    completed ``request`` of that search.

    Raises
    ------
    ValueError
        If it cannot be judged, with the reason in words for the user.
    """
    if bench.return_passes:
        raise ValueError(RETURNS)
    if not any(is_real(each) for each in bench.elements):
        raise ValueError(NO_LENS)
    own = _in_light_of(bench, start)
    before = _checked(own, request)
    trial, moved = _focus_set(own, request)
    notes = []
    if trial is not None:
        after = _checked(trial, request)
        if not before.quality <= after.quality / SHARPER:
            own, before = trial, after
            notes.append(moved)
    check = before
    if not math.isfinite(check.quality):
        raise ValueError("The light of one of your beams does not get through it")
    notes += [each.describe() for each in check.missed]
    try:
        gaps = free_space_gaps(own, request) if request.free_space_mm is not None else None
    except (ValueError, IndexError):  # it has fewer lenses, and no such place
        gaps = None
        notes.append("The place that is to stay free is not in this design")
    limits = replace(request, free_space_gaps=gaps)
    measured = space_and_pulse(own, limits, own.selected_field_index)
    notes += compared_notes(measured, limits)
    return OwnSwap(own, check, measured, tuple(notes))


def _checked(bench: OpticalState, request: LensSwapRequest) -> DesignCheck:
    try:
        return check_design(bench, request.design_request())
    except (ValueError, IndexError) as reason:
        raise ValueError(f"It cannot be judged: {reason}") from reason


def _in_light_of(bench: OpticalState, start: OpticalState) -> OpticalState:
    """A copy of a bench with the light of another: where that comes from points, they keep the
    distance that this bench has."""
    own = copy.deepcopy(bench)
    first_z, start_mm = own.elements[0].z, start.elements[0].z - start.source_z
    kinds = {type(some.fields[0]) for some in (own, start)}
    if len(kinds) > 1 or not isinstance(start.fields[0], ObjectPoint):
        # Room for the source at the start of the axis: nothing may stand in front of that
        shift_mm = max(AXIS_START_Z - (first_z - start_mm), 0.0)
        own.elements = [replace(each, z=each.z + shift_mm) for each in own.elements]
        own.image_z += shift_mm
        own.source_z = first_z + shift_mm - start_mm
    own.fields = copy.deepcopy(start.fields)
    own.selected_field_index = start.selected_field_index
    own.beam_profile = start.beam_profile
    own.fields_fill_stop = False  # they stay those of the other bench
    return own


def _focus_set(own: OpticalState, request: LensSwapRequest) -> tuple[OpticalState | None, str]:
    """A copy focused anew, or with the one gap that makes its light parallel set; None if that
    cannot be done. With what was moved, in words."""
    trial = copy.deepcopy(own)
    try:
        if request.design_request().goal == FOCUS:
            trial.image_z = focusing.focus_z(trial, focusing.FOCUS_ON_SPOT)
            trial.image_z = _best_for_all(trial, request)
            if not focusing.comes_to_a_focus(trial):
                raise NotFocused(NO_FOCUS)
            return trial, "It is focused anew for this light"
        lenses = [place for place, each in enumerate(trial.elements) if is_real(each)]
        gap = lenses[-1] - 1 if len(lenses) > 1 else SOURCE_GAP_INDEX
        found = optimise_gap(trial, gap, COLLIMATE, consider_flips=False)
        apply_gap(trial, gap, COLLIMATE, found.gap_after_mm)
    except NotFocused:
        raise
    except (ValueError, IndexError):
        return None, ""
    return trial, "One distance is set anew, so that its light leaves parallel"


def _best_for_all(state: OpticalState, request: LensSwapRequest) -> float:
    """The image plane with the smallest spots over every beam. As rays are straight, the mean
    square radius is a parabola in z, which three planes give."""
    middle = state.image_z
    planes = np.array([middle, middle + 1.0, middle + 2.0])
    squares = [_checked(replace(state, image_z=float(z)), request).quality ** 2 for z in planes]
    curve, slope, _least = np.polyfit(planes - middle, squares, 2)
    best = middle - slope / (2.0 * curve) if curve > 0.0 else math.nan
    return float(best) if math.isfinite(best) and best > state.last_back_z() else middle


def with_builds(own: OwnSwap, request: LensSwapRequest, stop: Callable[[], bool]) -> OwnSwap:
    """It with its simulated builds, for a search that listed its designs by them.

    Raises
    ------
    ValueError
        If it cannot be toleranced.
    """
    built = builds_of_designs([own.bench], request, lambda _number: None, stop, in_any_case=True)
    if built is None or isinstance(built[0], str):
        raise ValueError("No builds of it can be simulated, and the list goes by them")
    return replace(own, builds=built[0])
