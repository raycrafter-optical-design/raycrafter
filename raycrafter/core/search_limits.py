"""Two limits that every search for catalogue lenses can take (#593): a space that stays empty, and
how much a short laser pulse may be stretched.

``SearchLimits`` holds what is asked. The request of each search inherits it (``TubeLensRequest``,
``ScanLensRequest``, ``ExpanderRequest``, ``LensSwapRequest``), so both limits are asked for in the
same words everywhere. Swapping a lens of a finished design has rules of its own for where the space
may be, as that design can have anything on its bench (``lens_swap_limits``).

**A space kept free** is for a dichroic, a cube or a mount: before the first lens, behind the
last, or between two lenses. It is measured as a mount would need it: along the axis, between the
glass on its two sides that comes nearest, which is the rim of a hollow face and the vertex of a
bulging one (``reach_behind`` and ``reach_in_front``). It is a bound on the gaps of the search
itself (``TaskLimits.least_gaps``), so what is found is the best design WITH the space, not the
best design that happens to have it.

**The pulse** is stretched by the group delay dispersion (GDD) of the glass along the axis. That
follows from the lenses alone, so designs over the limit are left out before any ray is traced
(``TaskLimits.allows``). The dispersion of a glass is ``dispersion``'s, and so is the value that
each finished design is listed with (``space_and_pulse``). What is not known is never taken as 0:
a glass with no dispersion formula is left out where there is a limit, and a bought lens whose
glass is unknown says so.

It has no Qt code.
"""

from __future__ import annotations

import functools
import math
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, TypeVar, cast

import numpy as np

from raycrafter.core import fast_trace, plate_tilt
from raycrafter.core.build_limits import BuildLimits
from raycrafter.core.dispersion import (
    broadened_pulse_fs,
    compute_dispersion,
    group_velocity_dispersion,
)
from raycrafter.core.gaps import SURFACE_SAMPLE_COUNT, air_gaps, facing_surface
from raycrafter.core.glass_path import AIR
from raycrafter.core.lens_shapes import LensShape
from raycrafter.core.oriented_lenses import OrientedLenses, SearchLenses
from raycrafter.core.prescription import face_sag
from raycrafter.core.state import AnyElement, OpticalState

if TYPE_CHECKING:
    from raycrafter.core.expander_task import ExpanderTask
    from raycrafter.core.lens_search import SearchTask

# Where a space may be kept free. "gap 1" is the gap behind the first lens, "gap 2" the next.
BEFORE, BETWEEN, BEHIND = "before", "between", "behind"
NAMED_GAP = "gap "
FEWEST_BUILDS, MOST_BUILDS = 10, 1000  # of a design's tolerance analysis
MOST_NAMED_GAP = 2  # a later gap cannot be named: only a scan lens of four or five lenses has one

GAUSSIAN = 4.0 * math.log(2.0)  # of the pulse length's formula, for full widths at half maximum
# The image plane is put for the best image over the field after the search, some hundredths of a
# mm from the paraxial focus that the search measures the space behind the last lens to
FOCUS_MARGIN_MM = 0.25
ROUNDING_MM = 1e-3
TOO_MUCH_GDD = "more pulse stretching than allowed"
UNKNOWN_GDD = "a glass whose pulse stretching is not known"
# To say what stands in the way, triples are formed among this many lenses, taken evenly
LENSES_LOOKED_AT_AGAIN = 90


@dataclass(frozen=True, kw_only=True)
class SearchLimits:
    """The two limits, for the request of a search to inherit.

    Attributes
    ----------
    free_space_mm : float or None
        A length along the axis that stays empty, counted from the nearest glass on either side,
        rims included. None: none is asked for.
    free_space_at : str
        Where: ``"before"`` the first lens, ``"behind"`` the last, ``"between"`` two lenses,
        whichever, or in one gap (``"gap 1"``, behind the first lens, or ``"gap 2"``).
    largest_gdd_fs2 : float or None
        The most group delay dispersion of all the lenses together, in fs^2, of either sign.
        None: no limit.
    pulse_fs : float or None
        The length of the pulse in front of the design (full width at half maximum, Gaussian,
        not chirped). Each design's list then has its length behind it.
    longest_pulse_fs : float or None
        The longest it may be behind the design. It needs ``pulse_fs``.
    pulse_wavelength_nm : float or None
        Where the dispersion is taken. None: the middle wavelength of the search.
    build_limits : BuildLimits
        How far the parts may be off in the simulated builds, for the searches that make them.
    """

    free_space_mm: float | None = None
    free_space_at: str = BETWEEN
    largest_gdd_fs2: float | None = None
    pulse_fs: float | None = None
    longest_pulse_fs: float | None = None
    pulse_wavelength_nm: float | None = None
    build_limits: BuildLimits = BuildLimits()

    def __post_init__(self) -> None:
        if isinstance(self.build_limits, dict):  # as the search's own process is sent it
            object.__setattr__(self, "build_limits", BuildLimits(**self.build_limits))

    @property
    def gdd_limit_fs2(self) -> float | None:
        """The most GDD allowed: the smaller of the one given and what the pulse lengths allow."""
        limits = []
        if self.largest_gdd_fs2 is not None:
            limits.append(self.largest_gdd_fs2)
        if self.longest_pulse_fs is not None and self.pulse_fs is not None:
            limits.append(greatest_gdd_fs2(self.pulse_fs, self.longest_pulse_fs))
        return min(limits) if limits else None

    @property
    def lenses_for_space(self) -> int:
        """The fewest lenses a design needs to have the place that is to stay free."""
        if self.free_space_mm is None or self.free_space_at in (BEFORE, BEHIND):
            return 1
        return 2 if self.free_space_at == BETWEEN else 1 + _gap_number(self.free_space_at)

    def free_before_mm(self, already_mm: float) -> float:
        """The room in front of the first lens: ``already_mm``, or more if the free space is
        there and longer."""
        if self.free_space_mm is None or self.free_space_at != BEFORE:
            return already_mm
        return max(already_mm, self.free_space_mm)

    def free_behind_mm(self, already_mm: float) -> float:
        """As ``free_before_mm``, behind the last lens."""
        if self.free_space_mm is None or self.free_space_at != BEHIND:
            return already_mm
        return max(already_mm, self.free_space_mm)

    @property
    def free_space_words(self) -> str:
        """Where the space is to be, in words."""
        return place_words(self.free_space_at)

    def free_at_place_mm(self, measured: SpaceAndPulse) -> float:
        """The free length that a finished design has where it is asked for."""
        between = measured.free_between_mm
        if self.free_space_at == BEFORE:
            return measured.free_before_mm
        if self.free_space_at == BEHIND:
            return measured.free_behind_mm
        if self.free_space_at == BETWEEN:
            return max(between, default=0.0)
        number = _gap_number(self.free_space_at) - 1
        return between[number] if number < len(between) else 0.0


AnyLimits = TypeVar("AnyLimits", bound=SearchLimits)


def greatest_gdd_fs2(pulse_fs: float, longest_fs: float) -> float:
    """The most GDD (fs^2) that leaves a pulse of ``pulse_fs`` no longer than ``longest_fs``:
    ``dispersion.broadened_pulse_fs`` turned round."""
    if longest_fs <= pulse_fs:
        return 0.0
    return pulse_fs**2 / GAUSSIAN * math.sqrt((longest_fs / pulse_fs) ** 2 - 1.0)


def _gap_number(place: str) -> int:
    return int(place.removeprefix(NAMED_GAP))


def checked_place(place: Any) -> str:
    """A place as ``SearchLimits.free_space_at`` has it; a number is a gap's.

    Raises
    ------
    ValueError
        If there is no such place.
    """
    asked = str(place).strip().lower()
    if asked.isdigit():
        asked = NAMED_GAP + asked
    named = [f"{NAMED_GAP}{number}" for number in range(1, MOST_NAMED_GAP + 1)]
    if asked not in (BEFORE, BETWEEN, BEHIND, *named):
        raise ValueError(
            f"The free space must be {BEFORE!r} the first lens, {BEHIND!r} the last, {BETWEEN!r} two "
            f"lenses, or in one gap ({', '.join(map(repr, named))}), not {place!r}"
        )
    return asked


def checked_limits(
    request: AnyLimits,
    wavelengths_nm: tuple[float, ...],
    check_place: Callable[[Any], str] = checked_place,
) -> AnyLimits:
    """The request with its limits filled in. ``wavelengths_nm`` are its own, in order;
    ``check_place`` gives the place of the free space as the request is to have it.

    Raises
    ------
    ValueError
        With the reason, if a limit makes no sense.
    """
    for name, value in (
        ("free space", request.free_space_mm),
        ("greatest pulse stretching", request.largest_gdd_fs2),
        ("pulse length", request.pulse_fs),
        ("greatest pulse length", request.longest_pulse_fs),
        ("wavelength of the pulse", request.pulse_wavelength_nm),
    ):
        if value is not None and not (math.isfinite(value) and value > 0.0):
            raise ValueError(f"The {name} must be more than 0")
    if request.longest_pulse_fs is not None:
        if request.pulse_fs is None:
            raise ValueError("Give the pulse length in front too (pulse_fs), not only behind")
        if request.longest_pulse_fs <= request.pulse_fs:
            raise ValueError(
                "Glass always stretches a pulse a little: allow it to be longer behind the lenses "
                f"than the {request.pulse_fs:g} fs it starts with"
            )
    wavelength = request.pulse_wavelength_nm
    if wavelength is None:
        wavelength = wavelengths_nm[len(wavelengths_nm) // 2]
    elif wavelength < 100.0:
        raise ValueError(f"The wavelength of the pulse is in nm: {wavelength:g} nm is too short")
    return replace(
        request,
        free_space_at=check_place(request.free_space_at),
        pulse_wavelength_nm=float(wavelength),
    )


def check_numbers(request: Any, most_designs: int) -> None:
    """Raise ValueError unless the numbers of designs, lenses and builds that a search is asked for
    are whole and in range. (``nan`` and 2.5 otherwise failed only minutes later.)"""
    for name, number in (
        ("lenses", request.fewest_lenses),
        ("lenses", request.most_lenses),
        ("designs", request.designs),
        ("builds", request.as_built_builds),
    ):
        if number != number or number in (math.inf, -math.inf) or int(number) != number:
            raise ValueError(f"The number of {name} must be a whole number, not {number:g}")
    if not 1 <= request.designs <= most_designs:
        raise ValueError(f"The number of designs must be from 1 to {most_designs}")
    if not FEWEST_BUILDS <= request.as_built_builds <= MOST_BUILDS:
        raise ValueError(
            f"The builds of each design must be from {FEWEST_BUILDS} to {MOST_BUILDS}: fewer do not "
            "say how it is as built, more take hours"
        )


def fewest_with_space(request: SearchLimits, fewest: int, most: int) -> int:
    """The fewest lenses to search: more than asked where the free space needs a gap.

    Raises
    ------
    ValueError
        If not even the most lenses have the gap.
    """
    needed = request.lenses_for_space
    if needed > most:
        raise ValueError(
            f"A space kept free {place_words(request.free_space_at)} needs at least {needed} "
            f"lenses, and at most {most} are allowed"
        )
    return max(fewest, needed)


def place_words(place: str | int) -> str:
    """A place in words: "between two lenses", "between the first two lenses"."""
    if isinstance(place, int):
        place = f"{NAMED_GAP}{place + 1}"
    words = {
        BEFORE: "before the first lens",
        BETWEEN: "between two lenses",
        BEHIND: "behind the last lens",
        f"{NAMED_GAP}1": "between the first lens and the second",
        f"{NAMED_GAP}2": "between the second lens and the third",
        f"{NAMED_GAP}3": "between the third lens and the fourth",
        f"{NAMED_GAP}4": "between the fourth lens and the fifth",
    }
    return words[place]


# ------------------------------------------------------------------ in the search


def reach_behind(lenses: OrientedLenses, which: np.ndarray) -> np.ndarray:
    """How far each lens's rim reaches behind its last vertex (mm, 0 or more): a hollow back."""
    return np.maximum(0.0, fast_trace.sag(lenses.back_curvature[which], lenses.outer_radius[which]))


def reach_in_front(lenses: OrientedLenses, which: np.ndarray) -> np.ndarray:
    """How far each lens's rim reaches in front of its first vertex (mm, 0 or more)."""
    return np.maximum(
        0.0, -fast_trace.sag(lenses.front_curvature[which], lenses.outer_radius[which])
    )


@functools.lru_cache(maxsize=2000)
def _gvd(glass: str, wavelength_nm: float) -> float:
    return float(group_velocity_dispersion(glass, wavelength_nm)[0])


def gdd_of_lenses(lenses: OrientedLenses, wavelength_nm: float) -> np.ndarray:
    """The GDD (fs^2) of each oriented lens along the axis; NaN where a glass has no dispersion
    formula."""
    of_shape = [gdd_of_shape(shape, wavelength_nm) for shape in lenses.shapes]
    return np.array(of_shape, dtype=float)[lenses.shape_index]


def gdd_of_shape(shape: LensShape, wavelength_nm: float) -> float:
    """The same of one lens shape."""
    return sum(
        _gvd(surface.material_after, wavelength_nm) * surface.thickness_after
        for surface in shape.surfaces[:-1]
        if surface.material_after != AIR
    )


@dataclass
class TaskLimits:
    """The limits as the search's arrays want them (``lens_search.SearchTask.limits``).

    Attributes
    ----------
    gdd_fs2 : ndarray or None
        Of each oriented lens (``gdd_of_lenses``); None without a limit.
    largest_gdd_fs2 : float
    free_mm : float
        0 for no free space.
    place : str or int or None
        ``BEFORE``, ``BEHIND``, ``BETWEEN`` (any gap) or a gap's index from 0.
    room_in_front_mm : float or None
        From where the light starts to the first vertex, if the task fixes that: with the space
        before the first lens, a lens whose rim reaches too far into it is left out.
    """

    gdd_fs2: np.ndarray | None = None
    largest_gdd_fs2: float = math.inf
    free_mm: float = 0.0
    place: str | int | None = None
    room_in_front_mm: float | None = None

    def least_gaps(
        self, lenses: OrientedLenses, front: np.ndarray, back: np.ndarray, place: int
    ) -> np.ndarray | float:
        """The least gap ``place`` (vertex to vertex) between lenses that keeps the space; 0
        where it is not there."""
        if self.place != place:
            return 0.0
        return self.free_mm + reach_behind(lenses, front) + reach_in_front(lenses, back)

    def free_in_gaps(
        self, lenses: OrientedLenses, combination: np.ndarray, gaps_mm: np.ndarray
    ) -> np.ndarray:
        """The empty length in each gap [n, k - 1], rims included."""
        return (
            gaps_mm
            - reach_behind(lenses, combination[:, :-1])
            - reach_in_front(lenses, combination[:, 1:])
        )

    def allows(
        self,
        lenses: OrientedLenses,
        combination: np.ndarray,
        gaps_mm: np.ndarray,
        back_focal_mm: np.ndarray,
    ) -> np.ndarray:
        """True for each combination that keeps both limits."""
        within = np.ones(len(combination), dtype=bool)
        if self.gdd_fs2 is not None:  # a sum that is not known is not within the limit
            within &= np.abs(self.gdd_fs2[combination].sum(axis=1)) <= self.largest_gdd_fs2
        if self.place == BEFORE and self.room_in_front_mm is not None:
            room = self.room_in_front_mm - reach_in_front(lenses, combination[:, 0])
            within &= room >= self.free_mm - ROUNDING_MM
        elif self.place == BEHIND:
            room = back_focal_mm - reach_behind(lenses, combination[:, -1])
            within &= room >= self.free_mm + FOCUS_MARGIN_MM
        elif self.place is not None and self.place != BEFORE:
            if combination.shape[1] < 2:
                return np.zeros(len(combination), dtype=bool)
            free = self.free_in_gaps(lenses, combination, gaps_mm)
            if self.place == BETWEEN:
                within &= free.max(axis=1) >= self.free_mm - ROUNDING_MM
            elif int(self.place) < free.shape[1]:
                within &= free[:, int(self.place)] >= self.free_mm - ROUNDING_MM
            else:
                within[:] = False
        return within


def task_limits(
    request: SearchLimits, lenses: OrientedLenses, room_in_front_mm: float | None = None
) -> TaskLimits | None:
    """A request's limits for a search among ``lenses``; None if it has none. (``request`` is
    checked: ``checked_limits``.)"""
    largest = request.gdd_limit_fs2
    if largest is None and request.free_space_mm is None:
        return None
    limits = TaskLimits(room_in_front_mm=room_in_front_mm)
    if largest is not None:
        assert request.pulse_wavelength_nm is not None
        limits.gdd_fs2 = gdd_of_lenses(lenses, request.pulse_wavelength_nm)
        limits.largest_gdd_fs2 = largest
    if request.free_space_mm is not None:
        limits.free_mm = request.free_space_mm
        place = request.free_space_at
        limits.place = _gap_number(place) - 1 if place.startswith(NAMED_GAP) else place
    return limits


AnyTask = TypeVar("AnyTask", bound="SearchTask")


def each_place(task: AnyTask, lens_count: int) -> list[AnyTask]:
    """A task whose space may be between any two lenses, as one task for each gap: each then
    holds the space from the start. Any other task as it is."""
    limits = task.limits
    if limits is None or limits.place != BETWEEN or lens_count < 2:
        return [task]
    return [
        replace(task, limits=replace(limits, place=place))  # type: ignore[type-var]
        for place in range(lens_count - 1)
    ]


def lenses_within_limits(lenses: SearchLenses, request: SearchLimits) -> SearchLenses:
    """The lenses that some design within the limit on pulse stretching could have. One lens over
    it is over it in any design, unless another glass has dispersion of the other sign."""
    largest = request.gdd_limit_fs2
    if largest is None or not len(lenses.oriented):
        return lenses
    assert request.pulse_wavelength_nm is not None
    oriented = lenses.oriented
    gdd = np.full(len(oriented.shapes), np.nan)
    gdd[oriented.shape_index] = gdd_of_lenses(oriented, request.pulse_wavelength_nm)
    known = np.isfinite(gdd)
    of_one_sign = bool(np.all(gdd[known] >= 0.0) or np.all(gdd[known] <= 0.0))
    keep = known & ((np.abs(gdd) <= largest) | (not of_one_sign))
    left_out = Counter(lenses.left_out)
    for number in np.flatnonzero(~keep):
        left_out[TOO_MUCH_GDD if known[number] else UNKNOWN_GDD] += len(
            oriented.shapes[number].parts
        )
    kept = np.flatnonzero(keep)
    return SearchLenses(
        OrientedLenses(
            [oriented.shapes[number] for number in kept], tuple(oriented.wavelengths_nm)
        ),
        [lenses.parts[number] for number in kept],
        left_out,
    )


def lenses_without_limits(
    lenses: SearchLenses, request: SearchLimits, all_of_them: Callable[[], SearchLenses]
) -> SearchLenses:
    """The lenses for the designs that the found ones are compared with: those searched, unless
    the limit on pulse stretching left some out; then ``all_of_them``."""
    return lenses if request.gdd_limit_fs2 is None else all_of_them()


# --------------------------------------------------------- of a finished design


@dataclass
class SpaceAndPulse:
    """What a finished design leaves empty, and what it does to a short pulse.

    Attributes
    ----------
    free_before_mm : float
        From where the light is defined (the pupil, the scan mirror) to the nearest glass.
    free_between_mm : list of float
        In each gap between lenses, rims included. (Where other things stand on the bench too, in
        each gap between any two elements.)
    free_behind_mm : float
        From the glass of the last lens to the image plane.
    gdd_fs2 : float or None
        Of all the glass along the axis; None if it is not known (``gdd_note`` says why).
    gdd_wavelength_nm : float
    gdd_note : str
    pulse_fs, pulse_behind_fs : float or None
        The pulse's length in front of the design, if given, and behind it.
    """

    free_before_mm: float
    free_between_mm: list[float]
    free_behind_mm: float
    gdd_fs2: float | None
    gdd_wavelength_nm: float
    gdd_note: str = ""
    pulse_fs: float | None = None
    pulse_behind_fs: float | None = None

    def to_plain(self) -> dict:
        """As plain data, for JSON."""
        return {
            "free_before_mm": round(self.free_before_mm, 3),
            "free_between_mm": [round(free, 3) for free in self.free_between_mm],
            "free_behind_mm": round(self.free_behind_mm, 3),
            "gdd_fs2": self.gdd_fs2,
            "gdd_wavelength_nm": self.gdd_wavelength_nm,
            "gdd_note": self.gdd_note,
            "pulse_fs": self.pulse_fs,
            "pulse_behind_fs": self.pulse_behind_fs,
        }

    @property
    def gdd_text(self) -> str:
        """The GDD for a table: a whole number of fs^2, or "unknown"."""
        return "unknown" if self.gdd_fs2 is None else f"{self.gdd_fs2:.0f}"


def reach_mm(element: AnyElement, at_back: bool) -> float:
    """How far an element's glass reaches beyond the vertex of its front or back face (mm)."""
    face = facing_surface(element, at_back)
    if face is None:
        return 0.0
    surface, clear_radius_mm, glass_radius_mm = face
    heights = np.linspace(0.0, glass_radius_mm, SURFACE_SAMPLE_COUNT)
    sag_mm = face_sag(surface, heights, clear_radius_mm)
    reach = float(sag_mm.max() if at_back else -sag_mm.min())
    return reach + plate_tilt.rim_reach_mm(element)  # 0 but for a tilted plate


def free_lengths(state: OpticalState) -> tuple[float, list[float], float]:
    """The empty lengths of a design (mm), measured on the lenses as they stand on the bench,
    rims included: before the first lens, between each two (0 where one lens stands in the other's
    hollow), and behind the last. Whatever else stands on the bench (an aperture, a mirror)
    ends a free length as a lens does."""
    elements = state.elements
    between = [
        max(gap.width_mm - reach_mm(front, at_back=True) - reach_mm(back, at_back=False), 0.0)
        for gap, front, back in zip(air_gaps(state), elements, elements[1:], strict=False)
    ]
    return (
        float(elements[0].z - state.source_z - reach_mm(elements[0], at_back=False)),
        between,
        float(state.image_z - elements[-1].back_z - reach_mm(elements[-1], at_back=True)),
    )


def space_and_pulse(
    state: OpticalState, request: SearchLimits, field_index: int = 0
) -> SpaceAndPulse:
    """What a design leaves empty and how it stretches a pulse, by RayCrafter's own dispersion
    analysis (``dispersion.compute_dispersion``) of the ray along the axis: the central ray of
    the field at ``field_index``, which is to be the one on the axis."""
    assert request.pulse_wavelength_nm is not None
    before_mm, between_mm, behind_mm = free_lengths(state)
    wavelength_nm = request.pulse_wavelength_nm
    on_axis = replace(state.fields[field_index], wavelength_nm=wavelength_nm)
    result = compute_dispersion(replace(state, fields=[on_axis], selected_field_index=0))
    known = math.isfinite(result.gdd_fs2)
    note = result.unavailable_reason or " ".join(
        each for each in result.notes if "outside the dispersion formula" in each
    )
    measured = SpaceAndPulse(
        free_before_mm=before_mm,
        free_between_mm=between_mm,
        free_behind_mm=behind_mm,
        gdd_fs2=float(result.gdd_fs2) if known else None,
        gdd_wavelength_nm=wavelength_nm,
        gdd_note=note,
        pulse_fs=request.pulse_fs,
    )
    if known and request.pulse_fs is not None:
        measured.pulse_behind_fs = broadened_pulse_fs(request.pulse_fs, result.gdd_fs2)
    return measured


def limits_not_kept(measured: SpaceAndPulse, request: SearchLimits) -> list[str]:
    """Each limit that a finished design does not keep, in words."""
    over = []
    if request.free_space_mm is not None:
        if request.free_at_place_mm(measured) < request.free_space_mm - ROUNDING_MM:
            over.append(
                f"less than {request.free_space_mm:g} mm is free {request.free_space_words}"
            )
    largest = request.gdd_limit_fs2
    if largest is not None:
        if measured.gdd_fs2 is None:
            over.append("its pulse stretching is not known")
        elif abs(measured.gdd_fs2) > largest * (1.0 + 1e-6):
            over.append("it stretches the pulse more than allowed")
    return over


def why_over_limits(measured: SpaceAndPulse, request: SearchLimits) -> str:
    """Why a finished design does not keep the limits, the first reason; "" if it does."""
    return next(iter(limits_not_kept(measured, request)), "")


def compared_notes(measured: SpaceAndPulse, request: SearchLimits) -> list[str]:
    """What to say of a design that the found ones are only compared with, and that need not
    keep the limits."""
    over = limits_not_kept(measured, request)
    return [f"It does not keep the limits asked for: {', and '.join(over)}"] if over else []


# ---------------------------------------------------------------------- in words


def limit_sentences(request: SearchLimits) -> list[str]:
    """What the limits are, for a result's ``covered``."""
    said = []
    if request.free_space_mm is not None:
        said.append(
            f"{request.free_space_mm:g} mm stay free {request.free_space_words}, counted "
            "along the axis between the nearest glass, rims included. A holder that reaches beyond "
            "its lens takes some of it."
        )
    largest = request.gdd_limit_fs2
    if largest is not None:
        text = (
            f"The lenses together add at most {largest:,.0f} fs^2 of dispersion at "
            f"{request.pulse_wavelength_nm:g} nm"
        )
        if request.pulse_fs is not None:
            behind = broadened_pulse_fs(request.pulse_fs, largest)
            text += (
                f", which makes a Gaussian pulse of {request.pulse_fs:g} fs {behind:.0f} fs long"
            )
        said.append(text + ".")
    return said


def _sample_combinations(
    count: int, lens_count: int, first_gaps_mm: Sequence[float]
) -> tuple[np.ndarray, np.ndarray]:
    """Combinations of ``count`` lenses, and gaps, to find out what stands in the way: every
    single lens or pair, and the triples of ``LENSES_LOOKED_AT_AGAIN`` lenses at each first gap."""
    if lens_count == 1:
        return np.arange(count)[:, None], np.zeros((count, 0))
    if lens_count == 2:
        pool = np.arange(count)
        combination = np.stack(np.meshgrid(pool, pool, indexing="ij"), axis=-1).reshape(-1, 2)
        return combination, np.zeros((len(combination), 1))
    pool = np.unique(np.linspace(0, count - 1, min(count, LENSES_LOOKED_AT_AGAIN)).astype(int))
    grid = np.meshgrid(pool, pool, pool, np.asarray(first_gaps_mm), indexing="ij")
    combination = np.stack([each.ravel() for each in grid[:3]], axis=-1).astype(int)
    first_gap = grid[3].ravel()
    return combination, np.stack([first_gap, np.zeros(len(first_gap))], axis=1)


@dataclass
class Reached:
    """The best that combinations reach of each limit while they keep the other (or, as
    ``any_...``, while they need not)."""

    allowed: int = 0  # by all that is asked but the two limits
    longest_mm: float = -math.inf
    any_longest_mm: float = -math.inf
    least_gdd: float = math.inf
    any_least_gdd: float = math.inf

    def add(self, free_mm: np.ndarray, gdd: np.ndarray, limits: TaskLimits) -> None:
        if not len(free_mm):
            return
        self.allowed += len(free_mm)
        has_space = free_mm >= limits.free_mm - ROUNDING_MM
        within = gdd <= limits.largest_gdd_fs2
        self.any_longest_mm = max(self.any_longest_mm, float(free_mm.max()))
        self.any_least_gdd = min(self.any_least_gdd, float(gdd.min()))
        self.longest_mm = max(self.longest_mm, float(free_mm[within].max(initial=-math.inf)))
        self.least_gdd = min(self.least_gdd, float(gdd[has_space].min(initial=math.inf)))


def _complete_lens(task: SearchTask, combination: np.ndarray, gaps_mm: np.ndarray) -> tuple:
    """Of a lens that focuses: what is allowed, the gaps completed for the focal length, and the
    room behind the last lens."""
    allowed, gaps_mm = task.complete(combination, gaps_mm)
    _, behind_mm = fast_trace.focal_and_back_focal_length(
        task.lenses, combination, gaps_mm, task.light.reference
    )
    return allowed, gaps_mm, behind_mm


def limits_in_the_way(
    task: SearchTask | ExpanderTask,
    lens_counts: list[int],
    request: SearchLimits,
    complete: Callable[[Any, np.ndarray, np.ndarray], tuple] | None = None,
) -> list[str]:
    """For a search that found nothing: which limit is in the way and what would help, in
    sentences; empty if no limit is the reason. It looks at first-order optics only, again
    without the limits.

    Parameters
    ----------
    task : SearchTask or ExpanderTask
        The search's, with its limits, but among all the lenses there are without them.
    lens_counts : list of int
        The numbers of lenses that were searched.
    request : SearchLimits
    complete : callable, optional
        For a task that sets its gaps in another way: from the task without limits, combinations
        and gaps to (allowed, gaps, room behind the last lens). None: ``SearchTask.complete``.
    """
    limits = task.limits
    if limits is None:
        return []
    free_task = replace(task, limits=None)
    reached = Reached()
    work_out: Callable[[Any, np.ndarray, np.ndarray], tuple] = complete or _complete_lens
    first_gaps_mm: Sequence[float] = (0.0,)  # ``complete`` sets its own
    if complete is None:
        lens_task = cast("SearchTask", task)
        first_gaps_mm = [share * lens_task.focal_length_mm for share in lens_task.first_gap_shares]
    for lens_count in lens_counts:
        combination, gaps_mm = _sample_combinations(len(task.lenses), lens_count, first_gaps_mm)
        for start in range(0, len(combination), 150_000):
            some = combination[start : start + 150_000]
            some_gaps = gaps_mm[start : start + 150_000]
            allowed, some_gaps, behind_mm = work_out(free_task, some, some_gaps)
            some, some_gaps, behind_mm = some[allowed], some_gaps[allowed], behind_mm[allowed]
            reached.add(
                _free_at_place(limits, task.lenses, some, some_gaps, behind_mm),
                np.abs(limits.gdd_fs2[some].sum(axis=1))
                if limits.gdd_fs2 is not None
                else np.zeros(len(some)),
                limits,
            )
    if not reached.allowed:
        return []  # nothing would do even without them: what else is asked is the reason
    return what_would_help(reached, limits, request)


def _free_at_place(
    limits: TaskLimits,
    lenses: OrientedLenses,
    combination: np.ndarray,
    gaps_mm: np.ndarray,
    behind_mm: np.ndarray,
) -> np.ndarray:
    """The free length of each combination at the place asked for; without end if none is."""
    count = len(combination)
    if limits.place is None or (limits.place == BEFORE and limits.room_in_front_mm is None):
        return np.full(count, math.inf)
    if limits.place == BEFORE:
        assert limits.room_in_front_mm is not None
        return limits.room_in_front_mm - reach_in_front(lenses, combination[:, 0])
    if limits.place == BEHIND:
        return behind_mm - reach_behind(lenses, combination[:, -1]) - FOCUS_MARGIN_MM
    free = limits.free_in_gaps(lenses, combination, gaps_mm)
    if not free.shape[1]:
        return np.full(count, -math.inf)
    if limits.place == BETWEEN:
        return free.max(axis=1)
    assert isinstance(limits.place, int)
    return free[:, limits.place] if limits.place < free.shape[1] else np.full(count, -math.inf)


def what_would_help(reached: Reached, limits: TaskLimits, request: SearchLimits) -> list[str]:
    """``limits_in_the_way`` in sentences."""
    said = []
    space, pulse = request.free_space_mm is not None, limits.gdd_fs2 is not None
    where = request.free_space_words
    if space and reached.any_longest_mm < limits.free_mm - ROUNDING_MM:
        said.append(
            f"THE FREE SPACE IS IN THE WAY: the longest that these lenses leave {where}, with all "
            f"else that is asked, is about {max(reached.any_longest_mm, 0.0):.0f} mm, not "
            f"{limits.free_mm:g} mm. Ask for less, for the space in another place, or allow a "
            "longer design."
        )
    if pulse and not reached.any_least_gdd <= limits.largest_gdd_fs2:
        said.append(
            f"THE LIMIT ON PULSE STRETCHING IS IN THE WAY: the least that these lenses add is about "
            f"{reached.any_least_gdd:,.0f} fs^2, not {limits.largest_gdd_fs2:,.0f} fs^2. Allow "
            "more, or fewer or narrower lenses (they are thinner)."
        )
    if not said and space and pulse and reached.longest_mm < limits.free_mm - ROUNDING_MM:
        said.append(
            f"THE TWO LIMITS TOGETHER ARE IN THE WAY: with {limits.free_mm:g} mm free {where}, "
            f"these lenses add at least about {reached.least_gdd:,.0f} fs^2; within "
            f"{limits.largest_gdd_fs2:,.0f} fs^2 they leave at most about "
            f"{max(reached.longest_mm, 0.0):.0f} mm there. Loosen either."
        )
    return said


def nothing_found_sentences(general: str, in_the_way: list[str], request: SearchLimits) -> list:
    """Why there is no design: the limits if they are the reason (``limits_in_the_way``), else
    what the search says without them (``general``)."""
    if in_the_way:
        return ["NO DESIGN keeps all the limits asked for.", *in_the_way]
    if request.free_space_mm is None and request.gdd_limit_fs2 is None:
        return [general]
    return [
        general,
        "The limits on free space or pulse stretching leave fewer combinations to choose from: "
        "loosening them may help too.",
    ]
