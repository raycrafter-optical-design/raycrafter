"""What is asked of a search for a tube lens made of catalogue lenses (#593, recipe E).

``TubeLensRequest`` is a short form with sensible starting values: only the focal length, the
beam, the field and the wavelengths must be given. ``checked`` refuses what makes no sense and
fills in the rest, each from the focal length or the beam (``TubeLensRequest``'s attributes say
how). It has no Qt code.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass, field, replace
from typing import Protocol

from raycrafter.core.search_limits import (
    SearchLimits,
    check_numbers,
    checked_limits,
    fewest_with_space,
)
from raycrafter.core.search_pupil import EVEN, checked_profile, lit_width_mm
from raycrafter.lenscatalog import edmund_optics, thorlabs

SUPPLIERS = (thorlabs.VENDOR_NAME, edmund_optics.VENDOR_NAME)
MOST_LENSES = 3
MOST_DESIGNS = 30
LARGEST_FIELD_DEG = 30.0
LARGEST_TOLERANCE_PERCENT = 20.0
SHORTEST_WAVELENGTH_NM = 100.0  # below it someone meant micrometres

# The starting values that follow from the focal length ...
PUPIL_DISTANCE_SHARE = 0.75
LONGEST_SHARE = 1.5
ROOM_BEHIND_SHARE = 0.1
# ... and from the light: the widest lens taken, as a multiple of the clear diameter needed
WIDEST_LENS_FACTOR = 2.2


class LensChoice(Protocol):
    """What the parts shared by all the searches need to know of a request."""

    @property
    def wavelengths_nm(self) -> tuple[float, ...]: ...

    @property
    def leave_out(self) -> tuple[str, ...]: ...

    @property
    def any_coating(self) -> bool: ...

    @property
    def designs(self) -> int: ...

    @property
    def preferred_supplier(self) -> str | None: ...

    @property
    def preference_margin_percent(self) -> float: ...


@dataclass(frozen=True)
class TubeLensRequest(SearchLimits):
    """A tube lens to be found among catalogue lenses. The limits it can have too, a space kept
    free and a greatest pulse stretching, are ``SearchLimits``'s.

    Attributes
    ----------
    focal_length_mm : float
        Of the tube lens, at the middle wavelength. A design has this focal length wherever a
        gap between its lenses can give it.
    beam_diameter_mm : float
        Of the collimated beam at the pupil (the objective's back aperture).
    field_deg : float
        The largest angle of the beam to the axis (half the full field).
    wavelengths_nm : tuple of float
        One or more; the middle one is the reference.
    colours_together : bool
        True if the wavelengths form one image at the same time, so that lateral colour counts.
        False if they are used one at a time: each may then land at its own height. One flat
        image plane serves all of them either way.
    focal_tolerance_percent : float
        How far from ``focal_length_mm`` a design may be where no gap reaches it: one lens, or
        lenses that are as close as they go. 0 for none of those.
    pupil_distance_mm : float or None
        From the pupil to the first lens. None: ``PUPIL_DISTANCE_SHARE`` (0.75) of the focal
        length.
    farthest_pupil_distance_mm : float or None
        None: the first lens stands at ``pupil_distance_mm``. Otherwise the search chooses from
        there to here (``tube_lens_distance``); the result's request has the distance it chose.
    longest_mm : float or None
        The greatest length from the first glass to the image. None: ``LONGEST_SHARE`` (1.5)
        of the focal length.
    least_room_behind_mm : float or None
        The least distance from the last glass to the image. None: ``ROOM_BEHIND_SHARE`` (0.1)
        of the focal length. This and ``longest_mm`` are held for the focus on the axis: the best
        flat image can lie some hundredths of a mm nearer or further.
    fewest_lenses, most_lenses : int
        The numbers of lenses that are searched, 1 to 3.
    suppliers : tuple of str
        Whose lenses are taken: "Thorlabs", "Edmund Optics" or both.
    preferred_supplier : str or None
        With both suppliers: a design with a lens of the other one is listed only if it is
        better than the best design of the preferred supplier alone by more than
        ``preference_margin_percent``.
    preference_margin_percent : float
        Of the Strehl ratio the designs are ranked by.
    smallest_diameter_mm, largest_diameter_mm : float or None
        Of the lenses' glass. None for the smallest: any lens wide enough for the whole light
        at the first lens (beam plus field at the pupil distance). None for the largest:
        ``WIDEST_LENS_FACTOR`` (2.2) times that width.
    any_coating : bool
        False: only parts sold with a coating made for all the wavelengths. True: any part,
        and each design's loss in glass and coatings shows what that costs.
    leave_out : tuple of str
        Part numbers that are not to be used.
    designs : int
        About how many designs to return.
    as_built : bool
        True to work out each design's quality as built (the tolerance analysis's Monte Carlo
        with the default tolerances), which takes most of the time, and rank by it.
    as_built_builds : int
        The builds of each Monte Carlo (fewer for a design clearly behind the best).
    adjustments : bool
        True to say for each design what to make adjustable (``adjustments``): some 5 s each. It
        needs ``as_built``.
    beam_profile : str
        "gaussian" (a laser beam; ``beam_diameter_mm`` is then its diameter at 1/e^2) or "uniform", evenly
        lit up to an edge. A Gaussian beam is judged out to where something cuts it
        (``lit_diameter_mm``).
    fixed_na : bool
        True where the light has a fixed NA at the focus and a fixed width there, as that of a source
        that is collimated (``collimator_adapter``): a design is then measured with a beam in
        proportion to its own focal length. False: every design gets ``beam_diameter_mm``.
    flat_field : bool
        True if the whole field must be sharp on one flat plane, as on a camera. False if each place in
        it may have a focus of its own, as in a scanned image of thick tissue: field curvature then
        does not count as blur, in the ranking or in the simulated builds (``core.own_focus``, #646).
    """

    focal_length_mm: float
    beam_diameter_mm: float
    field_deg: float
    wavelengths_nm: tuple[float, ...]
    colours_together: bool = True
    focal_tolerance_percent: float = 1.0
    pupil_distance_mm: float | None = None
    farthest_pupil_distance_mm: float | None = None
    longest_mm: float | None = None
    least_room_behind_mm: float | None = None
    fewest_lenses: int = 1
    most_lenses: int = MOST_LENSES
    suppliers: tuple[str, ...] = SUPPLIERS
    preferred_supplier: str | None = None
    preference_margin_percent: float = 5.0
    smallest_diameter_mm: float | None = None
    largest_diameter_mm: float | None = None
    any_coating: bool = False
    leave_out: tuple[str, ...] = ()
    designs: int = 10
    as_built: bool = True
    as_built_builds: int = 60
    adjustments: bool = True
    beam_profile: str = EVEN
    flat_field: bool = field(default=True, kw_only=True)
    fixed_na: bool = False

    @property
    def lit_diameter_mm(self) -> float:
        """How wide the light is that the designs are judged with (``search_pupil.lit_width_mm``)."""
        return lit_width_mm(self.beam_diameter_mm, self.beam_profile)

    @property
    def clear_diameter_needed_mm(self) -> float:
        """The width of the light at the first lens: the beam, plus how far the field angle
        moves it over the pupil distance (which must be set: ``checked`` does that)."""
        assert self.pupil_distance_mm is not None
        shift_mm = self.pupil_distance_mm * math.tan(math.radians(self.field_deg))
        return self.lit_diameter_mm + 2.0 * shift_mm


def _positive(name: str, value: float | None, zero_too: bool = False) -> None:
    """Raise ValueError unless a value that was given is a number above 0 (or 0 too)."""
    if value is None:
        return
    if not math.isfinite(value) or value < 0.0 or (value == 0.0 and not zero_too):
        raise ValueError(f"The {name} must be {'0 or more' if zero_too else 'more than 0'}")


def as_list(value: str | float | Iterable) -> tuple:
    """One value given where several are wanted, as a list of one: ``suppliers="Thorlabs"``
    would otherwise be taken letter by letter."""
    if isinstance(value, (str, int, float)):
        return (value,)
    return tuple(value)


def _supplier(name: str) -> str:
    """A supplier by its full name, or by the start of it in any case ("edmund").

    Raises
    ------
    ValueError
        If it is none of ``SUPPLIERS``.
    """
    asked = str(name).strip().lower()
    for supplier in SUPPLIERS:
        if asked and supplier.lower().startswith(asked):
            return supplier
    raise ValueError(f"The suppliers must be of {', '.join(SUPPLIERS)}, not {name!r}")


def checked_wavelengths(wavelengths_nm: float | Iterable[float]) -> tuple[float, ...]:
    """The wavelengths of a search in order.

    Raises
    ------
    ValueError
        With the reason, if there is none, one is given twice, or one makes no sense.
    """
    wavelengths = tuple(sorted(float(w) for w in as_list(wavelengths_nm)))
    if not wavelengths:
        raise ValueError("Give at least one wavelength")
    for wavelength in wavelengths:
        _positive("wavelength", wavelength)
        if wavelength < SHORTEST_WAVELENGTH_NM:
            raise ValueError(
                f"The wavelengths are in nm: {wavelength:g} nm is shorter than any glass passes"
            )
    if len(set(wavelengths)) < len(wavelengths):
        raise ValueError("Give each wavelength once")
    return wavelengths


def checked_suppliers(
    names: str | Iterable[str], preferred_name: str | None
) -> tuple[tuple[str, ...], str | None]:
    """The suppliers of a search by their full names, and the preferred one, None if there is
    nothing to prefer it to.

    Raises
    ------
    ValueError
        With the reason, if one is not known or the preferred one is not among them.
    """
    suppliers = tuple(dict.fromkeys(_supplier(name) for name in as_list(names)))
    if not suppliers:
        raise ValueError(f"The suppliers must be of {', '.join(SUPPLIERS)}")
    preferred = _supplier(preferred_name) if preferred_name else None
    if preferred is not None and preferred not in suppliers:
        raise ValueError(
            f"The preferred supplier must be one of the suppliers: {', '.join(suppliers)}"
        )
    return suppliers, preferred if len(suppliers) > 1 else None


def checked(request: TubeLensRequest, most_possible: int = MOST_LENSES) -> TubeLensRequest:
    """The request with every value filled in and the wavelengths in order. ``most_possible``: the most
    lenses that this kind of search takes.

    Raises
    ------
    ValueError
        With the reason, if a value makes no sense.
    """
    _positive("focal length", request.focal_length_mm)
    _positive("beam diameter", request.beam_diameter_mm)
    _positive("field angle", request.field_deg, zero_too=True)
    request = replace(request, beam_profile=checked_profile(request.beam_profile))
    if request.field_deg > LARGEST_FIELD_DEG:
        raise ValueError(f"The field angle must be at most {LARGEST_FIELD_DEG:g} degrees")
    wavelengths = checked_wavelengths(request.wavelengths_nm)
    _positive("focal length tolerance", request.focal_tolerance_percent, zero_too=True)
    if request.focal_tolerance_percent > LARGEST_TOLERANCE_PERCENT:
        raise ValueError(
            f"The focal length tolerance must be at most {LARGEST_TOLERANCE_PERCENT:g} %"
        )
    _positive("distance from the pupil", request.pupil_distance_mm, zero_too=True)
    _positive("greatest length", request.longest_mm)
    _positive("room behind the last lens", request.least_room_behind_mm, zero_too=True)
    _positive("smallest lens diameter", request.smallest_diameter_mm)
    _positive("largest lens diameter", request.largest_diameter_mm)
    _positive("margin for the preferred supplier", request.preference_margin_percent, True)
    check_numbers(request, MOST_DESIGNS)
    if not 1 <= request.fewest_lenses <= request.most_lenses <= most_possible:
        raise ValueError(
            f"The numbers of lenses must be from 1 to {most_possible}, the fewest no more than the most"
        )
    request = checked_limits(request, wavelengths)
    fewest = fewest_with_space(request, request.fewest_lenses, request.most_lenses)
    suppliers, preferred = checked_suppliers(request.suppliers, request.preferred_supplier)
    focal = request.focal_length_mm
    filled = replace(
        request,
        wavelengths_nm=wavelengths,
        suppliers=suppliers,
        preferred_supplier=preferred,
        fewest_lenses=fewest,
        leave_out=tuple(str(part).strip() for part in as_list(request.leave_out)),
        pupil_distance_mm=(
            request.free_before_mm(PUPIL_DISTANCE_SHARE * focal)
            if request.pupil_distance_mm is None
            else request.pupil_distance_mm
        ),
        longest_mm=LONGEST_SHARE * focal if request.longest_mm is None else request.longest_mm,
        least_room_behind_mm=request.free_behind_mm(
            ROOM_BEHIND_SHARE * focal
            if request.least_room_behind_mm is None
            else request.least_room_behind_mm
        ),
    )
    assert filled.pupil_distance_mm is not None
    farthest = filled.farthest_pupil_distance_mm
    if farthest is not None and not filled.pupil_distance_mm <= farthest < math.inf:
        raise ValueError(
            "The farthest that the first lens may stand from the pupil is less than the nearest"
        )
    if filled.free_before_mm(0.0) > filled.pupil_distance_mm:
        raise ValueError(
            f"{filled.free_space_mm:g} mm cannot stay free before the first lens, which stands "
            f"{filled.pupil_distance_mm:g} mm from the pupil: allow a longer distance"
        )
    largest = request.largest_diameter_mm
    if largest is None:
        largest = WIDEST_LENS_FACTOR * filled.clear_diameter_needed_mm
    smallest = request.smallest_diameter_mm
    if smallest is not None and smallest > largest:
        raise ValueError("The smallest lens diameter is above the largest")
    assert filled.least_room_behind_mm is not None and filled.longest_mm is not None
    if filled.least_room_behind_mm >= filled.longest_mm:
        raise ValueError("The room behind the last lens must be less than the greatest length")
    if filled.lenses_for_space > 1 and (filled.free_space_mm or 0.0) >= filled.longest_mm:
        raise ValueError("The free space must be less than the greatest length")
    return replace(filled, largest_diameter_mm=largest)
