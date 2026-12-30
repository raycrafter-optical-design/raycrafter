"""What is asked of lenses that image an object at a magnification (#618): the request of
``imaging_search``, with its checks. It has no Qt code.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace

from raycrafter.core.build_limits import OBJECT_LIMITS, BuildLimits
from raycrafter.core.search_limits import (
    BETWEEN,
    SearchLimits,
    check_numbers,
    checked_limits,
    fewest_with_space,
)
from raycrafter.core.tube_lens_request import (
    MOST_DESIGNS,
    SUPPLIERS,
    _positive,
    as_list,
    checked_suppliers,
    checked_wavelengths,
)

MOST_LENSES = 3
MOST_NA = 0.6
MOST_MAGNIFICATION = 100.0


@dataclass(frozen=True)
class ImagingRequest(SearchLimits):
    """One to three lenses that image an object, upside down, at a magnification. The limits it can have
    too are ``SearchLimits``'s; a space can be kept free between the lenses.

    Attributes
    ----------
    object_mm : float
        The whole width of the object; 0 for a point.
    numerical_aperture : float
        Of the light that is taken in from the middle of the object, in air.
    magnification : float
        The size of the image over that of the object, without its sign.
    wavelengths_nm : tuple of float
        One or more; the middle one is the reference. All form one image.
    longest_mm : float
        The greatest length from the object to the image.
    least_room_object_mm, least_room_image_mm : float
        The least distance from the object to the first glass, and from the last glass to the image.
    fewest_lenses, most_lenses : int
        1 to 3.
    suppliers, preferred_supplier, preference_margin_percent, any_coating, leave_out, designs, as_built,
    as_built_builds, adjustments
        As in ``TubeLensRequest``.
    smallest_diameter_mm, largest_diameter_mm : float or None
        Of the lenses' glass; None for any that the light fits through.
    """

    object_mm: float
    numerical_aperture: float
    magnification: float
    wavelengths_nm: tuple[float, ...]
    longest_mm: float
    least_room_object_mm: float = 10.0
    least_room_image_mm: float = 10.0
    fewest_lenses: int = 1
    most_lenses: int = 2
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
    build_limits: BuildLimits = field(default=OBJECT_LIMITS, kw_only=True)

    @property
    def colours_together(self) -> bool:
        """The wavelengths form one image."""
        return True

    @property
    def slope(self) -> float:
        """The tangent of the light's angle to the axis at its edge, from the middle of the object."""
        return math.tan(math.asin(self.numerical_aperture))

    @property
    def clear_diameter_needed_mm(self) -> float:
        """The width of the light on the first lens where that stands as near as it may. The light
        of the whole object is aimed at the middle of that lens."""
        return 2.0 * self.least_room_object_mm * self.slope


def checked_imaging(request: ImagingRequest) -> ImagingRequest:
    """The request with every value filled in and the wavelengths in order.

    Raises
    ------
    ValueError
        With the reason, if a value makes no sense.
    """
    _positive("width of the object", request.object_mm, zero_too=True)
    _positive("NA", request.numerical_aperture)
    if request.numerical_aperture > MOST_NA:
        raise ValueError(
            f"The NA must be at most {MOST_NA:g}: spherical lenses do poorly long before"
        )
    _positive("magnification", request.magnification)
    if not 1.0 / MOST_MAGNIFICATION <= request.magnification <= MOST_MAGNIFICATION:
        raise ValueError(
            f"The magnification must be from {1.0 / MOST_MAGNIFICATION:g} to {MOST_MAGNIFICATION:g}"
        )
    if request.numerical_aperture / request.magnification >= 1.0:
        raise ValueError(
            f"At {request.magnification:g} times the light of NA {request.numerical_aperture:g} "
            "would have an NA above 1 at the image: ask for a larger image or a smaller NA"
        )
    wavelengths = checked_wavelengths(request.wavelengths_nm)
    _positive("greatest length", request.longest_mm)
    _positive("room at the object", request.least_room_object_mm)
    _positive("room at the image", request.least_room_image_mm)
    _positive("smallest lens diameter", request.smallest_diameter_mm)
    if request.largest_diameter_mm != math.inf:  # what None becomes
        _positive("largest lens diameter", request.largest_diameter_mm)
    _positive("margin for the preferred supplier", request.preference_margin_percent, True)
    check_numbers(request, MOST_DESIGNS)
    if not 1 <= request.fewest_lenses <= request.most_lenses <= MOST_LENSES:
        raise ValueError(f"The numbers of lenses must be from 1 to {MOST_LENSES}")
    if request.least_room_object_mm + request.least_room_image_mm >= request.longest_mm:
        raise ValueError(
            "The room at the object and the image must be less than the greatest length"
        )
    request = checked_limits(request, wavelengths)
    if request.free_space_mm is not None:
        if request.free_space_at != BETWEEN:
            raise ValueError(
                "A space can be kept free between the lenses; in front of them and behind them ask "
                "for room at the object or the image"
            )
        if request.free_space_mm >= request.longest_mm:
            raise ValueError("The free space must be less than the greatest length")
    fewest = fewest_with_space(request, request.fewest_lenses, request.most_lenses)
    suppliers, preferred = checked_suppliers(request.suppliers, request.preferred_supplier)
    largest = request.largest_diameter_mm
    return replace(
        request,
        wavelengths_nm=wavelengths,
        suppliers=suppliers,
        preferred_supplier=preferred,
        fewest_lenses=fewest,
        leave_out=tuple(str(part).strip() for part in as_list(request.leave_out)),
        largest_diameter_mm=math.inf if largest is None else largest,
    )
