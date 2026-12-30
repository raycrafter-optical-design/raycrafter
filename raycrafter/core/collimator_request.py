"""What is asked of lenses that make the light of a source parallel (#618), by a script or an agent: the
request of ``collimator_adapter.find_collimators``. The window asks by the values of its form. It has
no Qt code.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from raycrafter.core.build_limits import SOURCE_LIMITS, BuildLimits
from raycrafter.core.search_limits import SearchLimits
from raycrafter.core.tube_lens_request import SUPPLIERS


@dataclass(frozen=True)
class CollimatorRequest(SearchLimits):
    """One to three lenses that make the light of a fibre or an LED parallel. The limits it can have too
    are ``SearchLimits``'s; "before" the lenses is at the beam here, and "gap 1" is the one next to
    the source.

    Attributes
    ----------
    numerical_aperture : float
        Of the source's light.
    beam_diameter_mm : float
        Of the parallel beam. With the NA it sets the focal length.
    wavelengths_nm : tuple of float
        One or more, in use at the same time.
    source_mm : float
        The width of the source; 0 for a point or a single-mode fibre.
    beam_tolerance_percent : float
        How far from the beam diameter a design may be where no gap gives it.
    fewest_lenses, most_lenses : int
        1 to 3.
    longest_mm, least_room_at_source_mm : float or None
        From the source to the last glass (None: 1.5 x focal length), and from the source to the first
        glass (0.1 x).
    suppliers, preferred_supplier, any_coating, leave_out, as_built, adjustments
        As in ``TubeLensRequest``. A source wider than its light's diffraction spot has no quality as
        built.
    """

    numerical_aperture: float
    beam_diameter_mm: float
    wavelengths_nm: tuple[float, ...]
    source_mm: float = 0.0
    beam_tolerance_percent: float = 5.0
    fewest_lenses: int = 1
    most_lenses: int = 2
    longest_mm: float | None = None
    least_room_at_source_mm: float | None = None
    suppliers: tuple[str, ...] = SUPPLIERS
    preferred_supplier: str | None = None
    any_coating: bool = False
    leave_out: tuple[str, ...] = ()
    as_built: bool = True
    adjustments: bool = True
    build_limits: BuildLimits = field(default=SOURCE_LIMITS, kw_only=True)
