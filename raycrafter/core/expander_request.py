"""What is asked of a search for a beam expander made of catalogue lenses (#593).

``ExpanderRequest`` is a short form: only the width of the beam in front, the width behind (or the
ratio) and the wavelengths must be given. ``checked_expander`` refuses what makes no sense and
fills in the rest. A ratio under 1 asks for a beam reducer. It has no Qt code.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

from raycrafter.core.fast_trace import Light
from raycrafter.core.search_limits import (
    BEFORE,
    BEHIND,
    SearchLimits,
    check_numbers,
    checked_limits,
    fewest_with_space,
)
from raycrafter.core.search_pupil import GAUSSIAN, checked_profile, fill_factor, lit_width_mm
from raycrafter.core.tube_lens_request import (
    MOST_DESIGNS,
    SUPPLIERS,
    as_list,
    checked_suppliers,
    checked_wavelengths,
)

FEWEST_LENSES, MOST_LENSES = 2, 3
LARGEST_RATIO = 50.0
LARGEST_TOLERANCE_PERCENT = 20.0

# Whether the light may come to a focus between the lenses
NO_FOCUS, FOCUS_ALLOWED, FOCUS_ONLY = "none", "allowed", "only"

# The starting values that follow from the beam: the greatest length, at least ...
LONGEST_MM = 200.0
LONGEST_BEAMS = 20.0  # ... or as many times the wider beam
WIDEST_LENS_FACTOR = 2.0  # the widest lens, over the clear width needed for the wider beam ...
WIDEST_LENS_MM = 26.0  # ... and one-inch lenses in any case


@dataclass(frozen=True)
class ExpanderRequest(SearchLimits):
    """A beam expander to be found among catalogue lenses. The limits it can have too, a space
    kept free and a greatest pulse stretching, are ``SearchLimits``'s; in front of the first lens
    and behind the last the light is parallel, so any space there is free anyway.

    Attributes
    ----------
    beam_in_mm : float
        The diameter of the parallel beam in front: of an evenly lit beam its whole diameter, of a
        Gaussian laser beam the diameter at 1/e^2 of the middle's brightness.
    beam_profile : str
        "gaussian" or "uniform" (evenly lit up to an edge). A Gaussian beam is judged out to 1.5 times
        its width, which has 98.9 % of its power.
    wavelengths_nm : tuple of float
        One or more; the middle one is the reference.
    beam_out_mm : float or None
        The beam diameter behind. Give this or ``ratio``.
    ratio : float or None
        The beam diameter behind over that in front: 3 for a 3x expander, 0.5 for a reducer.
    longest_mm : float or None
        The greatest length from the first glass to the last. None: 200 mm, or 20 times the
        wider beam if that is more.
    focus : str
        ``"none"``: no focus between the lenses (shorter, and a strong pulse can ionise the air
        at a focus). ``"allowed"``: both kinds. ``"only"``: one focus, as for a pinhole.
    one_spacing : bool
        True: all the wavelengths are used at one setting of the spacing. False: the spacing is
        set again for each.
    ratio_tolerance_percent : float
        How far the ratio may be from the one asked for, where the catalogue has no two lenses
        that give it. Three lenses always give it.
    fewest_lenses, most_lenses : int
        2 or 3.
    lens_width_factor : float
        Every lens is clear over this many times the width of the light on it. The 1.5 it starts
        with passes 98.9 % of a Gaussian beam at each lens.
    suppliers, preferred_supplier, preference_margin_percent, any_coating, leave_out, designs,
    as_built, as_built_builds, adjustments
        As ``TubeLensRequest``.
    smallest_diameter_mm, largest_diameter_mm : float or None
        Of the lenses' glass. None for the smallest: any lens wide enough. None for the largest:
        twice the clear width the wider beam needs, and at least one inch.
    """

    beam_in_mm: float
    wavelengths_nm: tuple[float, ...]
    beam_out_mm: float | None = None
    ratio: float | None = None
    longest_mm: float | None = None
    focus: str = NO_FOCUS
    one_spacing: bool = True
    ratio_tolerance_percent: float = 5.0
    fewest_lenses: int = FEWEST_LENSES
    most_lenses: int = MOST_LENSES
    lens_width_factor: float = 1.5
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
    beam_profile: str = GAUSSIAN

    @property
    def light(self) -> Light:
        """The parallel light in front, at the wavelengths asked for."""
        # What the least clear lens lets past does not count
        clear_mm = self.lens_width_factor * self.beam_in_mm
        lit_mm = lit_width_mm(self.beam_in_mm, self.beam_profile, [clear_mm])
        fill = fill_factor(self.beam_in_mm, self.beam_profile, lit_mm)
        return Light(0.5 * lit_mm, 0.0, tuple(self.wavelengths_nm), False, fill_factor=fill)

    @property
    def clear_diameter_needed_mm(self) -> float:
        """The clear width of the narrowest lens that can be of use."""
        assert self.beam_out_mm is not None
        return self.lens_width_factor * min(self.beam_in_mm, self.beam_out_mm)


def _focus(focus: str | bool) -> str:
    """One of the three choices; False and True are "none" and "allowed"."""
    if isinstance(focus, bool):
        return FOCUS_ALLOWED if focus else NO_FOCUS
    asked = str(focus).strip().lower()
    if asked not in (NO_FOCUS, FOCUS_ALLOWED, FOCUS_ONLY):
        raise ValueError(
            f"The focus between the lenses must be {NO_FOCUS!r}, {FOCUS_ALLOWED!r} or "
            f"{FOCUS_ONLY!r}, not {focus!r}"
        )
    return asked


def checked_expander(request: ExpanderRequest) -> ExpanderRequest:
    """The request with every value filled in and the wavelengths in order.

    Raises
    ------
    ValueError
        With the reason, if a value makes no sense.
    """
    for name, value in (
        ("beam diameter in front", request.beam_in_mm),
        ("beam diameter behind", request.beam_out_mm),
        ("ratio", request.ratio),
        ("greatest length", request.longest_mm),
        ("smallest lens diameter", request.smallest_diameter_mm),
        ("largest lens diameter", request.largest_diameter_mm),
    ):
        if value is not None and not (math.isfinite(value) and value > 0.0):
            raise ValueError(f"The {name} must be more than 0")
    if request.beam_out_mm is None and request.ratio is None:
        raise ValueError("Give the beam diameter behind (beam_out_mm), or the ratio")
    ratio = request.ratio
    if ratio is None:
        assert request.beam_out_mm is not None
        ratio = request.beam_out_mm / request.beam_in_mm
    beam_out_mm = ratio * request.beam_in_mm
    if request.beam_out_mm is not None and abs(beam_out_mm / request.beam_out_mm - 1.0) > 1e-3:
        raise ValueError(
            f"A beam of {request.beam_in_mm:g} mm made {ratio:g} times as wide is {beam_out_mm:g} mm "
            f"wide, not {request.beam_out_mm:g} mm: give the diameter behind or the ratio, not both"
        )
    if not 1.0 / LARGEST_RATIO <= ratio <= LARGEST_RATIO:
        raise ValueError(f"The ratio must be from 1/{LARGEST_RATIO:g} to {LARGEST_RATIO:g}")
    if abs(ratio - 1.0) < 0.02:
        raise ValueError("The beam is as wide behind as in front: that needs no beam expander")
    wavelengths = checked_wavelengths(request.wavelengths_nm)
    if not 0.0 <= request.ratio_tolerance_percent <= LARGEST_TOLERANCE_PERCENT:
        raise ValueError(
            f"The tolerance on the ratio must be from 0 to {LARGEST_TOLERANCE_PERCENT:g} %"
        )
    if not 1.0 <= request.lens_width_factor <= 5.0:
        raise ValueError("The lenses must be from 1 to 5 times as wide as the light")
    if (
        not math.isfinite(request.preference_margin_percent)
        or request.preference_margin_percent < 0
    ):
        raise ValueError("The margin for the preferred supplier must be 0 or more")
    check_numbers(request, MOST_DESIGNS)
    if not FEWEST_LENSES <= request.fewest_lenses <= request.most_lenses <= MOST_LENSES:
        raise ValueError(
            f"The numbers of lenses must be from {FEWEST_LENSES} to {MOST_LENSES}, the fewest no "
            "more than the most"
        )
    suppliers, preferred = checked_suppliers(request.suppliers, request.preferred_supplier)
    request = checked_limits(request, wavelengths)
    if request.free_space_at in (BEFORE, BEHIND):  # free anyway (``PARALLEL_SPACE_SENTENCE``)
        request = replace(request, free_space_mm=None)
    wider_mm = max(beam_out_mm, request.beam_in_mm)
    longest_mm = request.longest_mm or max(LONGEST_MM, LONGEST_BEAMS * wider_mm)
    if request.lenses_for_space > 1 and (request.free_space_mm or 0.0) >= longest_mm:
        raise ValueError("The free space must be less than the greatest length")
    largest_mm = request.largest_diameter_mm or max(
        WIDEST_LENS_MM, WIDEST_LENS_FACTOR * request.lens_width_factor * wider_mm
    )
    if request.lens_width_factor * wider_mm > largest_mm:
        raise ValueError(
            f"The wider beam needs lenses clear over {request.lens_width_factor * wider_mm:.1f} mm, "
            f"more than the largest lens diameter of {largest_mm:g} mm"
        )
    if (request.smallest_diameter_mm or 0.0) > largest_mm:
        raise ValueError("The smallest lens diameter is above the largest")
    return replace(
        request,
        beam_out_mm=beam_out_mm,
        beam_profile=checked_profile(request.beam_profile),
        ratio=ratio,
        wavelengths_nm=wavelengths,
        focus=_focus(request.focus),
        fewest_lenses=fewest_with_space(request, request.fewest_lenses, request.most_lenses),
        suppliers=suppliers,
        preferred_supplier=preferred,
        leave_out=tuple(str(part).strip() for part in as_list(request.leave_out)),
        longest_mm=float(longest_mm),
        largest_diameter_mm=float(largest_mm),
    )
