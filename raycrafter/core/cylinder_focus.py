"""First-order properties of the two sections of a design with cylindrical lenses (#365).

Optiland's paraxial trace is of the y-z section only, so every single paraxial number of a
design (``analysis.system_summary``: effective and back focal length, magnification; and the
f-number, focal points and pupils) is that of the y-z section, the one the side view shows:
``optic_builder`` gives each cylinder the radius of its section along y. The x-z section's are
those of the same design with every cylindrical lens turned a further 90 degrees about the axis
(``x_section_state``), whose y-z section is the design's x-z section
(``cylinders.lens_section``).

A cylinder turned to an angle other than 0 or 90 degrees couples x and y: a ray in the y-z
section leaves it, so neither section has paraxial numbers; ``section_summaries`` then gives
only the reason (``cylinders.turned_cylinder_reason``).

It has no Qt code.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

from raycrafter.core.analysis import SystemSummary, system_summary
from raycrafter.core.cylinders import has_cylinders, turned_cylinder_reason
from raycrafter.core.optic_builder import build_optic
from raycrafter.core.state import OpticalState, PlacedLens


@dataclass(frozen=True)
class SectionSummaries:
    """The first-order properties of a design's two sections (``analysis.SystemSummary``).

    Attributes
    ----------
    y : SystemSummary or None
        Of the y-z section, the one the side view shows; the design's single numbers. None if
        there are none (``unavailable_reason``).
    x : SystemSummary or None
        Of the x-z section; None as ``y``.
    unavailable_reason : str
        Why neither section has paraxial numbers (a cylinder turned off 0 and 90 degrees),
        else "".
    """

    y: SystemSummary | None
    x: SystemSummary | None
    unavailable_reason: str = ""

    @property
    def differ(self) -> bool:
        """True if the two sections have different focal lengths, or have none (turned
        cylinders): the design is astigmatic."""
        if self.y is None or self.x is None:
            return True
        return not all(
            _same_mm(getattr(self.y, name), getattr(self.x, name))
            for name in ("effective_focal_length", "back_focal_length")
        )


def _same_mm(first: float, second: float) -> bool:
    """True for two lengths (mm) equal to rounding, both infinite counting as equal."""
    if math.isinf(first) or math.isinf(second):
        return first == second
    return math.isclose(first, second, rel_tol=1e-9, abs_tol=1e-9)


def x_section_state(state: OpticalState) -> OpticalState:
    """A copy of the design with every cylindrical lens turned a further 90 degrees: its y-z
    section is the design's x-z section. Only for the paraxial trace: nothing else of the
    design (its fields, say) is turned."""
    return replace(
        state,
        elements=[
            replace(element, rotation_deg=element.rotation_deg + 90.0)
            if isinstance(element, PlacedLens) and element.is_cylindrical
            else element
            for element in state.elements
        ],
    )


def section_summaries(state: OpticalState) -> SectionSummaries | None:
    """The first-order properties of both sections of a design with a cylindrical lens; None
    for a design with none, or with no lens. With a cylinder turned off 0 and 90 degrees, only
    the reason there are none. Builds two systems: not for the fast path."""
    if not has_cylinders(state):
        return None
    reason = turned_cylinder_reason(state)
    if reason:
        return SectionSummaries(y=None, x=None, unavailable_reason=reason)
    y = system_summary(state, build_optic(state))
    turned = x_section_state(state)
    x = system_summary(turned, build_optic(turned))
    if y is None or x is None:
        return None
    return SectionSummaries(y=y, x=x)
