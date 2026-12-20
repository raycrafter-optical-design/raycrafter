"""First-order properties of the two sections of a design with cylindrical lenses (#365, #404).

Every cylindrical or rectangular lens is turned by 0 or 90 degrees (``cylinders``), so a ray in
the y-z section stays in it, and so does one in the x-z section: each section is exactly a
system of revolution of its own, and has its own paraxial numbers.

Optiland's paraxial trace is of the y-z section only, so every single paraxial number of a
design (``analysis.system_summary``: effective and back focal length, magnification; and the
f-number, focal points and pupils) is that of the y-z section, the one the side view shows:
``optic_builder`` gives each cylinder the radius of its section along y. The x-z section's are
those of the same design with every cylindrical or rectangular lens turned by a further quarter
turn (``x_section_state``), whose y-z section is the design's x-z section. The f-number of each
section is that of its own focal length and the width of the beam that gets through along it
(``analysis.compute_f_number`` measures the width along y).

It has no Qt code.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

from raycrafter.core.analysis import (
    FNumberResult,
    SystemSummary,
    compute_f_number,
    system_summary,
    trace_spot,
)
from raycrafter.core.collimation import COLLIMATED_DIVERGENCE_URAD
from raycrafter.core.cylinders import QUARTER_TURN_DEG, has_cylinders, is_shaped, side_section
from raycrafter.core.optic_builder import build_optic
from raycrafter.core.replacement import focal_length_mm
from raycrafter.core.state import BeamField, OpticalState, PlacedLens


@dataclass(frozen=True)
class SectionSummaries:
    """The first-order properties of a design's two sections.

    Attributes
    ----------
    y : SystemSummary
        Of the y-z section, the one the side view shows; the design's single numbers.
    x : SystemSummary
        Of the x-z section.
    y_f_number, x_f_number : FNumberResult or None
        Each section's f-number (``analysis.compute_f_number``); None where it has none (an
        afocal section, an object point, no beam).
    """

    y: SystemSummary
    x: SystemSummary
    y_f_number: FNumberResult | None = None
    x_f_number: FNumberResult | None = None

    @property
    def differ(self) -> bool:
        """True if the two sections have different focal lengths: the design is
        astigmatic."""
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
    """A copy of the design with every cylindrical or rectangular lens turned by a further
    quarter turn (0 to 90 degrees and 90 to 0, the same as 180): its y-z section is the
    design's x-z section. Only for the paraxial trace and the f-number: nothing else of the
    design (its fields, say) is turned."""
    return replace(
        state,
        elements=[
            replace(element, rotation_deg=QUARTER_TURN_DEG - element.rotation_deg)
            if isinstance(element, PlacedLens) and is_shaped(element)
            else element
            for element in state.elements
        ],
    )


def section_summaries(state: OpticalState) -> SectionSummaries | None:
    """The first-order properties and f-numbers of both sections of a design with a
    cylindrical lens; None for a design with none, or with no lens. Builds four systems and
    traces two beams: not for the fast path."""
    if not has_cylinders(state):
        return None
    y = system_summary(state, build_optic(state))
    turned = x_section_state(state)
    x = system_summary(turned, build_optic(turned))
    if y is None or x is None:
        return None
    y_f_number, x_f_number = compute_f_number(state), compute_f_number(turned)
    # A section afocal but for a little has no focal length worth quoting, as a round design
    # (``availability.first_order``): an expander a hair out of adjustment would show metres.
    if _nearly_afocal(state, y):
        y, y_f_number = _afocal(y), None
    if _nearly_afocal(turned, x):
        x, x_f_number = _afocal(x), None
    return SectionSummaries(y=y, x=x, y_f_number=y_f_number, x_f_number=x_f_number)


# A section's focal length this many times its longest lens's (in that section) is taken for
# that of an afocal system a little out of adjustment, as ``availability.NEARLY_AFOCAL_RATIO``.
NEARLY_AFOCAL_RATIO = 10.0


def _nearly_afocal(section_state: OpticalState, summary: SystemSummary) -> bool:
    """True if the y-z section of ``section_state`` (a design, or ``x_section_state`` of it)
    is afocal but for a little, as ``availability.is_nearly_afocal`` judges a round design: a
    collimated beam goes in and comes out collimated in that section, and its focal length is
    ``NEARLY_AFOCAL_RATIO`` times its lenses' own in that section or more (lenses with no
    power there, a cylinder turned out of it or a window, are not counted). Coming out
    collimated matters: two lenses of +100 and -100 mm 3 mm apart have a focal length of 3.3 m,
    and focus a 10 mm beam (1.5 mrad RMS) as a round pair does."""
    light = section_state.selected_field
    if not isinstance(light, BeamField) or light.vergence_dioptres != 0.0:
        return False
    focal_length = summary.effective_focal_length
    if not math.isfinite(focal_length):
        return False  # exactly afocal already
    if _section_divergence_urad(section_state) >= COLLIMATED_DIVERGENCE_URAD:
        return False
    own_mm = [
        abs(focal_length_mm(side_section(lens), light.wavelength_nm))
        for lens in section_state.lenses
    ]
    longest_mm = max((length for length in own_mm if math.isfinite(length)), default=None)
    return longest_mm is not None and abs(focal_length) > NEARLY_AFOCAL_RATIO * longest_mm


def _section_divergence_urad(section_state: OpticalState) -> float:
    """How far (µrad) the selected beam's rays leaving the system spread in angle in the y-z
    section of ``section_state``: the RMS of their slopes along y about the mean, times the
    square root of 2, the RMS angle a round beam spread so in both sections would have (what
    ``collimation`` compares with ``COLLIMATED_DIVERGENCE_URAD``). Infinite if no light gets
    through."""
    spot = trace_spot(section_state)
    if spot.weight.size == 0 or not spot.weight.sum() > 0.0:
        return math.inf
    share = spot.weight / spot.weight.sum()
    spread = math.sqrt(float(share @ (spot.slope_y - share @ spot.slope_y) ** 2))
    return math.sqrt(2.0) * spread * 1e6


def _afocal(summary: SystemSummary) -> SystemSummary:
    """A section's first order given as an exactly afocal one's: infinite focal lengths and
    no magnification."""
    infinite = math.inf
    return replace(
        summary, effective_focal_length=infinite, back_focal_length=infinite, magnification=None
    )
