"""The Schmidt-Cassegrain telescope instrument (#421): corrector and mirrors designed live.

The user gives the clear aperture D in inches (5 to 18), the primary's and the system's focal
ratios, the back focus behind the primary, the field to be fully lit at the focus, the corrector
(a Schmidt asphere, or a flat plate to show the mirrors' spherical aberration) and the secondary
(convex, as in the classic design; flat on the same primary, which puts the focus inside the
tube; or flat on a slower primary, so that the focus still comes out behind it). RayCrafter
designs the telescope live (``raycrafter.core.sct_design``, whose docstring has the layout and
the design). Its elements are the corrector (the aperture stop, z = 0), the secondary's shadow,
the primary's central hole (an obstruction), the primary, the secondary and, where the light goes
back through the hole, an aperture (#456), unfolded along the light; the image is the d line's
best focus.

A flat secondary on the same primary is built all the same, with its focus inside the tube: the
results say so, in the warning colour, rather than refusing. The tube and the baffles are not
modelled; eyepieces and the view through them are #419.

Its kind is ``KIND``. This module has no Qt code.
"""

from __future__ import annotations

import math
from collections.abc import Mapping

from raycrafter.core.eyepieces import with_eyepiece
from raycrafter.core.instrument_kinds import (
    InputSpec,
    InstrumentKind,
    InstrumentResult,
    TelescopeOptics,
)
from raycrafter.core.objective_design import D_LINE_NM
from raycrafter.core.sct_design import (
    ASPHERE,
    CONVEX,
    CORRECTOR_GLASS,
    CORRECTORS,
    SECONDARIES,
    SctDesign,
    design_sct,
)
from raycrafter.core.state import AnyElement, InstrumentInput

MM_PER_INCH = 25.4
APERTURE_RANGE_IN = (5.0, 18.0)
PRIMARY_RATIO_RANGE = (1.5, 5.0)
FOCAL_RATIO_RANGE = (4.0, 30.0)
BACK_FOCUS_RANGE_MM = (0.0, 300.0)
# The field stop of the widest 2 inch eyepieces: the fully lit field need be no wider.
FIELD_RANGE_MM = (0.0, 46.0)

DEFAULT_APERTURE_IN = 8.0
DEFAULT_PRIMARY_RATIO = 2.0
DEFAULT_FOCAL_RATIO = 10.0
# 150 mm behind the primary, about a commercial 8 inch SCT's; about 0.5 degrees at f/10.
DEFAULT_BACK_FOCUS_MM = 150.0
DEFAULT_FIELD_MM = 18.0

# Dawes' limit on the closest double star resolved is 116 / D arcsec (D in mm); eyepieces are
# useful from an exit pupil of 7 mm (a dark-adapted eye) down to 0.5 mm.
DAWES_ARCSEC_MM = 116.0
LARGEST_EXIT_PUPIL_MM = 7.0
SMALLEST_EXIT_PUPIL_MM = 0.5


def design(inputs: Mapping[str, InstrumentInput]) -> SctDesign:
    """The telescope these inputs make (designed once, then remembered).

    Raises
    ------
    ValueError
        If the inputs make no telescope (``sct_design.design_sct``).
    """
    return design_sct(
        MM_PER_INCH * float(inputs["aperture_in"]),
        float(inputs["primary_ratio"]),
        float(inputs["focal_ratio"]),
        float(inputs["back_focus_mm"]),
        float(inputs["field_mm"]),
        str(inputs["corrector"]),
        str(inputs["secondary"]),
    )


def build(inputs: Mapping[str, InstrumentInput]) -> list[AnyElement]:
    """The telescope's elements (``SctDesign.elements``), the corrector's front at z = 0."""
    return design(inputs).elements()


def focus_behind_mm(inputs: Mapping[str, InstrumentInput]) -> float:
    """From the last element to the image, the d line's best focus (mm)."""
    return design(inputs).focus_behind_last_element_mm


def focus_text(design: SctDesign) -> str:
    """Where the focus is: "150.0 mm behind the primary", or "223.1 mm in front of the
    primary, inside the tube"."""
    if design.focus_inside_tube:
        return f"{-design.back_focus_mm:.1f} mm in front of the primary, inside the tube"
    return f"{design.back_focus_mm:.1f} mm behind the primary"


def airy_radius_um(design: SctDesign) -> float:
    """The Airy disc's radius at the d line (µm), 1.22 lambda N (unobstructed)."""
    return 1.22 * (D_LINE_NM / 1000.0) * design.focal_ratio


def hole_text(design: SctDesign) -> str:
    """The primary's hole, e.g. "31.0 mm", saying if it is wider than the secondary's shadow;
    "none" for a focus inside the tube."""
    if design.hole_semi_aperture_mm == 0.0:
        return "none"
    text = f"{2.0 * design.hole_semi_aperture_mm:.1f} mm"
    if design.hole_wider_than_secondary:
        text += ", wider than the secondary's shadow: it loses light from the primary"
    return text


def results(inputs: Mapping[str, InstrumentInput]) -> list[InstrumentResult]:
    """The focal length, focal ratio and aperture; where the focus is (a warning if inside the
    tube); the primary's focal ratio; the secondary's diameter and the obstruction ratio; the
    tube's length; the RMS spot on the axis, C, d and F together, beside the Airy radius."""
    sct = design(inputs)
    return [
        InstrumentResult("focal_length_mm", "focal length", sct.focal_length_mm, "mm"),
        InstrumentResult("focal_ratio", "f-ratio", sct.focal_ratio),
        InstrumentResult("aperture_mm", "aperture", sct.diameter_mm, "mm"),
        InstrumentResult(
            "back_focus_mm",
            "back focus",
            sct.back_focus_mm,
            "mm",
            display=f"focus {focus_text(sct)}",
            warning=sct.focus_inside_tube,
        ),
        InstrumentResult("primary_focal_ratio", "primary f-ratio", sct.primary_focal_ratio),
        InstrumentResult(
            "secondary_diameter_mm", "secondary", 2.0 * sct.secondary_semi_aperture_mm, "mm"
        ),
        InstrumentResult("obstruction_percent", "obstruction", 100.0 * sct.obstruction_share, "%"),
        InstrumentResult(
            "primary_hole_mm",
            "primary's hole",
            2.0 * sct.hole_semi_aperture_mm,
            "mm",
            display=f"primary's hole {hole_text(sct)}",
            warning=sct.hole_wider_than_secondary,
        ),
        InstrumentResult("tube_length_mm", "corrector to primary", sct.tube_length_mm, "mm"),
        InstrumentResult("rms_spot_um", "RMS spot", sct.rms_spot_um, "µm"),
        InstrumentResult("airy_radius_um", "Airy radius", airy_radius_um(sct), "µm"),
    ]


def prescription_rows(sct: SctDesign) -> list[tuple[str, str, float, float, float]]:
    """A row per part for a prescription table: its name, its shape, its radius (the
    corrector's front; infinite if flat), its diameter, and the gap behind it along the light
    in the folded telescope (mm): the corrector's thickness, from the corrector to the primary,
    from the secondary to the focus (negative: the focus is in front of the primary)."""
    secondary_radius_mm = math.inf if sct.secondary_radius_mm is None else sct.secondary_radius_mm
    return [
        (
            "Corrector",
            CORRECTORS[sct.corrector],
            sct.corrector_front_radius_mm,
            sct.diameter_mm,
            sct.corrector_thickness_mm,
        ),
        (
            "Primary",
            "Sphere",
            sct.primary_radius_mm,
            2.0 * sct.primary_semi_aperture_mm,
            sct.tube_length_mm,
        ),
        (
            "Secondary",
            "Flat" if sct.secondary_radius_mm is None else "Convex sphere",
            secondary_radius_mm,
            2.0 * sct.secondary_semi_aperture_mm,
            sct.image_distance_mm,
        ),
    ]


def asphere_text(sct: SctDesign) -> str:
    """The corrector's back surface, e.g. "Corrector back (N-BK7): A₄ 1.06e-09, A₆ ..."; for a
    flat plate, "Corrector: N-BK7 plate, flat both sides"."""
    if sct.corrector != ASPHERE:
        return f"Corrector: {CORRECTOR_GLASS} plate, flat both sides"
    a4, a6, a8 = sct.corrector_coefficients
    return f"Corrector back ({CORRECTOR_GLASS}): A₄ {a4:.3e}, A₆ {a6:.3e}, A₈ {a8:.2e}"


def summary(inputs: Mapping[str, InstrumentInput]) -> str:
    """The telescope these inputs make, a line per fact."""
    sct = design(inputs)
    diameter_mm = sct.diameter_mm
    low = diameter_mm / LARGEST_EXIT_PUPIL_MM
    high = diameter_mm / SMALLEST_EXIT_PUPIL_MM
    return "\n".join(
        [
            f"Focal length {sct.focal_length_mm:.0f} mm, f/{sct.focal_ratio:.2f}, "
            f"aperture {diameter_mm:.1f} mm",
            f"{CORRECTORS[sct.corrector]} corrector; {SECONDARIES[sct.secondary].lower()} "
            f"secondary on an f/{sct.primary_focal_ratio:.2f} spherical primary",
            f"Focus {focus_text(sct)}",
            f"Secondary {2 * sct.secondary_semi_aperture_mm:.1f} mm: "
            f"{100 * sct.obstruction_share:.0f} % obstruction",
            f"Primary's hole {hole_text(sct)}",
            f"RMS spot on the axis {sct.rms_spot_um:.1f} µm (C, d and F)",
            f"Resolves {DAWES_ARCSEC_MM / diameter_mm:.2f} arcsec; "
            f"useful magnification {low:.0f}× to {high:.0f}×",
        ]
    )


def telescope_optics(inputs: Mapping[str, InstrumentInput]) -> TelescopeOptics:
    """The telescope's focal length and aperture, for an eyepiece."""
    sct = design(inputs)
    return TelescopeOptics(sct.focal_length_mm, sct.diameter_mm, sct.field_diameter_mm)


def focus_problem(inputs: Mapping[str, InstrumentInput]) -> str | None:
    """Why no eyepiece can reach the focus: it is inside the tube (``focus_text``)."""
    sct = design(inputs)
    return focus_text(sct) if sct.focus_inside_tube else None


KIND = with_eyepiece(
    InstrumentKind(
        name="sct",
        title="Schmidt-Cassegrain telescope",
        description=(
            "A Schmidt corrector, a spherical primary and a convex spherical secondary, designed "
            "live from the aperture D (inches), the primary and system focal ratios and the back "
            "focus. A flat corrector shows the mirrors' spherical aberration; a flat secondary "
            "shows why the secondary is convex."
        ),
        inputs=(
            InputSpec(
                "aperture_in",
                "Aperture",
                DEFAULT_APERTURE_IN,
                "in",
                *APERTURE_RANGE_IN,
                decimals=2,
                description="Clear aperture of the corrector",
            ),
            InputSpec(
                "primary_ratio",
                "Primary f-ratio",
                DEFAULT_PRIMARY_RATIO,
                "",
                *PRIMARY_RATIO_RANGE,
                decimals=2,
                description="Primary mirror's focal ratio",
            ),
            InputSpec(
                "focal_ratio",
                "System f-ratio",
                DEFAULT_FOCAL_RATIO,
                "",
                *FOCAL_RATIO_RANGE,
                decimals=1,
                description="Focal ratio f/D of the telescope",
            ),
            InputSpec(
                "back_focus_mm",
                "Back focus",
                DEFAULT_BACK_FOCUS_MM,
                "mm",
                *BACK_FOCUS_RANGE_MM,
                decimals=0,
                description="Focus behind the primary",
            ),
            InputSpec(
                "field_mm",
                "Illuminated field",
                DEFAULT_FIELD_MM,
                "mm",
                *FIELD_RANGE_MM,
                decimals=1,
                description="Field diameter fully lit at the focus",
            ),
            InputSpec(
                "corrector",
                "Corrector",
                ASPHERE,
                choices=tuple(CORRECTORS),
                choice_labels=tuple(CORRECTORS.values()),
                description="Corrector plate",
            ),
            InputSpec(
                "secondary",
                "Secondary",
                CONVEX,
                choices=tuple(SECONDARIES),
                choice_labels=tuple(SECONDARIES.values()),
                description="Secondary mirror",
            ),
        ),
        build=build,
        results=results,
        stop_index=0,
        focus_behind_mm=focus_behind_mm,
        is_telescope=True,
        opens_folded=True,  # the straight view of its mirrors confuses (#498)
        summary=summary,
        # Seven inputs, and the dialog shows the design.
        inputs_in_dialog=True,
        telescope_optics=telescope_optics,
    ),
    focus_problem,
)
