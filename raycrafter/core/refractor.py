"""The refractor telescope instrument (#420), at prime focus: an objective designed from its inputs.

The user gives the objective's type (an achromat, an ED doublet apochromat or a triplet
apochromat), its clear aperture D in inches, from 2 to 12, and its focal ratio N, from f/4 to
f/10. RayCrafter designs the objective live (``raycrafter.core.objective_design``): glasses
fixed by the type, curvatures that give the focal length f = N D, bring the C and F lines to
one focus and correct the spherical aberration and the coma. Its elements are air-spaced
lenses, the first at z = 0; the first is the aperture stop, and the image is the best focus of
the C, d and F lines together.

A large fast objective (a 12 inch f/4 achromat) is poor, and is built all the same, so that its
colour and spherical aberration can be seen. The tube is not modelled; eyepieces and the view
through them are #419.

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
from raycrafter.core.objective_design import (
    ACHROMAT,
    D_LINE_NM,
    OBJECTIVE_TYPES,
    ObjectiveDesign,
    design_objective,
)
from raycrafter.core.state import AnyElement, InstrumentInput

MM_PER_INCH = 25.4
APERTURE_RANGE_IN = (2.0, 12.0)
FOCAL_RATIO_RANGE = (4.0, 10.0)
DEFAULT_APERTURE_IN = 4.0

ARCSEC_PER_RADIAN = 3600.0 * 180.0 / math.pi
# Dawes' limit on the closest double star resolved is 116 / D arcsec (D in mm); eyepieces are
# useful from an exit pupil of 7 mm (a dark-adapted eye) down to 0.5 mm.
DAWES_ARCSEC_MM = 116.0
LARGEST_EXIT_PUPIL_MM = 7.0
SMALLEST_EXIT_PUPIL_MM = 0.5


def objective(inputs: Mapping[str, InstrumentInput]) -> ObjectiveDesign:
    """The objective these inputs make (designed once, then remembered).

    Raises
    ------
    ValueError
        If no such objective could be designed.
    """
    return design_objective(
        str(inputs["objective"]),
        MM_PER_INCH * float(inputs["aperture_in"]),
        float(inputs["focal_ratio"]),
    )


def build(inputs: Mapping[str, InstrumentInput]) -> list[AnyElement]:
    """The objective's elements, air-spaced, the first at z = 0."""
    return list(objective(inputs).lenses())


def focus_behind_mm(inputs: Mapping[str, InstrumentInput]) -> float:
    """From the objective's last surface to its image, the d line's best focus (mm)."""
    return objective(inputs).back_focus_mm


def collimating_focus_behind_mm(inputs: Mapping[str, InstrumentInput]) -> float:
    """From the objective's last surface to its paraxial focus at the d line (mm): where an
    eyepiece's front focal point goes, so that the d line leaves it collimated on the axis."""
    return objective(inputs).paraxial_back_focus_mm[D_LINE_NM]


def secondary_spectrum_text(design: ObjectiveDesign) -> str:
    """The secondary spectrum as a share of the focal length, e.g. "f/1971"."""
    return f"f/{design.focal_length_mm / abs(design.secondary_spectrum_mm):,.0f}"


def results(inputs: Mapping[str, InstrumentInput]) -> list[InstrumentResult]:
    """The focal length, focal ratio and aperture; the back focus; the secondary spectrum (the
    d line's focus from the C and F lines', shown as a share of f); the RMS spot on the axis,
    C, d and F together, beside the Airy disc's radius at the d line."""
    design = objective(inputs)
    airy_um = 1.22 * (D_LINE_NM / 1000.0) * design.focal_ratio
    return [
        InstrumentResult("focal_length_mm", "focal length", design.focal_length_mm, "mm"),
        InstrumentResult("focal_ratio", "f-ratio", design.focal_ratio),
        InstrumentResult("aperture_mm", "aperture", design.diameter_mm, "mm"),
        InstrumentResult("back_focus_mm", "back focus", design.back_focus_mm, "mm"),
        InstrumentResult(
            "secondary_spectrum_mm",
            "secondary spectrum",
            design.secondary_spectrum_mm,
            "mm",
            display=f"secondary spectrum = {design.secondary_spectrum_mm * 1000:.0f} µm "
            f"({secondary_spectrum_text(design)})",
        ),
        InstrumentResult("rms_spot_um", "RMS spot", design.rms_spot_um, "µm"),
        InstrumentResult("airy_radius_um", "Airy radius", airy_um, "µm"),
    ]


def prescription_rows(design: ObjectiveDesign) -> list[tuple[str, str, float, float, float]]:
    """A row per element for a prescription table: its number, glass, front and back radii
    and centre thickness (mm)."""
    return [
        (
            str(number + 1),
            glass,
            design.radii_mm[2 * number],
            design.radii_mm[2 * number + 1],
            design.thicknesses_mm[number],
        )
        for number, glass in enumerate(design.objective.glasses)
    ]


def summary(inputs: Mapping[str, InstrumentInput]) -> str:
    """The telescope these inputs make, a line per fact."""
    design = objective(inputs)
    diameter_mm = design.diameter_mm
    glasses = " / ".join(design.objective.glasses)
    low = diameter_mm / LARGEST_EXIT_PUPIL_MM
    high = diameter_mm / SMALLEST_EXIT_PUPIL_MM
    return "\n".join(
        [
            f"Focal length {design.focal_length_mm:.0f} mm, f/{design.focal_ratio:g}, "
            f"aperture {diameter_mm:.1f} mm",
            f"{design.objective.label}: {glasses}, air-spaced",
            f"Back focus {design.back_focus_mm:.1f} mm",
            f"Secondary spectrum {secondary_spectrum_text(design)}",
            f"RMS spot on the axis {design.rms_spot_um:.1f} µm (C, d and F)",
            f"Resolves {DAWES_ARCSEC_MM / diameter_mm:.2f} arcsec; "
            f"useful magnification {low:.0f}× to {high:.0f}×",
        ]
    )


def telescope_optics(inputs: Mapping[str, InstrumentInput]) -> TelescopeOptics:
    """The objective's focal length and aperture, for an eyepiece."""
    design = objective(inputs)
    return TelescopeOptics(design.focal_length_mm, design.diameter_mm)


KIND = with_eyepiece(
    InstrumentKind(
        name="refractor",
        title="Refractor telescope",
        description=(
            "An objective of aperture D (inches) and focal ratio N, designed live: an achromat "
            "(N-BK7 and N-F2), an ED doublet apochromat or a triplet apochromat (S-FPL53 and "
            "N-KZFS2), air-spaced, with C and F brought to one focus and spherical aberration and "
            "coma corrected. Prime focus."
        ),
        inputs=(
            InputSpec(
                "objective",
                "Objective",
                ACHROMAT,
                choices=tuple(OBJECTIVE_TYPES),
                choice_labels=tuple(kind.label for kind in OBJECTIVE_TYPES.values()),
                description="Objective lens type",
            ),
            InputSpec(
                "aperture_in",
                "Aperture",
                DEFAULT_APERTURE_IN,
                "in",
                *APERTURE_RANGE_IN,
                decimals=2,
                description="Clear aperture of the objective",
            ),
            InputSpec(
                "focal_ratio",
                "Focal ratio",
                OBJECTIVE_TYPES[ACHROMAT].default_focal_ratio,
                "",
                *FOCAL_RATIO_RANGE,
                decimals=1,
                description="Focal ratio f/D",
            ),
        ),
        build=build,
        results=results,
        stop_index=0,
        focus_behind_mm=focus_behind_mm,
        collimating_focus_behind_mm=collimating_focus_behind_mm,
        is_telescope=True,
        summary=summary,
        # The objective's types are long names, and its dialog shows the prescription.
        inputs_in_dialog=True,
        telescope_optics=telescope_optics,
    )
)
