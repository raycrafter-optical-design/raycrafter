"""The Hubble Space Telescope instrument (#422): the 2.4 m Ritchey-Chretien, as flown or corrected.

One input of its own, the primary mirror: ``original`` (as flown, with the spherical aberration
that the wrong conic constant gave it) or ``corrected`` (the primary with its intended conic).
The prescription and its source are in ``raycrafter.core.hubble_design``. COSTAR and the
instruments' own corrective optics are not part of it, and there is no atmosphere. The eyepiece,
the view and its size are the inputs every telescope has (``raycrafter.core.eyepieces``).

The elements are the secondary's baffle (the central obstruction), the primary's central hole,
the primary (the aperture stop), the secondary and the hole again, unfolded along the light; the
image is the wavefront's best focus.
Its kind is ``KIND``. This module has no Qt code.
"""

from __future__ import annotations

from collections.abc import Mapping

from raycrafter.core.eyepieces import with_eyepiece
from raycrafter.core.hubble_design import (
    APERTURE_MM,
    MIRRORS,
    ORIGINAL,
    PRIMARY_RADIUS_MM,
    SECONDARY_CONIC,
    SECONDARY_DIAMETER_MM,
    SECONDARY_RADIUS_MM,
    SEPARATION_MM,
    TEST_WAVELENGTH_NM,
    HubbleDesign,
    airy_radius_arcsec,
    design_hubble,
    wavelengths_of_error,
)
from raycrafter.core.instrument_kinds import (
    InputSpec,
    InstrumentKind,
    InstrumentResult,
    TelescopeOptics,
)
from raycrafter.core.state import AnyElement, InstrumentInput

# Dawes' limit on the closest double star resolved is 116 / D arcsec (D in mm).
DAWES_ARCSEC_MM = 116.0
VISIBLE_WAVELENGTH_NM = 550.0


def design(inputs: Mapping[str, InstrumentInput]) -> HubbleDesign:
    """The telescope these inputs make (designed once, then remembered)."""
    return design_hubble(str(inputs["mirror"]))


def build(inputs: Mapping[str, InstrumentInput]) -> list[AnyElement]:
    """The telescope's elements (``HubbleDesign.elements``), the secondary's baffle at z = 0."""
    return design(inputs).elements()


def focus_behind_mm(inputs: Mapping[str, InstrumentInput]) -> float:
    """From the last element (the aperture in the primary's hole) to the image, the wavefront's
    best focus (mm)."""
    return design(inputs).back_focus_mm


def results(inputs: Mapping[str, InstrumentInput]) -> list[InstrumentResult]:
    """The focal length, focal ratio and aperture; the focus behind the primary; the central
    obstruction; the RMS wavefront on the axis (nm), and the Airy radius (arcsec)."""
    hubble = design(inputs)
    return [
        InstrumentResult("focal_length_mm", "focal length", hubble.focal_length_mm, "mm"),
        InstrumentResult("focal_ratio", "f-ratio", hubble.focal_ratio),
        InstrumentResult("aperture_mm", "aperture", APERTURE_MM, "mm"),
        InstrumentResult("back_focus_mm", "focus behind primary", hubble.back_focus_mm, "mm"),
        InstrumentResult(
            "obstruction_percent",
            "obstruction",
            100.0 * hubble.obstruction_diameter_mm / APERTURE_MM,
            "%",
        ),
        InstrumentResult("rms_wavefront_nm", "RMS wavefront", hubble.rms_wavefront_nm, "nm"),
        InstrumentResult(
            "airy_radius_arcsec",
            "Airy radius",
            airy_radius_arcsec(VISIBLE_WAVELENGTH_NM),
            "arcsec",
        ),
    ]


def prescription_rows(hubble: HubbleDesign) -> list[tuple[str, float, float, float, float]]:
    """A row per mirror for a prescription table: its name, its radius (mm; the secondary's
    negative, convex), its conic constant, its diameter and the spacing behind it in the folded
    telescope (mm): the primary to the secondary, the secondary to the focus behind the
    primary."""
    return [
        (
            "Primary",
            PRIMARY_RADIUS_MM,
            hubble.primary_conic,
            APERTURE_MM,
            SEPARATION_MM,
        ),
        (
            "Secondary",
            -SECONDARY_RADIUS_MM,
            SECONDARY_CONIC,
            SECONDARY_DIAMETER_MM,
            hubble.back_focus_mm,
        ),
    ]


def source_text() -> str:
    """Where the prescription comes from, for the dialog's table."""
    return "Allen et al., HST Optical Systems Failure Report (NASA, 1990), Tables E-1 and E-2"


def summary(inputs: Mapping[str, InstrumentInput]) -> str:
    """The telescope these inputs make, a line per fact."""
    hubble = design(inputs)
    flaw = (
        "Spherical aberration of the primary, as flown: "
        if hubble.mirror == ORIGINAL
        else "Primary with its intended conic: "
    )
    return "\n".join(
        [
            f"Focal length {hubble.focal_length_mm / 1000:.2f} m, f/{hubble.focal_ratio:.2f}, "
            f"aperture {APERTURE_MM:.0f} mm",
            f"{MIRRORS[hubble.mirror]} primary; conic {hubble.primary_conic:.6f}",
            f"Obstruction {100 * hubble.obstruction_diameter_mm / APERTURE_MM:.0f} % by diameter",
            f"{flaw}RMS wavefront {hubble.rms_wavefront_nm:.0f} nm "
            f"({wavelengths_of_error(hubble):.2f} waves at {TEST_WAVELENGTH_NM:g} nm)",
            f"Resolves {DAWES_ARCSEC_MM / APERTURE_MM:.3f} arcsec (Dawes); in vacuum, "
            "without COSTAR",
        ]
    )


def telescope_optics(inputs: Mapping[str, InstrumentInput]) -> TelescopeOptics:
    """The telescope's focal length and aperture, for an eyepiece."""
    return TelescopeOptics(design(inputs).focal_length_mm, APERTURE_MM)


KIND = with_eyepiece(
    InstrumentKind(
        name="hubble",
        title="Hubble Space Telescope",
        description=(
            "The 2.4 m f/24 Ritchey-Chretien of the Hubble Space Telescope, from its published "
            "prescription (Allen report, 1990). The primary is the original, as flown, with its "
            "spherical aberration, or corrected, with its intended conic. No COSTAR, no "
            "atmosphere."
        ),
        inputs=(
            InputSpec(
                "mirror",
                "Primary mirror",
                ORIGINAL,
                choices=tuple(MIRRORS),
                choice_labels=tuple(MIRRORS.values()),
                description="Primary mirror's figure",
            ),
        ),
        build=build,
        results=results,
        stop_index=2,
        focus_behind_mm=focus_behind_mm,
        is_telescope=True,
        opens_folded=True,  # the straight view of its mirrors confuses (#498)
        summary=summary,
        inputs_in_dialog=True,
        telescope_optics=telescope_optics,
    )
)
