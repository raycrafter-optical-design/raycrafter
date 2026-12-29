"""The Diesel2p mesoscope as an instrument: one scan path from the X galvo to the sample.

The lenses, gaps and glasses are those of the published prescription
(``raycrafter.core.diesel2p_design``, which has the source and its licence). In the order the light
meets them: the X galvo, the 1:1 relay (six doublets), the Y galvo, the scan lens, the cube that joins
the microscope's two scan paths, the tube lens, the objective and the coverslip. The focus is 0.5 mm
into the tissue, for which sea water stands, as in the paper.

It is placed with its light, so that the light is seen to arrive at the sample
(``InstrumentLight``): one 910 nm laser beam, Gaussian, 5.33 mm wide (1/e^2), whose faint edge
(``scanners.GAUSSIAN_CUTOFF_RADII``) is 8.0 mm wide. The paper does not state the beam's width: 8 mm
is read from its drawings, in which the beam is 7.9 to 8.2 mm wide on the galvos. NA 0.54 would take
8.3 mm, at which less of the field is as sharp as the paper says. A Gaussian beam of 8 mm (1/e^2)
would lose 4% on the galvos, and its edge, at NA 0.64, is more than the objective is corrected for.
The two-photon spot is 0.80 x 6.3 um (FWHM); the paper measured about 1 x 8 um with beads.

**The galvos** are Thorlabs' QS10X-AG and QS10Y-AG, which take a 10 mm beam. The makers of the
microscope used Cambridge Technology's 6220H, whose mirrors are not in the scanner catalogue. Both turn
the light to either side by the angle that takes the focus as far across the sample as the one input,
``field_mm``, asks (``galvo_angle_deg``). The galvos reach 22.5 degrees each way, which is
``MAX_FIELD_MM`` at the sample.

**The stop.** There is no aperture stop: the beam's own edge at the X galvo is the pupil, which the
relay images on the Y galvo and the scan and tube lenses on the objective.

Its kind is ``KIND``. This module has no Qt code.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from raycrafter.core import diesel2p_design as design
from raycrafter.core import scanner_parts, scanners
from raycrafter.core.instrument_kinds import (
    InputSpec,
    InstrumentKind,
    InstrumentLight,
    InstrumentResult,
    Publication,
)
from raycrafter.core.opening_view import SCAN_FOOTPRINT_VIEW
from raycrafter.core.state import AnyElement, InstrumentInput, PlacedLens, PlacedMirror
from raycrafter.lenscatalog.scanners import find_scanner

X_GALVO, Y_GALVO = "QS10X-AG", "QS10Y-AG"
BEAM_EDGE_MM = 8.0  # read from the paper's drawings; 8.3 mm would fill NA 0.54
BEAM_DIAMETER_MM = BEAM_EDGE_MM / scanners.GAUSSIAN_CUTOFF_RADII  # 1/e^2
DEFAULT_FIELD_MM = 2.5  # each way: the paper's 5 x 5 mm
MAX_FIELD_MM = 2.9
ANGLE_COUNT = 3  # of each galvo: both ends and the middle

# A galvo's optical angle (degrees) for the focus to be h mm off the axis is a h + b h^3: (a, b), fitted
# to the traced central ray at 910 nm within 0.002 mm, the same for both (``test_diesel2p``). The
# paraxial a is that of M / f = 3.979 / 30.43 mm; b is the lenses' distortion.
ANGLE_COEFFICIENTS = (7.5023, 0.0180)


def galvo_angle_deg(field_mm: float) -> float:
    """The optical angle (degrees) either galvo turns the light by for the focus to be ``field_mm``
    off the axis."""
    linear, cubic = ANGLE_COEFFICIENTS
    return linear * field_mm + cubic * field_mm**3


def _galvo(part_number: str, label: str, angle_deg: float, mirrors_before: int) -> PlacedMirror:
    """A galvo at z = 0 that scans ``angle_deg`` each way: across the side view's plane for the
    first, in it for the second."""
    (mirror,) = scanner_parts.make_scanner(
        find_scanner(part_number),
        0.0,
        rotation_deg=90.0 if mirrors_before else 0.0,
        mirrors_before=mirrors_before,
    )
    mirror.scan = scanners.make_scan(
        {"max_angle_deg": angle_deg, "angle_count": ANGLE_COUNT}, mirror.scan
    )
    mirror.label = label
    return mirror


def build(inputs: Mapping[str, InstrumentInput]) -> list[AnyElement]:
    """The microscope's elements, the X galvo at z = 0."""
    angle_deg = galvo_angle_deg(float(inputs["field_mm"]))
    x_galvo = _galvo(X_GALVO, "X galvo", angle_deg, mirrors_before=0)
    y_galvo = _galvo(Y_GALVO, "Y galvo", angle_deg, mirrors_before=1)
    groups: Sequence[tuple[float, Sequence[PlacedLens | PlacedMirror]]] = (  # gap in front, parts
        (design.GALVO_TO_RELAY_MM, design.relay_2_elements()),
        (design.RELAY_TO_GALVO_MM, [y_galvo]),
        (design.GALVO_TO_RELAY_MM, design.scan_lens_elements()),
        (design.SCAN_LENS_TO_CUBE_MM, [design.cube_element()]),
        (design.CUBE_TO_TUBE_LENS_MM, design.tube_lens_elements()),
        (design.TUBE_LENS_TO_OBJECTIVE_MM, design.objective_elements()),
        (design.OBJECTIVE_TO_COVERSLIP_MM, [design.coverslip_element()]),
    )
    elements: list[AnyElement] = [x_galvo]
    for gap_mm, parts in groups:
        front_z = elements[-1].back_z + gap_mm
        for part in parts:
            part.z += front_z
        elements.extend(parts)
    return elements


def results(inputs: Mapping[str, InstrumentInput]) -> list[InstrumentResult]:
    """The NA at the edge of the beam it is placed with (0.52; the paper's 0.54 takes an edge of
    8.3 mm), the objective's focal length, the edge's width at its pupil and the galvos' angles."""
    pupil_mm = abs(design.galvo_to_pupil_magnification()) * BEAM_EDGE_MM
    focal_length_mm = design.objective_focal_length_mm()
    return [
        InstrumentResult("numerical_aperture", "NA (edge)", pupil_mm / (2.0 * focal_length_mm)),
        InstrumentResult("objective_focal_length_mm", "objective f", focal_length_mm, "mm"),
        InstrumentResult("pupil_mm", "pupil", pupil_mm, "mm"),
        InstrumentResult(
            "galvo_angle_deg", "galvos ±", galvo_angle_deg(float(inputs["field_mm"])), "deg optical"
        ),
    ]


KIND = InstrumentKind(
    name="diesel2p",
    title="Diesel2p",
    description=(
        "The Diesel2p two-photon mesoscope (Yu et al. 2021): one of its two scan paths, from "
        "the X galvo to 0.5 mm deep in the sample, from the published lenses. NA 0.54, 5 x 5 mm. "
        "The galvos are Thorlabs parts that stand for the microscope's own."
    ),
    inputs=(
        InputSpec(
            "field_mm",
            "Scan ±",
            DEFAULT_FIELD_MM,
            unit="mm",
            minimum=0.0,
            maximum=MAX_FIELD_MM,
            decimals=2,
            description="Scan at the sample, to each side",
        ),
    ),
    build=build,
    results=results,
    focus_behind_mm=lambda _inputs: design.TISSUE_MM,
    image_medium=design.TISSUE_MEDIUM,
    light=InstrumentLight(
        BEAM_DIAMETER_MM, design.DESIGN_WAVELENGTH_NM, polarised=True, gaussian=True
    ),
    opening_view=SCAN_FOOTPRINT_VIEW,
    publication=Publication(
        introduction=(
            "This two-photon microscope has a 5 x 5 mm addressable FoV, which is sampled by two "
            "independent scan paths, each of which has a maximum FoV of 1.5 x 5 mm.",
            "RayCrafter shows a model of the Diesel2p using 910 nm excitation light and Thorlabs' QS10 "
            "galvos.",
            "It warns that elements 6 and 8 overlap: at the printed widths and distances, the rims of "
            "the two lenses beside the Y galvo meet in the corner of the fold. No light passes there. "
            "The paper does not say how the real lenses keep clear of each other.",
        ),
        authors="C.-H.\u00a0Yu, J.\u00a0N.\u00a0Stirman, Y.\u00a0Yu, R.\u00a0Hira and S.\u00a0L.\u00a0Smith",
        paper_title=(
            "Diesel2p mesoscope with dual independent scan engines for flexible capture of dynamics in "
            "distributed neural circuitry"
        ),
        journal="Nature Communications 12, 6639 (2021)",
        url="https://doi.org/10.1038/s41467-021-26736-4",
        licence=design.LICENCE,
        licence_url=design.LICENCE_URL,
        validation="from_raycrafter/diesel2p",
        validation_text=(
            "This instrument with its Gaussian beam, traced in Zemax and in RayCrafter at nine scan "
            "positions."
        ),
    ),
)
