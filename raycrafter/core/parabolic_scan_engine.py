"""The parabolic scan engine of Holdsworth et al. (2011) as an instrument, and its prescription.

Holdsworth, Sharafutdinova, Sanderson and van Helden, "Off-axis parabolic optical relays: almost
perfect imaging", Proc. SPIE 8011, 80112D (2011), doi:10.1117/12.903430, Section 2: two 90 degree
off-axis parabolas (OAPs) relay the beam from one scanning mirror to the other, laid out in a U with
each scanner at its OAP's parent focus, so that the beam pivots on both. Only mirrors, so the relay
adds no dispersion.

The OAPs are Thorlabs MPD249-P01 (2 in. across), whose focal length, 101.6 mm, is the catalogue's
nearest to the paper's 100 mm. The scanners are plain mirrors that turn about their own face. The
light is the paper's: a 5 mm beam at 790 nm, taken as Gaussian (1/e^2 width), as a laser's is,
scanned 10 degrees each way (optical; the mirrors turn 5), every combination of 5 angles of each. The
second scanner sends the light on to -y, away from the first scanner (to +y the image would fall on
it). An ideal lens of f 100 mm stands for the scan lens, its front focus on the second scanner, so
that every beam meets the image plane, at its back focus, square on.

``examples.parabolic_scan_engine`` has the same mirrors, not as an instrument, with the second
scanner turned to +y, an evenly lit beam, 7 mm scanners and an aperture in place of the lens
(evaluation compares it with Zemax). The kind is ``KIND``. This module has no Qt code.
"""

from __future__ import annotations

from collections.abc import Mapping

from raycrafter.core import fold_mirrors, oap_parts, placement, scanners
from raycrafter.core.instrument_kinds import (
    InputSpec,
    InstrumentKind,
    InstrumentLight,
    InstrumentResult,
    Publication,
)
from raycrafter.core.opening_view import SCAN_FOOTPRINT_VIEW
from raycrafter.core.state import AnyElement, InstrumentInput, PlacedMirror, ScanPattern
from raycrafter.lenscatalog import off_axis_parabolas

BEAM_DIAMETER_MM = 5.0
WAVELENGTH_NM = 790.0
OAP = "MPD249-P01"  # Thorlabs 90 degree OAP: RFL 101.6 mm, 2 in. across
PLAIN_MIRROR_MM = 7.0  # plain scanning mirrors: the smallest whole millimetre that clips none
MIRROR_FOR_GAUSSIAN_MM = 10.0  # the instrument's: they clip nothing of a Gaussian beam's faint edge
SCAN_DEG = 10.0  # optical, each way: the mirrors turn 5 degrees
MAX_SCAN_DEG = 12.0  # at 13 the OAPs' rims begin to cut the beam
SCAN_ANGLE_COUNT = 5
SOURCE_GAP_MM = 40.0  # the source plane is this far in front of the first scanner
SCAN_LENS_FOCAL_LENGTH_MM = 100.0  # an ideal lens, this far behind the second scanner
SCAN_LENS_DIAMETER_MM = 70.0  # clips nothing at the corners of the widest scan; 2 in. would


def parabola_focal_length_mm() -> float:
    """The reflected focal length of either OAP (mm)."""
    return off_axis_parabolas.find(OAP).focal_length


def make_parabola(z: float, collimates: bool) -> PlacedMirror:
    """One of the two OAPs at ``z``: the first turns the light up and collimates it, the second
    turns it the other way (a U) and focuses it."""
    return oap_parts.make_catalogue_mirror(
        off_axis_parabolas.find(OAP),
        z,
        turn_deg=90.0 if collimates else 270.0,
        collimates=collimates,
    )


def _scanner(z: float, turn_deg: float, scan_deg: float, diameter_mm: float) -> PlacedMirror:
    """A plain scanning mirror that turns about its own face."""
    mirror = fold_mirrors.make_mirror(z, turn_deg=turn_deg, diameter_mm=diameter_mm)
    mirror.scan = scanners.make_scan(
        {"max_angle_deg": scan_deg, "angle_count": SCAN_ANGLE_COUNT, "pivot_depth_mm": 0.0}, None
    )
    return mirror


def make_mirrors(
    scan_deg: float = SCAN_DEG,
    front_z: float = 0.0,
    last_turn_deg: float = 270.0,
    scanner_mm: float = PLAIN_MIRROR_MM,
) -> list[AnyElement]:
    """The engine's four mirrors, the first scanner at ``front_z``. ``last_turn_deg`` is where the
    second scanner sends the light: 270 to -y, 90 to +y. ``scanner_mm`` is how wide both scanners are.

    Scanner, OAP 1, OAP 2 and scanner are 1, 2 and 1 focal lengths apart. The first scans across the
    OAPs' plane (x), the second in it (y).
    """
    focal_length_mm = parabola_focal_length_mm()
    return [
        _scanner(front_z, 0.0, scan_deg, scanner_mm),
        make_parabola(front_z + focal_length_mm, collimates=True),
        make_parabola(front_z + 3.0 * focal_length_mm, collimates=False),
        _scanner(front_z + 4.0 * focal_length_mm, last_turn_deg, scan_deg, scanner_mm),
    ]


def build(inputs: Mapping[str, InstrumentInput]) -> list[AnyElement]:
    """The instrument's elements, named by what they are for."""
    elements = make_mirrors(float(inputs["scan_deg"]), scanner_mm=MIRROR_FOR_GAUSSIAN_MM)
    lens_z = elements[-1].z + SCAN_LENS_FOCAL_LENGTH_MM
    elements.append(
        placement.make_paraxial_lens(SCAN_LENS_FOCAL_LENGTH_MM, lens_z, SCAN_LENS_DIAMETER_MM)
    )
    names = ("X scanner", "Parabola 1", "Parabola 2", "Y scanner", "Scan lens (ideal)")
    for element, name in zip(elements, names, strict=True):
        element.label = name
    return elements


def results(inputs: Mapping[str, InstrumentInput]) -> list[InstrumentResult]:
    """The parabolas' focal length and how far each scanning mirror turns."""
    turn_deg = float(inputs["scan_deg"]) / 2.0
    return [
        InstrumentResult("oap_focal_length_mm", "parabolas f", parabola_focal_length_mm(), "mm"),
        InstrumentResult("mirror_turn_deg", "mirrors turn ±", turn_deg, "°"),
    ]


KIND = InstrumentKind(
    name="parabolic_scan_engine",
    title="Parabolic scan engine",
    description=(
        "The parabolic scan engine of Holdsworth et al. (2011): two scanning mirrors with a relay of "
        "two off-axis parabolas between them, for a laser scanning microscope. An ideal "
        "100 mm lens stands for the scan lens."
    ),
    inputs=(
        InputSpec(
            "scan_deg",
            "Scan ±",
            SCAN_DEG,
            unit="°",
            minimum=0.5,
            maximum=MAX_SCAN_DEG,
            description="How far each scanner turns the light, to each side",
        ),
    ),
    build=build,
    results=results,
    focus_behind_mm=lambda _inputs: SCAN_LENS_FOCAL_LENGTH_MM,
    light=InstrumentLight(
        BEAM_DIAMETER_MM,
        WAVELENGTH_NM,
        scan_pattern=ScanPattern.GRID,
        source_gap_mm=SOURCE_GAP_MM,
        gaussian=True,
    ),
    opening_view=SCAN_FOOTPRINT_VIEW,
    publication=Publication(
        introduction=(
            "The scanning part of a laser scanning microscope. Two curved mirrors relay the beam from "
            "the first scanning mirror to the second, so that it stays centred on both, and mirrors do "
            "not stretch short pulses as lenses do.",
            "On the bench: both scanning mirrors, the two parabolic mirrors (catalogue parts of 101.6 mm "
            "focal length; the paper's have 100 mm), and the paper's 5 mm beam at 790 nm, scanned ±10° "
            "in x and y. An ideal 100 mm lens stands where your scan lens goes. The plots show the "
            "mirrors in 3D and where every scan point lands on the image plane.",
        ),
        authors="J. L. Holdsworth, G. Sharafutdinova, M. J. Sanderson and D.\u00a0F.\u00a0van\u00a0Helden",
        paper_title="Off-axis parabolic optical relays: almost perfect imaging",
        journal="Proc. SPIE 8011, 80112D (2011)",
        url="https://doi.org/10.1117/12.903430",
        validation="from_raycrafter/parabolic_scan_engine",
        validation_text=(
            "The four mirrors, without the ideal lens, traced in Zemax and in RayCrafter at 25 scan "
            "positions."
        ),
    ),
)
