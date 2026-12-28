"""The excitation path of Twinkle, an open-source two-photon microscope, as an instrument.

    Schottdorf, M., Rich, P. D., Diamanti, E. M., Lin, A., Tafazoli, S., Nieh, E. H. & Thiberge, S. Y.
    TWINKLE: An open-source two-photon microscope for teaching and research.
    PLoS ONE 20(2), e0318924 (2025), doi 10.1371/journal.pone.0318924.

The paper, its instructions (S1 Appendix), its parts list and its Zemax file
(``zemax/Excitation/excitation_twinkle.zmx``) are at https://github.com/BrainCOGS/Microscope, all
under the Creative Commons BY 4.0 licence. In the order the light meets them: the resonant and the galvo
scanner, the scan lens (four lenses), two mirrors, the tube lens (two doublets), a third mirror that
sends the light down, the dichroic, the objective and water.

**Distances** are those of the Zemax file, between the glass and along the axis. Its one scanning mirror
stands for the pair, and the paper puts the pair's midpoint on the plane that is imaged on the
objective, so the midpoint is where the file's mirror is. In use the scanners are moved until that image
is on the objective's back aperture (S1 Appendix, "Scan and tube lens alignment"), so their distance is
an input. At the file's 66.1 mm the image is about 100 mm too far on; ``CONJUGATE_SCANNER_GAP_MM`` puts it
on the back aperture.

**Lenses** are the paper's. The file has the doublets AC508-200-B and AC508-750-A, older parts of the
same focal lengths; the paper has ACT508-200-B and ACT508-750-A, and the parts list ACT508-750-B. The
Newport lens is not in the catalogue: its numbers are the file's, which are also Newport's.

**The objective** (Nikon 16x/0.8 W, N16XLWD-PF) is an ideal lens of 7.2 mm in the file. Here it is
the first example of the patent that describes it, the one of the three that fits the product best
(f 12.53 mm at 920 nm, 3.02 mm working distance, a thick glass front, and 79.35 mm from the sample to the
last glass, for which Thorlabs' drawing leaves 80 mm). Its 20 mm back aperture is where the
file has its own, the tube lens's focal length behind the tube lens. The glasses of a patent are
nearest matches, and Nikon has not said which example it makes, if any.

**Scanners.** The resonant one is the catalogue's CRS 8 kHz. The mirror of the 6215H galvo is not
published, only that the set passes a 5 mm beam: it is a plain scanning mirror (``GALVO_MIRROR_MM``)
that lets a 5 mm beam through at every angle of the first. The distance between the two is read from the
authors' drawing of the scanner box (S1 Appendix, the figure of the lens groups). That the resonant
mirror is first is not stated; it is the smaller, so it cannot be behind a moving beam.

**Mirrors** are the parts list's: elliptical, elliptical and, in the middle, 3 inch round.

**The beam** is Gaussian and 2.4 mm wide (1/e^2): that gives the two-photon spot the paper measured
(``test_twinkle``). The paper does not state its width, and the sources disagree: the NA of 0.7 the paper
expects needs about 4.4 mm, which is also the file's entrance pupil (4.39 mm), but the file has a 2 mm
aperture in front of the scanner too, noted "MEASURED: ~2.0mm beam". So the width is an input.

Not on the bench: the windows of the scanner box, the objective's mount, the collection path, and what
is in front of the scanners. This module has no Qt code; its kind is ``KIND``.
"""

from __future__ import annotations

import copy
import functools
import math
from collections.abc import Mapping, Sequence

from raycrafter.core import assemblies, fold_mirrors, placement, scanner_parts, scanners, windows
from raycrafter.core.instrument_kinds import (
    InputSpec,
    InstrumentKind,
    InstrumentLight,
    InstrumentResult,
    Publication,
)
from raycrafter.core.lens_coating import FIXED_REFLECTANCE
from raycrafter.core.materials import WATER
from raycrafter.core.opening_view import SCAN_FOOTPRINT_VIEW
from raycrafter.core.prescription import LensSurface
from raycrafter.core.state import (
    AnyElement,
    InstrumentInput,
    LensCoating,
    MirrorShape,
    OpticalState,
    PlacedLens,
    PlacedMirror,
    ScanPattern,
    new_element_id,
)
from raycrafter.lenscatalog import vendors
from raycrafter.lenscatalog.scanners import find_scanner

WAVELENGTH_NM = 920.0
BEAM_DIAMETER_MM = 2.4  # gives the spot the paper measured
PAPER_NA_BEAM_DIAMETER_MM = 4.39  # gives about the NA the paper expects
SCAN_DEG = 8.0  # each way, of the light: a field 1.3 mm across its diagonal, as the paper's
MAX_SCAN_DEG = 13.0  # the resonant scanner's own limit
ANGLE_COUNT = 5

RESONANT_SCANNER = "CRS 8 kHz"
SCANNER_SPACING_MM = 6.7  # between the two mirrors, read from the authors' drawing
GALVO_MIRROR_MM = (10.0, 8.0)  # an ellipse, along its shaft and across it: not a published size
SCANNER_GAP_MM = 66.1  # the scanners' midpoint to the scan lens, in the Zemax file
CONJUGATE_SCANNER_GAP_MM = 72.8  # what images them on the objective's back aperture

NEWPORT_LENS = "KPC070AR.16"
# The plane face, then the hollow one (mm)
NEWPORT_RADIUS_MM, NEWPORT_THICKNESS_MM = 103.36, 2.5
TWO_INCH_MM = 50.8
NEWPORT_FACE_REFLECTANCE_PERCENT = 0.5  # typical of a coating for 650 to 1000 nm; not looked up
SINGLET, SCAN_DOUBLET, TUBE_DOUBLET = "LB1199-B", "ACT508-200-B", "ACT508-750-A"
OBJECTIVE = "NIKON-CFI75-LWD16XW-JP2005189732-EX1"

# Gaps between the glass (mm), from the Zemax file
NEWPORT_TO_SINGLET_MM = 4.599
SINGLET_TO_DOUBLET_MM = 5.0
BETWEEN_SCAN_DOUBLETS_MM = 2.0
SCAN_LENS_TO_MIRROR_1_MM = 72.3
MIRROR_1_TO_MIRROR_2_MM = 330.6
MIRROR_2_TO_TUBE_LENS_MM = 41.2
BETWEEN_TUBE_DOUBLETS_MM = 4.0
TUBE_LENS_TO_MIRROR_3_MM = 4.0 + 215.3
MIRROR_3_TO_DICHROIC_MM = (
    105.28  # to the plate as if square to the light; it turns about its centre
)
DICHROIC_TO_OBJECTIVE_MM = 49.45

BIG_MIRROR_MM = 76.2  # PF30-03-P01, round; the other two are PFE20-P01, 50.8 mm across the tilt
DICHROIC_SIDES_MM = (40.0, 55.0)  # FF665-Di02-40x55, its long side along the tilt
DICHROIC_THICKNESS_MM = 1.1
DICHROIC_TILT_DEG = 45.0  # reflects the fluorescence back under the table of the tube lens

# What these lenses do at 920 nm (``test_twinkle`` works them out from the glass)
MAGNIFICATION = 3.824  # beam at the back aperture over beam at the scanners; the paper says 3.75
OBJECTIVE_FOCAL_LENGTH_MM = 12.53
BACK_APERTURE_MM = 20.0
BARREL_PER_DEG2 = 2.7e-4  # how much nearer the axis the focus is, per degree squared of scan
FOCUS_BEHIND_OBJECTIVE_MM = 3.0198  # where the wavefront is best on the axis, 920 nm
SOURCE_GAP_MM = 60.0  # the light is seen arriving at the scanners

LICENCE = "CC BY 4.0"
LICENCE_URL = "https://creativecommons.org/licenses/by/4.0/"
# The page that compares it with Zemax: for now the authors' own file. This instrument's design there
# will be "from_raycrafter/twinkle"; change it here, with the sentence, once that page exists.
VALIDATION = "from_zemax/twinkle_excitation"
VALIDATION_TEXT = (
    "The authors' own Zemax file, with its ideal objective, traced in Zemax and in RayCrafter."
)


def _scanner_pair(scan_deg: float) -> list[PlacedMirror]:
    """The resonant scanner at z = 0, which sends the light to the side, and the galvo behind it, which
    sends it up."""
    (resonant,) = scanner_parts.make_scanner(find_scanner(RESONANT_SCANNER), 0.0, rotation_deg=0.0)
    width_mm, length_mm = GALVO_MIRROR_MM
    galvo = fold_mirrors.make_mirror(
        SCANNER_SPACING_MM,
        turn_deg=90.0,
        shape=MirrorShape.ELLIPSE_FREE,
        width_mm=width_mm,
        length_mm=length_mm,
        scan=scanners.make_scan({"pivot_depth_mm": 0.0}),
    )
    for mirror, label in ((resonant, "Resonant scanner"), (galvo, "Galvo scanner")):
        mirror.scan = scanners.make_scan(
            {"max_angle_deg": scan_deg, "angle_count": ANGLE_COUNT}, mirror.scan
        )
        mirror.label = label
    return [resonant, galvo]


def _newport_lens() -> PlacedLens:
    """The scan lens's first lens, which the catalogue lacks: hollow on the side away from the
    scanners."""
    lens = PlacedLens(
        part_number=NEWPORT_LENS,
        surfaces=[
            LensSurface(math.inf, NEWPORT_THICKNESS_MM, "N-BK7"),
            LensSurface(NEWPORT_RADIUS_MM, 0.0, "air"),
        ],
        semi_aperture=TWO_INCH_MM / 2.0,
        z=0.0,
        vendor="Newport",
        coating=LensCoating(
            FIXED_REFLECTANCE, reflectance_percent=NEWPORT_FACE_REFLECTANCE_PERCENT
        ),
    )
    lens.is_negative = True
    return lens


def _catalogue_lens(
    part_number: str, flipped: bool = False, vendor: str = "Thorlabs"
) -> PlacedLens:
    lens = placement.make_lens(vendors.load_catalog().find(part_number, vendor), 0.0)
    if flipped:
        assemblies.flip_lens(OpticalState(elements=[lens]), 0)
    return lens


@functools.cache
def _made_lenses() -> dict[str, PlacedLens]:
    """The lenses, each named by its place, made once."""
    dichroic = windows.make_window(
        thickness_mm=DICHROIC_THICKNESS_MM,
        material="N-BK7",
        width_mm=DICHROIC_SIDES_MM[0],
        height_mm=DICHROIC_SIDES_MM[1],
    )
    dichroic.tilt_x_deg = DICHROIC_TILT_DEG
    lenses = {
        "Scan lens 1": _newport_lens(),
        "Scan lens 2": _catalogue_lens(SINGLET),
        "Scan lens 3": _catalogue_lens(SCAN_DOUBLET),
        "Scan lens 4": _catalogue_lens(SCAN_DOUBLET, flipped=True),
        "Tube lens 1": _catalogue_lens(TUBE_DOUBLET, flipped=True),
        "Tube lens 2": _catalogue_lens(TUBE_DOUBLET, flipped=True),
        "Dichroic": dichroic,
        "Objective": _catalogue_lens(OBJECTIVE, flipped=True, vendor="Other"),
    }
    for name, lens in lenses.items():
        lens.label = name
    lenses["Objective"].is_back_aperture = True
    return lenses


def _lens(name: str) -> PlacedLens:
    lens = copy.deepcopy(_made_lenses()[name])
    lens.element_id = new_element_id()
    return lens


def _mirror(label: str, turn_deg: float, **settings: object) -> PlacedMirror:
    mirror = fold_mirrors.make_mirror(0.0, turn_deg=turn_deg, **settings)
    mirror.label = label
    return mirror


def build(inputs: Mapping[str, InstrumentInput]) -> list[AnyElement]:
    """The microscope's elements, the resonant scanner at z = 0. The light comes in level, goes up
    through the scan lens, level twice, and down through the objective."""
    scanner_gap_mm = float(inputs["scanner_gap_mm"]) - SCANNER_SPACING_MM / 2.0
    elements: list[AnyElement] = [*_scanner_pair(float(inputs["scan_deg"]))]
    behind: Sequence[tuple[float, AnyElement]] = (  # the gap in front, and the part
        (scanner_gap_mm, _lens("Scan lens 1")),
        (NEWPORT_TO_SINGLET_MM, _lens("Scan lens 2")),
        (SINGLET_TO_DOUBLET_MM, _lens("Scan lens 3")),
        (BETWEEN_SCAN_DOUBLETS_MM, _lens("Scan lens 4")),
        (SCAN_LENS_TO_MIRROR_1_MM, _mirror("Mirror 1", 270.0, diameter_mm=TWO_INCH_MM)),
        (
            MIRROR_1_TO_MIRROR_2_MM,
            _mirror("Mirror 2", 0.0, shape=MirrorShape.ROUND, diameter_mm=BIG_MIRROR_MM),
        ),
        (MIRROR_2_TO_TUBE_LENS_MM, _lens("Tube lens 1")),
        (BETWEEN_TUBE_DOUBLETS_MM, _lens("Tube lens 2")),
        (TUBE_LENS_TO_MIRROR_3_MM, _mirror("Mirror 3", 90.0, diameter_mm=TWO_INCH_MM)),
        (MIRROR_3_TO_DICHROIC_MM, _lens("Dichroic")),
        (DICHROIC_TO_OBJECTIVE_MM, _lens("Objective")),
    )
    for gap_mm, element in behind:
        element.z = elements[-1].back_z + gap_mm
        elements.append(element)
    return elements


def results(inputs: Mapping[str, InstrumentInput]) -> list[InstrumentResult]:
    """The beam at the objective's back aperture, the NA it makes (to its 1/e^2 width), and the side
    of the square scanned at the sample."""
    pupil_mm = MAGNIFICATION * float(inputs["beam_mm"])
    lit_mm = min(pupil_mm, BACK_APERTURE_MM)
    scan_deg = float(inputs["scan_deg"])
    side_mm = 2.0 * OBJECTIVE_FOCAL_LENGTH_MM / MAGNIFICATION * math.tan(math.radians(scan_deg))
    side_mm *= 1.0 - BARREL_PER_DEG2 * scan_deg**2
    return [
        InstrumentResult("back_aperture_beam_mm", "at objective", pupil_mm, "mm"),
        InstrumentResult(
            "numerical_aperture", "NA (1/e²)", lit_mm / (2.0 * OBJECTIVE_FOCAL_LENGTH_MM)
        ),
        InstrumentResult("field_mm", "field", side_mm, "mm"),
    ]


KIND = InstrumentKind(
    name="twinkle",
    title="Twinkle",
    description=(
        "The excitation path of the open-source Twinkle two-photon microscope (Schottdorf et al. "
        "2025), from its scanners to the sample, with the Nikon 16x/0.8 W from its patent."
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
        InputSpec(
            "beam_mm",
            "Beam",
            BEAM_DIAMETER_MM,
            unit="mm",
            minimum=0.5,
            maximum=6.0,
            decimals=2,
            description="Beam width (1/e²) at the scanners",
        ),
        InputSpec(
            "scanner_gap_mm",
            "Scanners to scan lens",
            SCANNER_GAP_MM,
            unit="mm",
            minimum=50.0,
            maximum=100.0,
            description="From between the scanners to the scan lens",
        ),
    ),
    build=build,
    results=results,
    focus_behind_mm=lambda _inputs: FOCUS_BEHIND_OBJECTIVE_MM,
    image_medium=WATER,
    light=InstrumentLight(
        BEAM_DIAMETER_MM,
        WAVELENGTH_NM,
        scan_pattern=ScanPattern.GRID,
        source_gap_mm=SOURCE_GAP_MM,
        gaussian=True,
    ),
    beam_diameter_mm=lambda inputs: float(inputs["beam_mm"]),
    opening_view=SCAN_FOOTPRINT_VIEW,
    publication=Publication(
        introduction=(
            "Twinkle is an open-source two-photon microscope for teaching and research, made largely "
            "of parts that can be bought. A resonant scanner and a galvo scanner sweep the laser over "
            "a field about 1 mm wide.",
            "RayCrafter shows the path of its 920 nm laser from the scanners to the sample. The Nikon "
            "16x/0.8 objective is taken from a patent, so it may differ a little from the real one.",
            "It warns of light outside the clear aperture of the tube lens. That is true of the "
            "published parts: at the corners of the field about a third of the beam passes near the "
            "rim of these 2 inch lenses.",
        ),
        authors=(
            "M.\u00a0Schottdorf, P.\u00a0D.\u00a0Rich, E.\u00a0M.\u00a0Diamanti, A.\u00a0Lin, "
            "S.\u00a0Tafazoli, E.\u00a0H.\u00a0Nieh and S.\u00a0Y.\u00a0Thiberge"
        ),
        paper_title="TWINKLE: An open-source two-photon microscope for teaching and research",
        journal="PLoS ONE 20(2), e0318924 (2025)",
        url="https://doi.org/10.1371/journal.pone.0318924",
        licence=LICENCE,
        licence_url=LICENCE_URL,
        validation=VALIDATION,
        validation_text=VALIDATION_TEXT,
    ),
)
