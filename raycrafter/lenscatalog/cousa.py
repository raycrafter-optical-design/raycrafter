"""The Cousa objective from its published lenses, with its correction collar.

The Cousa is a 10x, NA 0.5 air objective for two-photon microscopy with 20 mm of working
distance. Its design is published in full, "open source", in

    Yu, C.-H. et al. The Cousa objective: a long-working distance air objective for multiphoton
    imaging in vivo. Nature Methods 21, 132-141 (2024), doi 10.1038/s41592-023-02098-1,

an open access article under the Creative Commons Attribution 4.0 licence
(https://creativecommons.org/licenses/by/4.0/). ``PRESCRIPTION`` is the table of its Fig. 1a. It is
listed under the vendor "Other", beside the black box of the same objective
(``whitebox``, "Pacific Optica Cousa"), which is a fit to rays traced through the maker's own file.

**The numbers are those printed, none changed.** The table is small in the paper's figure, so each
digit was checked: traced with these glasses, the lens gives

================================  ==================  ==================
Quantity (920 nm if not said)     Paper               These lenses
================================  ==================  ==================
Focal length                      20 mm               20.01 mm
Group delay dispersion            4,910 fs^2          4,910 fs^2
Working distance, 800-1300 nm     20.006 to 20.080    within 0.004 mm
Best collar gap, 0 to 1 mm glass  5.546 to 5.993 mm   within 0.011 mm
RMS wavefront, 0 to 3 degrees     0.006 to 0.017      0.006 to 0.015
================================  ==================  ==================

and its rays agree with those of the maker's black box to 0.6 um at the focus, from 0 to 5 degrees and
800 to 1300 nm (``tests/test_unit/test_cousa.py``). A digit misread as one like it would move the
working distance or the best gap by more than that, but for some last digits, worth under 0.01 mm of
gap. The glasses are Ohara's (S-LAH58, S-LAL21, S-LAH59, S-FPM2, S-NPH3), from Ohara's published
catalogue data, which RayCrafter already carries (``core.glass_catalogues``).

**The stop.** The paper's stop is 20 mm across and 1 mm *behind* the vertex of the first lens, which
is hollow towards the light: the plane is inside the glass, so no part can be there. It is where the
light would cross that plane if it went straight on. ``INPUT_STOP`` says so, and
``core.optic_apertures.PupilStop`` stops the light beyond it, as the black box does.

**The correction collar** changes one gap, between the third and the fourth piece of glass
(``COLLAR_SURFACE``), from 5.4 to 6.0 mm. ``COVER_GLASS_GAPS_MM`` is the best gap for each
thickness of cover glass, with 0.35 mm of sea water behind it at 920 nm (Extended Data Fig. 7b);
``gap_for_cover_glass_mm`` is a smooth curve through them, which stands for the thicknesses engraved
on the collar. What the collar does on the bench is in ``core.correction_collar``.

It has no Qt code.
"""

from __future__ import annotations

import functools
import math
from typing import NamedTuple

import numpy as np

from raycrafter.lenscatalog.catalog import MICROSCOPE_OBJECTIVES, CatalogEntry

PART_NUMBER = "Cousa (published lenses)"
SOURCE = (
    "Yu et al. 2024, The Cousa objective: a long-working distance air objective for multiphoton "
    "imaging in vivo, Nature Methods 21, 132 (doi 10.1038/s41592-023-02098-1), Fig. 1a"
)
LICENCE = "CC BY 4.0 (creativecommons.org/licenses/by/4.0)"


class PublishedSurface(NamedTuple):
    """A row of the paper's table: lengths in mm; ``glass`` "" for air."""

    radius: float
    thickness: float
    glass: str
    semi_diameter: float


# Surfaces 2 to 12 of the paper's table. Surface 12 is the front face of the housing, from which
# the working distance is measured: a flat opening, no glass. Its thickness is the working distance.
PRESCRIPTION = (
    PublishedSurface(-14.773, 13.669, "S-LAH58", 11.27),
    PublishedSurface(1572.581, 12.899, "S-LAL21", 18.118),
    PublishedSurface(-26.775, 1.692, "", 20.155),
    PublishedSurface(240.655, 7.464, "S-LAH59", 21.497),
    PublishedSurface(-60.321, 5.621, "", 21.619),  # the collar's gap
    PublishedSurface(47.162, 10.302, "S-FPM2", 18.679),
    PublishedSurface(-41.597, 1.999, "S-NPH3", 18.679),
    PublishedSurface(84.414, 0.5, "", 16.643),
    PublishedSurface(22.719, 8.777, "S-LAH58", 16.090),
    PublishedSurface(45.328, 2.194, "", 13.93),
    PublishedSurface(math.inf, 20.006, "", 13.752),
)
COLLAR_SURFACE = 4  # of ``PRESCRIPTION``: the gap behind it is the collar's (the paper's surface 6)
COLLAR_RANGE_MM = (5.4, 6.0)  # "adjustment range 5.4-6.0 mm"

# Of the stop: its radius, and how far it is behind the first surface's vertex (mm).
INPUT_STOP_RADIUS_MM = 10.0
INPUT_STOP_BEHIND_MM = 1.0

NUMERICAL_APERTURE = 0.5
CREDIT = "lenses from Yu et al. 2024, Nature Methods 21, 132, CC BY 4.0"  # in a report
MAKER = "Pacific Optica"
SHORT_NAME = "Cousa"  # in a sentence, or where there is little room
FOCAL_LENGTH_MM = 20.009  # worked out at 920 nm; the paper says 20 mm
DESIGN_WAVELENGTH_NM = 920.0

# Extended Data Fig. 7b: the thickness of the cover glass (mm) and the best gap for it (mm), with
# 0.35 mm of sea water behind it at 920 nm.
COVER_GLASS_GAPS_MM = (
    (0.0, 5.546),
    (0.15, 5.613),
    (0.17, 5.622),
    (0.22, 5.645),
    (0.3, 5.681),
    (0.5, 5.770),
    (0.7, 5.860),
    (1.0, 5.993),
)
COVER_GLASS_RANGE_MM = (0.0, 1.0)
USUAL_COVER_GLASS_MM = 0.17
WATER_BEHIND_GLASS_MM = 0.35

# "The broadband antireflective coating ... was measured to transmit on average 99.5% of visible and
# near-infrared light (450-1,100 nm) per surface" (the paper's Methods).
COATING = "Broadband AR: 450-1100 nm"
COATING_BANDS = (((450.0, 1100.0), 0.005),)

DESCRIPTION = "Cousa 10x NA 0.5 air objective, 20 mm working distance: the lenses as published"
NOTES = (
    "The objective's own lenses, from the published prescription, with a correction collar for 0 to "
    "1 mm of cover glass. The black box of the same objective (vendor Whitebox) is a fit to the "
    "maker's file, with its collar fixed for 0.17 mm. The coating is the average over the measured "
    "range; the makers measured 86 % of 910 nm light through the whole objective.\n"
    f"Source: {SOURCE}. Licence: {LICENCE}. Changed: nothing in the prescription."
)


@functools.cache
def _collar_curve() -> tuple[float, float, float]:
    """The gap (mm) as a + b g + c g^2 of the cover glass's thickness g (mm): (c, b, a), the least
    squares fit to ``COVER_GLASS_GAPS_MM``, within 0.0005 mm of each."""
    glass, gap = np.array(COVER_GLASS_GAPS_MM).T
    c, b, a = np.polyfit(glass, gap, 2)
    return float(c), float(b), float(a)


def gap_for_cover_glass_mm(glass_mm: float) -> float:
    """The collar's gap (mm) with this thickness of cover glass (mm) at its mark."""
    c, b, a = _collar_curve()
    return a + b * glass_mm + c * glass_mm**2


def cover_glass_for_gap_mm(gap_mm: float) -> float:
    """The thickness of cover glass (mm) at the collar's mark for this gap: below 0 or above 1 where
    the collar is turned past its engraved thicknesses."""
    c, b, a = _collar_curve()
    offset = gap_mm - a
    return 2.0 * offset / (b + math.sqrt(b * b + 4.0 * c * offset))


def zmx_text() -> str:
    """The prescription as the text of a Zemax file, as every catalogue lens has. The stop is left
    out (see the module docstring): the pupil's diameter is the file's aperture."""
    lines = [
        "VERS 240000 3 0",
        "MODE SEQ",
        f"NAME {PART_NUMBER}",
        f"NOTE 0 {SOURCE}. {LICENCE}",
        "UNIT MM X W X CM MR CPMM",
        f"ENPD {2.0 * INPUT_STOP_RADIUS_MM:g}",
        "GCAT OHARA",
        "FTYP 0 0 1 1 0 0 0",
        "XFLN 0.0",
        "YFLN 0.0",
        f"WAVM 1 {DESIGN_WAVELENGTH_NM / 1000.0:g} 1",
        "PWAV 1",
        "SURF 0",
        "  TYPE STANDARD",
        "  CURV 0.0",
        "  DISZ INFINITY",
    ]
    for number, surface in enumerate(PRESCRIPTION, start=1):
        lines += [f"SURF {number}"]
        if number == len(PRESCRIPTION):
            lines.append(f"  COMM {OPENING_COMMENT}")
        lines += [
            "  TYPE STANDARD",
            f"  CURV {0.0 if math.isinf(surface.radius) else 1.0 / surface.radius!r}",
            f"  DISZ {surface.thickness!r}",
        ]
        if surface.glass:
            lines.append(f"  GLAS {surface.glass} 0 0 1.5 50.0 0.0 0 0 0 0 0")
        lines.append(f'  DIAM {surface.semi_diameter!r} 1 0 0 1 ""')
    lines += [f"SURF {len(PRESCRIPTION) + 1}", "  TYPE STANDARD", "  CURV 0.0", "  DISZ 0.0"]
    return "\n".join(lines) + "\n"


# On an air surface behind the last glass: it is an opening of the housing, so a part of the lens
# (``core.prescription`` drops other such surfaces as dummies).
OPENING_COMMENT = "RayCrafter opening"


def entry() -> CatalogEntry:
    """The objective as an entry of the lens catalogue, its collar at 0.17 mm of glass (5.621 mm, as
    the table prints)."""
    from raycrafter.lenscatalog.other import VENDOR_NAME  # which lists this entry

    return CatalogEntry(
        part_number=PART_NUMBER,
        zmx_text=zmx_text(),
        semi_aperture=max(surface.semi_diameter for surface in PRESCRIPTION),
        focal_length=FOCAL_LENGTH_MM,
        category=MICROSCOPE_OBJECTIVES,
        family="Microscope objective",
        coating=COATING,
        vendor=VENDOR_NAME,
        # Listed for every wavelength: it is used to 1300 nm, beyond where its coating was measured.
        coating_range_nm=(0.0, math.inf),
        reflectance_bands=COATING_BANDS,
        description=DESCRIPTION,
        per_surface_apertures=True,
        short_name=PART_NUMBER,
        numerical_aperture=NUMERICAL_APERTURE,
        working_distance_mm=PRESCRIPTION[-1].thickness,
        notes=NOTES,
        provenance="published-design",
    )


def is_cousa(part_number: str | None) -> bool:
    """True for the part number of this objective."""
    return part_number == PART_NUMBER
