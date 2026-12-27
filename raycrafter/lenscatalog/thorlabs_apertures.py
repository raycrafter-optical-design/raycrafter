"""The clear apertures Thorlabs states for its lenses (#145).

Thorlabs' lens files let light through the whole glass: LA1509-A's gives 25.4 mm, its outside
diameter. Its web pages state less, usually "> 90% of Diameter": where Thorlabs guarantees the
lens's quality, not where light stops. ``stated_clear_size`` gives the page's value, which
``thorlabs`` keeps in a lens's catalogue entry (``CatalogEntry.stated_clear_mm``) beside the
file's, for the warning about light outside it (``core.clear_aperture``). Where a page gives a
lower limit (">"), the limit itself is used: it is what Thorlabs states.

Every value was read from the product family's page on thorlabs.com on 2026-12-25, usually from
the uncoated lenses' page of each glass; the issue lists the pages. Two groups have no value:

- matched achromatic pairs (MAP): their pages state none;
- the 7-12 um doublets (AC254-...-E3): their page no longer has any content.

The discontinued achromats (AC508-200-A, ...) are given their family's 90%, though its page no
longer lists them.
"""

from __future__ import annotations

import re

# The clear aperture as a share of the diameter, or of each side of a rectangular lens.
SHARE_BY_FAMILY = {
    "Plano-convex lenses": 0.9,
    "Bi-convex lenses": 0.9,
    "Plano-concave lenses": 0.9,
    "Bi-concave lenses": 0.9,
    "Positive meniscus lenses": 0.9,
    "Negative meniscus lenses": 0.9,
    "Best form lenses": 0.9,
    "Achromatic doublets": 0.9,
    'Achromatic doublets, Ø2" long focal length': 0.9,
    "Negative achromatic doublets": 0.9,
    "Hastings achromatic triplets": 0.9,
    "Steinheil achromatic triplets": 0.9,
    "Aspheric condenser lenses": 0.9,
    'Aspheric lenses, Ø1"': 0.9,
    "Plano-convex cylindrical lenses": 0.9,
    "Plano-concave cylindrical lenses": 0.9,
}

# Zinc selenide (LA7..., LB7..., ...) and germanium (LA9...) singlets: 80%. The pages of the
# plano-concave and bi-concave ones, all of 1 inch, say "> 20.3 mm" instead.
SHARE_BY_PART_START = {"LA7": 0.8, "LA9": 0.8, "LB7": 0.8, "LE7": 0.8, "LF7": 0.8}
DIAMETER_BY_PART_START_MM = {"LC7": 20.3, "LD7": 20.3}

# Air-spaced doublets, by coating code (the end of the part number).
AIR_SPACED_DOUBLET_MM = {
    "UV": 18.0,
    "532": 18.0,
    "1064": 18.0,
    "A": 20.0,
    "B": 20.0,
    "D": 20.0,
}
MID_INFRARED_DOUBLET_MM = 20.0  # AC254-...-E (3-5 um)
CYLINDRICAL_DOUBLET_MM = 21.0  # ACY254-...

# Round cylinders in a housing (part numbers with "RM"), by the housing's size.
ROUND_CYLINDER_MM = 21.0  # 1 inch
HALF_INCH_ROUND_CYLINDER_MM = 10.5
HALF_INCH_ROUND_CYLINDERS = {"LJ5386RM", "LJ5440RM", "LJ5667RM"}

# Precision aspheres (AL) and acylindrical lenses (AYL: the side of a square), by part number
# without its coating code. The pages give two values, one for each way round, as the same edge
# ray is lower on the flat face. This is the aspheric face's, the collimated beam's width.
POLISHED_ASPHERE_MM = {
    "AL108": 9.0,
    "AL1210": 11.3,
    "AL1225": 11.3,
    "AL1512": 13.5,
    "AL1815": 16.5,
    "AL2018": 18.0,
    "AL2520": 22.5,
    "AL2550": 23.0,
    "AL3026": 28.0,
    "AL4532": 41.0,
    "AL5040": 46.0,
    "AL50100": 47.0,
    "AL7560": 69.0,
    "AL75150": 69.0,
    "AL100100": 92.0,
    "AL100200": 92.0,
    # Zinc selenide
    "AL72512": 22.86,
    "AL72525": 22.86,
    "AL72550": 22.86,
    # Diffraction-limited (MRF polished)
    "AL1225G": 10.6,
    "AL1225H": 10.6,
    "AL1225J": 10.6,
    "AL2520G": 21.9,
    "AL2520G-A": 21.6,  # the page gives the coated lens another value
    "AL2520H": 21.3,
    "AL2550G": 21.3,
    "AL2550H": 21.3,
    "AL2550J": 21.3,
    "AL5040G": 46.0,
    "AL5040H": 42.5,
    "AL50100G": 42.5,
    "AL50100H": 42.5,
    "AL50100J": 42.5,
    "AL75150G": 63.8,
    "AL75150H": 63.8,
    "AL100200G": 85.0,
    "AL100200H": 85.0,
    # Acylindrical
    "AYL108": 9.0,
    "AYL1210": 11.25,
    "AYL1512": 13.5,
    "AYL1815": 16.5,
    "AYL2018": 18.0,
    "AYL2520": 22.5,
    "AYL3026": 28.0,
    "AYL4532": 41.0,
    "AYL5040": 46.0,
}

# Molded aspheres, by model: the three digits a lens (354220-A) shares with its mounted form
# (C220TMD-A), or the A or N number. Where the page gives each face its own value, this is the
# wider face's, as RayCrafter's lens has one aperture for both.
MOLDED_ASPHERE_MM = {
    "060": 5.2,
    "061": 5.2,
    "105": 6.0,
    "110": 5.0,
    "140": 1.6,
    "151": 2.0,
    "171": 3.7,
    "220": 5.5,
    "230": 5.07,
    "240": 8.0,
    "260": 5.0,
    "280": 5.5,
    "330": 5.0,
    "340": 5.1,
    "350": 3.7,
    "390": 3.6,
    "392": 3.6,
    "397": 6.68,
    "430": 1.6,
    "440": 4.12,
    "453": 4.8,
    "560": 5.1,
    "610": 4.8,
    "660": 3.6,
    "710": 1.5,
    "775": 4.8,
    # Infrared (3900.., C0..TME)
    "028": 7.6,
    "036": 5.0,
    "037": 4.0,
    "093": 5.0,
    "110V": 4.0,
    # A and N series
    "A110": 5.0,
    "A220": 5.5,
    "A230": 4.95,
    "A240": 8.0,
    "A260": 5.0,
    "A280": 5.5,
    "A375": 4.5,
    "A390": 4.89,
    "A397": 6.59,
    "N414": 3.52,
}
# "354220-A", "C220TMD-A", "110VM-E", "A220TM-A", "N414-A": the group that matches is the model
_MOLDED_MODEL = re.compile(r"(?:3[59]\d|C)(\d{3})(?!\d)|(110V)M?-|([AN]\d{3})(?!\d)")


def stated_clear_size(
    part_number: str, family: str, full_sizes_mm: tuple[float, ...]
) -> tuple[float, ...] | None:
    """The clear diameter Thorlabs states for a lens, or a rectangular lens's width and height.

    Parameters
    ----------
    part_number : str
        E.g. "LA1509-A".
    family : str
        The part's Thorlabs family, as in the catalogue.
    full_sizes_mm : tuple of float
        The size of the glass (mm): its diameter, or its width and height.

    Returns
    -------
    tuple of float or None
        As many values (mm) as given; None if Thorlabs' pages state none.

    Example
    -------
    >>> stated_clear_size("LA1509-A", "Plano-convex lenses", (25.4,))
    (22.86,)
    """
    diameter_mm = _stated_diameter_mm(part_number, family)
    if diameter_mm is not None:
        return tuple(diameter_mm for _size in full_sizes_mm)
    share = SHARE_BY_PART_START.get(part_number[:3], SHARE_BY_FAMILY.get(family))
    if share is None or _has_no_statement(part_number):
        return None
    return tuple(round(share * size, 4) for size in full_sizes_mm)


def _has_no_statement(part_number: str) -> bool:
    """True for the 7-12 um doublets, whose family's page has no content any more."""
    return part_number.startswith("AC254-") and part_number.endswith("-E3")


def _stated_diameter_mm(part_number: str, family: str) -> float | None:
    """The clear diameter stated in mm rather than as a share; None if there is none."""
    model, _, code = part_number.partition("-")
    if model.startswith(("LJ", "LK")) and model.endswith("RM"):
        half_inch = model in HALF_INCH_ROUND_CYLINDERS
        return HALF_INCH_ROUND_CYLINDER_MM if half_inch else ROUND_CYLINDER_MM
    if family == "Air-spaced doublets (high power)":
        return AIR_SPACED_DOUBLET_MM.get(code.rpartition("-")[2])
    if model == "AC254" and code.endswith("-E"):
        return MID_INFRARED_DOUBLET_MM
    if family == "Cylindrical achromatic doublets":
        return CYLINDRICAL_DOUBLET_MM
    if family in ("Precision aspheric lenses", "Acylindrical lenses"):
        return POLISHED_ASPHERE_MM.get(part_number, POLISHED_ASPHERE_MM.get(model))
    if family.startswith("Molded glass aspheres") or family == "Vital mid-IR aspheres":
        found = _MOLDED_MODEL.match(part_number)
        return None if found is None else MOLDED_ASPHERE_MM.get(found.group(found.lastindex or 0))
    return DIAMETER_BY_PART_START_MM.get(part_number[:3])
