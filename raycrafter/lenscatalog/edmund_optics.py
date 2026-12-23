"""Edmund Optics lenses.

The packaged file ``data/edmund_optics.json.gz`` holds the spherical singlets, achromats,
aspheres, ball, half-ball and drum lenses and eyepieces of Edmund Optics' Zemax catalogue that
RayCrafter can model. It is made by
``scripts/make_catalogs.py``. This module says which records are offered, and turns them
into ``CatalogEntry`` objects: it maps Edmund product families onto RayCrafter's categories
and coating codes onto readable names, ranges and reflectances.

Lenses that Edmund makes of Corning 7980 fused silica are traced with Optiland's generic
fused silica, ``SILICA`` (https://github.com/raycrafter-optical-design/evaluation/issues/4).

Example
-------
>>> from raycrafter.lenscatalog import edmund_optics
>>> lenses = edmund_optics.load_lenses()
>>> lenses["32919"].vendor
'Edmund Optics'
"""

from __future__ import annotations

import re

from raycrafter.lenscatalog.catalog import (
    ACHROMATIC_TRIPLETS,
    ACHROMATS,
    AIR_SPACED_DOUBLETS,
    ASPHERES,
    BALL_LENSES,
    COATING_NOT_STATED,
    CYLINDRICAL_LENSES,
    EYEPIECES,
    MATCHED_ACHROMATIC_PAIRS,
    ROD_LENSES,
    SPHERICAL_LENSES,
    UNCOATED,
    CatalogEntry,
    ReflectanceBands,
    read_packaged_catalog,
)

CATALOG_FILE_NAME = "edmund_optics.json.gz"
VENDOR_NAME = "Edmund Optics"
VENDOR_CODE = "EO"  # the short name shown on the bench, e.g. "EO, Ø75, f=120"
PER_SURFACE_APERTURES = False  # singlets and doublets: one clear aperture each
BUILD_INPUT_PATH = "edmund_optics/edmund_optics_zmx.json"  # within the full catalogues

# The Edmund categories RayCrafter lists. The rest (such as the parts lens-vault
# could not classify, "Other") are left out; its mirrors are read by ``lenscatalog.mirrors``.
VENDOR_CATEGORY_TO_CATEGORY = {
    "Spherical singlets": SPHERICAL_LENSES,
    "Achromats": ACHROMATS,
    "Aspheres": ASPHERES,
    "Cylindrical lenses": CYLINDRICAL_LENSES,
    "Ball, rod and drum lenses": BALL_LENSES,
    "Eyepieces and relay lenses": EYEPIECES,
}
FAMILY_TO_CATEGORY = {
    "Air-spaced doublets": AIR_SPACED_DOUBLETS,
    "Hastings achromatic triplets": ACHROMATIC_TRIPLETS,
    "Steinheil achromatic triplets": ACHROMATIC_TRIPLETS,
    "Air-spaced achromatic triplets": ACHROMATIC_TRIPLETS,
    "Matched achromatic pairs": MATCHED_ACHROMATIC_PAIRS,
    "Rod and drum lenses": ROD_LENSES,
}
# A stock number ending in this is the same lens with blackened edges: optically identical.
INKED_SUFFIX = "INK"
# The fused silica aspheres 33-009 to 33-020. Their files all give a centre thickness of
# 17 mm, for 15 mm and 25 mm lenses alike, and with it their on-axis spot is 28 to 75 um RMS.
# It is near the diffraction limit at about 9 to 10 mm, so the thickness is taken to be wrong.
WRONG_THICKNESS_PARTS = frozenset(f"330{number:02d}" for number in range(9, 21))

V_COAT_HALF_WIDTH_NM = 5.0  # how far from its wavelength a laser-line value is taken to hold


def _around(wavelength_nm: float) -> tuple[float, float]:
    """The narrow band a value published for one wavelength is taken to hold over."""
    return (wavelength_nm - V_COAT_HALF_WIDTH_NM, wavelength_nm + V_COAT_HALF_WIDTH_NM)


# Coating code -> readable name, the design range (nm) used to offer lenses that suit the
# beams (None: only listed under "All coatings"), and the reflectance of one coated surface.
#
# The reflectances are the limits Edmund Optics publishes: the average over the range, and
# for VIS-NIR and YAG-BBAR also the tighter absolute limit at their laser lines (listed
# first, so that it is the one used there). The broadband values are from Edmund's guide
# "All about Coatings" (2014), and agree with its coating curve sheets (the NIR II sheet's
# text says 1150 nm where the guide, and the sheet's own plot, give 1550 nm). These two were
# read on 2026-11-30 from web search results quoting edmundoptics.com, not from a document:
# - a laser V-coat is "below 0.25% at the design wavelength"; seen for 266, 355, 405, 532,
#   633, 785, 1064 and 1550 nm, and assumed for 980 and 1310 nm;
# - the near-ultraviolet achromats' UV-VIS coating is specified from 345 nm.
# No value was found for the 2000 nm, RAR-SW and RAR-LW coatings, nor looked for for the
# aspheres' UV, VIS and NIR coatings, so their surfaces are treated as uncoated.
_V_COAT_REFLECTANCE = 0.0025
_V_COAT_WAVELENGTHS_NM = (266, 355, 405, 532, 633, 785, 980, 1064, 1310, 1550)

Coating = tuple[str, tuple[float, float] | None, ReflectanceBands]

COATINGS: dict[str, Coating] = {
    "VIS 0": ("VIS 0°: 425-675 nm", (425.0, 675.0), (((425.0, 675.0), 0.004),)),
    "VIS-EXT": ("VIS-EXT: 350-700 nm", (350.0, 700.0), (((350.0, 700.0), 0.005),)),
    "VIS-NIR": (
        "VIS-NIR: 400-1000 nm",
        (400.0, 1000.0),
        ((_around(880.0), 0.0025), ((400.0, 1000.0), 0.0125)),
    ),
    "NIR I": ("NIR I: 600-1050 nm", (600.0, 1050.0), (((600.0, 1050.0), 0.005),)),
    "NIR II": ("NIR II: 750-1550 nm", (750.0, 1550.0), (((750.0, 1550.0), 0.007),)),
    "YAG-BBAR": (
        "YAG-BBAR: 500-1100 nm",
        (500.0, 1100.0),
        ((_around(532.0), 0.0025), (_around(1064.0), 0.0025), ((500.0, 1100.0), 0.01)),
    ),
    "MgF2": ("MgF2: 400-700 nm", (400.0, 700.0), (((400.0, 700.0), 0.0175),)),
    "UV-AR": ("UV-AR: 250-425 nm", (250.0, 425.0), (((250.0, 425.0), 0.0075),)),
    "UV-VIS": ("UV-VIS: 250-700 nm", (250.0, 700.0), (((250.0, 700.0), 0.015),)),
    "TELECOM-NIR": (
        "Telecom-NIR: 1200-1600 nm",
        (1200.0, 1600.0),
        (((1200.0, 1600.0), 0.0025),),
    ),
    "SWIR": ("SWIR: 900-1700 nm", (900.0, 1700.0), (((900.0, 1700.0), 0.01),)),
    "RAR-SW": ("RAR-SW coating", None, ()),
    "RAR-LW": ("RAR-LW coating", None, ()),
    "2000NM": ("2000 nm coating", None, ()),
    # Broadband coatings of the infrared and some newly offered lenses (#144): the range is the
    # one the code names; no reflectance was looked for, so their surfaces are treated as
    # uncoated.
    **{
        code: (f"{code[:-2]} {'µm' if code.endswith('UM') else 'nm'} coating", range_nm, ())
        for code, range_nm in {
            "350-700NM": (350.0, 700.0),
            "600-1050NM": (600.0, 1050.0),
            "600-1060NM": (600.0, 1060.0),
            "1050-1600NM": (1050.0, 1600.0),
            "1.75-3UM": (1750.0, 3000.0),
            "2-6UM": (2000.0, 6000.0),
            "3-5UM": (3000.0, 5000.0),
            "3-12UM": (3000.0, 12000.0),
            "7-14UM": (7000.0, 14000.0),
            "8-12UM": (8000.0, 12000.0),
        }.items()
    },
    # Coatings of the aspheres, whose files give no range.
    "UV": ("UV coating", None, ()),
    "VIS": ("VIS coating", None, ()),
    "NIR": ("NIR coating", None, ()),
    **{
        f"{wavelength}NM": (
            f"{wavelength} nm V-coat",
            None,
            ((_around(wavelength), _V_COAT_REFLECTANCE),),
        )
        for wavelength in _V_COAT_WAVELENGTHS_NM
    },
}
# The near-ultraviolet achromats' UV-VIS coating starts at a longer wavelength.
UV_VIS_ACHROMAT_COATING: Coating = (
    "UV-VIS: 345-700 nm",
    (345.0, 700.0),
    (((345.0, 700.0), 0.015),),
)


def exclusion_reason(part_number: str, lens_record: dict) -> str | None:
    """Why this record is not offered, whatever its shape; None if it may be.

    ``scripts/make_catalogs.py`` asks this before checking that the lens can be modelled.
    """
    if part_number.upper().endswith(INKED_SUFFIX):
        return "inked twin of another part"
    if part_number in WRONG_THICKNESS_PARTS:
        return "wrong centre thickness in the lens file"
    if lens_record["category"] not in VENDOR_CATEGORY_TO_CATEGORY:
        return f"category not listed: {lens_record['category']}"
    if re.search(r"\bRELAY\b", lens_record["description"], re.IGNORECASE):
        return "relay lens (a finite-conjugate design, not an eyepiece)"
    return None


def category_of(lens_record: dict) -> str:
    """The RayCrafter category of one Edmund lens record."""
    family_category = FAMILY_TO_CATEGORY.get(lens_record["family"])
    if family_category is not None:
        return family_category
    return VENDOR_CATEGORY_TO_CATEGORY[lens_record["category"]]


def coating_of(lens_record: dict) -> Coating:
    """The coating of a record: its readable name, design range and reflectances.

    A record with no coating code is uncoated only if the lens file says so; otherwise the
    coating is "not stated".
    """
    code = lens_record["coating"]
    if not code:
        says_uncoated = re.search(r"uncoated|unctd", lens_record["zmx"], re.IGNORECASE)
        return (UNCOATED if says_uncoated else COATING_NOT_STATED), None, ()
    if code == "UV-VIS" and lens_record["category"] == "Achromats":
        return UV_VIS_ACHROMAT_COATING
    return COATINGS.get(code, (f"{code} coating", None, ()))


def entry_from_lens_record(part_number: str, lens_record: dict) -> CatalogEntry:
    """Make a CatalogEntry from one lens record of the Edmund catalogue."""
    coating_name, coating_range_nm, reflectance_bands = coating_of(lens_record)
    return CatalogEntry(
        part_number=part_number,
        zmx_text=lens_record["zmx"],
        semi_aperture=lens_record["max_clear_diameter_mm"] / 2.0,
        focal_length=lens_record["efl_mm"],
        category=category_of(lens_record),
        family=lens_record["family"],
        coating=coating_name,
        vendor=VENDOR_NAME,
        coating_range_nm=coating_range_nm,
        reflectance_bands=reflectance_bands,
        description=lens_record["description"],
        mechanical_diameter_mm=lens_record["mechanical_diameter_mm"],
        rectangle_mm=_rectangle(lens_record),
    )


def _rectangle(lens_record: dict) -> tuple[float, float] | None:
    """The width and height (mm) of a rectangular lens, from its packaged record; None if
    round."""
    rectangle = lens_record.get("rectangle_mm")
    return None if rectangle is None else (float(rectangle[0]), float(rectangle[1]))


def load_lenses() -> dict[str, CatalogEntry]:
    """Load the packaged Edmund Optics lenses: part number -> CatalogEntry."""
    records = read_packaged_catalog(CATALOG_FILE_NAME)["lenses"]
    return {
        part_number: entry_from_lens_record(part_number, record)
        for part_number, record in records.items()
    }
