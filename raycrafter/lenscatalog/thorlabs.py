"""Thorlabs lenses.

The packaged file ``data/thorlabs.json.gz`` holds the lenses of Thorlabs' Zemax catalogue
that RayCrafter can model. It is made by ``scripts/make_catalogs.py``. This module turns its
records into ``CatalogEntry`` objects: it maps Thorlabs product families onto RayCrafter's
categories and coating codes onto readable names and reflectances.

Example
-------
>>> from raycrafter.lenscatalog import thorlabs
>>> lenses = thorlabs.load_lenses()
>>> lenses["ACT508-200-A"].focal_length
200.0
"""

from __future__ import annotations

import re

from raycrafter.lenscatalog import outside_sizes, thorlabs_apertures
from raycrafter.lenscatalog.catalog import (
    ACHROMATIC_TRIPLETS,
    ACHROMATS,
    AIR_SPACED_DOUBLETS,
    ASPHERES,
    CYLINDRICAL_LENSES,
    MATCHED_ACHROMATIC_PAIRS,
    SPHERICAL_LENSES,
    UNCOATED,
    CatalogEntry,
    ReflectanceBands,
    read_packaged_catalog,
)

CATALOG_FILE_NAME = "thorlabs.json.gz"
VENDOR_NAME = "Thorlabs"
VENDOR_CODE = "TL"  # the short name shown on the bench, e.g. "TL, Ø25.5, f=200"
PER_SURFACE_APERTURES = False  # singlets and doublets: one clear aperture each
BUILD_INPUT_PATH = "thorlabs/thorlabs_zmx.json"  # within the folder of full catalogues

# LC4210-AB-Z and LC4232-AB-Z: described as the -AB coated lenses, under numbers of their own
# with a coating code, "Z", that means nothing known.
ODD_SUFFIX = "-Z"

# Thorlabs family -> RayCrafter category. Families not listed take the category named by
# their Thorlabs category in VENDOR_CATEGORY_TO_CATEGORY.
FAMILY_TO_CATEGORY = {
    "Air-spaced doublets (high power)": AIR_SPACED_DOUBLETS,
    "Hastings achromatic triplets": ACHROMATIC_TRIPLETS,
    "Steinheil achromatic triplets": ACHROMATIC_TRIPLETS,
    "Matched achromatic pairs": MATCHED_ACHROMATIC_PAIRS,
    # Cylinders go together, so that none is taken for a round achromat (#365).
    "Cylindrical achromatic doublets": CYLINDRICAL_LENSES,
}
VENDOR_CATEGORY_TO_CATEGORY = {
    "Spherical singlets": SPHERICAL_LENSES,
    "Achromats": ACHROMATS,
    "Aspheres": ASPHERES,
    "Cylindrical lenses": CYLINDRICAL_LENSES,
}

# Thorlabs coating suffixes. The broadband anti-reflection coatings get their design
# wavelength range; the rarer codes are shown as they are.
COATING_NAMES = {
    "": UNCOATED,
    "A": "A: 350-700 nm",
    "AB": "AB: 400-1100 nm",
    "B": "B: 650-1050 nm",
    "C": "C: 1050-1700 nm",
    "UV": "UV: 245-400 nm",
}

# The design wavelength range (nm) of each broadband coating, used to offer only lenses
# whose coating suits the beams. The rarer codes (E, E1, D and the laser-line coatings such
# as 532 or YAG) have no range here, so they are only listed under "All coatings".
COATING_RANGES_NM = {
    "A": (350.0, 700.0),
    "AB": (400.0, 1100.0),
    "B": (650.0, 1050.0),
    "C": (1050.0, 1700.0),
    "UV": (245.0, 400.0),
}

# The reflectance of one coated surface: the limit Thorlabs publishes for the average over
# each anti-reflection coating's range (A, B and C: below 0.5%; AB and D: below 1%; E and E1:
# below 1.25%). For the laser-line (V) coatings it publishes "less than 0.25% at the coating
# wavelength" (on the 532/1064 nm "YAG" lenses; assumed for the others), taken here to hold
# within V_COAT_HALF_WIDTH_NM of that wavelength. Read from thorlabs.com on 2026-11-29. The
# UV coating's limit (average below 0.5%) was read on 2026-12-01 from web search results
# quoting thorlabs.com, not from the page itself.
V_COAT_HALF_WIDTH_NM = 5.0
_V_COAT_REFLECTANCE = 0.0025
_V_COAT_WAVELENGTHS_NM = {
    "532": (532.0,),
    "633": (633.0,),
    "780": (780.0,),
    "1064": (1064.0,),
    "1550": (1550.0,),
    "YAG": (532.0, 1064.0),
}
COATING_REFLECTANCE: dict[str, ReflectanceBands] = {
    "A": (((350.0, 700.0), 0.005),),
    "AB": (((400.0, 1100.0), 0.01),),
    "B": (((650.0, 1050.0), 0.005),),
    "C": (((1050.0, 1700.0), 0.005),),
    "UV": (((245.0, 400.0), 0.005),),
    "D": (((1650.0, 3000.0), 0.01),),
    "E": (((2000.0, 5000.0), 0.0125),),
    "E1": (((2000.0, 5000.0), 0.0125),),
    # The infrared lenses offered since #144: ranges from their descriptions (E3 "AR Coated:
    # 7-12 µm", F "AR: 8 - 12 µm"); the 1% average is assumed (like D), not read from Thorlabs.
    "E3": (((7000.0, 12000.0), 0.01),),
    "F": (((8000.0, 12000.0), 0.01),),
    # The zinc selenide cylinders offered since #365 (LJ7003RM-G, LJ7926RM-G): "-G", AR coated
    # 7-12 µm, average below 1.0% (Thorlabs' page for that family, read 2026-12-20).
    "G": (((7000.0, 12000.0), 0.01),),
    **{
        code: tuple(
            ((centre - V_COAT_HALF_WIDTH_NM, centre + V_COAT_HALF_WIDTH_NM), _V_COAT_REFLECTANCE)
            for centre in centres
        )
        for code, centres in _V_COAT_WAVELENGTHS_NM.items()
    },
}


def coating_name(coating_code: str) -> str:
    """Readable name of a Thorlabs coating code, e.g. "B" -> "B: 650-1050 nm"."""
    return COATING_NAMES.get(coating_code, f"{coating_code} coating")


def exclusion_reason(part_number: str, lens_record: dict) -> str | None:
    """Why this record is not offered, whatever its shape; None if it may be.

    ``scripts/make_catalogs.py`` asks this before checking that the lens can be modelled.
    """
    if part_number.upper().endswith(ODD_SUFFIX):
        return "part number ending -Z, a variant of unknown kind"
    if lens_record["category"] not in VENDOR_CATEGORY_TO_CATEGORY:
        return f"category not listed: {lens_record['category']}"
    return None


def category_of(lens_record: dict) -> str:
    """The RayCrafter category of one Thorlabs lens record."""
    family_category = FAMILY_TO_CATEGORY.get(lens_record["family"])
    if family_category is not None:
        return family_category
    return VENDOR_CATEGORY_TO_CATEGORY[lens_record["category"]]


def mount_type_of(lens_record: dict) -> str | None:
    """The mount type, "Mounted" or "Unmounted", if the record's description gives it.

    The catalogue has no field for the mounting and only a few descriptions mention it. The
    other lenses give None (unknown) rather than being assumed to be unmounted.
    """
    match = re.search(r"\b(un)?mounted\b", lens_record["description"], re.IGNORECASE)
    return match.group().capitalize() if match else None


def entry_from_lens_record(part_number: str, lens_record: dict) -> CatalogEntry:
    """Make a CatalogEntry from one lens record of the Thorlabs catalogue.

    Light passes through the whole glass, as in Thorlabs' lens files (or, of a few molded
    aspheres, the smaller aperture the file gives). The clear aperture Thorlabs states
    (``thorlabs_apertures``) is where it guarantees quality, not where light stops (#145).
    """
    clear_diameter_mm = lens_record["max_clear_diameter_mm"]
    rectangle_mm = _rectangle(lens_record)
    outside_mm, size_note = None, ""
    if rectangle_mm is None:
        outside_mm, size_note = outside_sizes.outside_diameter(
            part_number,
            lens_record["description"],
            lens_record["mechanical_diameter_mm"],
            clear_diameter_mm,
        )
    if size_note == outside_sizes.NOT_STATED_NOTE:
        size_note = ""  # the whole glass is clear, so its one size is the outside one
    glass_mm = rectangle_mm or (outside_mm or clear_diameter_mm,)
    stated_mm = thorlabs_apertures.stated_clear_size(part_number, lens_record["family"], glass_mm)
    if stated_mm is not None:
        lets_through_mm = rectangle_mm or (clear_diameter_mm,)
        if all(stated >= size for stated, size in zip(stated_mm, lets_through_mm)):
            stated_mm = None  # light already stops there
    return CatalogEntry(
        part_number=part_number,
        zmx_text=lens_record["zmx"],
        semi_aperture=clear_diameter_mm / 2.0,
        focal_length=lens_record["efl_mm"],
        category=category_of(lens_record),
        family=lens_record["family"],
        coating=coating_name(lens_record["coating"]),
        vendor=VENDOR_NAME,
        mount_type=mount_type_of(lens_record),
        coating_range_nm=COATING_RANGES_NM.get(lens_record["coating"]),
        reflectance_bands=COATING_REFLECTANCE.get(lens_record["coating"], ()),
        description=outside_sizes.with_note(lens_record["description"], size_note),
        mechanical_diameter_mm=lens_record["mechanical_diameter_mm"],
        discontinued=lens_record.get("discontinued", False),  # absent means still sold
        rectangle_mm=rectangle_mm,
        outside_diameter_mm=outside_mm,
        stated_clear_mm=stated_mm,
    )


def _rectangle(lens_record: dict) -> tuple[float, float] | None:
    """The width and height (mm) of a rectangular lens, from its packaged record; None if
    round."""
    rectangle = lens_record.get("rectangle_mm")
    return None if rectangle is None else (float(rectangle[0]), float(rectangle[1]))


def load_lenses() -> dict[str, CatalogEntry]:
    """Load the packaged Thorlabs lenses: part number -> CatalogEntry."""
    records = read_packaged_catalog(CATALOG_FILE_NAME)["lenses"]
    return {
        part_number: entry_from_lens_record(part_number, record)
        for part_number, record in records.items()
    }
