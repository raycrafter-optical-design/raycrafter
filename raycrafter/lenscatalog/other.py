"""Complete lens designs from other sources: microscope objectives, eyepieces, camera lenses.

The packaged file ``data/other.json.gz`` holds the designs that RayCrafter can model. It is
made by ``scripts/make_catalogs.py``. These are published designs (from patents and books) to
study or start from, not parts that can be bought, listed for testing under the vendor
"Other".

Each surface has the clear aperture the file gives it, and the lens is listed by the widest.
Many of these are the size of the real element; others the file worked out from the rays of
the design's own fields, so wider beams or larger angles are clipped even where the real
glass may be larger. Every design has its stop, wherever the file puts it; one whose file
gives only a pupil inside the glass, not a part, is left out (#146).

The designs come from www.lens-designs.com. Unless a file's notes say otherwise, they are
under the MIT License (see ``LICENCE_NOTICE``); each design's notes stay in its ``zmx`` text.

Example
-------
>>> from raycrafter.lenscatalog import other
>>> designs = other.load_lenses()
>>> designs["Note60-Fig1"].category
'Camera lenses'
"""

from __future__ import annotations

import math

from raycrafter.lenscatalog.catalog import (
    CAMERA_LENSES,
    COATING_NOT_STATED,
    EYEPIECES,
    MICROSCOPE_OBJECTIVES,
    CatalogEntry,
    read_packaged_catalog,
)

CATALOG_FILE_NAME = "other.json.gz"
VENDOR_NAME = "Other"
VENDOR_CODE = "Other"  # the short name shown on the bench, e.g. "Other, Ø30.1, f=50"
PER_SURFACE_APERTURES = True  # these are complete designs
BUILD_INPUT_PATH = "lens_designs/lens_designs_zmx.json"  # within the full catalogues

VENDOR_CATEGORY_TO_CATEGORY = {
    "Microscope objectives": MICROSCOPE_OBJECTIVES,
    "Eyepieces": EYEPIECES,
    "Photographic primes": CAMERA_LENSES,
}

# The file of this macro lens gives a conic constant of 0.9487, with which its spot is 26 um RMS
# on the axis and worse than with no asphere at every angle. With 1 less, -0.0513, it is 6 um, so
# the file is taken to hold the patent's number, which is 1 for a sphere, not Zemax's, 0.
WRONG_CONIC_PARTS = frozenset({"US07777974-2"})

# A design names no coating. It is traced uncoated (with a note), and is not a coated part
# that could be wrong for a wavelength, so it is listed whatever the beams' wavelengths.
ANY_WAVELENGTH_NM = (0.0, math.inf)

# The licence asks for this notice to go with copies of the files.
LICENCE_NOTICE = """\
The MIT License (MIT)
Copyright (c) 2014, Daniel J. Reiley

Permission is hereby granted, free of charge, to any person obtaining a copy of this software
and associated documentation files (the "Software"), to deal in the Software without
restriction, including without limitation the rights to use, copy, modify, merge, publish,
distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the
Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or
substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING
BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND
NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM,
DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
"""


def exclusion_reason(part_number: str, lens_record: dict) -> str | None:
    """Why this design is not offered, whatever its shape; None if it may be.

    ``scripts/make_catalogs.py`` asks this before checking that the design can be modelled.
    """
    if part_number in WRONG_CONIC_PARTS:
        return "wrong conic constant in the design file"
    return None


def short_description(description: str) -> str:
    """The description without its repeats: some say the same thing twice.

    Example
    -------
    >>> short_description("AF Nikkor 80mm f/2.8; AF Nikkor 80mm f/2.8")
    'AF Nikkor 80mm f/2.8'
    """
    parts = [part.strip().rstrip(".") for part in description.split(";")]
    return "; ".join(dict.fromkeys(part for part in parts if part))


def entry_from_lens_record(part_number: str, lens_record: dict) -> CatalogEntry:
    """Make a CatalogEntry from one design record.

    A design has no product family, so what it is (e.g. "AF Nikkor 80mm f/2.8") takes that
    place. The lens browser lists it by that name too, as the part number alone says little.
    """
    category = VENDOR_CATEGORY_TO_CATEGORY[lens_record["category"]]
    description = short_description(lens_record["description"])
    return CatalogEntry(
        part_number=part_number,
        zmx_text=lens_record["zmx"],
        semi_aperture=lens_record["max_clear_diameter_mm"] / 2.0,
        focal_length=lens_record["efl_mm"],
        category=category,
        family=description or category,
        coating=COATING_NOT_STATED,
        vendor=VENDOR_NAME,
        coating_range_nm=ANY_WAVELENGTH_NM,
        description=description,
        mechanical_diameter_mm=lens_record["mechanical_diameter_mm"],
        per_surface_apertures=PER_SURFACE_APERTURES,
    )


def load_lenses() -> dict[str, CatalogEntry]:
    """Load the packaged designs: part number -> CatalogEntry."""
    records = read_packaged_catalog(CATALOG_FILE_NAME)["lenses"]
    return {
        part_number: entry_from_lens_record(part_number, record)
        for part_number, record in records.items()
    }
