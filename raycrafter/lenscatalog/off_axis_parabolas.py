"""Off-axis parabolas (OAPs) from Thorlabs and Edmund Optics, as catalogue entries (#481).

The packaged file ``data/off_axis_parabolas.json.gz`` is made by
``scripts/make_oap_catalogue.py FOLDER`` from the vendors' Zemax files (the
parent's curvature and the clear aperture give its focal length and size). Only 90 degree parts
are catalogued. Each is a ``CatalogEntry`` of the category ``OFF_AXIS_PARABOLAS`` with
``off_axis`` set, listed beside the lenses (``vendors.load_catalog`` adds them) so that the
lens browser, its search and ``search_lenses`` find them. Placing one makes a mirror
(``raycrafter.core.oap_parts``), not a lens.

The coating is a name only: RayCrafter's mirrors reflect perfectly. The files hold no thickness.
Sources are the vendors' file names, never web links (they go stale).

Example
-------
>>> from raycrafter.lenscatalog import off_axis_parabolas
>>> entry = off_axis_parabolas.find("MPD129-P01")
>>> entry.vendor, entry.focal_length, entry.off_axis.parent_focal_length_mm
('Thorlabs', 50.8, 25.4)
"""

from __future__ import annotations

import functools
import math

from raycrafter.lenscatalog.catalog import (
    OFF_AXIS_PARABOLAS,
    CatalogEntry,
    OffAxisData,
    read_packaged_catalog,
)

CATALOG_FILE_NAME = "off_axis_parabolas.json.gz"
FAMILY = "Off-axis parabolas"


def reflected_focal_length_mm(parent_focal_length_mm: float, off_axis_deg: float) -> float:
    """The reflected focal length 2 f_p / (1 + cos theta) (mm), from the face to the focus.

    Example
    -------
    >>> reflected_focal_length_mm(25.4, 90.0)
    50.8
    """
    return 2.0 * parent_focal_length_mm / (1.0 + math.cos(math.radians(off_axis_deg)))


def _description(diameter_mm: float, off_axis_deg: float, rfl_mm: float, parent_mm: float) -> str:
    """What a user sees beside the part number, e.g. "Ø25.4 mm 90° OAP, RFL 50.8 mm, f_p 25.4 mm"."""
    return f"Ø{diameter_mm:g} mm {off_axis_deg:g}° OAP, RFL {rfl_mm:.4g} mm, parent f {parent_mm:.4g} mm"


def entry_from_record(record: dict) -> CatalogEntry:
    """A ``CatalogEntry`` from one packaged record (the build's ``package_parabola``)."""
    parent_mm = float(record["parent_focal_length_mm"])
    angle_deg = float(record["off_axis_deg"])
    diameter_mm = float(record["diameter_mm"])
    rfl_mm = reflected_focal_length_mm(parent_mm, angle_deg)
    return CatalogEntry(
        part_number=record["part_number"],
        zmx_text="",
        semi_aperture=0.5 * diameter_mm,
        focal_length=rfl_mm,
        category=OFF_AXIS_PARABOLAS,
        family=FAMILY,
        coating=record["coating"],
        vendor=record["vendor"],
        description=_description(diameter_mm, angle_deg, rfl_mm, parent_mm),
        notes=record["notes"],
        off_axis=OffAxisData(parent_mm, angle_deg, tuple(record["sources"])),
    )


@functools.cache
def load_off_axis_parabolas() -> tuple[CatalogEntry, ...]:
    """Every packaged off-axis parabola, read the first time it is asked for.

    Callers share the one set, so never change an entry.
    """
    packaged = read_packaged_catalog(CATALOG_FILE_NAME)
    return tuple(entry_from_record(record) for record in packaged["parabolas"])


def find(part_number: str, vendor: str | None = None) -> CatalogEntry:
    """The off-axis parabola with this part number (case ignored; of this vendor if given).

    Raises
    ------
    KeyError
        If there is none, or two vendors have it and none was named.
    """
    matches = [
        entry
        for entry in load_off_axis_parabolas()
        if entry.part_number.lower() == part_number.lower()
        and (vendor is None or entry.vendor.lower() == vendor.lower())
    ]
    if len(matches) == 1:
        return matches[0]
    known = ", ".join(entry.part_number for entry in load_off_axis_parabolas())
    if not matches:
        raise KeyError(f"No off-axis parabola {part_number!r}; the catalogue has {known}")
    raise KeyError(f"Several vendors have an off-axis parabola {part_number!r}: say which vendor")
