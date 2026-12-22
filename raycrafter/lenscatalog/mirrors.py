"""Edmund Optics' curved mirrors used on axis, as catalogue entries (#534).

The packaged file ``data/edmund_mirrors.json.gz`` is made by ``scripts/make_mirror_catalogue.py``
from the prescriptions of Edmund Optics' Zemax catalogue. It holds concave spherical, on-axis
parabolic and convex mirrors, which this module reads, and 90 degree off-axis parabolas, which
``off_axis_parabolas`` reads. Each coating of a mirror is a part of its own. Mirrors with a
hole through the middle are left out, and with them all of Edmund's elliptical ones.

Each is a ``CatalogEntry`` of the category ``MIRRORS`` with ``on_axis`` set, listed beside the
lenses (``vendors.load_catalog`` adds them). Placing one makes a mirror
(``raycrafter.core.oap_parts``), not a lens. The coating is a name only: RayCrafter's mirrors
reflect perfectly.

Example
-------
>>> from raycrafter.lenscatalog import mirrors
>>> entry = mirrors.find_mirror("43466")
>>> entry.focal_length, entry.on_axis.radius_mm, entry.on_axis.conic
(50.0, 100.0, 0.0)
"""

from __future__ import annotations

import functools

from raycrafter.lenscatalog.catalog import (
    MIRRORS,
    CatalogEntry,
    OnAxisMirrorData,
    find_part,
    read_packaged_catalog,
)
from raycrafter.lenscatalog.off_axis_parabolas import (
    EDMUND_MIRRORS_FILE_NAME,
    load_off_axis_parabolas,
)

SHAPE_NAMES = {0.0: "spherical", -1.0: "parabolic"}  # by conic constant


def _description(record: dict) -> str:
    """What a user sees beside the part number, e.g. "Ø25 mm concave spherical mirror, f 50 mm,
    R 100 mm"; the clear diameter too, where it is less than the mirror's."""
    clear_mm, outer_mm = record["clear_diameter_mm"], record["mechanical_diameter_mm"]
    size = f"Ø{outer_mm:g} mm" + (f" (clear Ø{clear_mm:g} mm)" if clear_mm < outer_mm else "")
    radius_mm = record["radius_mm"]
    bend = "concave" if radius_mm > 0 else "convex"
    shape = SHAPE_NAMES[record["conic"]]
    return f"{size} {bend} {shape} mirror, f {radius_mm / 2:g} mm, R {radius_mm:g} mm"


def entry_from_record(record: dict) -> CatalogEntry:
    """A ``CatalogEntry`` from one packaged record (the build's ``on_axis_record``)."""
    return CatalogEntry(
        part_number=record["part_number"],
        zmx_text="",
        semi_aperture=0.5 * record["clear_diameter_mm"],
        focal_length=0.5 * record["radius_mm"],
        category=MIRRORS,
        family=record["family"],
        coating=record["coating"],
        vendor=record["vendor"],
        description=_description(record),
        mechanical_diameter_mm=record["mechanical_diameter_mm"],
        on_axis=OnAxisMirrorData(record["radius_mm"], record["conic"], tuple(record["sources"])),
    )


@functools.cache
def load_mirrors() -> tuple[CatalogEntry, ...]:
    """Every packaged on-axis mirror, read the first time it is asked for.

    Callers share the one set, so never change an entry.
    """
    packaged = read_packaged_catalog(EDMUND_MIRRORS_FILE_NAME)
    return tuple(entry_from_record(record) for record in packaged["on_axis"])


def find_mirror(part_number: str, vendor: str | None = None) -> CatalogEntry:
    """The catalogue mirror, on axis or off, with this part number (as ``find_part``)."""
    return find_part([*load_mirrors(), *load_off_axis_parabolas()], part_number, vendor, "mirror")
