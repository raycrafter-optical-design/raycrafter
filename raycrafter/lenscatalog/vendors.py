"""The vendors whose lenses RayCrafter ships, and the combined catalogue (which also lists the
catalogue mirrors, ``mirrors`` and ``off_axis_parabolas``, after the lenses).

Each vendor has a module in this package with ``VENDOR_NAME``, ``CATALOG_FILE_NAME`` (its
packaged data), ``BUILD_INPUT_PATH`` (where ``scripts/make_catalogs.py`` finds its full
catalogue, or a tuple of several to merge), ``PER_SURFACE_APERTURES`` (as
``CatalogEntry.per_surface_apertures``), ``exclusion_reason(part_number, lens_record)``
(records the build leaves out whatever their shape) and ``load_lenses()``; optionally
``package(folder)``, if its input is not a full catalogue, and ``stated_immersion(record)``,
if its designs may put their object in a medium. To add a vendor, write its module and add
it to ``VENDORS``.
"""

from __future__ import annotations

import functools

from raycrafter.lenscatalog import (
    edmund_optics,
    mirrors,
    off_axis_parabolas,
    other,
    thorlabs,
    whitebox,
)
from raycrafter.lenscatalog.catalog import LensCatalog

VENDORS = (thorlabs, edmund_optics, other, whitebox)  # the order lenses are listed and matched in


def vendor_code(vendor_name: str | None) -> str | None:
    """The short code of a vendor, from its full name, e.g. "TL" for "Thorlabs".

    Returns None for a name that is not a shipped vendor (or for no name), such as a user
    part's own maker.
    """
    for vendor in VENDORS:
        if vendor.VENDOR_NAME == vendor_name:
            return vendor.VENDOR_CODE
    return None


@functools.cache
def load_catalog() -> LensCatalog:
    """Every packaged lens and mirror of every vendor, read the first time it is asked for.

    Every caller shares the one catalogue, so its entries must not be changed.

    Example
    -------
    >>> from raycrafter.lenscatalog import vendors
    >>> vendors.load_catalog()["ACT508-200-A"].focal_length
    200.0
    """
    lenses = [entry for vendor in VENDORS for entry in vendor.load_lenses().values()]
    return LensCatalog(
        [*lenses, *mirrors.load_mirrors(), *off_axis_parabolas.load_off_axis_parabolas()]
    )


def is_discontinued(part_number: str | None, vendor_name: str | None) -> bool:
    """True if this is a catalogue part its maker no longer sells (``CatalogEntry.discontinued``).

    For a part on the bench: False for one with no vendor, such as an imported or paraxial lens.

    Example
    -------
    >>> from raycrafter.lenscatalog import vendors
    >>> vendors.is_discontinued("AC508-300-C", "Thorlabs")
    True
    >>> vendors.is_discontinued("ACT508-200-A", "Thorlabs")
    False
    """
    if part_number is None or vendor_name is None:
        return False
    entry = load_catalog().get(part_number, vendor_name)
    return entry is not None and entry.discontinued
