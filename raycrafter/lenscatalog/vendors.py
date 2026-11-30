"""The vendors whose lenses RayCrafter ships, and the combined catalogue.

Each vendor has a module in this package with ``VENDOR_NAME``, ``CATALOG_FILE_NAME`` (its
packaged data), ``BUILD_INPUT_PATH`` (where ``scripts/make_catalogs.py`` finds its full
catalogue) and ``load_lenses()``. To add a vendor, write its module and add it to
``VENDORS``.
"""

from __future__ import annotations

from raycrafter.lenscatalog import thorlabs
from raycrafter.lenscatalog.catalog import LensCatalog

VENDORS = (thorlabs,)


def load_catalog() -> LensCatalog:
    """Load every packaged lens of every vendor.

    Example
    -------
    >>> from raycrafter.lenscatalog import vendors
    >>> vendors.load_catalog()["ACT508-200-A"].focal_length
    200.0
    """
    return LensCatalog(entry for vendor in VENDORS for entry in vendor.load_lenses().values())
