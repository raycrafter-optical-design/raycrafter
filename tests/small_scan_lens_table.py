"""A catalogue of ten lenses, for testing the search for a scan lens (#593) in seconds: what the
whole search uses at 50 mm, a lens coated for the visible, and two bought scan lenses. The lenses
are the packaged catalogue's own.
"""

import functools

from raycrafter.lenscatalog.catalog import LensCatalog
from raycrafter.lenscatalog.vendors import load_catalog

PARTS = (
    "LD1170-B",
    "AC508-075-B",
    "AC508-080-AB",
    "AC254-050-AB",
    "LA1145-AB",
    "65439",
    "48790",
    "47318",
    "AC508-080-A",  # coated for the visible
    "AC127-050-B",  # too narrow for the light
    "Thorlabs SL50-2P2",
    "Thorlabs LSM54-850",
)


@functools.cache
def small_scan_catalog() -> LensCatalog:
    """The lenses as a catalogue."""
    everything = load_catalog()
    return LensCatalog([everything.find(part_number) for part_number in PARTS])
