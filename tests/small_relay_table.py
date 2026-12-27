"""A catalogue of some twenty lenses, for testing the search for a scan lens and a tube lens
together (#593) in seconds: some of what the whole search uses for a 5x relay, a lens coated for the
visible, and lenses to buy. The lenses are the packaged catalogue's own.
"""

import functools

from raycrafter.lenscatalog.catalog import LensCatalog
from raycrafter.lenscatalog.vendors import load_catalog

PARTS = (
    "AC508-075-B",
    "AC508-080-AB",
    "LC1715-B",
    "LD1170-B",
    "65439",
    "48790",
    "ACT508-200-B",
    "ACT508-300-B",
    "ACT508-400-B",
    "ACT508-500-B",
    "47318",
    "AC508-080-A",  # coated for the visible
    "AC127-050-B",  # too narrow for the light
    "Thorlabs SL50-2P2",
    "Thorlabs LSM54-850",
    "Thorlabs LSM54-1050",  # the same optics with another coating
    "Thorlabs TL200-2P2",
)


@functools.cache
def small_relay_catalog() -> LensCatalog:
    """The lenses as a catalogue."""
    everything = load_catalog()
    return LensCatalog([everything.find(part_number) for part_number in PARTS])
