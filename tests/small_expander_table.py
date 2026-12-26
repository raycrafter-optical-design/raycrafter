"""A catalogue of a dozen small lenses, for testing the search for a beam expander (#593) in
seconds: what the whole search uses for 3x at 4 mm, lenses for a design with a focus, and the two
uncoated lenses of the program's own Galilean example. The lenses are the packaged catalogue's own.
"""

import functools

from raycrafter.lenscatalog.catalog import LensCatalog
from raycrafter.lenscatalog.vendors import load_catalog

PARTS = (
    "ACN254-100-B",
    "AC254-300-B",
    "AC254-150-B",
    "AC254-060-B",
    "LF1822-B",
    "LA1419-AB",
    "LC2679-B",
    "LA1907-AB",
    "47271",
    "LA1951-B",
    "LA1461-B",
    "LC1715",  # uncoated: the example's
    "LA1708",
)


@functools.cache
def small_expander_catalog() -> LensCatalog:
    """The lenses as a catalogue."""
    everything = load_catalog()
    return LensCatalog([everything.find(part_number) for part_number in PARTS])
