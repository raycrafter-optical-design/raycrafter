"""A catalogue of a dozen lenses, for testing the searches among catalogue lenses (#593) in
seconds: 50 mm achromats and singlets for the near infrared, one coated for the visible, and
the bought tube lens. The lenses are the packaged catalogue's own.
"""

import functools

from raycrafter.lenscatalog.catalog import LensCatalog
from raycrafter.lenscatalog.vendors import load_catalog

NEAR_INFRARED_NM = (920.0, 980.0, 1040.0)
THORLABS_PARTS = (
    "ACT508-200-B",
    "ACT508-250-B",
    "ACT508-300-B",
    "ACT508-400-B",
    "ACT508-500-B",
    "AC508-180-AB",
    "LC1611-B",
    "ACT508-200-A",  # coated for the visible
    "AC254-200-B",  # too narrow for the light of the tests
)
EDMUND_PARTS = ("47319", "49539")
BOUGHT_TUBE_LENS = "Thorlabs TL200-2P2"


@functools.cache
def small_catalog() -> LensCatalog:
    """The dozen lenses as a catalogue."""
    everything = load_catalog()
    wanted = (*THORLABS_PARTS, *EDMUND_PARTS, BOUGHT_TUBE_LENS)
    return LensCatalog([everything.find(part_number) for part_number in wanted])
