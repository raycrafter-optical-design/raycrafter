"""A catalogue of ten lenses, for testing the search for a scan lens (#593) in seconds: what the
whole search uses at 50 mm, a lens coated for the visible, and three bought scan lenses. The lenses
are the packaged catalogue's own.
"""

import functools

from raycrafter.core.scan_lens_request import ScanLensRequest
from raycrafter.core.scan_lens_result import ScanLensResult
from raycrafter.core.scan_lens_search import find_scan_lenses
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
    "Thorlabs LSM54-1050",  # the same optics with another coating
)


# In even light, for which the figures of the tests are known
# On one flat plane; a focus for each angle: test_search_own_focus
ASKED = ScanLensRequest(50.0, designs=3, as_built=False, beam_profile="uniform", flat_field=True)


@functools.cache
def small_scan_catalog() -> LensCatalog:
    """The lenses as a catalogue."""
    everything = load_catalog()
    return LensCatalog([everything.find(part_number) for part_number in PARTS])


@functools.cache
def found_scan_lenses() -> ScanLensResult:
    """What the search finds among them for ``ASKED``: worked out once for all the tests that
    look at it (half a minute). They must not change it."""
    return find_scan_lenses(ASKED, small_scan_catalog())
