"""The NA that is stated for an objective of the catalogue, and which way round it stands.

It has no Qt code.
"""

from __future__ import annotations

from raycrafter.core.state import PlacedLens
from raycrafter.lenscatalog import cousa, vendors, whitebox


def stated_lens_aperture(lens: PlacedLens) -> tuple[float | None, bool]:
    """The NA stated for a lens, by the maker of a black box or a catalogue design's patent or
    paper (None if none is), and whether its front, as it stands, is its sample side. A datasheet
    objective's NA is its own setting, not looked up here."""
    if lens.black_box is not None:  # its input is its back aperture
        return whitebox.numerical_aperture(lens.black_box), lens.flipped
    if cousa.is_cousa(lens.part_number):  # its front is its back aperture, as a black box's
        return cousa.NUMERICAL_APERTURE, lens.flipped
    # A catalogue design's front is its sample side
    entry = vendors.load_catalog().get(lens.part_number, lens.vendor)
    return (None if entry is None else entry.numerical_aperture), not lens.flipped
