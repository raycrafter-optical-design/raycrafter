"""Thorlabs lenses as wide as their glass, for checks against numbers from Zemax or a trace.

Those numbers were made with the vendor's lens files, which leave the whole glass clear. The
catalogue has the smaller clear aperture Thorlabs states (#145).
"""

from raycrafter import Bench
from raycrafter.core.state import OpticalState
from raycrafter.lenscatalog import thorlabs


def open_to_the_rim(design: Bench | OpticalState) -> None:
    """Give the design's Thorlabs lenses the apertures of their files."""
    state = design._tools.model.state if isinstance(design, Bench) else design
    catalogue = thorlabs.load_lenses()
    for lens in state.lenses:
        entry = catalogue.get(lens.part_number)
        if entry is not None:
            lens.semi_aperture = entry.file_semi_aperture
            lens.rectangle_mm = entry.file_rectangle_mm
