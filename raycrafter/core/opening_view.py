"""Which plots the window shows when an example is opened or an instrument is placed.

``examples.EXAMPLE_MENUS`` has one for every example, ``InstrumentKind.opening_view`` one for an
instrument that asks for it; ``gui.analysis_tab_control`` carries it out. This module has no Qt code.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class OpeningView:
    """What the window shows when an example is opened or an instrument is placed.

    Attributes
    ----------
    mode : str
        The analysis mode (``"Summary"``, ``"Rays"``, ``"Field"`` or ``"Wavefront"``).
    plots : tuple of str
        The tabs brought to the front, by the window's plot keys.
    view_3d : bool
        Show the 3D view in place of the middle and right panes.
    footprints_on_image : bool
        The footprint diagram is of the image plane, not of its usual surface.
    quality : str
        The view of the "Quality" tab.
    selected_element : int or None
        The element selected with the Move tool, so that its settings are in the context bar.
    lock_focus : bool
        Switch "Lock focus" on, for a design whose point is how its focus moves. The next design
        opened switches it off again, unless the user has used the button.
    """

    mode: str = "Summary"
    plots: tuple[str, ...] = ("spot", "field_curvature", "mtf")
    view_3d: bool = False
    footprints_on_image: bool = False
    quality: str = "RMS spot"
    selected_element: int | None = None
    lock_focus: bool = False


# For a design with scanners: how the mirrors stand, and where every scan point lands on the image
SCAN_FOOTPRINT_VIEW = OpeningView(
    "Field", ("footprint_diagram",), view_3d=True, footprints_on_image=True
)
