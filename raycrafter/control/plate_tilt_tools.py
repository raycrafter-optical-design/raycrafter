"""The agent tool for tilting a flat plate: a dichroic, filter or window at an angle (#425).

``DesignTools`` (``raycrafter.control.tools``) inherits it. It is kept apart from that module to
keep it a manageable size. The rules are those of ``raycrafter.core.plate_tilt``, and a refused
request raises its ``ValueError``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from raycrafter.core.model import OpticalModel
from raycrafter.core.plate_tilt import is_flat_plate, tilt_angles_deg
from raycrafter.core.state import PlacedLens


def tilt_properties(lens: PlacedLens) -> dict:
    """A lens's tilt, for ``get_design``: whether it can be tilted (a flat plate), and its tilts
    about x and y (degrees; one of them is 0)."""
    return {
        "can_tilt": is_flat_plate(lens),
        "tilt_x_deg": lens.tilt_x_deg,
        "tilt_y_deg": lens.tilt_y_deg,
    }


class PlateTiltTools:
    """Tilting a flat plate, for ``DesignTools`` to inherit."""

    model: OpticalModel

    if TYPE_CHECKING:  # provided by DesignTools

        def get_design(self) -> dict: ...

        def _element_index(self, element: int | str) -> int: ...

    def set_plate_tilt(self, element: int | str, tilt_deg: float, axis: str = "x") -> dict:
        """Tilt a flat plate (a window, filter or dichroic) by ``tilt_deg`` about ``axis``,
        "x" (leaning up or down in the side view) or "y" (towards or away from the viewer).

        It turns about its centre, and the elements behind it stay on the axis, as in a cube
        or tilting holder: only the light is shifted and aberrated (astigmatism in light that
        is not collimated). 0 sets it straight. Up to 60 degrees, about one axis at a time.
        Refused for a lens with a curved face, and if the plate's rim would reach a neighbour.
        Paraxial values (focal lengths, f-number) take the plate as untilted. ``get_design``
        gives each lens's ``can_tilt``, ``tilt_x_deg`` and ``tilt_y_deg``.
        """
        tilt_x_deg, tilt_y_deg = tilt_angles_deg(tilt_deg, axis)
        self.model.set_plate_tilt(self._element_index(element), tilt_x_deg, tilt_y_deg)
        return self.get_design()
