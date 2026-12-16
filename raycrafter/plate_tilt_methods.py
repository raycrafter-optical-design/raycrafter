"""The ``Bench`` method for tilting a flat plate: a dichroic, filter or window at an angle (#425).

``Bench`` (``raycrafter.api``) inherits it, so a script calls it on a bench. It is kept apart
from ``raycrafter.api`` to keep that file a manageable size.

>>> from raycrafter import Bench
>>> bench = Bench(empty=True)
>>> _ = bench.add_window(front_z_mm=50.0, diameter_mm=25.0, thickness_mm=1.0)
>>> bench.set_plate_tilt(0, 45.0, axis="y")
>>> bench.elements[0].tilt_y_deg
45.0
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from raycrafter.core.state import plain_reference


class PlateTiltMethods:
    """Tilting a flat plate, for ``Bench`` to inherit.

    Every method goes through ``Bench._call``, so it works the same on a headless bench and
    on one connected to a RayCrafter window.
    """

    if TYPE_CHECKING:  # provided by Bench

        def _call(self, tool_name: str, **arguments) -> dict: ...

    def set_plate_tilt(self, element: int | str, tilt_deg: float, axis: str = "x") -> None:
        """Tilt a flat plate (a window, filter or dichroic) by ``tilt_deg`` degrees about
        ``axis``: "x" leans it up or down in the side view, "y" towards or away from the viewer.

        It turns about its centre and the elements behind it stay on the axis, as in a cube or
        tilting holder; only the light is shifted and aberrated. 0 sets it straight.
        Paraxial values (focal lengths, f-number) take the plate as untilted.

        Raises
        ------
        ValueError
            If the element is not a flat plate, the tilt is over 60 degrees, the axis is not
            "x" or "y", or the plate's rim would reach a neighbour.
        """
        self._call(
            "set_plate_tilt", element=plain_reference(element), tilt_deg=float(tilt_deg), axis=axis
        )
