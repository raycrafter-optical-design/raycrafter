"""The ``Bench`` methods for cylindrical lenses turned about the axis by 0 or 90 degrees (#365).

``Bench`` (``raycrafter.api``) inherits these, so a script calls them on a bench. They are
kept apart from ``raycrafter.api`` to keep that file a manageable size. A cylindrical lens is
made with ``make_singlet_part(..., cylinder=True)``.

The example saves a user part, so it is not run as a test:

>>> from raycrafter import Bench
>>> bench = Bench(empty=True)
>>> name = bench.make_singlet_part(  # doctest: +SKIP
...     50.0, 25.0, shape="plano", cylinder=True, width_mm=30.0
... )
>>> _ = bench.insert_user_part(name, 20.0)  # doctest: +SKIP
>>> bench.set_lens_rotation(0, 90.0)  # doctest: +SKIP
>>> sections = bench.section_focal_lengths()  # doctest: +SKIP
>>> sections["x"]["effective_focal_length_mm"], sections["y"]["effective_focal_length_mm"]
... # doctest: +SKIP
(50.0, None)
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from raycrafter.core.state import plain_reference


class CylinderMethods:
    """Turning cylindrical lenses and their two sections, for ``Bench`` to inherit.

    Every method goes through ``Bench._call``, so it works the same on a headless bench and
    on one connected to a RayCrafter window.
    """

    if TYPE_CHECKING:  # provided by Bench

        def _call(self, tool_name: str, **arguments) -> dict: ...

    def set_lens_rotation(self, element: int | str, rotation_deg: float) -> None:
        """Turn a cylindrical or rectangular lens about the optical axis by ``rotation_deg``,
        0 or 90 degrees (from +x towards +y). A cylinder made by ``make_singlet_part`` has its
        power in y at 0 and in x at 90.

        Raises
        ------
        ValueError
            If the element is a round lens of revolution, or not a lens, or the angle is not
            0 or 90 degrees (a multiple of 90 is taken as one of them).
        """
        self._call(
            "set_lens_rotation", element=plain_reference(element), rotation_deg=float(rotation_deg)
        )

    def section_focal_lengths(self) -> dict | None:
        """The first-order properties of the design's y-z and x-z sections, under "y" and "x":
        each a dict of ``effective_focal_length_mm`` and ``back_focal_length_mm`` (None if
        infinite), ``magnification`` (None for an object at infinity) and ``f_number`` (None
        where the section has none); and whether the focal lengths differ, under "differ".
        None for a design with no cylindrical lens. The single numbers of ``summary`` are the
        y-z section's, the one the side view shows."""
        return self._call("get_summary").get("sections")
