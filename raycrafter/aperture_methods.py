"""The ``Bench`` methods for variable apertures (irises).

``Bench`` (``raycrafter.api``) inherits these, so a script calls them on a bench. An
aperture is an element of the bench like a lens, so the methods for moving, deleting, gaps
and assemblies work on it too. They are kept apart from ``raycrafter.api`` to keep that file
a manageable size.

>>> from raycrafter import Bench
>>> bench = Bench()
>>> iris = bench.add_aperture(front_z_mm=60.0)
>>> iris.kind, iris.index, iris.clear_diameter_mm  # open: it blocks nothing
('aperture', 0, None)
>>> bench.set_aperture(iris.index, diameter_mm=4.0).clear_diameter_mm
4.0
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from raycrafter.core.state import plain_reference

if TYPE_CHECKING:
    from raycrafter.api import ElementInfo


def _sizes(
    diameter_mm: float | None, width_mm: float | None, height_mm: float | None
) -> dict[str, float]:
    """The sizes that were given, in plain Python."""
    sizes = {"diameter_mm": diameter_mm, "width_mm": width_mm, "height_mm": height_mm}
    return {name: float(value) for name, value in sizes.items() if value is not None}


class ApertureMethods:
    """Adding and sizing apertures, for ``Bench`` to inherit.

    Every method goes through ``Bench._call``, so it works the same on a headless bench and
    on one connected to a RayCrafter window.
    """

    if TYPE_CHECKING:  # provided by Bench

        def _call(self, tool_name: str, **arguments) -> dict: ...

        @property
        def elements(self) -> list[ElementInfo]: ...

        def element(self, element: int | str) -> ElementInfo: ...

    def add_aperture(
        self,
        front_z_mm: float | None = None,
        diameter_mm: float | None = None,
        width_mm: float | None = None,
        height_mm: float | None = None,
    ) -> ElementInfo:
        """Put a variable aperture on the bench and return its snapshot.

        Parameters
        ----------
        front_z_mm : float, optional
            Where it goes: into the free position nearest this z, which unlike a lens may be
            inside a locked gap or an assembly. Without it, just behind the last element.
        diameter_mm : float, optional
            The diameter it blocks rays outside of (0 is closed). With no size the aperture is
            open: it follows the rays and blocks none.
        width_mm, height_mm : float, optional
            Of a rectangular aperture, along x and y, centred on the axis: given instead of a
            diameter.

        Example
        -------
        >>> bench = Bench()
        >>> bench.add_aperture(diameter_mm=2.0).front_z_mm > bench.elements[0].back_z_mm
        True
        >>> slit = bench.add_aperture(width_mm=6.0, height_mm=2.0)
        >>> slit.shape, slit.width_mm, slit.height_mm
        ('rectangle', 6.0, 2.0)
        """
        arguments = _sizes(diameter_mm, width_mm, height_mm)
        if front_z_mm is not None:
            arguments["front_z_mm"] = float(front_z_mm)
        result = self._call("add_aperture", **arguments)
        return self.elements[result["new_element_index"]]

    def set_aperture(
        self,
        element: int | str,
        diameter_mm: float | None = None,
        width_mm: float | None = None,
        height_mm: float | None = None,
    ) -> ElementInfo:
        """Set an aperture's size, or open it (no size given), and return it.

        ``diameter_mm`` makes it round (0 is closed); ``width_mm`` and ``height_mm`` make it a
        rectangle (one of them is enough if it is one already).

        Raises
        ------
        ValueError
            If the element is not an aperture, a size is not allowed, both kinds of size are
            given, or it is the aperture stop, which has to be round.

        Example
        -------
        >>> bench = Bench()
        >>> index = bench.add_aperture(diameter_mm=2.0).index
        >>> bench.set_aperture(index).clear_diameter_mm is None
        True
        """
        sizes = _sizes(diameter_mm, width_mm, height_mm)
        self._call("set_aperture", element=plain_reference(element), **sizes)
        return self.element(element)
