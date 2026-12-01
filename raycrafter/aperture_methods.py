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
        self, front_z_mm: float | None = None, diameter_mm: float | None = None
    ) -> ElementInfo:
        """Put a variable aperture on the bench and return its snapshot.

        Parameters
        ----------
        front_z_mm : float, optional
            Where it goes: into the free position nearest this z, which unlike a lens may be
            inside a locked gap or an assembly. Without it, just behind the last element.
        diameter_mm : float, optional
            The diameter it blocks rays outside of (0 is closed). Without it the aperture is
            open: it follows the rays and blocks none.

        Example
        -------
        >>> bench = Bench()
        >>> bench.add_aperture(diameter_mm=2.0).front_z_mm > bench.elements[0].back_z_mm
        True
        """
        arguments = {}
        if front_z_mm is not None:
            arguments["front_z_mm"] = float(front_z_mm)
        if diameter_mm is not None:
            arguments["diameter_mm"] = float(diameter_mm)
        result = self._call("add_aperture", **arguments)
        return self.elements[result["new_element_index"]]

    def set_aperture(self, element: int | str, diameter_mm: float | None = None) -> ElementInfo:
        """Set an aperture's diameter (0 is closed), or open it (None), and return it.

        Raises
        ------
        ValueError
            If the element is not an aperture, or the diameter is negative.

        Example
        -------
        >>> bench = Bench()
        >>> index = bench.add_aperture(diameter_mm=2.0).index
        >>> bench.set_aperture(index).clear_diameter_mm is None
        True
        """
        diameter = None if diameter_mm is None else float(diameter_mm)
        self._call("set_aperture", element=plain_reference(element), diameter_mm=diameter)
        return self.element(element)
