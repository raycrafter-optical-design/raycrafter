"""The ``Bench`` methods for glass windows: flat plates with a material and coating (#185).

``Bench`` (``raycrafter.api``) inherits these, so a script calls them on a bench. A window is
a lens with two flat, parallel faces, so the methods for moving, deleting, gaps, locks and
assemblies work on it too. Its ``ElementInfo`` has ``is_window`` true, ``clear_diameter_mm``
and ``thickness_mm`` for its size (``width_mm`` and ``height_mm`` of a rectangular one), and
``window_material`` and ``window_coating``. The rules
and limits are those of ``raycrafter.core.windows``.

>>> from raycrafter import Bench
>>> bench = Bench(empty=True)
>>> window = bench.add_window(thickness_mm=5.0, material="diamond")
>>> window.is_window, window.window_material, window.clear_diameter_mm
(True, 'DIAMOND', 25.4)
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from raycrafter.core.state import plain_reference
from raycrafter.material_info import MaterialInfo

if TYPE_CHECKING:
    from raycrafter.api import ElementInfo


def _settings(
    diameter_mm: float | None,
    thickness_mm: float | None,
    material: str | None,
    coating: str | None,
    refractive_index: float | None,
    abbe_number: float | None,
    line: str | None,
    width_mm: float | None,
    height_mm: float | None,
) -> dict:
    """The window settings that were given, in plain Python (None means leave as it is)."""
    numbers = {
        "diameter_mm": diameter_mm,
        "width_mm": width_mm,
        "height_mm": height_mm,
        "thickness_mm": thickness_mm,
        "refractive_index": refractive_index,
        "abbe_number": abbe_number,
    }
    settings: dict = {name: float(value) for name, value in numbers.items() if value is not None}
    texts = {"material": material, "coating": coating, "line": line}
    settings.update({name: str(value) for name, value in texts.items() if value is not None})
    return settings


class WindowMethods:
    """Adding, setting and listing glass windows, for ``Bench`` to inherit.

    Every method goes through ``Bench._call``, so it works the same on a headless bench and
    on one connected to a RayCrafter window.
    """

    if TYPE_CHECKING:  # provided by Bench

        def _call(self, tool_name: str, **arguments) -> dict: ...

        @property
        def elements(self) -> list[ElementInfo]: ...

        def element(self, element: int | str) -> ElementInfo: ...

    def add_window(
        self,
        front_z_mm: float | None = None,
        diameter_mm: float | None = None,
        thickness_mm: float | None = None,
        material: str | None = None,
        coating: str | None = None,
        refractive_index: float | None = None,
        abbe_number: float | None = None,
        line: str | None = None,
        width_mm: float | None = None,
        height_mm: float | None = None,
    ) -> ElementInfo:
        """Put a flat glass window on the bench and return its snapshot.

        It goes just after the last element, or, with ``front_z_mm``, into the free position
        nearest that z, as a lens does (check the returned ``front_z_mm``). A window never
        overlaps a neighbour.

        Parameters
        ----------
        front_z_mm : float, optional
            Where its front face goes, along the light.
        diameter_mm : float, optional
            Of the plate; 25.4 by default.
        thickness_mm : float, optional
            Between its faces; 2 by default.
        material : str, optional
            A name or label from ``window_materials`` ("N-BK7" by default); case does not
            matter. Leave it out for a custom material.
        coating : str, optional
            A name from ``window_coatings`` for the anti-reflection coating on both faces
            ("Uncoated" by default).
        refractive_index, abbe_number : float, optional
            A custom, non-absorbing material, given instead of ``material``: its index (above
            1) and Abbe number (above 0), both at ``line``.
        line : str, optional
            "d" (587.6 nm, the default) or "e" (546.1 nm): where the two numbers are given.
        width_mm, height_mm : float, optional
            Of a rectangular plate, along x and y: given instead of ``diameter_mm``.

        Raises
        ------
        ValueError
            If a setting is not allowed (a size not above 0, a material or coating not
            offered, numbers that describe no glass), or the window fits nowhere.

        Example
        -------
        >>> bench = Bench(empty=True)
        >>> window = bench.add_window(diameter_mm=10.0, refractive_index=1.45, abbe_number=60.0)
        >>> window.window_material
        'MODEL nd=1.45 Vd=60'
        >>> plate = bench.add_window(width_mm=20.0, height_mm=10.0)
        >>> plate.shape, plate.width_mm, plate.height_mm
        ('rectangle', 20.0, 10.0)
        """
        settings = _settings(
            diameter_mm,
            thickness_mm,
            material,
            coating,
            refractive_index,
            abbe_number,
            line,
            width_mm,
            height_mm,
        )
        if front_z_mm is not None:
            settings["front_z_mm"] = float(front_z_mm)
        result = self._call("add_window", **settings)
        return self.elements[result["new_element_index"]]

    def set_window(
        self,
        element: int | str,
        diameter_mm: float | None = None,
        thickness_mm: float | None = None,
        material: str | None = None,
        coating: str | None = None,
        refractive_index: float | None = None,
        abbe_number: float | None = None,
        line: str | None = None,
        width_mm: float | None = None,
        height_mm: float | None = None,
    ) -> ElementInfo:
        """Change a window's size, material or coating and return its snapshot.

        The settings left out (None) stay as they are; they are described in ``add_window``.
        ``diameter_mm`` makes the window round, ``width_mm`` and ``height_mm`` rectangular (one of
        them is enough if it is so already).
        The window keeps its place as a replaced lens does: a locked gap in front keeps its
        front face, else a locked gap behind keeps its back face; otherwise it stays centred
        where it was.

        Raises
        ------
        ValueError
            If the element is not a window, a setting is not allowed, or the new window
            would overlap a neighbour. Nothing changes then.

        Example
        -------
        >>> bench = Bench(empty=True)
        >>> index = bench.add_window(thickness_mm=2.0).index
        >>> bench.set_window(index, thickness_mm=6.0, coating="Thorlabs A").thickness_mm
        6.0
        """
        settings = _settings(
            diameter_mm,
            thickness_mm,
            material,
            coating,
            refractive_index,
            abbe_number,
            line,
            width_mm,
            height_mm,
        )
        self._call("set_window", element=plain_reference(element), **settings)
        return self.element(element)

    def window_materials(self) -> list[MaterialInfo]:
        """The materials a window may be made of, in the order offered.

        Example
        -------
        >>> [material.name for material in Bench(empty=True).window_materials()][:2]
        ['N-BK7', 'SILICA']
        """
        result = self._call("list_window_options")
        return [MaterialInfo(**material) for material in result["materials"]]

    def window_coatings(self) -> list[MaterialInfo]:
        """The coatings a window may have, "Uncoated" first (``note`` is empty).

        Example
        -------
        >>> Bench(empty=True).window_coatings()[0].name
        'Uncoated'
        """
        result = self._call("list_window_options")
        return [MaterialInfo(note="", **coating) for coating in result["coatings"]]
