"""The agent tools for glass windows (#185, #189).

``DesignTools`` (``raycrafter.control.tools``) inherits these. They are kept apart from that
module to keep it a manageable size. A window is a lens with two flat faces: the rules and
limits are those of ``raycrafter.core.windows``, and a refused request raises its
``ValueError``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from raycrafter.control.medium_tools import says_where_medium_ends
from raycrafter.core import windows
from raycrafter.core.materials import WINDOW_MATERIALS, material_label, resolve_material
from raycrafter.core.model import OpticalModel
from raycrafter.core.state import AnyElement, PlacedLens
from raycrafter.lenscatalog.catalog import UNCOATED


def window_properties(element: AnyElement) -> dict | None:
    """A window's spec as the agent sees it; None for any other element. A rectangular one has no
    diameter: its ``rectangle_mm`` is given with the lens's own (``cylinder_properties``)."""
    if not isinstance(element, PlacedLens) or element.window is None:
        return None
    spec = element.window
    return {
        "diameter_mm": 2.0 * element.semi_aperture if element.rectangle_mm is None else None,
        "thickness_mm": spec.thickness_mm,
        "material": spec.material,
        "material_label": material_label(spec.material),
        "coating": spec.coating,
    }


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
    """The window settings that were given, as ``OpticalModel.make_window`` takes them."""
    settings = {
        "diameter_mm": diameter_mm,
        "width_mm": width_mm,
        "height_mm": height_mm,
        "thickness_mm": thickness_mm,
        "material": resolve_material(material, refractive_index, abbe_number, line),
        "coating": None if coating is None else windows.named_coating(coating),
    }
    return {name: value for name, value in settings.items() if value is not None}


class WindowTools:
    """Adding, changing and listing glass windows, for ``DesignTools`` to inherit."""

    model: OpticalModel

    if TYPE_CHECKING:  # provided by DesignTools

        def get_design(self) -> dict: ...

        def _element_index(self, element: int | str) -> int: ...

        def _place(self, new_element, front_z_mm: float, no_room_message: str) -> dict: ...

        def _append(self, new_element) -> dict: ...

    @says_where_medium_ends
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
    ) -> dict:
        """Put a flat glass window (a plate with parallel faces) on the bench.

        With no ``front_z_mm`` it goes just after the last element; otherwise into the free
        position nearest that z, as a lens does (it never overlaps a neighbour). Settings
        left out (null) take the defaults: ``diameter_mm`` 25.4, ``thickness_mm`` 2,
        ``material`` N-BK7, ``coating`` Uncoated. For a rectangular plate give ``width_mm``
        (along x) and ``height_mm`` (along y) instead of ``diameter_mm``. ``list_window_options`` gives the materials
        and coatings offered; a material may be given by name or label ("Diamond"). For a
        custom material (non-absorbing) leave ``material`` out and give ``refractive_index``
        (above 1) and ``abbe_number`` (above 0) at ``line``, "d" (587.6 nm, the default) or
        "e" (546.1 nm). The coating is on both faces. A window is an element like a lens
        (``type`` "lens"): ``get_design`` marks it with ``is_window`` and gives its spec in
        ``window``. The result includes ``new_element_index``.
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
        new_window = self.model.make_window(**settings)
        if front_z_mm is None:
            return self._append(new_window)
        return self._place(new_window, front_z_mm, "A window does not fit anywhere")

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
    ) -> dict:
        """Change a window's size, thickness, material or coating; null keeps a setting.

        ``element`` is the window's index or id. The settings are those of ``add_window``,
        which see: ``diameter_mm`` makes it round, ``width_mm`` and ``height_mm`` rectangular (one
        of them is enough if it is so already). The window keeps its place as a replaced lens
        does: a locked gap in front
        keeps its front face, else a locked gap behind keeps its back face; otherwise it
        stays centred where it was. It is refused (and nothing changes) if it would overlap a
        neighbour, or if the element is not a window.
        """
        element_index = self._element_index(element)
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
        self.model.set_window(element_index, **settings)
        return self.get_design()

    def list_window_options(self) -> dict:
        """The materials and coatings a window may have.

        ``materials`` and ``coatings`` each list ``name`` (what to pass to ``add_window`` or
        ``set_window``) and ``label``; a material also has a ``note`` about its data (empty if
        none). Any other material is custom: see ``add_window``.
        """
        return {
            "materials": [
                {"name": material.name, "label": material.label, "note": material.note}
                for material in WINDOW_MATERIALS
            ],
            "coatings": [
                {"name": UNCOATED, "label": UNCOATED},
                *(
                    {"name": coating.key, "label": coating.coating}
                    for coating in windows.WINDOW_COATINGS.values()
                ),
            ],
        }
