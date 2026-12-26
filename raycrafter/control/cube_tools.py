"""The agent tools for beam splitter cubes (#592).

``DesignTools`` (``raycrafter.control.tools``) inherits these. They are kept apart from that module
to keep it a manageable size. The rules are those of ``raycrafter.core.beam_splitter_cube``, and a
refused request raises its ``ValueError``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from raycrafter.core import windows
from raycrafter.core.beam_splitter_cube import side_deg as side_of
from raycrafter.core.materials import resolve_material
from raycrafter.core.model import OpticalModel
from raycrafter.core.state import AnyElement, PlacedLens


def cube_properties(element: AnyElement) -> dict | None:
    """What makes an element a beam splitter cube, for ``get_design``; None for any other."""
    if not isinstance(element, PlacedLens) or element.cube is None:
        return None
    return {
        "size_mm": element.thickness,
        "side_deg": side_of(element.cube),
        "turns": element.cube.turns,
        "turns_back": element.cube.turns_back,
    }


def _settings(
    size_mm: float | None,
    material: str | None,
    coating: str | None,
    side_deg: float | None,
    turns: bool | None,
    turns_back: bool | None,
) -> dict:
    """The settings that were given, as ``OpticalModel.make_cube`` takes them."""
    settings = {
        "size_mm": size_mm,
        "material": resolve_material(material, None, None, None),
        "coating": None if coating is None else windows.named_coating(coating),
        "side_deg": side_deg,
        "turns": turns,
        "turns_back": turns_back,
    }
    return {name: value for name, value in settings.items() if value is not None}


class CubeTools:
    """Adding and changing beam splitter cubes, for ``DesignTools`` to inherit."""

    model: OpticalModel

    if TYPE_CHECKING:  # provided by DesignTools

        def get_design(self) -> dict: ...

        def _element_index(self, element: int | str) -> int: ...

        def _place(self, new_element, front_z_mm: float, no_room_message: str) -> dict: ...

        def _append(self, new_element) -> dict: ...

    def add_beam_splitter_cube(
        self,
        front_z_mm: float | None = None,
        size_mm: float | None = None,
        material: str | None = None,
        coating: str | None = None,
        side_deg: float | None = None,
        turns: bool | None = None,
        turns_back: bool | None = None,
    ) -> dict:
        """Put a beam splitter cube on the bench: a cube of glass with a 45-degree diagonal that
        lets the light straight through or turns it out of one of its sides.

        You choose which: ``turns`` for the light going in (default false: straight through),
        ``turns_back`` for light a mirror sends back through it (default true: out of the side; see
        ``send_light_back``). ``side_deg`` is the side the turned light leaves by, in the axes
        across the light: 0 (+x), 90 (+y, up in the side view, the default), 180 (-x) or 270 (-y);
        it is that of the light going in if that is turned, else of the light coming back. A
        cube that does not do the same on both passes is where the way back ends: parts behind
        it stand at the cube's side, out of the light going in.

        ``size_mm`` (25.4 by default) is the length of its edges, ``material`` its glass (N-BK7 by
        default; N-SF1 is the other common one; ``list_window_options``) and ``coating`` that of
        the outer faces ("Uncoated" by default). With no ``front_z_mm`` it goes just after the last
        element; otherwise into the free position nearest that z.

        Only the geometry is modelled: not how the diagonal shares the light, nor polarisation.
        ``get_design`` lists a cube as a window with its ``beam_splitter_cube`` settings. The
        result includes ``new_element_index``.
        """
        settings = _settings(size_mm, material, coating, side_deg, turns, turns_back)
        new_cube = self.model.make_cube(**settings)
        if front_z_mm is None:
            return self._append(new_cube)
        return self._place(new_cube, front_z_mm, "A beam splitter cube does not fit anywhere")

    def set_beam_splitter_cube(
        self,
        element: int | str,
        size_mm: float | None = None,
        material: str | None = None,
        coating: str | None = None,
        side_deg: float | None = None,
        turns: bool | None = None,
        turns_back: bool | None = None,
    ) -> dict:
        """Change a beam splitter cube's size, glass or coating, or which way the light goes in
        it; null keeps a setting.

        ``element`` is the cube's index or id; the settings are those of
        ``add_beam_splitter_cube``. Asked of the cube on the way back of a return pass, ``turns``
        is for the light coming back and ``turns_back`` for the light going in. It keeps its
        place as a window does (``set_window``), and is refused if it would overlap a neighbour.
        """
        settings = _settings(size_mm, material, coating, side_deg, turns, turns_back)
        self.model.set_cube(self._element_index(element), **settings)
        return self.get_design()
