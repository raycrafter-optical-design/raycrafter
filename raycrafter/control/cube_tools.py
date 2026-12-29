"""The agent tools for beam splitter cubes (#592).

``DesignTools`` (``raycrafter.control.tools``) inherits these. They are kept apart from that module
to keep it a manageable size. The rules are those of ``raycrafter.core.beam_splitter_cube``, and a
refused request raises its ``ValueError``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from raycrafter.control.medium_tools import says_where_medium_ends
from raycrafter.core import windows
from raycrafter.core.beam_splitter_cube import shares_from_extinction, sharing_of
from raycrafter.core.beam_splitter_cube import side_deg as side_of
from raycrafter.core.materials import resolve_material
from raycrafter.core.model import OpticalModel
from raycrafter.core.state import AnyElement, CubeKind, PlacedLens


def cube_properties(element: AnyElement) -> dict | None:
    """What makes an element a beam splitter cube, for ``get_design``; None for any other."""
    if not isinstance(element, PlacedLens) or element.cube is None:
        return None
    return {
        "size_mm": element.thickness,
        "side_deg": side_of(element.cube),
        "turns": element.cube.turns,
        "turns_back": element.cube.turns_back,
        **sharing_of(element.cube),
        "kind": str(element.cube.kind),
        # Of a catalogue cube; null for all the rest of the light
        "p_turned": element.cube.p_turned,
        "s_transmitted": element.cube.s_transmitted,
        "straight_share": element.cube.straight_share,
    }


def _sharing_settings(
    kind: str | None,
    turned_share: float | None,
    p_transmitted: float | None,
    s_turned: float | None,
    extinction_straight: float | None,
    extinction_turned: float | None,
) -> dict:
    """How the diagonal shares the light, as ``make_cube`` takes it. A share says which kind of cube
    is meant, if ``kind`` does not.

    Raises
    ------
    ValueError
        If the settings given do not go together.
    """
    ratios = (extinction_straight, extinction_turned)
    if any(ratio is not None for ratio in ratios):
        if extinction_straight is None or extinction_turned is None:
            raise ValueError(
                "Give both extinction ratios, of the light straight on and of that turned"
            )
        if p_transmitted is not None or s_turned is not None:
            raise ValueError(
                "Give p_transmitted and s_turned, or the two extinction ratios, not both"
            )
        p_transmitted, s_turned = shares_from_extinction(extinction_straight, extinction_turned)
    polarising = p_transmitted is not None or s_turned is not None
    if polarising and turned_share is not None:
        raise ValueError(
            "A cube is a split (turned_share) or polarising (p_transmitted, s_turned), not both"
        )
    meant = CubeKind.POLARISING if polarising else None if turned_share is None else CubeKind.SPLIT
    if kind is None:
        kind = meant
    elif meant is not None and kind != meant:
        raise ValueError(f"The shares given are those of a {meant} cube, not of a {kind} one")
    return {
        "kind": kind,
        "turned_share": turned_share,
        "p_transmitted": p_transmitted,
        "s_turned": s_turned,
    }


def _settings(
    size_mm: float | None,
    material: str | None,
    coating: str | None,
    side_deg: float | None,
    turns: bool | None,
    turns_back: bool | None,
    **sharing: str | float | None,
) -> dict:
    """The settings that were given, as ``OpticalModel.make_cube`` takes them."""
    settings = {
        "size_mm": size_mm,
        "material": resolve_material(material, None, None, None),
        "coating": None if coating is None else windows.named_coating(coating),
        "side_deg": side_deg,
        "turns": turns,
        "turns_back": turns_back,
        **_sharing_settings(**sharing),  # type: ignore[arg-type]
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

    @says_where_medium_ends
    def add_beam_splitter_cube(
        self,
        front_z_mm: float | None = None,
        size_mm: float | None = None,
        material: str | None = None,
        coating: str | None = None,
        side_deg: float | None = None,
        turns: bool | None = None,
        turns_back: bool | None = None,
        kind: str | None = None,
        turned_share: float | None = None,
        p_transmitted: float | None = None,
        s_turned: float | None = None,
        extinction_straight: float | None = None,
        extinction_turned: float | None = None,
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
        default; N-SF1 is the other common one, SILICA is offered too) and ``coating`` that of
        the outer faces ("Uncoated" by default). With no ``front_z_mm`` it goes just after the last
        element; otherwise into the free position nearest that z.

        ``kind`` is how the diagonal shares the light. "split" (the default) turns the share
        ``turned_share`` (0.5) of all light. "polarising" lets p light (its field along the side it
        turns to) straight on, the share ``p_transmitted`` (Tp, 0.95), and turns s light (across
        it), the share ``s_turned`` (Rs, 0.995); 1 and 1 is a perfect one. Or give the maker's
        extinction ratios, ``extinction_straight`` (Tp:Ts) and ``extinction_turned`` (Rs:Rp). What is not
        let through is turned. ``get_polarisation`` says how much light goes which way.
        ``get_design`` lists a cube as a window with its ``beam_splitter_cube`` settings. The
        result includes ``new_element_index``.
        """
        settings = _settings(
            size_mm,
            material,
            coating,
            side_deg,
            turns,
            turns_back,
            kind=kind,
            turned_share=turned_share,
            p_transmitted=p_transmitted,
            s_turned=s_turned,
            extinction_straight=extinction_straight,
            extinction_turned=extinction_turned,
        )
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
        kind: str | None = None,
        turned_share: float | None = None,
        p_transmitted: float | None = None,
        s_turned: float | None = None,
        extinction_straight: float | None = None,
        extinction_turned: float | None = None,
    ) -> dict:
        """Change a beam splitter cube's size, glass or coating, which way the light goes in
        it or how it shares it; null keeps a setting.

        ``element`` is the cube's index or id; the settings are those of
        ``add_beam_splitter_cube``. Asked of the cube on the way back of a return pass, ``turns``
        is for the light coming back and ``turns_back`` for the light going in. It keeps its
        place as a window does (``set_window``), and is refused if it would overlap a neighbour.
        """
        settings = _settings(
            size_mm,
            material,
            coating,
            side_deg,
            turns,
            turns_back,
            kind=kind,
            turned_share=turned_share,
            p_transmitted=p_transmitted,
            s_turned=s_turned,
            extinction_straight=extinction_straight,
            extinction_turned=extinction_turned,
        )
        self.model.set_cube(self._element_index(element), **settings)
        return self.get_design()
