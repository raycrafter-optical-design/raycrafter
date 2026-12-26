"""The ``Bench`` methods for beam splitter cubes (#592).

``Bench`` (``raycrafter.api``) inherits these, so a script calls them on a bench. A cube is a square
window with a 45-degree diagonal, so what moves, locks and deletes a window works on it too. The
rules are those of ``raycrafter.core.beam_splitter_cube``.

>>> from raycrafter import Bench
>>> bench = Bench(empty=True)
>>> cube = bench.add_beam_splitter_cube(size_mm=20.0, material="N-SF1")
>>> cube.beam_splitter_cube["side_deg"], cube.beam_splitter_cube["turns_back"]
(90.0, True)
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from raycrafter.core.state import plain_reference

if TYPE_CHECKING:
    from raycrafter.api import ElementInfo


def _settings(
    size_mm: float | None,
    material: str | None,
    coating: str | None,
    side_deg: float | None,
    turns: bool | None,
    turns_back: bool | None,
    kind: str | None,
    **numbers: float | None,
) -> dict:
    """The settings that were given, in plain Python (None means leave as it is)."""
    settings: dict = {
        "size_mm": None if size_mm is None else float(size_mm),
        "material": None if material is None else str(material),
        "coating": None if coating is None else str(coating),
        "side_deg": None if side_deg is None else float(side_deg),
        "turns": None if turns is None else bool(turns),
        "turns_back": None if turns_back is None else bool(turns_back),
        "kind": None if kind is None else str(kind),
        **{name: None if value is None else float(value) for name, value in numbers.items()},
    }
    return {name: value for name, value in settings.items() if value is not None}


class CubeMethods:
    """Adding and setting beam splitter cubes, for ``Bench`` to inherit.

    Every method goes through ``Bench._call``, so it works the same on a headless bench and
    on one connected to a RayCrafter window.
    """

    if TYPE_CHECKING:  # provided by Bench

        def _call(self, tool_name: str, **arguments) -> dict: ...

        @property
        def elements(self) -> list[ElementInfo]: ...

        def element(self, element: int | str) -> ElementInfo: ...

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
    ) -> ElementInfo:
        """Put a beam splitter cube on the bench and return its snapshot.

        It goes just after the last element, or, with ``front_z_mm``, into the free position
        nearest that z.

        Parameters
        ----------
        front_z_mm : float, optional
            Where its front face goes, along the light.
        size_mm : float, optional
            The length of its edges; 25.4 by default.
        material, coating : str, optional
            Its glass ("N-BK7" by default; "N-SF1" is the other common one) and the coating of its
            outer faces ("Uncoated"), as a window's (``add_window``).
        side_deg : float, optional
            The side the turned light leaves by: 0 (+x), 90 (+y, up in the side view, the
            default), 180 (-x) or 270 (-y). Of the light going in if that is turned, else of the
            light coming back.
        turns : bool, optional
            True for a diagonal that turns the light going in; False (the default) if it goes
            straight through.
        turns_back : bool, optional
            The same for light a mirror sends back (``send_light_back``); True by default. A cube
            that does not do the same on both passes is where the way back ends, and parts behind
            it stand at its side.
        kind : str, optional
            How the diagonal shares the light: "split" (the default) or "polarising".
        turned_share : float, optional
            Of a split: the share of the light turned, 0 to 1; 0.5 by default.
        p_transmitted, s_turned : float, optional
            Of a polarising cube: the share of p light (its field along the side it turns to) let
            straight on, Tp, and of s light turned, Rs; 0.95 and 0.995 by default, 1 and 1 for a
            perfect one. What is not let through is turned (``polarisation`` says how much).
        extinction_straight, extinction_turned : float, optional
            Instead of those two: the maker's extinction ratios Tp:Ts and Rs:Rp, e.g. 1000 and 20.

        Raises
        ------
        ValueError
            If a setting is not allowed, or the cube fits nowhere.

        Example
        -------
        >>> bench = Bench(empty=True)
        >>> cube = bench.add_beam_splitter_cube(front_z_mm=50.0)
        >>> mirror = bench.add_mirror(z_mm=120.0, incidence_deg=0.0, diameter_mm=25.4)
        >>> _ = bench.send_light_back(mirror.index)
        >>> [element.beam_splitter_cube["turns"] for element in bench.elements[::2]]
        [False, True]
        """
        settings = _settings(
            size_mm,
            material,
            coating,
            side_deg,
            turns,
            turns_back,
            kind,
            turned_share=turned_share,
            p_transmitted=p_transmitted,
            s_turned=s_turned,
            extinction_straight=extinction_straight,
            extinction_turned=extinction_turned,
        )
        if front_z_mm is not None:
            settings["front_z_mm"] = float(front_z_mm)
        result = self._call("add_beam_splitter_cube", **settings)
        return self.elements[result["new_element_index"]]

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
    ) -> ElementInfo:
        """Change a cube, or which way the light goes in it, and return its snapshot.

        The settings left out (None) stay as they are; they are described in
        ``add_beam_splitter_cube``. Asked of the cube on the way back, ``turns`` is for the light
        coming back. It keeps its place as a window does (``set_window``).

        Raises
        ------
        ValueError
            If the element is not a cube, a setting is not allowed, or it would overlap a
            neighbour. Nothing changes then.

        Example
        -------
        >>> bench = Bench(empty=True)
        >>> index = bench.add_beam_splitter_cube().index
        >>> bench.set_beam_splitter_cube(index, side_deg=270.0).beam_splitter_cube["side_deg"]
        270.0
        """
        settings = _settings(
            size_mm,
            material,
            coating,
            side_deg,
            turns,
            turns_back,
            kind,
            turned_share=turned_share,
            p_transmitted=p_transmitted,
            s_turned=s_turned,
            extinction_straight=extinction_straight,
            extinction_turned=extinction_turned,
        )
        self._call("set_beam_splitter_cube", element=plain_reference(element), **settings)
        return self.element(element)
