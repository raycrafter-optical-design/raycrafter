"""The ``Bench`` methods for catalogue scanners (#451): list them and place one.

``Bench`` (``raycrafter.api``) inherits these. A scanner is a scanning fold mirror whose face
and largest angle are a real part's (``raycrafter.core.scanner_parts``); a close-coupled pair is
two mirrors in a locked assembly. Their scan is set with ``Bench.set_mirror_scan``.

>>> from raycrafter import Bench
>>> bench = Bench(empty=True)
>>> [scanner["part_number"] for scanner in bench.list_scanners("scannermax")][:2]
['Saturn 1B-3mm', 'Saturn 5B-5mm']
>>> fast, slow = bench.add_scanner("GVS002", z_mm=50.0)
>>> fast.label, slow.label
('GVS002 fast', 'GVS002 slow')
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from raycrafter.api import ElementInfo


class ScannerMethods:
    """Listing and placing catalogue scanners, for ``Bench`` to inherit."""

    if TYPE_CHECKING:  # provided by Bench

        def _call(self, tool_name: str, **arguments) -> dict: ...

        @property
        def elements(self) -> list[ElementInfo]: ...

    def list_scanners(self, maker: str | None = None) -> list[dict]:
        """The catalogue scanners ``add_scanner`` can place (galvos, close-coupled pairs and
        resonant scanners), each a dict.

        Parameters
        ----------
        maker : str, optional
            Keep the parts whose maker contains this text (case ignored).

        Returns
        -------
        list of dict
            Each has ``part_number``, ``maker``, ``description``, ``kind`` ("galvo" or
            "resonant"), ``is_pair``, ``mirrors`` (in beam order: ``shape``, ``width_mm``,
            ``length_mm``, ``max_optical_angle_deg`` each way, ``pivot_depth_mm``),
            ``rated_beam_diameter_mm`` (None where the maker gives none),
            ``default_light_to`` and ``notes``; a pair has ``face_spacing_mm``, a resonant
            scanner ``resonant_frequency_hz``.
        """
        return self._call("list_scanners", **({} if maker is None else {"maker": maker}))[
            "scanners"
        ]

    def add_scanner(
        self,
        part_number: str,
        z_mm: float | None = None,
        light_to: str | None = None,
        mirror_index: int | None = None,
    ) -> list[ElementInfo]:
        """Put a catalogue scanner on the bench; return its mirrors' snapshots (two for a pair).

        A scanner is a scanning fold mirror (``set_mirror_scan``) with the part's real face and
        largest angle (start: 5 degrees optical each way, 3 angles, never above the part's
        maximum). A close-coupled pair is two mirrors in a locked assembly named after the part,
        "<part> fast" then "<part> slow". The design stays straight (``add_mirror``). The part's
        plates and a pair's second turn are fixed hardware.

        Parameters
        ----------
        part_number : str
            One of ``list_scanners``, e.g. "GVS002".
        z_mm : float, optional
            Where the axis meets the first mirror's face, along the light; it goes where it
            fits and nothing moves. Without it, just behind the last element.
        light_to : str, optional
            "+y", "-y", "+x" or "-x" (the window's "Orientation"): where the first mirror sends
            the light, in the axes in front of it (+y is up in the side view); the whole unit
            turns with it. A single galvo scans in the plane it turns the light in. By default
            a single scanner sends the light to "+y" (scanning in the side view's plane) and a
            pair to "+x" (not turned).
        mirror_index : int, optional
            Place only this mirror (0 or 1) of a pair, as a single scanner.

        Raises
        ------
        ValueError
            For an unknown part, another ``light_to``, a mirror the part has not, a design that
            cannot scan (object points, a light guide), or no room.

        Notes
        -----
        A scanner placed in front of every lens and curved mirror makes the beams as wide as
        it passes, as the window does: set them back with ``set_all_fields`` if needed.

        Example
        -------
        >>> bench = Bench(empty=True)
        >>> [mirror.label for mirror in bench.add_scanner("GVS001", light_to="+x")]
        ['GVS001']
        """
        arguments: dict = {"part_number": str(part_number)}
        if light_to is not None:
            arguments["light_to"] = str(light_to)
        if mirror_index is not None:
            arguments["mirror_index"] = int(mirror_index)
        if z_mm is None:
            result = self._call("add_scanner", **arguments)
        else:
            result = self._call("insert_scanner", z_mm=float(z_mm), **arguments)
        return [self.elements[index] for index in result["new_element_indices"]]

    def insert_scanner(
        self,
        part_number: str,
        z_mm: float,
        light_to: str | None = None,
        mirror_index: int | None = None,
    ) -> list[ElementInfo]:
        """Put a catalogue scanner where its first face meets the axis at ``z_mm``; as
        ``add_scanner(part_number, z_mm=...)``, which see."""
        return self.add_scanner(part_number, z_mm, light_to, mirror_index)

    def set_fast_scanner(self, element: int | str | None = None) -> None:
        """Choose which scanning mirror is the design's fast axis, the one sweeps and plots
        "against scan angle" turn; ``None`` goes back to the automatic choice (a resonant
        scanner, the first mirror of a close-coupled pair, a much smaller galvo, else the first
        on the path).

        Parameters
        ----------
        element : int or str, optional
            The scanning mirror's index or id.

        Example
        -------
        >>> bench = Bench(empty=True)
        >>> fast, slow = bench.add_scanner("GVS002")
        >>> bench.set_fast_scanner(slow.index)
        """
        if element is None:
            self._call("set_fast_scanner")
        else:
            self._call("set_fast_scanner", element=element)
