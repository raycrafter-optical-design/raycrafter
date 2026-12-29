"""The ``Bench`` methods for catalogue wave plates, polarisers and beam splitter cubes (#592).

``Bench`` (``raycrafter.api``) inherits these. The rules are those of
``raycrafter.core.polarisation_parts``.

>>> from raycrafter import Bench
>>> bench = Bench(empty=True)
>>> [plate] = bench.add_polarisation_part("WPMQ05M-633", axis_deg=30.0)
>>> plate.polarisation_plate["waves"]
14.25
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from raycrafter.lenscatalog.polarisation_parts import PolarisationPart, search_polarisation_parts

if TYPE_CHECKING:
    from raycrafter.api import ElementInfo


class PolarisationPartMethods:
    """Finding and placing these parts, for ``Bench`` to inherit."""

    if TYPE_CHECKING:  # provided by Bench

        def _call(self, tool_name: str, **arguments) -> dict: ...

        @property
        def elements(self) -> list[ElementInfo]: ...

    def find_polarisation_parts(
        self, text: str = "", wavelength_nm: float | None = None, kind: str | None = None
    ) -> list[PolarisationPart]:
        """The catalogue's wave plates, polarisers and beam splitter cubes that fit.

        Parameters
        ----------
        text : str
            Words that must all be in the part number, family or description.
        wavelength_nm : float, optional
            Keep the parts made for this wavelength.
        kind : str, optional
            "half_wave_plate", "quarter_wave_plate", "linear_polariser" or "cube".
        """
        wavelengths_nm = () if wavelength_nm is None else (float(wavelength_nm),)
        return search_polarisation_parts(text, wavelengths_nm, kind)

    def add_polarisation_part(
        self,
        part_number: str,
        front_z_mm: float | None = None,
        axis_deg: float | None = None,
        side_deg: float | None = None,
        turns: bool | None = None,
        turns_back: bool | None = None,
    ) -> list[ElementInfo]:
        """Put a catalogue part on the bench and return its snapshot: one element, or the plate and
        the cube of a variable beam splitter.

        Parameters
        ----------
        part_number : str
            Thorlabs' number, e.g. "WPH10M-633", "CCM1-PBS251/M", "GL10-B" or "VA5-633".
        front_z_mm : float, optional
            Where its front face goes; just after the last element by default.
        axis_deg : float, optional
            Of a plate (``add_polarisation_plate``); 45 by default.
        side_deg, turns, turns_back : float, bool, bool, optional
            Which way the light goes in a cube (``add_beam_splitter_cube``).

        Raises
        ------
        ValueError
            If there is no such part, it does not have a setting given, or it fits nowhere.
        """
        numbers = {"front_z_mm": front_z_mm, "axis_deg": axis_deg, "side_deg": side_deg}
        ways = {"turns": turns, "turns_back": turns_back}
        settings: dict = {name: float(each) for name, each in numbers.items() if each is not None}
        settings |= {name: bool(each) for name, each in ways.items() if each is not None}
        result = self._call("add_polarisation_part", part_number=str(part_number), **settings)
        return [self.elements[index] for index in result["new_element_indices"]]
