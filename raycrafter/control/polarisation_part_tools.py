"""The agent tools for catalogue wave plates, polarisers and beam splitter cubes (#592).

``DesignTools`` (``raycrafter.control.tools``) inherits these. The rules are those of
``raycrafter.core.polarisation_parts``, and a refused request raises its ``ValueError``.
"""

from __future__ import annotations

from dataclasses import asdict
from typing import TYPE_CHECKING

from raycrafter.control.medium_tools import says_where_medium_ends
from raycrafter.core.model import OpticalModel
from raycrafter.lenscatalog.polarisation_parts import (
    PART_KINDS,
    PolarisationPart,
    kind_of,
    search_polarisation_parts,
)

MAX_PARTS = 40


def _summary(part: PolarisationPart) -> dict:
    """What an agent needs to choose a part."""

    def figures(data) -> dict | None:
        return None if data is None else asdict(data)

    return {
        "part_number": part.part_number,
        "has_metric_version": part.has_metric,
        "vendor": part.vendor,
        "kind": kind_of(part),
        "family": part.family,
        "description": part.description,
        "wavelengths_nm": list(part.wavelengths_nm),
        "plate": figures(part.plate),
        "cube": figures(part.cube),
    }


class PolarisationPartTools:
    """Finding and placing these parts, for ``DesignTools`` to inherit."""

    model: OpticalModel

    if TYPE_CHECKING:  # provided by DesignTools

        def get_design(self) -> dict: ...

    def search_polarisation_parts(
        self,
        text: str = "",
        wavelength_nm: float | None = None,
        kind: str | None = None,
        limit: int = MAX_PARTS,
    ) -> dict:
        """Find wave plates, polarisers and beam splitter cubes to buy (Thorlabs), for
        ``add_polarisation_part``. They are not among the lenses of ``search_lenses``.

        ``text``: words that must all be in the part number, family or description, e.g. "PBS25",
        "Glan", "achromatic", "cage", "variable", "50:50". ``wavelength_nm`` keeps the parts made for that
        wavelength. ``kind`` is "half_wave_plate", "quarter_wave_plate", "linear_polariser" or "cube"
        (which includes variable beam splitters: a half-wave plate to turn, in front of a cube).
        Each part has its maker's figures: ``plate`` (``waves``: its whole retardance at the design
        wavelength, so 14.25 is a multi-order plate, which drifts fast with wavelength;
        ``achromatic`` ones keep theirs over ``wavelengths_nm``) and ``cube`` (Tp, Rs and Ts as
        shares; ``is_split``: a non-polarising one, which shares p and s alike). ``found`` is how
        many there are, ``parts`` the first ``limit``.
        """
        if kind is not None and kind not in PART_KINDS:
            raise ValueError(f"{kind!r} is not a kind of part: choose from {', '.join(PART_KINDS)}")
        wavelengths_nm = () if wavelength_nm is None else (wavelength_nm,)
        parts = search_polarisation_parts(text, wavelengths_nm, kind)
        return {"found": len(parts), "parts": [_summary(part) for part in parts[: max(limit, 0)]]}

    @says_where_medium_ends
    def add_polarisation_part(
        self,
        part_number: str,
        front_z_mm: float | None = None,
        axis_deg: float | None = None,
        side_deg: float | None = None,
        turns: bool | None = None,
        turns_back: bool | None = None,
    ) -> dict:
        """Put a catalogue wave plate, polariser or beam splitter cube on the bench, with its maker's
        figures (``search_polarisation_parts``).

        ``axis_deg`` (45 by default) is a plate's, as in ``add_polarisation_plate``; ``side_deg``,
        ``turns`` and ``turns_back`` say which way the light goes in a cube, as in
        ``add_beam_splitter_cube``. These are all that can be set of it later too
        (``set_polarisation_plate``, ``set_beam_splitter_cube``): the rest is the maker's. With no
        ``front_z_mm`` it goes just after the last element, otherwise into the free position nearest
        that z. A variable beam splitter is two elements in one assembly: turn its plate to set
        how the light is shared. The result includes ``new_element_indices``.
        """
        settings = {
            "axis_deg": axis_deg,
            "side_deg": side_deg,
            "turns": turns,
            "turns_back": turns_back,
        }
        new_indices = self.model.add_polarisation_part(
            part_number,
            front_z_mm,
            {name: value for name, value in settings.items() if value is not None},
        )
        return {**self.get_design(), "new_element_indices": new_indices}
