"""Glasses used at a wavelength where Zemax refuses them, and what a ZMX file has instead.

A catalogue gives each glass a dispersion formula and the wavelengths it holds for. RayCrafter
(through Optiland) carries the formula on beyond them; Zemax stops with "Wavelength ... is not
within valid range of dispersion formula". Such a glass is therefore written as a model glass that
has RayCrafter's index at the design's wavelengths (``zmx_media.named_model_glasses``), with its
name in the surface's comment, by which the import takes the glass itself again. A glass used
only within its limits is written by name, as ever.

The limits are those of Zemax's own catalogues. RayCrafter's data have the same ones, but for the
glasses in ``RANGES_FILE`` (``scripts/make_zemax_glass_ranges.py``): most of Ohara's, which Zemax
takes from 365 or 405 nm on, and a few that it takes further into the infrared (LF7).

It has no Qt code.
"""

from __future__ import annotations

import functools
import json
from collections.abc import Iterable
from pathlib import Path

from raycrafter.core.glass_catalogues import find_glass, formula_range_um
from raycrafter.core.optic_builder import glass

RANGES_FILE = Path(__file__).parent / "material_data" / "zemax_glass_ranges.json"
_ROUNDING_UM = 1e-9  # a wavelength in nm over 1000 may miss a limit it is exactly on by this


@functools.cache
def _other_ranges_um() -> dict[str, dict[str, list[float]]]:
    """Zemax's limits (um) where RayCrafter's data have others, by catalogue and glass."""
    return json.loads(RANGES_FILE.read_text(encoding="utf-8"))


@functools.cache
def zemax_range_um(material: str) -> tuple[float, float] | None:
    """The wavelengths (um) at which Zemax traces a catalogue glass; None for a material that is no
    catalogue's (air, a model glass) or whose data give no limits."""
    entry = find_glass(material)
    if entry is None:
        return None
    limits = _other_ranges_um().get(entry.catalogue, {}).get(entry.name.upper())
    return formula_range_um(glass(material)) if limits is None else (limits[0], limits[1])


def refused_wavelengths_um(material: str, wavelengths_um: Iterable[float]) -> list[float]:
    """Those of the wavelengths (um) at which Zemax would refuse the material, in order."""
    limits = zemax_range_um(material)
    if limits is None:
        return []
    low, high = limits[0] - _ROUNDING_UM, limits[1] + _ROUNDING_UM
    return sorted({value for value in wavelengths_um if not low <= value <= high})
