"""The immersion of a catalogue design: the medium its object is in (#318).

A design file may put its object in a medium: a water-immersion objective's lens file has
water on its object surface (``SURF 0``). The bench drops that surface, so the medium is not
part of the placed lens. As the ZMX import does with surface 0 (``zmx_import._source_medium``):

- an immersion design put on the bench as the first element, facing the source, fills the
  source gap with its medium if that gap holds air (``fill_object_medium``, called by
  ``placement.insert_elements``, so the same undo step);
- in every other case (turned round, not first, the gap emptied or filled with something
  else) ``immersion_warnings`` says that the gap on its object side holds another medium. It
  is in ``get_summary``'s warnings and on the window's status line.

The design is found by its part number and vendor in the packaged catalogue. It has no Qt code.
"""

from __future__ import annotations

import functools
import re
from collections.abc import Sequence

from raycrafter.core.gaps import SOURCE_GAP_INDEX
from raycrafter.core.materials import AIR, material_label
from raycrafter.core.media import set_gap_medium
from raycrafter.core.prescription import model_glass_name
from raycrafter.core.state import AnyElement, OpticalState, PlacedLens
from raycrafter.lenscatalog import vendors

# The object surface's lines: from "SURF 0" to the next surface.
_OBJECT_SURFACE = re.compile(r"^SURF 0\s*$(.*?)(?=^SURF )", re.MULTILINE | re.DOTALL)
_GLASS_LINE = re.compile(r"^\s*GLAS\s+(.*)$", re.MULTILINE)


def object_medium(zmx_text: str) -> str:
    """The medium a lens file's object is in (the glass of ``SURF 0``), as the bench holds it
    (``zmx_media.medium_for_glass``, as the ZMX import does); "air" if it gives none.

    Raises
    ------
    ValueError
        If the line cannot be read, or the glass is one the bench cannot hold as a medium.

    Example
    -------
    >>> object_medium("SURF 0\\n  GLAS ___BLANK 1 0 1.333 55.79 0.0\\nSURF 1\\n")
    'MODEL nd=1.333 Vd=55.79'
    """
    # zmx_media imports windows, which imports replacement and so placement: a cycle at
    # import time, as placement uses this module.
    from raycrafter.core.zmx_media import medium_for_glass

    object_surface = _OBJECT_SURFACE.search(zmx_text)
    glass_line = None if object_surface is None else _GLASS_LINE.search(object_surface.group(1))
    if glass_line is None:
        return AIR
    words = glass_line.group(1).split()
    try:
        if words[0] == "___BLANK":
            index_d, abbe_d, partial_offset = (float(word) for word in words[3:6])
            glass = model_glass_name(index_d, abbe_d, partial_offset=partial_offset)
        else:
            glass = words[0]
    except (IndexError, ValueError) as error:
        raise ValueError(f"the object surface's glass line cannot be read: {error}") from error
    medium = medium_for_glass(glass)
    if medium is None:
        raise ValueError(f"the object is in {glass}, which cannot be a medium")
    return medium


@functools.cache
def _design_medium(part_number: str, vendor: str | None) -> str | None:
    """The medium a packaged design's object is in, or None for any other lens (cached: the
    catalogue never changes)."""
    entry = vendors.load_catalog().get(part_number, vendor)
    if entry is None or not entry.immersion:
        return None
    return object_medium(entry.zmx_text)


def design_medium(element: AnyElement) -> str | None:
    """The medium a placed catalogue design's object is meant to be in; None for any other
    element (a lens without one, a user part's lens, an aperture, a mirror)."""
    if not isinstance(element, PlacedLens):
        return None
    return _design_medium(element.part_number, element.vendor)


def object_side_gap(state: OpticalState, element_index: int) -> int:
    """The gap on a lens's object side: the one in front of it, or behind it if turned round."""
    element = state.elements[element_index]
    if isinstance(element, PlacedLens) and element.flipped:
        return element_index
    return element_index - 1 if element_index > 0 else SOURCE_GAP_INDEX


def fill_object_medium(state: OpticalState, added: Sequence[AnyElement]) -> str | None:
    """If the first of these elements, just put on the bench, is an immersion design that is
    the first element and faces the source, and the source gap holds air, fill that gap with
    the design's medium. Returns the medium filled, or None.

    Nothing is changed if the medium cannot go there (an object point's NA above its index):
    ``immersion_warnings`` then says so.
    """
    first = added[0] if added else None
    if not isinstance(first, PlacedLens) or state.elements[0] is not first:
        return None
    medium = design_medium(first)
    if medium is None or first.flipped or state.source_medium != AIR:
        return None
    try:
        set_gap_medium(state, SOURCE_GAP_INDEX, medium)
    except ValueError:
        return None
    return medium


def immersion_warnings(state: OpticalState) -> list[str]:
    """A sentence for each immersion design whose object side holds another medium than the
    one its design has there."""
    warnings = []
    for index, element in enumerate(state.elements):
        medium = design_medium(element)
        if medium is None or not isinstance(element, PlacedLens):
            continue
        held = state.medium_behind(object_side_gap(state, index))
        if held != medium:
            entry = vendors.load_catalog().find(element.part_number, element.vendor)
            name = element.label or entry.list_name
            warnings.append(
                f"{name} is designed with its object in {entry.immersion}, but the gap on its "
                f"object side holds {material_label(held)}"
            )
    return warnings
