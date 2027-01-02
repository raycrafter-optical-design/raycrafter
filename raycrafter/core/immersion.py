"""The immersion of a catalogue design: the medium its front (object side) is in (#318).

A design file may put its object in a medium: a water-immersion objective's lens file has
water on its object surface (``SURF 0``). The bench drops that surface, so the medium is not
part of the placed lens, and placing the lens changes no gap's medium (Rob, 2026-12-07: an
automatic fill was confusing, as an objective is as often turned round, focusing a scanned
beam into the sample on its right). Instead ``immersion_warnings`` says, while the gap on the
design's front holds another medium, which gap that is and how to fill it: the gap in front
of it when it faces the source, the gap after it when turned round. It also says so if the
medium is on its back as well. The warnings are in
``get_summary``'s and ``Bench.summary``'s, the report and the window's status line.

A water design is satisfied by the Immersion tool's Water (Rob, 2026-12-07) as well as by its
own model water: the two differ by less than ``WATER_TOLERANCE_N_D`` in n_d. The patents' model
water has n_d 1.333 to 1.33306 (V_d 55.79 or 55.8); RayCrafter's Water (Daimon and Masumura,
20 °C) has n_d 1.33340, and at 520 nm 1.33588 against 1.33549 to 1.33555, 0.0003 to 0.0004
more. Turned round, focusing a collimated beam at 520 nm, that moves the focus about 1 µm
further (40x: 3.2996 to 3.3006 mm; 16x and 20x likewise) and leaves the NA as it is.

The design is found by its part number and vendor in the packaged catalogue. It has no Qt code.
"""

from __future__ import annotations

import functools
import re

from raycrafter.core.gaps import SOURCE_GAP_INDEX
from raycrafter.core.materials import AIR, WATER, material_label
from raycrafter.core.media import medium_index
from raycrafter.core.model_glass import D_LINE_UM
from raycrafter.core.prescription import model_glass_of_line
from raycrafter.core.state import AnyElement, OpticalState, PlacedLens
from raycrafter.core.zmx_media import medium_for_glass
from raycrafter.lenscatalog import vendors

# The object surface's lines: from "SURF 0" to the next surface.
_OBJECT_SURFACE = re.compile(r"^SURF 0\s*$(.*?)(?=^SURF )", re.MULTILINE | re.DOTALL)
_GLASS_LINE = re.compile(r"^\s*GLAS\s+(.*)$", re.MULTILINE)

# How far the Immersion tool's Water may differ in n_d from a design's model water to stand in
# for it; RayCrafter's Water differs from the patents' by 0.0004.
WATER_TOLERANCE_N_D = 0.003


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
    object_surface = _OBJECT_SURFACE.search(zmx_text)
    glass_line = None if object_surface is None else _GLASS_LINE.search(object_surface.group(1))
    if glass_line is None:
        return AIR
    try:
        glass = model_glass_of_line(glass_line.group(0)) or glass_line.group(1).split()[0]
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
    """The gap on a lens's front (object side): the one in front of it, or after it if it is
    turned round (``SOURCE_GAP_INDEX`` for the gap from the source plane)."""
    element = state.elements[element_index]
    if isinstance(element, PlacedLens) and element.flipped:
        return element_index
    return element_index - 1 if element_index > 0 else SOURCE_GAP_INDEX


def _image_side_gap(state: OpticalState, element_index: int) -> int:
    """The gap on a lens's back (image side): the other one than ``object_side_gap``."""
    is_after = object_side_gap(state, element_index) == element_index
    return element_index - 1 if is_after else element_index


def _medium_behind_too_warning(state: OpticalState, index: int, name: str) -> str | None:
    """A sentence if an objective whose front is in its medium has that same medium on its back
    as well, else None. Only when both sides hold it: with the medium on its back alone the
    light may be meant to come out into it, and the gap on its front is named already."""
    back_gap = _image_side_gap(state, index)
    held = state.medium_behind(back_gap)
    if held == AIR or held != state.medium_behind(object_side_gap(state, index)):
        return None
    where = "after it" if back_gap == index else "in front of it"
    return (
        f"{name} has {material_label(held)} on both sides, but only its front is meant to be in "
        f"it: empty the gap {where} (select its medium and press Delete)"
    )


def immersion_warnings(state: OpticalState) -> list[str]:
    """A sentence for each immersion design whose front's gap holds another medium than its
    design's (which gap, and how to fill it), or whose back is in its medium as well."""
    warnings = []
    for index, element in enumerate(state.elements):
        if isinstance(element, PlacedLens) and element.objective is not None:
            warning = _objective_warning(state, index, element)
            if warning is not None:
                warnings.append(warning)
            continue
        medium = design_medium(element)
        if medium is None or not isinstance(element, PlacedLens):
            continue
        held = state.medium_behind(object_side_gap(state, index))
        entry = vendors.load_catalog().find(element.part_number, element.vendor)
        name = element.label or entry.list_name
        if held == medium or (_is_water(entry.immersion) and _stands_in_for(held, medium)):
            if behind_too := _medium_behind_too_warning(state, index, name):
                warnings.append(behind_too)
            continue
        gap = "after it (it is turned round)" if element.flipped else "in front of it"
        warnings.append(
            f"{name} is designed for {entry.immersion} on its front, but the gap {gap} holds "
            f"{material_label(held)}: fill it with the Immersion tool → {_how_to_fill(entry.immersion)}"
        )
    return warnings


# How far the index of the gap in front of a datasheet objective, at the d line, may differ from
# the datasheet's (a datasheet's 1.33 or 1.515 is rounded; the Immersion tool's water is 1.3334).
OBJECTIVE_INDEX_TOLERANCE = 0.005


def _objective_warning(state: OpticalState, index: int, objective_lens: PlacedLens) -> str | None:
    """A sentence if the gap on a datasheet objective's front holds a medium whose index is not
    the datasheet's (#355), or its back is in that medium as well, else None. The objective has
    no medium of its own: its mapping is for the index the datasheet gives, as the lens file of
    a catalogue immersion design is for its model water. Turned round its front is behind it, and
    the light comes to its focus n f behind it with the n of that gap, whatever that is."""
    assert objective_lens.objective is not None
    wanted = objective_lens.objective.object_index
    held = state.medium_behind(object_side_gap(state, index))
    held_index = medium_index(held, D_LINE_UM * 1000)
    if abs(held_index - wanted) <= OBJECTIVE_INDEX_TOLERANCE:
        return _medium_behind_too_warning(state, index, objective_lens.name)
    how = (
        "leave it air"
        if wanted == 1.0
        else f"fill it with the Immersion tool, Custom (n, V), with n_d {wanted:g}"
        if not _is_nearly_water(wanted)
        else "fill it with the Immersion tool, Water"
    )
    where = "after it (it is turned round)" if objective_lens.flipped else "in front of it"
    return (
        f"{objective_lens.name} is a datasheet objective for an object in a medium of index "
        f"{wanted:g}, but the gap {where} holds {material_label(held)} (n_d "
        f"{held_index:.4f}): {how}"
    )


def _is_nearly_water(index: float) -> bool:
    """Whether an index is water's, close enough for the Immersion tool's Water to stand in."""
    return abs(medium_index(WATER, D_LINE_UM * 1000) - index) <= OBJECTIVE_INDEX_TOLERANCE


def _is_water(immersion: str) -> bool:
    """Whether a catalogue immersion, e.g. "water (n_d 1.333, V_d 55.79)", is a water."""
    return immersion.startswith("water")


def _stands_in_for(held: str, medium: str) -> bool:
    """Whether a gap's medium is the Immersion tool's Water, close enough in n_d to a design's
    model water."""
    n_d_nm = D_LINE_UM * 1000
    return held == WATER and abs(medium_index(WATER, n_d_nm) - medium_index(medium, n_d_nm)) <= (
        WATER_TOLERANCE_N_D
    )


def _how_to_fill(immersion: str) -> str:
    """The Immersion tool's choice for a catalogue immersion: Water, or else its numbers, e.g.
    "Custom (n, V): n_d 1.47, V_d 42" from "immersion liquid (n_d 1.47, V_d 42)"."""
    if _is_water(immersion):
        return "Water"
    return f"Custom (n, V): n_d {immersion.partition('n_d ')[2].rstrip(')')}"
