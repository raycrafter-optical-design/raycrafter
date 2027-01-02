"""What links the parts of the design report to each other (stage 5 of the redesign): the table
of parts beside the ray diagram, and the row of fields that hides or highlights a field in every
plot and in the 3D view. ``assets/linked.js`` does the linking in the browser; the drawings carry
``data-field`` and ``data-element`` (``report.linking``). Every number is the design's own.
"""

from __future__ import annotations

import html
import math

from raycrafter.core import cage_cubes, instruments, obstructions
from raycrafter.core.back_aperture import clear_rectangle_half_sides_mm
from raycrafter.core.beam_splitter_cube import share_text, way_text
from raycrafter.core.correction_collar import has_collar, setting_text
from raycrafter.core.element_drawing import black_box_side_text, objective_side_text
from raycrafter.core.field_colours import field_colours
from raycrafter.core.field_names import field_name
from raycrafter.core.plot_geometry import focal_length_text, position_text
from raycrafter.core.polarisation_plates import axis_text, is_wave_plate
from raycrafter.core.replacement import focal_length_mm
from raycrafter.core.state import (
    OpticalState,
    PlacedAperture,
    PlacedCubeSection,
    PlacedLens,
    PlacedMirror,
    PlacedObstruction,
)
from raycrafter.lenscatalog import cousa
from raycrafter.report.scan_fields import scan_grid_html

AIR = "air"


def element_kind(element) -> str:
    """What an element is, in a word, for the table."""
    if isinstance(element, PlacedAperture):
        return "aperture"
    if isinstance(element, PlacedObstruction):
        return "obstruction"
    if isinstance(element, PlacedCubeSection):
        return "cage cube"
    if isinstance(element, PlacedMirror):
        if element.is_off_axis:
            return "off-axis parabola"
        return "curved mirror" if element.is_curved else "fold mirror"
    if element.is_black_box:
        return "black box"
    if has_collar(element):
        return "objective"
    if element.is_objective:
        return "objective (datasheet)"
    if element.is_paraxial:
        return "ideal lens" if element.aberrations is None else "ideal lens with aberrations"
    if element.cube is not None:
        return "beam splitter cube"
    if element.polarisation is not None:
        return "wave plate" if is_wave_plate(element.polarisation) else "polariser"
    return "window" if element.window is not None else "lens"


def glass_names(element) -> str:
    """The glasses of a real lens, in order and each once ("" for the rest)."""
    if not isinstance(element, PlacedLens) or element.is_paraxial or element.is_black_box:
        return ""
    names = [surface.material_after for surface in element.surfaces_in_use()]
    return ", ".join(dict.fromkeys(name for name in names if name.lower() != AIR))


def clear_diameter_mm(element) -> float | None:
    """The clear diameter of an element, or None where it has none to give (an open or
    rectangular aperture, an obstruction)."""
    if isinstance(element, PlacedAperture):
        return element.diameter_mm
    if isinstance(element, PlacedObstruction):
        return None
    if isinstance(element, PlacedCubeSection):
        return cage_cubes.section_clear_diameter_mm(element)
    if isinstance(element, PlacedMirror):
        return element.diameter_mm
    return 2.0 * element.semi_aperture


def row_values(element, wavelength_nm: float) -> dict[str, str]:
    """The cells of one element's row: strings made from the state."""
    focal = ""
    if isinstance(element, PlacedLens):
        length = focal_length_mm(element, wavelength_nm)
        focal = "" if math.isinf(length) else focal_length_text(length)
    elif isinstance(element, PlacedMirror) and element.is_curved:
        focal = focal_length_text(element.focal_length_mm)
    diameter = clear_diameter_mm(element)
    notes = []
    if isinstance(element, PlacedLens):
        if element.is_black_box:
            notes.append(black_box_side_text(element) or "")
        elif element.is_objective:
            notes.append(objective_side_text(element) or "")
        elif element.flipped:
            notes.append("flipped")
        if element.cube is not None:
            notes += [f"light {way_text(element.cube)}", share_text(element.cube)]
        if element.polarisation is not None:
            notes.append(axis_text(element.polarisation))
        if has_collar(element):
            notes += [setting_text(element), cousa.CREDIT]
        if element.is_stop:
            notes.append("aperture stop")
    elif isinstance(element, PlacedMirror) and element.is_curved and element.is_stop:
        notes.append("aperture stop")
    elif isinstance(element, PlacedObstruction):
        notes.append(obstructions.description(element))
    shown_diameter = "open" if diameter is None else f"{diameter:.4g}"
    if isinstance(element, PlacedObstruction):
        shown_diameter = ""  # it blocks the middle: its size is in the notes
    half_sides_mm = clear_rectangle_half_sides_mm(element)
    if half_sides_mm is not None:  # as it stands on the bench
        shown_diameter = " \u00d7 ".join(f"{2.0 * half:.4g}" for half in half_sides_mm)
    return {
        "name": element.name,
        "kind": element_kind(element),
        "z": f"{element.z:.1f}",
        "diameter": shown_diameter,
        "focal": focal,
        "glass": glass_names(element),
        "notes": ", ".join(notes),
    }


def single_part_row_values(state: OpticalState, members: list[int]) -> dict[str, str]:
    """The cells of the one row of a part such as a bought beam expander (#628) or a custom tunable
    lens: its name, where it starts, the opening of its first lens, and what it does."""
    first = state.elements[members[0]]
    name, _, summary = instruments.describe_part(state, members[0]).partition(" \u00b7 ")
    return {
        "name": name,
        "kind": instruments.instrument_of(state, members[0]).kind.replace("_", " "),
        "z": f"{first.z:.1f}",
        "diameter": f"{clear_diameter_mm(first):.4g}",
        "focal": "",
        "glass": "",
        "notes": summary,
    }


def cube_row_values(state: OpticalState, members: list[int]) -> dict[str, str]:
    """The cells of a cage cube's one row (#450): its name, where it starts, its narrowest
    opening, its dichroic's glass, and what it holds."""
    first = state.elements[members[0]]
    sections = [
        element
        for element in (state.elements[index] for index in members)
        if isinstance(element, PlacedCubeSection)
    ]
    diameter = min(cage_cubes.section_clear_diameter_mm(section) for section in sections)
    name, _, summary = instruments.describe_part(state, members[0]).partition(" \u00b7 ")
    plate = [
        state.elements[index] for index in members if isinstance(state.elements[index], PlacedLens)
    ]
    return {
        "name": name,
        "kind": "cage cube",
        "z": f"{first.z:.1f}",
        "diameter": f"{diameter:.4g}",
        "focal": "",
        "glass": glass_names(plate[0]) if plate else "",
        "notes": summary,
    }


def tip_text(values: dict[str, str]) -> str:
    """The line a part shows when the pointer rests on it in a plot."""
    pieces = [values["name"], f"z = {values['z']} mm"]
    if values["focal"]:
        pieces.append(f"f = {values['focal']}")
    if values["diameter"]:
        size = "open" if values["diameter"] == "open" else values["diameter"] + " mm"
        pieces.append(f"clear {size}" if "\u00d7" in size else f"clear Ø {size}")
    if values["glass"]:
        pieces.append(values["glass"])
    return " · ".join(pieces)


def parts_table_html(state: OpticalState) -> str:
    """The table of every element in order, a row for each, linked to its drawing in the plots
    (``data-element``) and numbered from 0, as in the window and in every message. The focal
    lengths are at the first field's wavelength."""
    wavelength_nm = state.fields[0].wavelength_nm
    rows = []
    for index, element in enumerate(state.elements):
        part = instruments.single_part_indices(state, index)
        if part is not None and index != part[0]:
            continue  # a cage cube, a beam expander or a tunable lens has one row, its first element's
        if part is None:
            values = row_values(element, wavelength_nm)
        elif instruments.cage_cube_indices(state, index) is not None:
            values = cube_row_values(state, part)
        else:
            values = single_part_row_values(state, part)
        cells = "".join(
            f"<td>{html.escape(values[key])}</td>"
            for key in ("name", "kind", "z", "diameter", "focal", "glass", "notes")
        )
        rows.append(
            f'<tr class="part-row" tabindex="0" data-element="{index}" '
            f'data-tip="{html.escape(tip_text(values), quote=True)}"><td class="num">{index}</td>{cells}</tr>'
        )
    head = "".join(
        f"<th>{label}</th>"
        for label in (
            "#",
            "Part",
            "Kind",
            "z (mm)",
            "Clear Ø (mm)",
            "Focal length",
            "Glass",
            "Notes",
        )
    )
    return (
        '<div class="table-scroll"><table class="data parts"><thead><tr>'
        f"{head}</tr></thead><tbody>{''.join(rows)}</tbody></table></div>"
    )


def field_legend_html(state: OpticalState) -> str:
    """One chip for each field, in its colour: click hides or shows the field in every plot and
    in the 3D view, and resting on it highlights the field. Empty for a single field. The scan
    points of a bench that scans are a small grid instead (``scan_fields.scan_grid_html``)."""
    if len(state.fields) < 2:
        return ""
    grid = scan_grid_html(state)
    if grid:
        return grid
    chips = "".join(
        f'<button type="button" class="field-chip" data-field="{index}" aria-pressed="true" '
        f'title="Click to hide or show {field_name(index)} in every plot">'
        f'<span class="swatch" style="background:{colour}"></span>'
        f"{html.escape(field_name(index))} <small>{html.escape(position_text(state, light))}</small></button>"
        for index, (light, colour) in enumerate(zip(state.fields, field_colours(state)))
    )
    return f'<div class="field-legend" role="group" aria-label="Fields">{chips}</div>'
