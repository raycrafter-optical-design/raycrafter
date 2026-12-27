"""The unscattered rays of a tissue phantom's emitter in a ZMX file: the object inside the tissue.

RayCrafter launches them where they leave the tissue (``field_launch``), so the optical system it
hands on starts at the source plane. The file gets the tissue instead: the object at the
emitter's depth, in a model glass of the tissue's index, and a flat surface at the source plane
(``put_object_in_tissue``). Zemax then refracts the light there itself.

It has no Qt code and does not use Optiland.
"""

from __future__ import annotations

import math

from raycrafter.core.media import medium_index
from raycrafter.core.model_glass import ZemaxModelGlass
from raycrafter.core.optic_builder import glass
from raycrafter.core.scattered_collection import phantom_medium
from raycrafter.core.state import ObjectPoint, OpticalState
from raycrafter.core.zmx_fold_export import medium_lines
from raycrafter.core.zmx_import_surfaces import MEDIUM_MARKER

TISSUE_TOP_COMMENT = "Top of the tissue (RayCrafter)"
SAME_INDEX = 1e-5  # indices this close are one medium: no surface between them


def put_object_in_tissue(lines: list[str], state: OpticalState) -> list[str]:
    """The file with its object inside the tissue; as it is for a design whose fields are not a
    phantom's unscattered rays.

    ``lines`` has the object where Optiland was given it: at the depth it looks to be from above
    the tissue (``optic_builder.build_optic_for_object``). With the tissue's own medium above it
    (under a coverslip) that is the depth it is at, and nothing changes. Cones about the axis are
    a telecentric object space (``FTYP``'s second number).
    """
    point = state.selected_field
    if not isinstance(point, ObjectPoint) or point.in_tissue is None:
        return lines
    tissue = point.in_tissue
    if tissue.cone_about_axis and not state.fields_fill_stop:
        lines = [_telecentric(line) if line.startswith("FTYP ") else line for line in lines]
    assert state.tissue_phantom is not None
    index_above = medium_index(state.medium_at_source(), point.wavelength_nm)
    if abs(index_above - tissue.index) <= SAME_INDEX:
        return lines
    starts = [number for number, line in enumerate(lines) if line.startswith("SURF ")]
    header, object_surface = lines[: starts[0]], lines[starts[0] : starts[1]]
    comment, medium_above = medium_lines(object_surface)
    tissue_top = [
        "SURF 1",
        *(comment or [f"  COMM {TISSUE_TOP_COMMENT}"]),
        "  TYPE STANDARD",
        "  CURV 0.0",
        "  MIRR 2 0",
        f"  DISZ {state.first_surface_z() - state.source_z!r}",
        *medium_above,
    ]
    in_tissue = [
        f"  DISZ {tissue.depth_mm!r}" if line.startswith("  DISZ ") else line
        for line in object_surface
        if line.split()[:1] not in (["COMM"], ["GLAS"])
    ]
    in_tissue[1:1] = [f"  COMM {MEDIUM_MARKER}"]
    in_tissue += _tissue_glass(state)
    later = lines[starts[1] :]
    number = 1
    renumbered: list[str] = []
    for line in later:
        if line.startswith("SURF "):
            number += 1
            line = f"SURF {number}"
        renumbered.append(line)
    return [*header, *in_tissue, *tissue_top, *renumbered]


def _telecentric(line: str) -> str:
    """The ``FTYP`` line with a telecentric object space."""
    words = line.split()
    words[2] = "1"
    return " ".join(words)


def _tissue_glass(state: OpticalState) -> list[str]:
    """The line that puts the object in the tissue (none for an index of 1)."""
    assert state.tissue_phantom is not None
    if math.isclose(state.tissue_phantom.refractive_index, 1.0, abs_tol=SAME_INDEX):
        return []
    material = glass(phantom_medium(state.tissue_phantom))
    assert isinstance(material, ZemaxModelGlass)
    numbers = f"{material.index_d!r} {material.abbe_d!r} {material.partial_offset!r}"
    return [f"  GLAS ___BLANK 1 0 {numbers} 0 0 0 0 0"]
