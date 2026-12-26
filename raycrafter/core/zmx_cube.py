"""Beam splitter cubes that turn the light, in a Zemax file (#592).

Such a cube (``beam_splitter_cube``) is written as what the light meets, one block of glass with a
mirror in it::

    front     the entry face, thickness half the cube, the cube's glass
    COORDBRK  45 degrees about x or y, thickness 0
    MIRROR    the diagonal, a flat rectangle, thickness 0
    COORDBRK  the same 45 degrees, thickness the other half (reversed after an odd number of mirrors)
    back      the face the light leaves by

A coordinate break has no glass of its own and a mirror sends the light back into the medium in
front of it, so the glass of the entry face fills the cube. Those are the surfaces of a fold mirror
in a medium, so ``with_diagonals`` hands ``zmx_fold_export`` a bench with the diagonal as a fold
mirror standing in its block of glass, and the signs are those of every other fold. The faces are
square, the cube's size wide; the diagonal is as wide, and the square root of 2 times as long.

A cube the light goes straight through is its block of glass alone, with no diagonal. The cube of a
return pass is met twice and so written twice, once as each of the two; where both are in space
follows from the folds and distances between them.

**Read back**, a mirror at 45 degrees in the middle of a cube of glass is a cube that turns the
light (``cubes_from_folds``), if its comment is the one written here: the surfaces of a right-angle
prism with a mirror on its long face are the same. The file says nothing of how a real diagonal
shares the light, and its mirror turns all of it, so the cube does too. Any other mirror inside
glass is refused (``zmx_folds.refuse_folds_in_glass``).

It has no Qt code and does not use Optiland.
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Collection, Sequence
from typing import TYPE_CHECKING

from raycrafter.core.beam_splitter_cube import SIDES_DEG, make_cube
from raycrafter.core.materials import CUBE_MATERIALS, material_label, model_glass_numbers
from raycrafter.core.state import (
    AnyElement,
    MirrorShape,
    OpticalState,
    PlacedLens,
    PlacedMirror,
    is_beam_splitter_cube,
    turns_light,
)

if TYPE_CHECKING:  # both import ``zmx_fold_export``, which imports this module
    from raycrafter.core.zmx_folds import MirrorFace
    from raycrafter.core.zmx_import_surfaces import SurfaceGrouping

DIAGONAL_DEG = 45.0  # the light's angle of incidence on it
DIAGONAL_COMMENT = "Beam splitter cube diagonal"  # the mirror surface's: a cube, not a prism
SAME_MM = 1e-6  # sizes and places of a file's cube this close are the same
SAME_DEG = 1e-6


def with_diagonals(state: OpticalState) -> OpticalState:
    """The bench as it is written: every cube that turns the light a cube that lets it straight
    through, followed by its diagonal as a fold mirror in the middle of the glass (module
    docstring). The same state if it has no such cube. Only for writing: elsewhere, a mirror
    never stands inside an element."""
    if not any(map(turns_light, state.elements)):
        return state
    elements: list[AnyElement] = []
    for element in state.elements:
        if not (isinstance(element, PlacedLens) and element.cube is not None):
            elements.append(element)
            continue
        elements.append(
            dataclasses.replace(element, cube=dataclasses.replace(element.cube, turns=False))
        )
        if element.cube.turns:
            elements.append(_diagonal(element, element.cube.turn_deg))
    return dataclasses.replace(state, elements=elements)


def _diagonal(cube: PlacedLens, turn_deg: float) -> PlacedMirror:
    """A cube's diagonal as a fold mirror in its glass."""
    return PlacedMirror(
        z=cube.z + 0.5 * cube.thickness,
        incidence_deg=DIAGONAL_DEG,
        turn_deg=turn_deg,
        shape=MirrorShape.RECTANGLE,
        width_mm=cube.thickness,
        length_mm=math.sqrt(2.0) * cube.thickness,
        label=DIAGONAL_COMMENT,
        medium_after=cube.medium_after,  # as every mirror's: that of the gap it is in front of
    )


def is_diagonal(state: OpticalState, element_index: int) -> bool:
    """Whether this element of a bench made by ``with_diagonals`` is the diagonal of the cube in
    front of it: the one mirror that may stand inside glass."""
    if element_index < 1 or not isinstance(state.elements[element_index], PlacedMirror):
        return False
    cube, mirror = state.elements[element_index - 1], state.elements[element_index]
    return is_beam_splitter_cube(cube) and cube.z < mirror.z < cube.back_z


def cubes_from_folds(
    faces: Sequence[MirrorFace],
    grouping: SurfaceGrouping,
    scanning: Collection[int],
    notes: list[str],
) -> set[int]:
    """Make each lens of an imported file that is a cube of glass with a mirror for its diagonal
    a beam splitter cube, in place in ``grouping``.

    Parameters
    ----------
    faces : sequence of MirrorFace
        The file's folds, where they are on the bench.
    grouping : SurfaceGrouping
        The file's surfaces as lenses.
    scanning : collection of int
        The folds whose mirror scans (which a cube's does not).
    notes : list of str
        A note for each cube is appended.

    Returns
    -------
    set of int
        The folds (by their place in ``faces``) that are diagonals, and so no mirrors of the bench.
    """
    diagonals: set[int] = set()
    for lens_index, numbers in enumerate(grouping.lens_surface_numbers):
        inside = [
            index
            for index, face in enumerate(faces)
            if face.fold.previous_surface in numbers and face.fold.next_surface in numbers
        ]
        if len(inside) != 1 or inside[0] in scanning:
            continue
        if not all(grouping.lens_surface_has_file_aperture[lens_index]):
            continue
        lens, face = grouping.lenses[lens_index], faces[inside[0]]
        cube = _cube(lens, face)
        if cube is None:
            continue
        if lens.part_number.startswith("Imported lens"):  # a name the cube does not keep
            grouping.unmatched_count -= 1
        grouping.lenses[lens_index] = cube
        diagonals.add(inside[0])
        notes.append(
            f"The mirror at surface {face.fold.mirror_surface_number} is the diagonal of a cube of "
            f"{material_label(cube.surfaces[0].material_after)}, imported as a beam splitter cube "
            "that turns all of the light: the file does not say what share a real one turns."
        )
    return diagonals


def _cube(lens: PlacedLens, face: MirrorFace) -> PlacedLens | None:
    """The beam splitter cube that a lens with a mirror inside it is, or None if it is none, or
    if the file does not say that it is one."""
    fold = face.fold
    if fold.label.strip() != DIAGONAL_COMMENT:
        return None
    if len(lens.surfaces) != 2 or not all(surface.is_flat for surface in lens.surfaces):
        return None
    if lens.rectangle_mm is None or fold.shape != MirrorShape.RECTANGLE or fold.notes:
        return None
    size_mm = lens.rectangle_mm[0]
    lengths = (  # each with what it is in a cube of that size
        (lens.rectangle_mm[1], size_mm),
        (lens.thickness, size_mm),
        (face.z - lens.z, 0.5 * size_mm),
        (fold.width_mm, size_mm),
        (fold.length_mm, math.sqrt(2.0) * size_mm),
    )
    if any(abs(found - wanted) > SAME_MM for found, wanted in lengths):
        return None
    turn_deg = next(
        (
            side
            for side in SIDES_DEG
            if abs((fold.turn_deg - side + 180.0) % 360.0 - 180.0) < SAME_DEG
        ),
        None,
    )
    if (
        turn_deg is None
        or fold.tilt_deg != 0.0
        or abs(fold.incidence_deg - DIAGONAL_DEG) > SAME_DEG
    ):
        return None
    material = lens.surfaces[0].material_after
    offered = [glass.name for glass in CUBE_MATERIALS]
    if material not in offered and model_glass_numbers(material) is None:
        return None
    cube = make_cube(
        size_mm=size_mm,
        material=material,
        side_deg=turn_deg,
        turns=True,
        turns_back=True,
        z=lens.z,
        turned_share=1.0,
    )
    cube.medium_after = lens.medium_after
    return cube
