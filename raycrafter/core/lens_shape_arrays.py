"""Many lenses' surfaces as plain numpy arrays, for tracing them all at once (#593).

``surface_arrays`` gives the lenses of the shape table (``lens_shapes``), either way round, in one
form that every search engine can take. ``lens_faces`` says what is known of each face's
reflection, for ``face_reflection.face_reflectance``. Nothing is traced here.

It has no Qt code.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from raycrafter.core.face_reflection import Face
from raycrafter.core.glass_path import AIR, SurfaceCrossing, refractive_index
from raycrafter.core.lens_shapes import LensShape, absorption_per_mm
from raycrafter.core.prescription import MAX_ASPHERIC_COEFFICIENTS
from raycrafter.core.ray_losses import face_of
from raycrafter.lenscatalog.catalog import CatalogEntry


@dataclass(frozen=True, eq=False)
class SurfaceArrays:
    """Lenses in air, as arrays: L lenses, S surfaces (of the lens with most), W wavelengths.

    Surfaces are in the order the light meets them, travelling to +z. The sag of one at a height h
    from the axis is c h^2 / (1 + sqrt(1 - (1 + k) c^2 h^2)) + a_1 h^2 + a_2 h^4 + ..., as in
    ``prescription``. A lens with fewer than S surfaces is filled up with flat ones at its last
    vertex, with air on both sides and no rim: tracing through them changes nothing, so all lenses
    can be traced through all S.

    Attributes
    ----------
    surface_count : (L,) int
        How many of the surfaces are the lens's own.
    curvature_per_mm, conic : (L, S)
        c and k.
    aspheric_terms : (L, S, 8)
        a_1 to a_8, in mm^(1 - 2i); a_1 is always 0.
    position_mm : (L, S)
        Each vertex's z from the lens's first vertex; the last column is the lens's length.
    index_after : (L, S, W)
        The refractive index behind the surface; that in front of the first is 1.
    absorption_per_mm : (L, S, W)
        A length in mm of what is behind the surface leaves exp(-this x length) of the light; 0
        in air and where it is not known (``LensChoice.absorption_unknown``).
    semi_diameter_mm : (L, S)
        A ray further from the axis than this, where it meets the surface, is stopped.
    """

    surface_count: np.ndarray
    curvature_per_mm: np.ndarray
    conic: np.ndarray
    aspheric_terms: np.ndarray
    position_mm: np.ndarray
    index_after: np.ndarray
    absorption_per_mm: np.ndarray
    semi_diameter_mm: np.ndarray


def surface_arrays(
    shapes: Sequence[LensShape],
    wavelengths_nm: Sequence[float],
    turned: bool | Sequence[bool] = False,
) -> SurfaceArrays:
    """The surfaces of these lenses as arrays.

    Parameters
    ----------
    shapes : sequence of LensShape
        The lenses; one may come more than once, e.g. to have it both ways round.
    wavelengths_nm : sequence of float
        Where the indices are taken. ``LensShapeTable.choose`` has checked that the glasses have
        one there; this does not.
    turned : bool or sequence of bool
        True for a lens turned round from how the table has it; one for all, or one for each.

    Raises
    ------
    ValueError
        For a black box, a cylinder or a rectangular lens.

    Example
    -------
    >>> from raycrafter.core.lens_shapes import lens_shape_table
    >>> from raycrafter.lenscatalog.vendors import load_catalog
    >>> table = lens_shape_table()
    >>> lens = table.shapes[table.number_of(load_catalog()["ACL25416U-A"])]
    >>> surface_arrays([lens, lens], [555.0], turned=[False, True]).position_mm.tolist()
    [[0.0, 14.0], [0.0, 14.0]]
    """
    for shape in shapes:
        if not shape.is_traceable:
            raise ValueError(
                f"{shape.parts[0].part_number} is a black box, a cylinder or a rectangular lens, "
                "which has no surfaces of revolution to trace"
            )
    wavelengths = np.atleast_1d(np.asarray(wavelengths_nm, dtype=float))
    lens_count = len(shapes)
    is_turned_round = np.broadcast_to(np.asarray(turned, dtype=bool), (lens_count,))
    size = (lens_count, max((len(shape.surfaces) for shape in shapes), default=0))
    arrays = SurfaceArrays(
        surface_count=np.array([len(shape.surfaces) for shape in shapes], dtype=int),
        curvature_per_mm=np.zeros(size),
        conic=np.zeros(size),
        aspheric_terms=np.zeros((*size, MAX_ASPHERIC_COEFFICIENTS)),
        position_mm=np.zeros(size),
        index_after=np.ones((*size, wavelengths.size)),
        absorption_per_mm=np.zeros((*size, wavelengths.size)),
        semi_diameter_mm=np.full(size, math.inf),
    )
    materials = {glass for shape in shapes for glass in shape.glasses}
    index_of = {material: refractive_index(material, wavelengths) for material in materials}
    absorption_of = {material: absorption_per_mm(material, wavelengths) for material in materials}

    for lens, (shape, is_turned) in enumerate(zip(shapes, is_turned_round)):
        surfaces, glasses = shape.surfaces, shape.glasses
        semi_diameters_mm = shape.surface_semi_diameters_mm
        sign = 1.0
        if is_turned:  # the other way round every sag is negated, and the conic constant stays
            surfaces, glasses, sign = surfaces[::-1], glasses[::-1], -1.0
            semi_diameters_mm = semi_diameters_mm[::-1]
        count = len(surfaces)
        for number, surface in enumerate(surfaces):
            if not math.isinf(surface.radius):
                arrays.curvature_per_mm[lens, number] = sign / surface.radius
            arrays.conic[lens, number] = surface.conic
            terms = surface.aspheric_coefficients
            arrays.aspheric_terms[lens, number, : len(terms)] = [sign * term for term in terms]
        thicknesses = [surface.thickness_after for surface in shape.surfaces[:-1]]
        if is_turned:
            thicknesses.reverse()
        arrays.position_mm[lens, 1:count] = np.cumsum(thicknesses)
        arrays.position_mm[lens, count:] = arrays.position_mm[lens, count - 1]
        arrays.semi_diameter_mm[lens, :count] = semi_diameters_mm
        for number, glass in enumerate(glasses):
            arrays.index_after[lens, number] = index_of[glass]
            arrays.absorption_per_mm[lens, number] = absorption_of[glass]
    return arrays


def lens_faces(
    shape: LensShape, part: CatalogEntry, wavelength_nm: float, turned: bool = False
) -> list[Face]:
    """What is known of the reflection at each surface of a lens in air, in the order the light
    meets them: with the coating of this part on the faces against air, bare between cemented
    glasses, as ``ray_losses.design_faces`` has them for the lens on a bench. Their
    ``surface_number`` is the surface's place in the arrays, from 0.

    Example
    -------
    >>> from raycrafter.core.lens_shapes import lens_shape_table
    >>> table = lens_shape_table()
    >>> choice = table.choose([555.0], focal_length_ranges_mm=[(100.0, 100.0)])
    >>> faces = lens_faces(table.shapes[choice.shapes[0]], choice.parts[0], 555.0)
    """
    materials = (AIR, *shape.glasses, AIR)
    if turned:
        materials = materials[::-1]
    last = len(shape.surfaces) - 1
    return [
        face_of(
            SurfaceCrossing(
                element_index=0,
                lens_name=part.part_number,
                surface_number=number,
                material_before=materials[number],
                material_after=materials[number + 1],
                is_outer=number in (0, last),
            ),
            # A surface with air on both sides (a design's stop) reflects nothing
            None if materials[number] == materials[number + 1] else part,
            wavelength_nm,
        )
        for number in range(last + 1)
    ]
