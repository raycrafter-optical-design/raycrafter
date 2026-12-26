"""Catalogue lenses as a search over combinations wants them (#593): round lenses with spherical
surfaces, each both ways round, as arrays at given wavelengths.

The lenses come from the shared table of lens shapes (``lens_shapes``), which lists every optical
shape of the catalogue once with the parts that have it. ``lenses_for_search`` takes from it the
shapes that the fast code (``fast_trace``) can trace and that a recipe allows, chooses the part
to buy for each, and counts what it leaves out and why. ``OrientedLenses`` holds them as arrays
in a fixed number of surface slots (``MAX_SURFACES``).

What this adds to the table's own ``LensShapeTable.choose``: lenses with any coating (the loss
then shows), a preferred supplier, parts left out by name, and the clear aperture the maker
STATES, which is what the light of a found design must stay inside. It has no Qt code.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np

from raycrafter.core.glass_path import AIR, dispersion_range_nm
from raycrafter.core.lens_shape_arrays import surface_arrays
from raycrafter.core.lens_shapes import (
    NO_LONGER_SOLD,
    LensShape,
    LensShapeTable,
    absorption_per_mm,
)
from raycrafter.lenscatalog.catalog import COATING_NOT_STATED, UNCOATED, CatalogEntry

MAX_SURFACES = 4  # a cemented triplet, or an air-spaced doublet
# The share of a lens's radius that is taken as clear where its maker states no clear aperture.
CLEAR_SHARE_WHERE_NOT_STATED = 0.95
LEAST_GLASS_TRANSMISSION = 0.5  # a lens whose glass passes less along the axis is left out

# Why a part is not among the lenses of a search (the keys of ``SearchLenses.left_out``)
NOT_A_ROUND_SPHERICAL_LENS = "not a round lens with spherical surfaces"
COATING_UNKNOWN = "coating not stated"
COATING_UNSUITABLE = "no coating made for these wavelengths"
GLASS_UNSUITABLE = "a glass that does not pass these wavelengths"


@dataclass
class SearchLenses:
    """The lenses of a search.

    Attributes
    ----------
    oriented : OrientedLenses
        As arrays, each shape both ways round.
    parts : list of CatalogEntry
        The part to buy for each of ``oriented.shapes``.
    left_out : Counter
        How many catalogue parts are not among them, by reason.
    """

    oriented: OrientedLenses
    parts: list[CatalogEntry]
    left_out: Counter

    def narrowest(self, most: int) -> SearchLenses:
        """The narrowest shapes, as many as give no more than ``most`` lenses with each way
        round counted: narrow lenses cost less, and a wider one is seldom needed."""
        oriented = self.oriented
        ways = Counter(int(index) for index in oriented.shape_index)
        order = sorted(ways, key=lambda index: (oriented.shapes[index].outer_diameter_mm, index))
        kept, total = [], 0
        for index in order:
            if total + ways[index] > most:
                break
            kept.append(index)
            total += ways[index]
        kept.sort()
        shapes = [oriented.shapes[index] for index in kept]
        return SearchLenses(
            OrientedLenses(shapes, oriented.wavelengths_nm),
            [self.parts[index] for index in kept],
            Counter(),
        )


def has_coating_for(part: CatalogEntry, wavelengths_nm: Sequence[float]) -> bool:
    """True if the part is sold with a coating made for all of the wavelengths. (An uncoated
    lens can be used at any wavelength, ``CatalogEntry.suits_wavelengths``, but it has no
    coating made for them: it loses some 4 % at each surface.)"""
    return part.coating != UNCOATED and part.suits_wavelengths(wavelengths_nm)


def clear_radius_mm(shape: LensShape) -> float:
    """The radius inside which the light must stay: the smallest clear aperture a maker states
    for the shape's parts, or ``CLEAR_SHARE_WHERE_NOT_STATED`` of the lens's radius, and no more
    than any surface's own."""
    radius_mm = min(shape.surface_semi_diameters_mm)
    stated = [min(part.stated_clear_mm) / 2.0 for part in shape.parts if part.stated_clear_mm]
    if stated:
        return min(radius_mm, *stated)
    return CLEAR_SHARE_WHERE_NOT_STATED * radius_mm


def glass_key(shape: LensShape) -> tuple:
    """What makes two lenses the same glass, whatever their diameter, coating or mount."""
    return tuple(
        (round(surface.radius, 3), round(surface.thickness_after, 3), surface.material_after)
        for surface in shape.surfaces
    )


def _glass_passes(shape: LensShape, wavelengths_nm: np.ndarray) -> bool:
    """True if every glass of a lens has an index at the wavelengths (they lie in the range of
    its dispersion formula) and the glass passes at least ``LEAST_GLASS_TRANSMISSION`` along the
    axis, as far as its absorption is known."""
    passed = np.ones_like(wavelengths_nm)
    for surface in shape.surfaces[:-1]:
        glass = surface.material_after
        if glass == AIR:
            continue
        limits = dispersion_range_nm(glass)
        if limits is not None and not np.all(
            (wavelengths_nm >= limits[0]) & (wavelengths_nm <= limits[1])
        ):
            return False
        passed = passed * np.exp(
            -absorption_per_mm(glass, wavelengths_nm) * surface.thickness_after
        )
    return bool(np.all(passed >= LEAST_GLASS_TRANSMISSION))


def lenses_for_search(
    table: LensShapeTable,
    wavelengths_nm: Sequence[float],
    wanted: Callable[[CatalogEntry], str | None],
    least_clear_radius_mm: float,
    any_coating: bool = False,
    preferred_vendor: str | None = None,
    too_narrow: str = "too narrow",
) -> SearchLenses:
    """The lenses of the shape table that a search may combine.

    Parameters
    ----------
    table : LensShapeTable
        Every shape of the catalogue.
    wavelengths_nm : sequence of float
        Shortest first.
    wanted : callable
        Asked of each part: None to take it, or the reason it is left out (supplier, size, name).
    least_clear_radius_mm : float
        A shape with a smaller clear radius (``clear_radius_mm``) is left out as ``too_narrow``.
    any_coating : bool
        False: only parts with a coating made for all the wavelengths (``has_coating_for``).
        True: any part; one with such a coating is still taken first, then an uncoated one.
    preferred_vendor : str, optional
        Whose part is taken where a shape is sold by more than one supplier.
    """
    wavelengths = np.asarray(wavelengths_nm, dtype=float)
    left_out: Counter = Counter()
    shapes: list[LensShape] = []
    parts: list[CatalogEntry] = []

    def order(part: CatalogEntry) -> tuple:
        return (
            not has_coating_for(part, wavelengths),
            part.coating != UNCOATED,  # of the others an uncoated one, whose loss is known
            part.coating == COATING_NOT_STATED,
            part.vendor != preferred_vendor,
            part.mount_type is not None,  # the bare lens rather than the mounted one
            part.part_number,
        )

    for shape in table.shapes:
        reasons = [NO_LONGER_SOLD if part.discontinued else wanted(part) for part in shape.parts]
        allowed = [part for part, reason in zip(shape.parts, reasons, strict=True) if not reason]
        left_out.update(reason for reason in reasons if reason)
        if not allowed:
            continue
        count = len(allowed)
        surfaces = shape.surfaces
        if (
            not shape.is_traceable
            or not 2 <= len(surfaces) <= MAX_SURFACES
            or not all(surface.is_spherical for surface in surfaces)
        ):
            left_out[NOT_A_ROUND_SPHERICAL_LENS] += count
        elif clear_radius_mm(shape) < least_clear_radius_mm:
            left_out[too_narrow] += count
        elif not _glass_passes(shape, wavelengths):
            left_out[GLASS_UNSUITABLE] += count
        elif not any_coating and not any(has_coating_for(part, wavelengths) for part in allowed):
            unknown = all(part.coating == COATING_NOT_STATED for part in allowed)
            left_out[COATING_UNKNOWN if unknown else COATING_UNSUITABLE] += count
        else:
            shapes.append(shape)
            parts.append(min(allowed, key=order))
    return SearchLenses(OrientedLenses(shapes, wavelengths), parts, left_out)


class OrientedLenses:
    """Lens shapes as arrays, each both ways round, at given wavelengths.

    A lens that is the same both ways round (an equiconvex singlet) is there once. Every lens
    fills ``MAX_SURFACES`` slots: a lens with fewer surfaces has flat surfaces of no thickness
    with air on both sides behind its own, which change nothing.

    Parameters
    ----------
    shapes : list of LensShape
        Round lenses with spherical surfaces, ``MAX_SURFACES`` at most, whose glasses have an
        index at the wavelengths (``lenses_for_search`` sees to all that).
    wavelengths_nm : sequence of float
        The wavelengths, shortest first.

    Attributes
    ----------
    shapes : list of LensShape
        Those given.
    shape_index : ndarray [m] of int
        Which shape each oriented lens is.
    reversed : ndarray [m] of bool
        True where it is turned round from the catalogue's orientation.
    curvatures : ndarray [m, MAX_SURFACES]
        1 / radius, in 1/mm.
    thicknesses : ndarray [m, MAX_SURFACES]
        Behind each surface, mm; 0 behind the last.
    indices : ndarray [m, MAX_SURFACES, wavelengths]
        The refractive index behind each surface.
    clear_radius, outer_radius, length : ndarray [m]
        In mm; ``length`` is from the first vertex to the last.
    matrices : ndarray [m, wavelengths, 4]
        A, B, C, D of the paraxial ray transfer (height, angle) from the first vertex to the
        last, in air.
    power : ndarray [m, wavelengths]
        1 / focal length, in 1/mm.
    front_curvature, back_curvature : ndarray [m]
        Of the first and the last surface.
    """

    def __init__(self, shapes: list[LensShape], wavelengths_nm: Sequence[float]) -> None:
        self.shapes = shapes
        self.wavelengths_nm = np.asarray(wavelengths_nm, dtype=float)
        shape_index, turned = [], []
        for number, shape in enumerate(shapes):
            shape_index.append(number)
            turned.append(False)
            if not shape.is_symmetric:
                shape_index.append(number)
                turned.append(True)
        self.shape_index = np.array(shape_index, dtype=int)
        self.reversed = np.array(turned, dtype=bool)
        count = len(shape_index)
        arrays = surface_arrays([shapes[n] for n in shape_index], self.wavelengths_nm, turned)
        own = arrays.curvature_per_mm.shape[1] if count else 0
        self.curvatures = np.zeros((count, MAX_SURFACES))
        self.thicknesses = np.zeros((count, MAX_SURFACES))
        self.indices = np.ones((count, MAX_SURFACES, len(self.wavelengths_nm)))
        if count:
            self.curvatures[:, :own] = arrays.curvature_per_mm
            self.thicknesses[:, : own - 1] = np.diff(arrays.position_mm, axis=1)
            self.indices[:, :own] = arrays.index_after
        self.clear_radius = np.array([clear_radius_mm(shapes[n]) for n in shape_index])
        self.outer_radius = np.array([shapes[n].outer_diameter_mm / 2.0 for n in shape_index])
        self.length = self.thicknesses.sum(axis=1)
        self.matrices = self._matrices()
        self.power = -self.matrices[..., 2]
        self.front_curvature = self.curvatures[:, 0]
        surface_counts = np.array([len(shapes[n].surfaces) for n in shape_index], dtype=int)
        self.back_curvature = self.curvatures[np.arange(count), surface_counts - 1]

    def __len__(self) -> int:
        return len(self.shape_index)

    def _matrices(self) -> np.ndarray:
        """The paraxial matrix of each lens at each wavelength, from first vertex to last."""
        count, wavelength_count = len(self.shape_index), len(self.wavelengths_nm)
        index_before = np.ones((count, wavelength_count))
        a, b = np.ones_like(index_before), np.zeros_like(index_before)
        c, d = np.zeros_like(index_before), np.ones_like(index_before)
        for slot in range(MAX_SURFACES):
            index_after = self.indices[:, slot]
            curvature = self.curvatures[:, slot, None]
            # Refraction changes the angle; the transfer to the next surface, the height
            c = (index_before * c - (index_after - index_before) * curvature * a) / index_after
            d = (index_before * d - (index_after - index_before) * curvature * b) / index_after
            a = a + self.thicknesses[:, slot, None] * c
            b = b + self.thicknesses[:, slot, None] * d
            index_before = index_after
        return np.stack([a, b, c, d], axis=-1)
