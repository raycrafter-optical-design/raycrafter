"""The table of lens shapes that a search over catalogue lenses works on (#593).

Thousands of catalogue parts share far fewer *shapes*: the same glass is sold with several
coatings, mounted and unmounted. A search traces a shape once and lists its parts afterwards.

- ``LensShape``: one round lens with spherical surfaces (a singlet, a cemented doublet or triplet,
  an air-spaced doublet), with the parts that have it (``ShapePart``).
- ``catalogue_shapes``: every shape of the catalogue that a search can use, and how many parts
  were left out and why.
- ``OrientedLenses``: the shapes as arrays for given wavelengths, each shape both ways round, in
  the fixed number of surface slots (``MAX_SURFACES``) that the fast code (``fast_trace``) wants.

Aspheres, cylinders, rectangular lenses, mirrors, complete designs and discontinued parts are not
shapes. The module is kept small and on its own, so that the recipes of #593 can share one table.
It has no Qt code.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

import numpy as np

from raycrafter.core.glass_path import AIR, refractive_index
from raycrafter.core.prescription import prescription_from_zmx_text
from raycrafter.lenscatalog.catalog import (
    COATING_NOT_STATED,
    DESIGN_CATEGORIES,
    UNCOATED,
    CatalogEntry,
    LensCatalog,
)

MAX_SURFACES = 4  # a cemented triplet, or an air-spaced doublet
# The share of a lens's radius that is taken as clear where its maker states no clear aperture.
CLEAR_SHARE_WHERE_NOT_STATED = 0.95
# A glass with an index above this at the wavelengths asked for is an infrared material
# (silicon, germanium, zinc selenide), which a search in the visible or near infrared leaves out.
HIGHEST_INDEX = 2.2

# Why a part is not in the table (the keys of ``catalogue_shapes``'s count)
OTHER_SUPPLIER = "of another supplier"
NOT_A_ROUND_SPHERICAL_LENS = "not a round lens with spherical surfaces"
NO_LONGER_SOLD = "no longer sold"
WRONG_SIZE = "too narrow or too wide"
LEFT_OUT_BY_NAME = "left out by name"
COATING_UNKNOWN = "coating not stated"
COATING_UNSUITABLE = "no coating for these wavelengths"
INFRARED_MATERIAL = "an infrared material"


@dataclass(frozen=True)
class ShapePart:
    """One catalogue part that has a shape.

    Attributes
    ----------
    vendor, part_number, coating : str
        As in the catalogue.
    coating_range_nm : tuple of float or None
        The wavelengths its coating is made for; None for an uncoated lens or one whose coating
        is not stated.
    gaps_nm : tuple
        Ranges inside ``coating_range_nm`` that the coating does not cover.
    mounted : bool
        True for a lens sold in a mount.
    """

    vendor: str
    part_number: str
    coating: str
    coating_range_nm: tuple[float, float] | None
    gaps_nm: tuple[tuple[float, float], ...]
    mounted: bool

    def suits(self, wavelengths_nm: Sequence[float]) -> bool:
        """True if the part is sold with a coating made for all of the wavelengths."""
        if self.coating_range_nm is None:
            return False
        shortest, longest = min(wavelengths_nm), max(wavelengths_nm)
        low, high = self.coating_range_nm
        in_a_gap = any(gap[0] < longest and gap[1] > shortest for gap in self.gaps_nm)
        return low <= shortest and high >= longest and not in_a_gap


@dataclass
class LensShape:
    """One lens shape, in the catalogue's orientation.

    Attributes
    ----------
    radii_mm : tuple of float
        Of each surface, front to back; infinity for a flat one.
    thicknesses_mm : tuple of float
        Along the axis behind each surface; 0 behind the last.
    materials : tuple of str
        Behind each surface; air behind the last (and inside an air-spaced doublet).
    clear_radius_mm : float
        The radius inside which the light must stay: the maker's stated clear aperture, or
        ``CLEAR_SHARE_WHERE_NOT_STATED`` of the lens's radius.
    outer_radius_mm : float
        Of the glass.
    focal_length_mm : float
        As the catalogue states it.
    category : str
        The catalogue's category of its parts.
    parts : list of ShapePart
        The parts that have this shape.
    """

    radii_mm: tuple[float, ...]
    thicknesses_mm: tuple[float, ...]
    materials: tuple[str, ...]
    clear_radius_mm: float
    outer_radius_mm: float
    focal_length_mm: float
    category: str
    parts: list[ShapePart] = field(default_factory=list)

    @property
    def glass_key(self) -> tuple:
        """What makes two lenses the same glass, whatever their diameter, coating or mount."""
        return (
            tuple(round(radius, 3) for radius in self.radii_mm),
            tuple(round(thickness, 3) for thickness in self.thicknesses_mm),
            self.materials,
        )


def _shape_of(entry: CatalogEntry) -> LensShape | None:
    """The shape of a catalogue lens, or None if it is not a round lens with spherical surfaces
    that fits the surface slots."""
    try:
        surfaces = prescription_from_zmx_text(entry.zmx_text, entry.per_surface_apertures)
    except Exception:  # a file that cannot be read is not a lens a search can use
        return None
    if not 2 <= len(surfaces) <= MAX_SURFACES or not all(s.is_spherical for s in surfaces):
        return None
    last = len(surfaces) - 1
    semi_apertures = [s.semi_aperture_mm for s in surfaces if s.semi_aperture_mm]
    radius_mm = min([entry.semi_aperture, *semi_apertures])
    if entry.stated_clear_mm:
        clear_radius_mm = min(radius_mm, min(entry.stated_clear_mm) / 2.0)
    else:
        clear_radius_mm = CLEAR_SHARE_WHERE_NOT_STATED * radius_mm
    return LensShape(
        radii_mm=tuple(float(s.radius) for s in surfaces),
        thicknesses_mm=tuple(
            float(s.thickness_after) if n < last else 0.0 for n, s in enumerate(surfaces)
        ),
        materials=tuple(s.material_after if n < last else AIR for n, s in enumerate(surfaces)),
        clear_radius_mm=float(clear_radius_mm),
        outer_radius_mm=entry.glass_diameter_mm / 2.0,
        focal_length_mm=float(entry.focal_length),
        category=entry.category,
    )


def catalogue_shapes(
    catalog: LensCatalog,
    vendors: Sequence[str],
    wanted: Callable[[CatalogEntry], str | None] | None = None,
) -> tuple[list[LensShape], Counter]:
    """Every lens shape of a catalogue that a search can use.

    Parameters
    ----------
    catalog : LensCatalog
        The catalogue.
    vendors : sequence of str
        The suppliers whose parts are taken.
    wanted : callable, optional
        Asked of each part before its file is read (which takes a millisecond or two each):
        None to take it, or the reason it is left out (one of this module's reasons, or the
        caller's own).

    Returns
    -------
    shapes : list of LensShape
        In a fixed order (by supplier and part number of each shape's first part), so that a
        search gives the same answer every time.
    left_out : Counter
        How many parts were left out, by reason.
    """
    shapes: dict[tuple, LensShape] = {}
    left_out: Counter = Counter()
    entries = sorted(catalog.values(), key=lambda entry: (entry.vendor, entry.part_number))
    for entry in entries:
        if entry.vendor not in vendors:
            left_out[OTHER_SUPPLIER] += 1
            continue
        if entry.is_mirror or entry.rectangle_mm or entry.category in DESIGN_CATEGORIES:
            left_out[NOT_A_ROUND_SPHERICAL_LENS] += 1
            continue
        if entry.discontinued:
            left_out[NO_LONGER_SOLD] += 1
            continue
        reason = wanted(entry) if wanted is not None else None
        if reason is not None:
            left_out[reason] += 1
            continue
        shape = _shape_of(entry)
        if shape is None:
            left_out[NOT_A_ROUND_SPHERICAL_LENS] += 1
            continue
        key = (shape.glass_key, round(shape.outer_radius_mm, 2))
        kept = shapes.setdefault(key, shape)
        kept.clear_radius_mm = min(kept.clear_radius_mm, shape.clear_radius_mm)
        kept.parts.append(
            ShapePart(
                entry.vendor,
                entry.part_number,
                entry.coating,
                entry.coating_range_nm,
                tuple(entry.gaps_nm),
                entry.mount_type is not None,
            )
        )
    return list(shapes.values()), left_out


def parts_for(shape: LensShape, wavelengths_nm: Sequence[float], any_coating: bool) -> list:
    """The parts of a shape that a search may use: those with a coating made for all the
    wavelengths, or, with ``any_coating``, every part (uncoated ones last but for those whose
    coating is not stated)."""
    suitable = [part for part in shape.parts if part.suits(wavelengths_nm)]
    if not any_coating:
        return suitable
    others = [part for part in shape.parts if part not in suitable]
    others.sort(key=lambda part: (part.coating == COATING_NOT_STATED, part.coating == UNCOATED))
    return suitable + others


def why_no_part(shape: LensShape) -> str:
    """Why a shape has no part with a coating for the wavelengths: one of the reasons above."""
    if all(part.coating == COATING_NOT_STATED for part in shape.parts):
        return COATING_UNKNOWN
    return COATING_UNSUITABLE


class OrientedLenses:
    """Lens shapes as arrays, each both ways round, at given wavelengths.

    A lens that is the same both ways round (an equiconvex singlet) is there once. Every lens
    fills ``MAX_SURFACES`` slots: a lens with fewer surfaces has flat surfaces of no thickness
    with air on both sides behind its own, which change nothing.

    Parameters
    ----------
    shapes : list of LensShape
        The shapes; those with a glass whose index is unknown at a wavelength, or above
        ``HIGHEST_INDEX``, are left out (``left_out`` counts their parts).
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
        self.left_out: Counter = Counter()
        index_of_glass: dict[str, np.ndarray | None] = {}
        curvatures, thicknesses, indices, shape_index, turned = [], [], [], [], []
        for number, shape in enumerate(shapes):
            glass_indices = [self._index(index_of_glass, name) for name in shape.materials]
            if any(index is None for index in glass_indices):
                self.left_out[INFRARED_MATERIAL] += len(shape.parts)
                continue
            count = len(shape.radii_mm)
            padding = MAX_SURFACES - count
            both_ways = [(shape.radii_mm, shape.thicknesses_mm, glass_indices)]
            symmetric = count == 2 and abs(shape.radii_mm[0] + shape.radii_mm[1]) < 1e-6
            if not symmetric:
                both_ways.append(
                    (
                        tuple(-radius for radius in reversed(shape.radii_mm)),
                        (*reversed(shape.thicknesses_mm[:-1]), 0.0),
                        [*reversed(glass_indices[:-1]), glass_indices[-1]],
                    )
                )
            for way, (radii, behind, index) in enumerate(both_ways):
                curvatures.append(
                    [0.0 if np.isinf(radius) else 1.0 / radius for radius in radii] + [0.0] * padding
                )
                thicknesses.append([*behind, *([0.0] * padding)])
                indices.append(np.vstack([*index, *([np.ones_like(index[0])] * padding)]))
                shape_index.append(number)
                turned.append(way == 1)
        wavelength_count = len(self.wavelengths_nm)
        self.curvatures = np.array(curvatures, dtype=float).reshape(-1, MAX_SURFACES)
        self.thicknesses = np.array(thicknesses, dtype=float).reshape(-1, MAX_SURFACES)
        self.indices = np.array(indices, dtype=float).reshape(-1, MAX_SURFACES, wavelength_count)
        self.shape_index = np.array(shape_index, dtype=int)
        self.reversed = np.array(turned, dtype=bool)
        self.clear_radius = np.array([shapes[n].clear_radius_mm for n in shape_index], dtype=float)
        self.outer_radius = np.array([shapes[n].outer_radius_mm for n in shape_index], dtype=float)
        self.length = self.thicknesses.sum(axis=1)
        self.matrices = self._matrices()
        self.power = -self.matrices[..., 2]
        self.front_curvature = self.curvatures[:, 0]
        surface_counts = np.array([len(shapes[n].radii_mm) for n in shape_index], dtype=int)
        self.back_curvature = self.curvatures[np.arange(len(shape_index)), surface_counts - 1]

    def __len__(self) -> int:
        return len(self.shape_index)

    def _index(self, known: dict[str, np.ndarray | None], material: str) -> np.ndarray | None:
        """A glass's index at the wavelengths; None if it is unknown or an infrared material."""
        if material not in known:
            try:
                index = refractive_index(material, self.wavelengths_nm)
                usable = bool(np.all(np.isfinite(index)) and np.all(index < HIGHEST_INDEX))
            except Exception:  # no data for this glass at these wavelengths
                usable = False
            known[material] = np.array(index, dtype=float) if usable else None
        return known[material]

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
