"""What the light of one field crosses on its way through: each surface and each piece of glass.

Transmission (``transmission``, #88) and dispersion (``dispersion``, #87) are both worked out
along the **central ray** of a field: its chief ray, through the middle of the beam (or of the
aperture stop, while the fields fill it). ``central_ray_path`` traces it once and lists the
surfaces it meets and the length of its path in every piece of glass. A lens's outer faces
meet whatever fills the gap beside them: air, or a medium such as water (``media``, #186), and
the path through each filled gap is listed too (``CentralRayPath.media``, #188), from the
source plane to the image plane. The air between the lenses is left out: it neither absorbs
nor disperses enough to matter here. Paraxial lenses
are ideal, with no surfaces of glass, so they appear only by name. A black box's glass is not
known: it is listed by name with the ray the surrogate takes (``BlackBoxCrossing``), which gives
its GDD (``dispersion``, #289) but no transmission, which has no data for a box
(``transmission.black_box_reason``).

The functions at the end answer questions about Optiland's data for a glass.

It has no Qt code.
"""

from __future__ import annotations

import functools
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from optiland.materials import Material
from optiland.materials.base import BaseMaterial

from raycrafter.core.black_box import Surrogate
from raycrafter.core.element_drawing import face_z
from raycrafter.core.gaps import SOURCE_GAP_INDEX
from raycrafter.core.glass_catalogues import formula_range_um, has_formula
from raycrafter.core.image_surface import image_sag_mm, image_shape
from raycrafter.core.materials import absorption_source, material_label
from raycrafter.core.optic_builder import build_optic, glass
from raycrafter.core.prescription import model_glass_numbers
from raycrafter.core.ray_launch import (
    launch_fields,
    trace_reference_rays,
)
from raycrafter.core.state import AnyElement, OpticalState, PlacedLens, PlacedMirror, is_focusing

AIR = "air"
_K_SAMPLES = 200  # where a glass's absorption table is looked at for any absorption


@dataclass(frozen=True)
class SurfaceCrossing:
    """One lens surface the central ray crosses."""

    element_index: int
    lens_name: str
    surface_number: int  # as in ``OpticalState.surface_range`` (the object is surface 0)
    material_before: str  # a glass name, a medium's, or "air"
    material_after: str
    is_outer: bool = False  # a lens's first or last face, which meets the gap beside it


@dataclass(frozen=True)
class GlassPiece:
    """One piece of glass the central ray crosses, and how far it goes in it. For a medium
    filling a gap, ``element_index`` is the gap's (``SOURCE_GAP_INDEX`` for the gap from the
    source plane) and ``lens_name`` says which gap it is."""

    element_index: int
    lens_name: str
    glass: str
    length_mm: float


@dataclass(frozen=True)
class BlackBoxCrossing:
    """A black box the central ray crosses (#266). It is two flat surfaces in air
    (``placement.black_box_surfaces``): no glass is known, but the surrogate has the optical
    path against wavelength of the ray that enters it, which is ``ray``: ``(x_mm, y_mm, cos_x, cos_y)``
    on its input plane (NaN if the ray is outside the beam it was fitted to)."""

    element_index: int
    lens_name: str
    surrogate: Surrogate
    ray: tuple[float, float, float, float]
    wavelength_um: float


@dataclass
class CentralRayPath:
    """The central ray of one field through the lenses. With nothing to give, the lists are
    empty and ``unavailable_reason`` says why."""

    field_index: int
    wavelength_nm: float
    surfaces: list[SurfaceCrossing] = field(default_factory=list)
    pieces: list[GlassPiece] = field(default_factory=list)
    media: list[GlassPiece] = field(default_factory=list)  # the filled gaps, front to back
    black_boxes: list[BlackBoxCrossing] = field(default_factory=list)
    paraxial_lenses: list[str] = field(default_factory=list)
    unavailable_reason: str = ""


def central_ray_path(state: OpticalState, field_index: int | None = None) -> CentralRayPath:
    """Trace the central ray of a field (default: the selected one) and list what it crosses.

    Raises
    ------
    IndexError
        If there is no such field.
    """
    number = state.selected_field_index if field_index is None else field_index
    if not 0 <= number < len(state.fields):
        raise IndexError(f"There is no field {number}")
    light = state.fields[number]
    path = CentralRayPath(number, light.wavelength_nm)
    # Ideal lenses only: a datasheet objective has glass, if unknown (transmission.objectives_not_known)
    path.paraxial_lenses = [lens.name for lens in state.lenses if lens.is_ideal_thin_lens]
    real_lenses = [
        (index, element)
        for index, element in enumerate(state.elements)
        if isinstance(element, PlacedLens) and not element.is_paraxial and not element.is_black_box
    ]
    if not state.focusing_elements:
        path.unavailable_reason = "No lens on the bench"
        return path
    optic = build_optic(state)
    centre = np.zeros(1)
    (rays,) = launch_fields(state, [light], optic, centre, centre)
    trace_reference_rays(optic, rays)  # an obstruction does not stop it (#374)
    # Where the ray met every surface, and whether it was still there: only the lenses (and
    # curved mirrors) matter,
    # so an aperture behind the last one may block it.
    points = np.column_stack(
        [np.asarray(getattr(optic.surfaces, name), dtype=float)[:, 0] for name in "xyz"]
    )
    intensity = np.asarray(optic.surfaces.intensity, dtype=float)[:, 0]
    last_lens = max(i for i, e in enumerate(state.elements) if is_focusing(e))
    last_number = state.surface_range(last_lens)[1]
    if not intensity[last_number] > 0.0 or not np.isfinite(points[1 : last_number + 1]).all():
        path.unavailable_reason = "The central ray of the field is blocked"
        return path

    path.surfaces = surface_crossings(state)
    for index, lens in real_lenses:
        first_number = state.surface_range(index)[0]
        for position, surface in enumerate(lens.surfaces_in_use()[:-1]):
            if surface.material_after != AIR:
                here = first_number + position
                length_mm = float(np.linalg.norm(points[here + 1] - points[here]))
                path.pieces.append(GlassPiece(index, lens.name, surface.material_after, length_mm))
    path.media = _medium_pieces(state, points)
    path.black_boxes = _black_box_crossings(state, optic, light.wavelength_nm)
    return path


def surface_crossings(state: OpticalState) -> list[SurfaceCrossing]:
    """Every surface of the design's lenses of real glass at which the material changes, in the
    order the light meets them. A lens's outer faces meet whatever fills the gap beside them.
    Nothing is traced."""
    crossings = []
    for index, lens in enumerate(state.elements):
        if not isinstance(lens, PlacedLens) or lens.is_paraxial or lens.is_black_box:
            continue
        first_number = state.surface_range(index)[0]
        surfaces = lens.surfaces_in_use()
        before = state.medium_behind(index - 1)  # what fills the gap in front of the lens
        for position, surface in enumerate(surfaces):
            is_last = position == len(surfaces) - 1
            after = lens.medium_after if is_last else surface.material_after
            if before != after:
                crossings.append(
                    SurfaceCrossing(
                        index,
                        lens.name,
                        first_number + position,
                        before,
                        after,
                        is_outer=position == 0 or is_last,
                    )
                )
            before = after
    return crossings


def _black_box_crossings(
    state: OpticalState, optic: Any, wavelength_nm: float
) -> list[BlackBoxCrossing]:
    """Each black box on the bench, with the central ray as it entered it (from the trace of
    ``optic`` just made)."""
    crossings = []
    for index, element in enumerate(state.elements):
        if not (isinstance(element, PlacedLens) and element.is_black_box):
            continue
        interaction = optic.surfaces[state.surface_range(index)[0]].interaction_model
        x_mm, y_mm, cos_x, cos_y = (float(value) for value in interaction.input_rays[0])
        crossings.append(
            BlackBoxCrossing(
                index,
                element.name,
                interaction.surrogate,
                (x_mm, y_mm, cos_x, cos_y),
                wavelength_nm * 1e-3,
            )
        )
    return crossings


def _is_objective(element: AnyElement) -> bool:
    return isinstance(element, PlacedLens) and element.is_objective


def _medium_edge_z(element: AnyElement, at_back: bool) -> float:
    """Where (bench z, mm) a medium beside this element ends: at its plane, or at the end of a
    datasheet objective's housing, whose inside holds none of it."""
    return float(face_z(element, np.zeros(1), at_back)[0])


def _medium_pieces(state: OpticalState, points: np.ndarray) -> list[GlassPiece]:
    """The central ray's path through each filled gap.

    ``points`` is where it met every surface (the object is surface 0, the image plane the
    last). The gap from the source plane is measured from where the ray crosses that plane,
    not from the object surface, which may be far in front of it; and a gap beside an open
    aperture, which has no surface, from or to where the ray crosses the aperture's plane.
    """
    elements = state.elements
    image_number = len(points) - 1
    # Optiland's z is RayCrafter's shifted: the image surface's vertex is at state.image_z.
    end_x, end_y, end_z = points[image_number]
    z_shift = state.image_z + float(image_sag_mm(image_shape(state), end_x, end_y)) - end_z

    def crossing(start: np.ndarray, end: np.ndarray, bench_z: float) -> np.ndarray:
        """Where the ray between two points crosses the plane at ``bench_z``."""
        if end[2] == start[2]:
            return start
        fraction = (bench_z - z_shift - start[2]) / (end[2] - start[2])
        return start + float(np.clip(fraction, 0.0, 1.0)) * (end - start)

    pieces = []
    for gap_index in range(SOURCE_GAP_INDEX, len(elements)):
        medium = state.medium_behind(gap_index)
        if medium == AIR:
            continue
        # The surfaces the gap lies between, and the planes it is cut off at, if any
        is_first, is_last = gap_index == SOURCE_GAP_INDEX, gap_index == len(elements) - 1
        start_number = 0 if is_first else state.surface_range(gap_index)[1]
        end_number = image_number if is_last else state.surface_range(gap_index + 1)[0]
        before, behind = points[start_number], points[end_number]
        start, end = before, behind
        if is_first:
            name = f"{material_label(medium)}, from the source plane"
            start = crossing(before, behind, state.source_z)
        else:
            name = f"{material_label(medium)}, behind {elements[gap_index].name}"
            if not elements[gap_index].surface_count or _is_objective(elements[gap_index]):
                start = crossing(before, behind, _medium_edge_z(elements[gap_index], True))
        if not is_last and (
            not elements[gap_index + 1].surface_count or _is_objective(elements[gap_index + 1])
        ):
            end = crossing(before, behind, _medium_edge_z(elements[gap_index + 1], False))
        length_mm = float(np.linalg.norm(end - start))
        if length_mm > 0.0:
            pieces.append(GlassPiece(gap_index, name, medium, length_mm))
    return pieces


# --------------------------------------------------------------------- the glass data


def refractive_index(material: str, wavelength_nm) -> np.ndarray:
    """The refractive index of a glass (or "air": 1) at each wavelength (nm)."""
    wavelengths_um = np.atleast_1d(np.asarray(wavelength_nm, dtype=float)) * 1e-3
    if material == AIR:
        return np.ones_like(wavelengths_um)
    return np.ravel(np.asarray(glass(material).n(wavelengths_um), dtype=float))


@functools.cache
def absorption_data(material: str) -> BaseMaterial:
    """Optiland's material holding a glass's or medium's absorption: its own, or the data set
    ``materials.absorption_source`` names (water's)."""
    source = absorption_source(material)
    if source is None:
        return glass(material)
    return Material(source.optiland_name, reference=source.reference)


@functools.cache
def absorption_range_nm(material: str) -> tuple[float, float] | None:
    """The wavelengths (nm) over which Optiland has absorption data for a glass; None if it
    has none. A table that says the glass absorbs nothing at any wavelength is none: it is a
    maker's catalogue with the column left at 1, as for B270, which does absorb (#540)."""
    if model_glass_numbers(material) is not None:
        return None  # two numbers say nothing about absorption
    data = absorption_data(material)
    limits = data.spectral_range("k")
    if limits is None:
        return None
    k = np.ravel(np.asarray(data.k(np.linspace(*limits, _K_SAMPLES)), dtype=float))
    return _range_in_nm(limits) if np.any(k > 0.0) else None


def dispersion_range_nm(material: str) -> tuple[float, float] | None:
    """The wavelengths (nm) a glass's dispersion formula was fitted over; None if its data do
    not say."""
    if model_glass_numbers(material) is not None:
        return None
    return _range_in_nm(formula_range_um(glass(material)))


def _range_in_nm(range_um: tuple[float, float] | None) -> tuple[float, float] | None:
    """A range of wavelengths in nm, from one in um; None stays None."""
    return None if range_um is None else (range_um[0] * 1000.0, range_um[1] * 1000.0)


def has_dispersion_formula(material: str) -> bool:
    """True if a glass's index follows a formula. Without one it is interpolated between
    measured points, which gives no useful second derivative."""
    if model_glass_numbers(material) is not None:
        return True  # a smooth estimate, said to be one by ``substitution_notes``
    return has_formula(glass(material))


def formula_range_notes(state: OpticalState, wavelengths_nm: list[float]) -> list[str]:
    """A note for each glass on the bench whose dispersion formula does not cover all of the
    wavelengths: its index there is a guess."""
    materials = dict.fromkeys(
        surface.material_after
        for lens in state.lenses
        if not lens.is_paraxial
        for surface in lens.surfaces_in_use()
        if surface.material_after != AIR
    )
    notes = []
    for material in materials:
        fitted = dispersion_range_nm(material)
        if fitted is None:
            continue
        outside = [value for value in wavelengths_nm if not fitted[0] <= value <= fitted[1]]
        if outside:
            listed = ", ".join(f"{value:g}" for value in outside)
            notes.append(
                f"{listed} nm: outside the dispersion formula of {material} "
                f"({fitted[0]:.0f} to {fitted[1]:.0f} nm)"
            )
    return notes


def extrapolated_index_warnings(state: OpticalState) -> list[str]:
    """``formula_range_notes`` at the design's own wavelengths, as warnings about the bench: every
    result there rests on an index that is carried on beyond what was measured."""
    wavelengths_nm = sorted({light.wavelength_nm for light in state.fields})
    return [
        f"{note}, so its index is extrapolated"
        for note in formula_range_notes(state, wavelengths_nm)
    ]


def substitution_notes(materials: list[str]) -> list[str]:
    """A note for each glass whose dispersion is only estimated (a model glass: every other
    glass is a catalogue's own, ``glass_catalogues``)."""
    return [
        f"{name}: its dispersion is only estimated from its index and Abbe number"
        for name in dict.fromkeys(materials)
        if model_glass_numbers(name) is not None
    ]


def mirrors_word(state: OpticalState) -> str:
    """How the notes name the bench's mirrors: "Fold mirrors" if every one is flat, else
    "Mirrors" (a curved one is there)."""
    curved = any(
        isinstance(element, PlacedMirror) and element.is_curved for element in state.elements
    )
    return "Mirrors" if curved else "Fold mirrors"
