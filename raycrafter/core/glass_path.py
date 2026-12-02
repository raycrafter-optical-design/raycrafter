"""What the light of one field crosses on its way through: each surface and each piece of glass.

Transmission (``transmission``, #88) and dispersion (``dispersion``, #87) are both worked out
along the **central ray** of a field: its chief ray, through the middle of the beam (or of the
aperture stop, while the fields fill it). ``central_ray_path`` traces it once and lists the
surfaces it meets and the length of its path in every piece of glass. A lens's outer faces
meet whatever fills the gap beside them: air, or a medium such as water (``media``, #186). The
air between the lenses is left out: it neither absorbs nor disperses enough to matter here. Paraxial lenses
are ideal, with no surfaces of glass, so they appear only by name.

The functions at the end answer questions about Optiland's data for a glass.

It has no Qt code.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from raycrafter.core.materials import has_own_data_set
from raycrafter.core.optic_builder import build_optic, glass
from raycrafter.core.prescription import model_glass_numbers
from raycrafter.core.ray_launch import launch_fields, trace_rays
from raycrafter.core.state import OpticalState, PlacedLens

AIR = "air"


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
    """One piece of glass the central ray crosses, and how far it goes in it."""

    element_index: int
    lens_name: str
    glass: str
    length_mm: float


@dataclass
class CentralRayPath:
    """The central ray of one field through the lenses. With nothing to give, the lists are
    empty and ``unavailable_reason`` says why."""

    field_index: int
    wavelength_nm: float
    surfaces: list[SurfaceCrossing] = field(default_factory=list)
    pieces: list[GlassPiece] = field(default_factory=list)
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
    path.paraxial_lenses = [lens.name for lens in state.lenses if lens.is_paraxial]
    real_lenses = [
        (index, element)
        for index, element in enumerate(state.elements)
        if isinstance(element, PlacedLens) and not element.is_paraxial
    ]
    if not state.lenses:
        path.unavailable_reason = "No lens on the bench"
        return path

    optic = build_optic(state)
    centre = np.zeros(1)
    (rays,) = launch_fields(state, [light], optic, centre, centre)
    trace_rays(optic, rays)
    # Where the ray met every surface, and whether it was still there: only the lenses matter,
    # so an aperture behind the last one may block it.
    points = np.column_stack(
        [np.asarray(getattr(optic.surfaces, name), dtype=float)[:, 0] for name in "xyz"]
    )
    intensity = np.asarray(optic.surfaces.intensity, dtype=float)[:, 0]
    last_lens = max(i for i, e in enumerate(state.elements) if isinstance(e, PlacedLens))
    last_number = state.surface_range(last_lens)[1]
    if not intensity[last_number] > 0.0 or not np.isfinite(points[1 : last_number + 1]).all():
        path.unavailable_reason = "The central ray of the field is blocked"
        return path

    for index, lens in real_lenses:
        first_number = state.surface_range(index)[0]
        surfaces = lens.surfaces_in_use()
        before = state.medium_behind(index - 1)  # what fills the gap in front of the lens
        for position, surface in enumerate(surfaces):
            here = first_number + position
            is_last = position == len(surfaces) - 1
            after = lens.medium_after if is_last else surface.material_after
            if before != after:
                is_outer = position == 0 or is_last
                path.surfaces.append(
                    SurfaceCrossing(index, lens.name, here, before, after, is_outer=is_outer)
                )
            if not is_last and after != AIR:
                length_mm = float(np.linalg.norm(points[here + 1] - points[here]))
                path.pieces.append(GlassPiece(index, lens.name, after, length_mm))
            before = after
    return path


# --------------------------------------------------------------------- the glass data


def refractive_index(material: str, wavelength_nm) -> np.ndarray:
    """The refractive index of a glass (or "air": 1) at each wavelength (nm)."""
    wavelengths_um = np.atleast_1d(np.asarray(wavelength_nm, dtype=float)) * 1e-3
    if material == AIR:
        return np.ones_like(wavelengths_um)
    return np.ravel(np.asarray(glass(material).n(wavelengths_um), dtype=float))


def absorption_range_nm(material: str) -> tuple[float, float] | None:
    """The wavelengths (nm) over which Optiland has absorption data for a glass; None if it
    has none.

    Optiland offers no public way to ask, and asking such a glass for its extinction
    coefficient prints a warning to standard output, which agents talk to RayCrafter on
    (see ``optiland_fix.md``).
    """
    if model_glass_numbers(material) is not None:
        return None  # two numbers say nothing about absorption
    data = glass(material)
    if data._k is None or data._k_wavelength is None:
        return None
    wavelengths_um = np.asarray(data._k_wavelength, dtype=float)
    return float(wavelengths_um.min()) * 1000.0, float(wavelengths_um.max()) * 1000.0


def dispersion_range_nm(material: str) -> tuple[float, float] | None:
    """The wavelengths (nm) a glass's dispersion formula was fitted over; None if its data do
    not say. Optiland offers no public way to ask (see ``optiland_fix.md``)."""
    if model_glass_numbers(material) is not None:
        return None
    limits_um = glass(material)._formula_wavelength_range
    if limits_um is None:
        return None
    return float(limits_um[0]) * 1000.0, float(limits_um[1]) * 1000.0


def has_dispersion_formula(material: str) -> bool:
    """True if a glass's index follows a formula. Without one it is interpolated between
    measured points, which gives no useful second derivative. Optiland offers no public way
    to ask (see ``optiland_fix.md``)."""
    if model_glass_numbers(material) is not None:
        return True  # a smooth estimate, said to be one by ``substitution_notes``
    return str(glass(material)._n_formula).startswith("formula")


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


def substituted_glass(material: str) -> str | None:
    """The other glass whose data Optiland uses for this name (e.g. N-BK7 for "BK7"), or
    None if the data are the glass's own."""
    if model_glass_numbers(material) is not None or has_own_data_set(material):
        return None
    source = Path(glass(material).filename)
    own_names = {source.stem.lower(), *(part.lower() for part in source.parts)}
    return None if material.lower() in own_names else source.stem


def substitution_notes(materials: list[str]) -> list[str]:
    """A note for each glass whose data are another's, or are only estimated."""
    notes = []
    for name in dict.fromkeys(materials):
        if model_glass_numbers(name) is not None:
            notes.append(f"{name}: its dispersion is only estimated from these two numbers")
        elif (other := substituted_glass(name)) is not None:
            notes.append(f"{name}: the data of {other} are used")
    return notes
