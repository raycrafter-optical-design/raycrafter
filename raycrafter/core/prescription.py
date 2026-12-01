"""Lens prescriptions: the surfaces of a single catalogue lens.

A prescription is a list of ``LensSurface`` objects, front to back, each holding the radius
of curvature, the distance to the next surface, the material that fills that gap and, if it
differs from surface to surface, the surface's own clear semi-diameter. This
module reads prescriptions from Zemax ZMX text (through Optiland), flips them, and computes
simple geometry such as surface sag and lens thickness. It has no Qt code.
"""

from __future__ import annotations

import re
import tempfile
import warnings
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
from optiland.fileio import load_zemax_file


@dataclass
class LensSurface:
    """One lens surface: its radius of curvature and the material that follows it.

    Attributes
    ----------
    radius : float
        Radius of curvature in mm; ``inf`` for a flat surface.
    thickness_after : float
        Distance in mm from this surface's vertex to the next one.
    material_after : str
        Glass name of the material after this surface, or ``"air"``.
    semi_aperture_mm : float or None
        Half the clear diameter of this surface, in mm; None (the default, as for catalogue
        singlets and doublets) if it is that of the whole lens.
    is_own_stop : bool
        True for the surface of a complete design where its own aperture stop is: where the
        stop is when the lens is made the stop (``raycrafter.core.stop``). A lens with no
        such surface has it at the front.
    """

    radius: float
    thickness_after: float
    material_after: str
    semi_aperture_mm: float | None = None
    is_own_stop: bool = False


def prescription_from_zmx_text(zmx_text: str, surface_apertures: bool = False) -> list[LensSurface]:
    """Parse ZMX text with Optiland and return the lens surfaces.

    The text is written to a temporary UTF-8 file because Optiland's reader needs a path.
    The object and image surfaces are dropped (the bench places its own image plane), and so
    are any leading flat air surface (the air-spaced doublets have one) and any trailing dummy
    surfaces (``without_trailing_dummies``), but never a design's stop. A surface is followed
    by glass if Optiland gives its following material a name; otherwise it is air.

    Parameters
    ----------
    zmx_text : str
        Contents of a Zemax .zmx file for one lens.
    surface_apertures : bool
        True for a complete design (``CatalogEntry.per_surface_apertures``): each surface is
        given the semi-diameter the file gives it (``DIAM``), and the file's stop is marked
        (``LensSurface.is_own_stop``) and kept, with the air about it, even in front of the
        first glass or behind the last. False (catalogue singlets and doublets): no surface
        has a clear aperture or a stop of its own.

    Returns
    -------
    list of LensSurface
        The lens surfaces, front to back, in the catalogue orientation.
    """
    with tempfile.TemporaryDirectory() as temp_dir:
        temp_path = Path(temp_dir) / "lens.zmx"
        temp_path.write_text(zmx_text, encoding="utf-8")
        with warnings.catch_warnings():
            # Optiland warns about catalogue details it cannot use; none matter for a single lens.
            warnings.simplefilter("ignore")
            loaded_optic = load_zemax_file(str(temp_path))
            surfaces = loaded_optic.surfaces.surfaces[1:-1]

    lens_surfaces = []
    for surface in surfaces:
        material_name = getattr(surface.material_post, "name", None)
        lens_surfaces.append(
            LensSurface(
                radius=float(surface.geometry.radius),
                thickness_after=float(surface.thickness),
                material_after=material_name if isinstance(material_name, str) else "air",
            )
        )

    if surface_apertures:
        _read_design_surfaces(zmx_text, lens_surfaces)

    while (
        lens_surfaces
        and np.isinf(lens_surfaces[0].radius)
        and lens_surfaces[0].material_after == "air"
        and not lens_surfaces[0].is_own_stop
    ):
        lens_surfaces.pop(0)
    return without_trailing_dummies(lens_surfaces)


def _read_design_surfaces(zmx_text: str, lens_surfaces: list[LensSurface]) -> None:
    """Give each surface the semi-diameter (``DIAM``) the file gives it, and mark the stop.
    Optiland's reader keeps only the stop's size, so the file's text is read here.

    ``lens_surfaces`` are the file's surfaces between its object and image. Those behind both
    the last glass and the stop are left without one: they are no part of the lens.
    """
    blocks = re.split(r"(?m)^SURF\s+\d+\s*$", zmx_text)[2:]  # from SURF 1 on
    blocks = blocks[: len(lens_surfaces)]
    stop = next(
        (number for number, block in enumerate(blocks) if re.search(r"(?m)^\s*STOP\b", block)), -1
    )
    last_back_face = max(
        (
            number + 1
            for number, surface in enumerate(lens_surfaces)
            if surface.material_after != "air"
        ),
        default=-1,
    )
    for surface, block in zip(lens_surfaces[: max(stop, last_back_face) + 1], blocks):
        semi_diameter = re.search(r"(?m)^\s*DIAM\s+(\S+)", block)
        if semi_diameter:
            surface.semi_aperture_mm = float(semi_diameter.group(1))
    # A stop listed in front of the first glass but a negative distance from it stands for a
    # pupil seen inside the lens: no part is there, so it is not kept.
    first_glass = next(
        (n for n, surface in enumerate(lens_surfaces) if surface.material_after != "air"), 0
    )
    is_virtual = any(surface.thickness_after < 0 for surface in lens_surfaces[stop:first_glass])
    if 0 <= stop < len(lens_surfaces) and not is_virtual:
        lens_surfaces[stop].is_own_stop = True


def without_trailing_dummies(lens_surfaces: list[LensSurface]) -> list[LensSurface]:
    """The surfaces without any dummy ones at the back: flat, with air on both sides.

    Nothing happens to the light at such a surface, but left in place it would make the air in
    front of it count as part of the lens (#147). A flat back face of a piece of glass has
    glass in front of it, so it is kept; so is a surface with a clear aperture of its own,
    which blocks light (a design's stop behind its glass).
    """
    kept = list(lens_surfaces)
    while (
        len(kept) >= 2
        and np.isinf(kept[-1].radius)
        and kept[-1].material_after == "air"
        and kept[-2].material_after == "air"
        and kept[-1].semi_aperture_mm is None
    ):
        kept.pop()
    return kept


@dataclass(frozen=True)
class GlassElement:
    """One piece of glass of a lens, between two of its surfaces.

    Each face reaches its own clear radius; the element reaches the wider of the two, the
    narrower face being flat from its own rim out to there.

    Attributes
    ----------
    front_radius, back_radius : float
        Radii of curvature of its two surfaces in mm; ``inf`` for a flat one.
    front_z, back_z : float
        z of the two surfaces' vertices in mm, from the lens's front vertex.
    material : str
        The glass name.
    front_semi_aperture_mm, back_semi_aperture_mm : float
        Half the clear diameter of each face, in mm.
    """

    front_radius: float
    front_z: float
    back_radius: float
    back_z: float
    material: str
    front_semi_aperture_mm: float
    back_semi_aperture_mm: float

    @property
    def outer_radius_mm(self) -> float:
        """How far from the axis the element reaches (mm)."""
        return max(self.front_semi_aperture_mm, self.back_semi_aperture_mm)

    def thickness_at_mm(self, heights: np.ndarray) -> np.ndarray:
        """The glass thickness along z (mm) at these distances from the axis."""
        front = face_sag(self.front_radius, heights, self.front_semi_aperture_mm)
        back = face_sag(self.back_radius, heights, self.back_semi_aperture_mm)
        return self.back_z + back - (self.front_z + front)


def glass_elements(
    lens_surfaces: list[LensSurface], lens_semi_aperture_mm: float
) -> list[GlassElement]:
    """The pieces of glass of a lens, front to back; the air gaps between them are left out.

    The cemented face of a doublet belongs to both of its elements. A surface with no clear
    aperture of its own has the lens's, ``lens_semi_aperture_mm``.
    """
    elements = []
    vertex_z = 0.0
    for front, back in zip(lens_surfaces[:-1], lens_surfaces[1:]):
        back_vertex_z = vertex_z + front.thickness_after
        if front.material_after != "air":
            front_semi_mm, back_semi_mm = (
                lens_semi_aperture_mm
                if surface.semi_aperture_mm is None
                else surface.semi_aperture_mm
                for surface in (front, back)
            )
            elements.append(
                GlassElement(
                    front.radius,
                    vertex_z,
                    back.radius,
                    back_vertex_z,
                    front.material_after,
                    front_semi_mm,
                    back_semi_mm,
                )
            )
        vertex_z = back_vertex_z
    return elements


def surfaces_in_air(lens_surfaces: list[LensSurface]) -> list[tuple[int, float]]:
    """The surfaces with air on both sides, such as the stop inside a complete design: each
    one's number, and the z of its vertex (mm) from the lens's front vertex."""
    found = []
    vertex_z = 0.0
    material_before = "air"
    for number, surface in enumerate(lens_surfaces):
        if material_before == "air" and surface.material_after == "air":
            found.append((number, vertex_z))
        material_before = surface.material_after
        vertex_z += surface.thickness_after
    return found


def surface_sag(radius: float, height: np.ndarray) -> np.ndarray:
    """Sag (z displacement from the vertex, mm) of a spherical surface at the given heights.

    A flat surface (infinite radius) has no sag. Heights beyond the sphere are clipped.
    """
    if np.isinf(radius):
        return np.zeros_like(height, dtype=float)
    return radius - np.sign(radius) * np.sqrt(np.maximum(radius**2 - height**2, 0.0))


def face_sag(radius: float, heights: np.ndarray, semi_aperture_mm: float) -> np.ndarray:
    """The sag (mm) of a lens face at these distances from the axis: that of its surface out
    to its own clear radius, and flat beyond it."""
    return surface_sag(radius, np.minimum(heights, semi_aperture_mm))


def flipped_prescription(lens_surfaces: list[LensSurface]) -> list[LensSurface]:
    """Return the lens turned around: surface order reversed and radii negated.

    The glass that followed surface k now precedes it, so each surface takes the thickness
    and material that used to sit *before* it in the original order. Its clear aperture, and
    its being the stop, stay with it.
    """
    surface_count = len(lens_surfaces)
    flipped = []
    for new_index in range(surface_count):
        old_index = surface_count - 1 - new_index
        previous_old_index = old_index - 1
        if previous_old_index >= 0:
            thickness = lens_surfaces[previous_old_index].thickness_after
            material = lens_surfaces[previous_old_index].material_after
        else:
            thickness, material = 0.0, "air"
        old = lens_surfaces[old_index]
        flipped.append(
            replace(old, radius=-old.radius, thickness_after=thickness, material_after=material)
        )
    return flipped


def lens_thickness(lens_surfaces: list[LensSurface]) -> float:
    """Distance (mm) from the front vertex to the back vertex: the sum of the glass thicknesses."""
    return sum(surface.thickness_after for surface in lens_surfaces[:-1])
