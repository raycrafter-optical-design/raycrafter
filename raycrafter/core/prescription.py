"""Lens prescriptions: the surfaces of a single catalogue lens.

A prescription is a list of ``LensSurface`` objects, front to back, each holding the shape of
the surface, the distance to the next surface and the material that fills that gap. This
module reads prescriptions from Zemax ZMX text (through Optiland), flips them, and computes
simple geometry such as surface sag and lens thickness. It has no Qt code.

The shape of a surface is a sphere or a flat, or an even asphere (#2): its sag, the distance
along z from the vertex at a height h from the axis, is

    z(h) = c h^2 / (1 + sqrt(1 - (1 + k) c^2 h^2)) + a_1 h^2 + a_2 h^4 + a_3 h^6 + ...

with c the curvature (1 / radius), k the conic constant and a_i the aspheric coefficients, as
in Zemax's ``EVENASPH`` surface and Optiland's ``even_asphere``. The coefficient of h^2, a_1,
must be zero, and there are at most eight (``unsupported_asphere_reason``).
"""

from __future__ import annotations

import math
import tempfile
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from optiland.fileio import load_zemax_file
from optiland.geometries import EvenAsphere, Plane, StandardGeometry

# Zemax's even asphere, which lens files use, has the terms h^2 to h^16.
MAX_ASPHERIC_COEFFICIENTS = 8


@dataclass
class LensSurface:
    """One lens surface: its shape and the material that follows it.

    Attributes
    ----------
    radius : float
        Radius of curvature at the vertex in mm; ``inf`` for a flat base.
    thickness_after : float
        Distance in mm from this surface's vertex to the next one.
    material_after : str
        Glass name of the material after this surface, or ``"air"``.
    conic : float
        Conic constant k: 0 for a sphere, -1 for a paraboloid. Always 0 on a flat base,
        where it changes nothing.
    aspheric_coefficients : tuple of float
        a_1, a_2, ... of the terms a_i h^(2i) of the sag (see the module docstring), each in
        mm^(1 - 2i). Empty for a plain conic surface; trailing zeros are dropped.
    """

    radius: float
    thickness_after: float
    material_after: str
    conic: float = 0.0
    aspheric_coefficients: tuple[float, ...] = ()

    def __post_init__(self) -> None:
        # One form for one shape, so that equal surfaces compare equal. JSON gives a list.
        coefficients = [float(value) for value in self.aspheric_coefficients]
        while coefficients and coefficients[-1] == 0.0:
            coefficients.pop()
        self.aspheric_coefficients = tuple(coefficients)
        if math.isinf(self.radius):
            self.conic = 0.0

    @property
    def is_flat(self) -> bool:
        """True for a plane."""
        return math.isinf(self.radius) and not self.aspheric_coefficients

    @property
    def is_spherical(self) -> bool:
        """True for a sphere or a plane: no conic constant and no aspheric terms."""
        return self.conic == 0.0 and not self.aspheric_coefficients

    @property
    def reach_mm(self) -> float:
        """How far from the axis the surface exists (mm): a sphere ends at its radius.

        Infinite for a flat base, a paraboloid or a hyperboloid.
        """
        if math.isinf(self.radius) or self.conic <= -1.0:
            return math.inf
        return abs(self.radius) / math.sqrt(1.0 + self.conic)


def prescription_from_zmx_text(zmx_text: str) -> list[LensSurface]:
    """Parse ZMX text with Optiland and return the lens surfaces.

    The text is written to a temporary UTF-8 file because Optiland's reader needs a path.
    The object and image surfaces are dropped (the bench places its own image plane), and so
    are any leading flat air surface (the air-spaced doublets have one) and any trailing dummy
    surfaces (``without_trailing_dummies``). A surface is followed by glass if Optiland gives
    its following material a name; otherwise it is air.

    Parameters
    ----------
    zmx_text : str
        Contents of a Zemax .zmx file for one lens.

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
            lens_surface_from_geometry(
                surface.geometry,
                thickness_after=float(surface.thickness),
                material_after=material_name if isinstance(material_name, str) else "air",
            )
        )

    while lens_surfaces and lens_surfaces[0].is_flat and lens_surfaces[0].material_after == "air":
        lens_surfaces.pop(0)
    return without_trailing_dummies(lens_surfaces)


def lens_surface_from_geometry(
    geometry: Any, thickness_after: float, material_after: str
) -> LensSurface:
    """The ``LensSurface`` of an Optiland surface's geometry, as read from a lens file.

    Raises
    ------
    ValueError
        If the geometry is one a ``LensSurface`` cannot hold: a toroid, say, or an asphere
        with an h^2 term (``unsupported_asphere_reason``).
    """
    # Exact types: subclasses of these (a toroid, an odd asphere) have other shapes.
    if type(geometry) not in (Plane, StandardGeometry, EvenAsphere):
        raise ValueError(f"RayCrafter cannot hold a surface of type {type(geometry).__name__}")
    coefficients = tuple(getattr(geometry, "coefficients", ()))
    reason = unsupported_asphere_reason(coefficients)
    if reason is not None:
        raise ValueError(reason)
    return LensSurface(
        radius=float(geometry.radius),
        thickness_after=thickness_after,
        material_after=material_after,
        conic=float(getattr(geometry, "k", 0.0)),  # a Plane has none
        aspheric_coefficients=coefficients,
    )


def unsupported_asphere_reason(coefficients: tuple[float, ...]) -> str | None:
    """Why RayCrafter cannot model aspheric terms with these coefficients; None if it can.

    An h^2 term changes a surface's curvature at the vertex, and Optiland 0.6.3's paraxial
    trace ignores it (see optiland_fix.md), so focal lengths and principal planes would be
    wrong. No lens of the packaged catalogues has one.
    """
    if len(coefficients) > 0 and coefficients[0] != 0.0:
        return "an aspheric surface with an r^2 term"
    if any(value != 0.0 for value in coefficients[MAX_ASPHERIC_COEFFICIENTS:]):
        return f"an aspheric surface with terms beyond r^{2 * MAX_ASPHERIC_COEFFICIENTS}"
    return None


def without_trailing_dummies(lens_surfaces: list[LensSurface]) -> list[LensSurface]:
    """The surfaces without any dummy ones at the back: flat, with air on both sides.

    Nothing happens to the light at such a surface, but left in place it would make the air in
    front of it count as part of the lens (#147). A flat back face of a piece of glass has
    glass in front of it, so it is kept.
    """
    kept = list(lens_surfaces)
    while (
        len(kept) >= 2
        and kept[-1].is_flat
        and kept[-1].material_after == "air"
        and kept[-2].material_after == "air"
    ):
        kept.pop()
    return kept


@dataclass(frozen=True)
class GlassElement:
    """One piece of glass of a lens, between two of its surfaces.

    Attributes
    ----------
    front, back : LensSurface
        Its two surfaces.
    front_z, back_z : float
        z of the two surfaces' vertices in mm, from the lens's front vertex.
    material : str
        The glass name.
    """

    front: LensSurface
    front_z: float
    back: LensSurface
    back_z: float
    material: str


def glass_elements(lens_surfaces: list[LensSurface]) -> list[GlassElement]:
    """The pieces of glass of a lens, front to back; the air gaps between them are left out.

    The cemented face of a doublet belongs to both of its elements.
    """
    elements = []
    vertex_z = 0.0
    for front, back in zip(lens_surfaces[:-1], lens_surfaces[1:]):
        back_vertex_z = vertex_z + front.thickness_after
        if front.material_after != "air":
            elements.append(
                GlassElement(front, vertex_z, back, back_vertex_z, front.material_after)
            )
        vertex_z = back_vertex_z
    return elements


def surface_sag(surface: LensSurface, height: np.ndarray) -> np.ndarray:
    """Sag (z displacement from the vertex, mm) of a surface at the given heights.

    A flat surface has no sag. Heights beyond where the surface exists (``reach_mm``) are
    clipped to it. See the module docstring for the formula.
    """
    height = np.minimum(np.abs(np.asarray(height, dtype=float)), surface.reach_mm)
    height_squared = height**2
    curvature = 1.0 / surface.radius  # 0 for a flat base
    root = np.maximum(1.0 - (1.0 + surface.conic) * curvature**2 * height_squared, 0.0)
    sag = curvature * height_squared / (1.0 + np.sqrt(root))
    for power, coefficient in enumerate(surface.aspheric_coefficients, start=1):
        sag = sag + coefficient * height_squared**power
    return sag


def flipped_prescription(lens_surfaces: list[LensSurface]) -> list[LensSurface]:
    """Return the lens turned around: surface order reversed and every sag negated.

    Negating the sag negates the radius and the aspheric coefficients; the conic constant
    stays. The glass that followed surface k now precedes it, so each surface takes the
    thickness and material that used to sit *before* it in the original order.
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
        coefficients = tuple(-value for value in old.aspheric_coefficients)
        flipped.append(LensSurface(-old.radius, thickness, material, old.conic, coefficients))
    return flipped


def lens_thickness(lens_surfaces: list[LensSurface]) -> float:
    """Distance (mm) from the front vertex to the back vertex: the sum of the glass thicknesses."""
    return sum(surface.thickness_after for surface in lens_surfaces[:-1])
