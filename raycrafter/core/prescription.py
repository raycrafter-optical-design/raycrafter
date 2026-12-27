"""Lens prescriptions: the surfaces of a single catalogue lens.

A prescription is a list of ``LensSurface`` objects, front to back, each holding the shape of
the surface, the distance to the next surface, the material that fills that gap and, if it
differs from surface to surface, the surface's own clear semi-diameter. This
module reads prescriptions from Zemax ZMX text (through Optiland), flips them, and computes
simple geometry such as surface sag and lens thickness. It has no Qt code.

The shape of a surface is a sphere or a flat, or an even asphere (#2): its sag, the distance
along z from the vertex at a height h from the axis, is

    z(h) = c h^2 / (1 + sqrt(1 - (1 + k) c^2 h^2)) + a_1 h^2 + a_2 h^4 + a_3 h^6 + ...

with c the curvature (1 / radius), k the conic constant and a_i the aspheric coefficients, as
in Zemax's ``EVENASPH`` surface and Optiland's ``even_asphere``. The coefficient of h^2, a_1,
must be zero, and there are at most eight (``unsupported_asphere_reason``). A flat base with
an h^2 term, as some vendors' aspheres are written, is read as the same surface with a_1 = 0
(``flat_base_as_parabola``).

A surface may instead be a cylinder (``LensSurface.is_cylinder``, #365): the same curve in its
own y-z section, extruded along its own x, so z depends on y alone. With a conic constant or
aspheric terms it is an acylinder. Its sag at a height h in its own y is the formula above.
"""

from __future__ import annotations

import math
import re
import tempfile
import warnings
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
from optiland.fileio import load_zemax_file
from optiland.geometries import EvenAsphere, Plane, StandardGeometry

from raycrafter.lenscatalog.cousa import OPENING_COMMENT

# Zemax's even asphere, which lens files use, has the terms h^2 to h^16.
MAX_ASPHERIC_COEFFICIENTS = 8
SAG_SAMPLE_COUNT = 200  # heights at which two faces are compared, to see if they cross
# A glass with no name, known only by its index and Abbe number (Zemax's "model glass"), is
# named by those two numbers (``model_glass_name``), so a surface still names its glass. The
# numbers are those at the d line (587.56 nm), as glass data sheets give them, or at the e line
# (546.07 nm), as immersion oil data sheets do (#185). Zemax's third number, the partial
# dispersion offset dPgF, follows when it is not 0 (``model_glass`` gives the dispersion).
_MODEL_GLASS_NAME = re.compile(r"^MODEL n([de])=([0-9.]+) V([de])=([0-9.]+)(?: dPgF=(-?[0-9.]+))?$")
D_LINE, E_LINE = "d", "e"


def model_glass_name(
    index: float, abbe: float, line: str = D_LINE, partial_offset: float = 0.0
) -> str:
    """The material name of a model glass.

    Parameters
    ----------
    index : float
        Refractive index at the line, above 1.
    abbe : float
        Abbe number at the line, above 0.
    line : str
        ``D_LINE`` (587.56 nm, the default) or ``E_LINE`` (546.07 nm).
    partial_offset : float
        Zemax's dPgF, left out of the name when 0.

    Raises
    ------
    ValueError
        If the numbers describe no glass, or the line is neither.
    """
    if line not in (D_LINE, E_LINE):
        raise ValueError(f"a model glass is given at the d or e line, not {line!r}")
    if not math.isfinite(partial_offset):
        raise ValueError(
            f"a model glass needs a finite partial dispersion offset, not {partial_offset}"
        )
    if not (math.isfinite(index) and math.isfinite(abbe) and index > 1.0 and abbe > 0.0):
        raise ValueError(
            f"a model glass needs an index above 1 and an Abbe number above 0, "
            f"not {index:g} and {abbe:g}"
        )
    index_text, abbe_text, offset_text = (
        f"{value:.8f}".rstrip("0").rstrip(".") for value in (index, abbe, partial_offset)
    )
    offset = f" dPgF={offset_text}" if float(offset_text) != 0.0 else ""
    return f"MODEL n{line}={index_text} V{line}={abbe_text}{offset}"


def model_glass_of_line(glass_line: str) -> str | None:
    """The material name (``model_glass_name``) of a ZMX file's model glass line,
    ``GLAS ___BLANK 1 0 nd Vd dPgF ...`` (decimal commas allowed); None for any other line.

    Raises
    ------
    ValueError
        If it is a model glass line whose numbers cannot be read or describe no glass.

    Example
    -------
    >>> model_glass_of_line("  GLAS ___BLANK 1 0 1.5597 42.43 0 0 0 0 0 0")
    'MODEL nd=1.5597 Vd=42.43'
    """
    words = glass_line.split()
    if words[:2] != ["GLAS", "___BLANK"]:
        return None
    try:
        numbers = [float(word.replace(",", ".")) for word in words[4:7]]
        index_d, abbe_d = numbers[:2]
    except ValueError as error:
        raise ValueError(
            f"a model glass line that cannot be read: {glass_line.strip()!r}"
        ) from error
    partial_offset = numbers[2] if len(numbers) > 2 else 0.0
    return model_glass_name(index_d, abbe_d, partial_offset=partial_offset)


def model_glasses_in_zmx_text(zmx_text: str) -> dict[int, str]:
    """The model glass (``model_glass_of_line``) after each surface of a ZMX file that has one,
    by surface number. The object's medium (``SURF 0``) is left out: it is no part of the lens
    (``immersion.object_medium`` reads it).

    Raises
    ------
    ValueError
        If a model glass's numbers cannot be read or describe no glass.
    """
    found = {}
    blocks = re.split(r"(?m)^SURF\s+(\d+)\s*$", zmx_text)[1:]  # number, block, number, ...
    for number, block in zip(blocks[::2], blocks[1::2]):
        if int(number) == 0:
            continue
        for line in block.splitlines():
            name = model_glass_of_line(line)
            if name is not None:
                found[int(number)] = name
    return found


def model_glass_numbers(material: str) -> tuple[float, float] | None:
    """The index and Abbe number in a model glass's name, at its line
    (``model_glass_line``); None for any other material."""
    match = _MODEL_GLASS_NAME.match(material)
    if match is None or match.group(1) != match.group(3):
        return None
    return float(match.group(2)), float(match.group(4))


def model_glass_offset(material: str) -> float:
    """The partial dispersion offset dPgF in a model glass's name (0 if it has none, or for any
    other material)."""
    match = _MODEL_GLASS_NAME.match(material)
    return 0.0 if match is None or match.group(5) is None else float(match.group(5))


def model_glass_line(material: str) -> str | None:
    """The line (``D_LINE`` or ``E_LINE``) a model glass's numbers are given at; None for
    any other material."""
    return None if model_glass_numbers(material) is None else material[len("MODEL n")]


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
    semi_aperture_mm : float or None
        Half the clear diameter of this surface, in mm; None (the default, as for catalogue
        singlets and doublets) if it is that of the whole lens.
    is_own_stop : bool
        True for the surface of a complete design where its own aperture stop is: where the
        stop is when the lens is made the stop (``raycrafter.core.stop``). A lens with no
        such surface has it at the front.
    is_cylinder : bool
        True for a cylinder (#365): the sag is that of the formula at the height along the
        surface's own y, whatever its x; it has no power in its own x-z section. Its own axes
        are the lens's, turned by ``PlacedLens.rotation_deg``. Always False on a flat.
    """

    radius: float
    thickness_after: float
    material_after: str
    conic: float = 0.0
    aspheric_coefficients: tuple[float, ...] = ()
    semi_aperture_mm: float | None = None
    is_own_stop: bool = False
    is_cylinder: bool = False

    def __post_init__(self) -> None:
        # One form for one shape, so that equal surfaces compare equal. JSON gives a list.
        coefficients = [float(value) for value in self.aspheric_coefficients]
        while coefficients and coefficients[-1] == 0.0:
            coefficients.pop()
        self.aspheric_coefficients = tuple(coefficients)
        if math.isinf(self.radius):
            self.conic = 0.0
        if self.is_flat:
            self.is_cylinder = False  # a flat cylinder is a plane

    @property
    def is_flat(self) -> bool:
        """True for a plane."""
        return math.isinf(self.radius) and not self.aspheric_coefficients

    @property
    def is_spherical(self) -> bool:
        """True for a sphere or a plane: no conic constant, no aspheric terms, not a
        cylinder."""
        return self.conic == 0.0 and not self.aspheric_coefficients and not self.is_cylinder

    @property
    def reach_mm(self) -> float:
        """How far from the axis the surface exists (mm): a sphere ends at its radius.

        Infinite for a flat base, a paraboloid or a hyperboloid.
        """
        if math.isinf(self.radius) or self.conic <= -1.0:
            return math.inf
        return abs(self.radius) / math.sqrt(1.0 + self.conic)


def prescription_from_zmx_text(zmx_text: str, surface_apertures: bool = False) -> list[LensSurface]:
    """Parse ZMX text with Optiland and return the lens surfaces.

    The text is written to a temporary file because Optiland's reader needs a path, its glasses
    given RayCrafter's n_d and V_d first, as Optiland lacks some (``zmx_optiland_text``).
    The object and image surfaces are dropped (the bench places its own image plane), and so
    are any leading flat air surface (the air-spaced doublets have one) and any trailing dummy
    surfaces (``without_trailing_dummies``), but never a design's stop. A surface is followed
    by glass if the file names one on its ``GLAS`` line, or gives it a model glass
    (``model_glasses_in_zmx_text``); otherwise it is air.

    A cylinder (Zemax's ``TOROIDAL`` flat in its x-z section, as the vendors' cylindrical
    lenses are, #365) is read as the ZMX import reads it (``zmx_toroid.take_out_lens_toroids``):
    a ``LensSurface`` with ``is_cylinder`` set, its power in its own y.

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

    Raises
    ------
    ValueError
        For a surface a ``LensSurface`` cannot hold (a toroid curved in both sections, or a
        cylinder with its power in x), or a model glass that is no glass.
    """
    # Imported here: zmx_toroid needs core.state, which needs this module.
    from raycrafter.core.zmx_errors import without_air_pickups
    from raycrafter.core.zmx_optiland_text import for_optiland
    from raycrafter.core.zmx_toroid import take_out_lens_toroids

    zmx_text = without_air_pickups(zmx_text)
    optiland_text, toroids = take_out_lens_toroids(zmx_text)
    if any(toroid.power_along_x for toroid in toroids.values()):
        # A lens file's lens has no turn: it would be one of 90 degrees (``PlacedLens``).
        raise ValueError("a cylinder with its power in x")

    with tempfile.TemporaryDirectory() as temp_dir:
        temp_path = Path(temp_dir) / "lens.zmx"
        temp_path.write_text(for_optiland(optiland_text), encoding="utf-16")
        with warnings.catch_warnings():
            # Optiland warns about catalogue details it cannot use; none matter for a single lens.
            warnings.simplefilter("ignore")
            loaded_optic = load_zemax_file(str(temp_path))
            surfaces = loaded_optic.surfaces.surfaces[1:-1]

    # A model glass has no name in Optiland, and Optiland's own dispersion for it is not
    # Zemax's: the surface is given the model glass's name instead (``model_glass_name``),
    # as the ZMX import does.
    model_glasses = model_glasses_in_zmx_text(zmx_text)
    file_glass_names = _file_glass_names(zmx_text)
    lens_surfaces = []
    for number, surface in enumerate(surfaces, start=1):
        # The file's name: RayCrafter looks it up in its own glass data (glass_catalogues).
        # Optiland makes a glass it lacks (LightPath's D-ZK3M, say) a model glass, with no name.
        material_name = file_glass_names[number - 1] if number <= len(file_glass_names) else None
        if number in model_glasses:
            material_name = model_glasses[number]
        lens_surface = lens_surface_from_geometry(
            surface.geometry,
            thickness_after=float(surface.thickness),
            material_after=material_name if isinstance(material_name, str) else "air",
        )
        if number in toroids:
            lens_surface = replace(lens_surface, is_cylinder=True)
        lens_surfaces.append(lens_surface)
    return own_surfaces(lens_surfaces, zmx_text, surface_apertures)


def own_surfaces(
    lens_surfaces: list[LensSurface], zmx_text: str, surface_apertures: bool
) -> list[LensSurface]:
    """The lens's own surfaces, from all those of its file between object and image: without the
    dummy ones, and in a complete design with their apertures and stop (see
    ``prescription_from_zmx_text``, also for the parameters)."""
    if surface_apertures:
        _read_design_surfaces(zmx_text, lens_surfaces)

    while (
        lens_surfaces
        and lens_surfaces[0].is_flat
        and lens_surfaces[0].material_after == "air"
        and not lens_surfaces[0].is_own_stop
    ):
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
    radius, conic, coefficients = flat_base_as_parabola(
        float(geometry.radius),
        float(getattr(geometry, "k", 0.0)),  # a Plane has none
        tuple(float(value) for value in getattr(geometry, "coefficients", ())),
    )
    reason = unsupported_asphere_reason(coefficients)
    if reason is not None:
        raise ValueError(reason)
    return LensSurface(
        radius=radius,
        thickness_after=thickness_after,
        material_after=material_after,
        conic=conic,
        aspheric_coefficients=coefficients,
    )


def flat_base_as_parabola(
    radius: float, conic: float, coefficients: tuple[float, ...]
) -> tuple[float, float, tuple[float, ...]]:
    """The same surface with no h^2 term, if its base is flat; else the shape unchanged.

    Some vendors write an asphere as a flat base (``CURV 0``) whose whole vertex power is in
    the h^2 term a_1 (Edmund's 68105-68156, #144). On a flat base the conic constant does
    nothing, and the sag is a_1 h^2 + a_2 h^4 + ... A parabola (k = -1) of curvature c has the
    sag c h^2 / 2 exactly, at every height, so c = 2 a_1 with k = -1 and the other terms kept
    is the very same surface, with no h^2 term (which ``unsupported_asphere_reason`` refuses).

    Parameters
    ----------
    radius : float
        The base radius (mm); infinite for a flat base.
    conic : float
        The conic constant.
    coefficients : tuple of float
        The aspheric coefficients, of h^2, h^4, ...

    Returns
    -------
    tuple
        The radius (mm), conic constant and aspheric coefficients of the surface.
    """
    if math.isfinite(radius) or not coefficients or coefficients[0] == 0.0:
        return radius, conic, coefficients
    curvature_per_mm = 2.0 * coefficients[0]
    return 1.0 / curvature_per_mm, -1.0, (0.0,) + coefficients[1:]


def unsupported_asphere_reason(coefficients: tuple[float, ...]) -> str | None:
    """Why RayCrafter cannot model aspheric terms with these coefficients; None if it can.

    An h^2 term changes a surface's curvature at the vertex. Optiland's paraxial trace takes it
    from 0.7.0, but RayCrafter's own uses of 1 / radius as the vertex curvature do not (see
    optiland_fix.md), so some first-order results would be wrong. On a flat base the term is
    rewritten first, exactly (``flat_base_as_parabola``).
    """
    if len(coefficients) > 0 and coefficients[0] != 0.0:
        return "an aspheric surface with an r^2 term"
    if any(value != 0.0 for value in coefficients[MAX_ASPHERIC_COEFFICIENTS:]):
        return f"an aspheric surface with terms beyond r^{2 * MAX_ASPHERIC_COEFFICIENTS}"
    return None


def _file_glass_names(zmx_text: str) -> list[str | None]:
    """The glass each surface from ``SURF 1`` on names on its ``GLAS`` line; None where it names
    none, a mirror or a model glass (``___BLANK``: an index with no glass name)."""
    names: list[str | None] = []
    for block in re.split(r"(?m)^SURF\s+\d+\s*$", zmx_text)[2:]:  # from SURF 1 on
        glass = re.search(r"(?m)^\s*GLAS\s+(\S+)", block)
        name = glass.group(1) if glass else None
        names.append(None if name in (None, "MIRROR", "___BLANK") else name)
    return names


def _read_design_surfaces(zmx_text: str, lens_surfaces: list[LensSurface]) -> None:
    """Give each surface the semi-diameter (``DIAM``) the file gives it, and mark the stop.
    Optiland's reader keeps only the stop's size, so the file's text is read here.

    ``lens_surfaces`` are the file's surfaces between its object and image. Those behind both
    the last glass and the stop are left without one: they are no part of the lens, unless the file
    says one is an opening of its housing (``cousa.OPENING_COMMENT``).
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
    openings = [number for number, block in enumerate(blocks) if OPENING_COMMENT in block]
    last_part = max(stop, last_back_face, *openings)
    for surface, block in zip(lens_surfaces[: last_part + 1], blocks):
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
        and kept[-1].is_flat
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
    front, back : LensSurface
        Its two surfaces.
    front_z, back_z : float
        z of the two surfaces' vertices in mm, from the lens's front vertex.
    material : str
        The glass name.
    front_semi_aperture_mm, back_semi_aperture_mm : float
        Half the clear diameter of each face, in mm.
    """

    front: LensSurface
    front_z: float
    back: LensSurface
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
        front = face_sag(self.front, heights, self.front_semi_aperture_mm)
        back = face_sag(self.back, heights, self.back_semi_aperture_mm)
        return self.back_z + back - (self.front_z + front)

    def thinnest_mm(self) -> float:
        """The least glass thickness along z (mm) within the element; negative if its faces
        cross."""
        heights = np.linspace(0.0, self.outer_radius_mm, SAG_SAMPLE_COUNT)
        rims = [self.front_semi_aperture_mm, self.back_semi_aperture_mm]
        return float(self.thickness_at_mm(np.append(heights, rims)).min())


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
                    front,
                    vertex_z,
                    back,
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


def surface_sag_and_slope(
    surface: LensSurface, heights: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """The sag (mm) and its slope dz/dh at these heights; NaN where the surface does not
    exist (``surface_sag`` holds the sag of its edge there instead)."""
    curvature = 0.0 if math.isinf(surface.radius) else 1.0 / surface.radius
    with np.errstate(invalid="ignore"):
        root = np.sqrt(1.0 - (1.0 + surface.conic) * curvature**2 * heights**2)
        sag = curvature * heights**2 / (1.0 + root)
        slope = curvature * heights / root
    for order, coefficient in enumerate(surface.aspheric_coefficients, start=1):
        sag = sag + coefficient * heights ** (2 * order)
        slope = slope + 2 * order * coefficient * heights ** (2 * order - 1)
    return sag, slope


def surface_sag_xy(surface: LensSurface, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Sag (mm) of a surface at points (x, y) in its own axes: at the distance from the axis,
    or for a cylinder (``LensSurface.is_cylinder``) at y alone (``surface_sag``)."""
    if surface.is_cylinder:
        return surface_sag(surface, y)
    return surface_sag(surface, np.hypot(x, y))


def face_sag(surface: LensSurface, heights: np.ndarray, semi_aperture_mm: float) -> np.ndarray:
    """The sag (mm) of a lens face at these distances from the axis: that of its surface out
    to its own clear radius, and flat beyond it."""
    return surface_sag(surface, np.minimum(heights, semi_aperture_mm))


def flipped_prescription(lens_surfaces: list[LensSurface]) -> list[LensSurface]:
    """Return the lens turned around: surface order reversed and every sag negated.

    Negating the sag negates the radius and the aspheric coefficients; the conic constant
    stays. The glass that followed surface k now precedes it, so each surface takes the
    thickness and material that used to sit *before* it in the original order. Its clear
    aperture, and its being the stop, stay with it.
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
            replace(
                old,
                radius=-old.radius,
                thickness_after=thickness,
                material_after=material,
                aspheric_coefficients=tuple(-value for value in old.aspheric_coefficients),
            )
        )
    return flipped


def lens_thickness(lens_surfaces: list[LensSurface]) -> float:
    """Distance (mm) from the front vertex to the back vertex: the sum of the glass thicknesses."""
    return sum(surface.thickness_after for surface in lens_surfaces[:-1])
