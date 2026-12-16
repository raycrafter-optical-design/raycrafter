"""Cylindrical lenses, turned by any angle about the axis (#365): their geometry and rules.

A cylindrical surface (``LensSurface.is_cylinder``) has its curve in its own y-z section and
none in its own x-z section. A lens is turned about the axis by ``PlacedLens.rotation_deg``,
from +x towards +y, so a cylinder made with its power in its own y has it along
90 + ``rotation_deg`` degrees (``power_angle_deg``).

**Sections.** Along a line through the axis at an angle phi to the cylinder's own y, a point
at distance h from the axis is at h cos(phi) along the cylinder's own y. So the cylinder's
section there is its own curve at h cos(phi): for a curve of curvature c, conic constant k and
aspheric terms a_i h^(2i) that is exactly a conic of curvature c cos^2(phi), conic constant
(1 + k) / cos^2(phi) - 1 and terms a_i cos^(2i)(phi) (``section_surface``). The side view
draws the y-z section this way (``side_section``), and the paraxial trace sees each cylinder as
its section along y (``optic_builder``) or, for the x section, along x (``cylinder_focus``).

**Analyses.** The bench is otherwise rotationally symmetric. With a cylinder on it, what is
traced ray by ray (spots, ray fans, footprints, autofocus on the smallest spot, ...) is right;
what assumes one focus or symmetry about the axis (MTF, PSF, wavefront, image simulation,
Seidel, distortion, ...) is refused with ``CYLINDER_REASON`` (``NOT_FOR_CYLINDERS``,
``cylinder_reason``), until it works with two sections. A single paraxial number (the
effective focal length, f-number, focal points, pupils) is that of the y-z section, the one the
side view shows, and is always marked as such.

**Turned cylinders.** A cylinder turned to an angle other than 0 or 90 degrees couples x and y:
a ray in the y-z section leaves it, so no paraxial trace of one section is right (two turned
cylinders 50 mm apart: 28.5 mm against 20.1 mm by a real ray), and even a lone turned
cylinder's "focal length" in y is not where its line focus is. Such a design has no paraxial
focal length, back focal length or f-number (``turned_cylinder_reason``); the real trace, which
the spots and fans use, is exact.

It has no Qt code and does not use Optiland.
"""

from __future__ import annotations

import math
from dataclasses import replace

from raycrafter.core.prescription import LensSurface
from raycrafter.core.state import OpticalState, PlacedLens

CYLINDER_REASON = "Not yet for cylindrical lenses"
TURNED_CYLINDERS_REASON = "turned cylinders"  # why there is no paraxial focal length
# A cylinder turned less than this (degrees) from 0 or 90 counts as square to the axes.
SQUARE_TOLERANCE_DEG = 1e-9
# The analyses (plot names, ``report.figures.PLOT_KINDS``) that assume one focus or symmetry
# about the axis, so are refused for a design with a cylindrical lens.
NOT_FOR_CYLINDERS = (
    "mtf",
    "psf",
    "wavefront_vs_field",
    "wavefront_map",
    "opd_fan",
    "encircled_energy",
    "image_simulation",
    "seidel",
    "colour_mtf",
    "field_curvature",
    "grid_distortion",
    "distortion",
    "teaching",
    "star_test",
)
# Below this |cos| a section is taken as flat: the cylinder is seen along its axis.
FLAT_SECTION_COSINE = 1e-12


def has_cylinders(state: OpticalState) -> bool:
    """True if a lens on the bench has a cylindrical surface."""
    return any(lens.is_cylindrical for lens in state.lenses)


def cylinder_reason(state: OpticalState, kind: str) -> str:
    """Why an analysis (by its plot name) is refused for a design with a cylindrical lens; ""
    if it is not, or there is none. The ``compute_`` function of each analysis of
    ``NOT_FOR_CYLINDERS`` asks it, so that every front end agrees."""
    if kind in NOT_FOR_CYLINDERS and has_cylinders(state):
        return CYLINDER_REASON
    return ""


def turned_cylinder_reason(state: OpticalState) -> str:
    """Why the design has no paraxial focal lengths or f-number: ``TURNED_CYLINDERS_REASON``
    if a cylindrical lens is turned to an angle other than 0 or 90 degrees (see the module
    docstring), else "". Cheap: it only looks at the lenses."""
    for lens in state.lenses:
        if lens.is_cylindrical:
            off_square = lens.rotation_deg % 90.0
            if SQUARE_TOLERANCE_DEG < off_square < 90.0 - SQUARE_TOLERANCE_DEG:
                return TURNED_CYLINDERS_REASON
    return ""


def power_angle_deg(lens: PlacedLens) -> float:
    """The direction of a cylindrical lens's power about the axis, in degrees from +x towards
    +y, from 0 up to 180: 90 + ``rotation_deg`` for a cylinder made with its power in its own
    y."""
    return (90.0 + lens.rotation_deg) % 180.0


def checked_rotation_deg(rotation_deg: float) -> float:
    """The angle as it is kept, from 0 up to 180: a cylinder or a rectangle turned half a turn
    is the same.

    Raises
    ------
    ValueError
        If it is not a finite number.
    """
    if not math.isfinite(rotation_deg):
        raise ValueError(f"A lens is turned by a finite angle, not {rotation_deg!r}")
    return float(rotation_deg) % 180.0 + 0.0  # + 0.0: no -0.0


def set_lens_rotation(state: OpticalState, index: int, rotation_deg: float) -> None:
    """Turn a cylindrical or rectangular lens about the axis to ``rotation_deg`` (degrees from
    +x towards +y; kept from 0 up to 180).

    Raises
    ------
    IndexError
        If there is no element ``index``.
    ValueError
        If the element is not a lens that is cylindrical or rectangular (a round lens of
        revolution looks the same however it is turned), or the angle is not a number.
    """
    element = state.elements[index]
    if not isinstance(element, PlacedLens) or not (
        element.is_cylindrical or element.rectangle_mm is not None
    ):
        raise ValueError("Only a cylindrical or rectangular lens can be turned about the axis")
    element.rotation_deg = checked_rotation_deg(rotation_deg)


def section_surface(surface: LensSurface, angle_deg: float) -> LensSurface:
    """The section of a surface along a line through the axis at ``angle_deg`` to the
    surface's own y, as a surface of revolution (the module docstring gives the formula).

    A surface of revolution is its own section. A cylinder seen along its axis (90 degrees) is
    flat.
    """
    if not surface.is_cylinder:
        return surface
    cosine = math.cos(math.radians(angle_deg))
    if abs(cosine) < FLAT_SECTION_COSINE:
        return replace(
            surface, radius=math.inf, conic=0.0, aspheric_coefficients=(), is_cylinder=False
        )
    squared = cosine * cosine
    return replace(
        surface,
        radius=surface.radius / squared,  # inf stays inf: an acylinder on a flat base
        conic=(1.0 + surface.conic) / squared - 1.0,
        aspheric_coefficients=tuple(
            coefficient * squared**order
            for order, coefficient in enumerate(surface.aspheric_coefficients, start=1)
        ),
        is_cylinder=False,
    )


def section_reach_mm(lens: PlacedLens, angle_deg: float) -> float:
    """How far a lens reaches from the axis (mm) along a line at ``angle_deg`` to its own y:
    its radius if round; to the nearer side of its rectangle if rectangular."""
    if lens.rectangle_mm is None:
        return lens.semi_aperture
    half_width, half_height = (size / 2.0 for size in lens.rectangle_mm)
    along_y = abs(math.cos(math.radians(angle_deg)))
    along_x = abs(math.sin(math.radians(angle_deg)))
    reaches = [half_height / along_y if along_y > 0.0 else math.inf]
    reaches.append(half_width / along_x if along_x > 0.0 else math.inf)
    return min(reaches)


def lens_section(lens: PlacedLens, angle_deg: float) -> PlacedLens:
    """A round lens of revolution whose profile is the lens's section along a line at
    ``angle_deg`` (degrees from +x towards +y, on the bench) through the axis: what is drawn
    of it, or what the paraxial trace of that section sees. A lens of revolution that is round
    is returned as it is."""
    if not lens.is_cylindrical and lens.rectangle_mm is None:
        return lens
    # The line's angle to the lens's own y: the lens's own y is at 90 + rotation_deg.
    own_angle_deg = angle_deg - 90.0 - lens.rotation_deg
    return replace(
        lens,
        surfaces=[section_surface(surface, own_angle_deg) for surface in lens.surfaces],
        semi_aperture=section_reach_mm(lens, own_angle_deg),
        rotation_deg=0.0,
        rectangle_mm=None,
    )


def side_section(lens: PlacedLens) -> PlacedLens:
    """The lens as the side view shows it: its y-z section (``lens_section`` along +y)."""
    return lens_section(lens, 90.0)


def check_rectangle(width_mm: float, height_mm: float) -> None:
    """ValueError unless both sides of a rectangular lens are finite and above 0 mm."""
    for name, size in (("width", width_mm), ("height", height_mm)):
        if not (math.isfinite(size) and size > 0.0):
            raise ValueError(f"A rectangular lens's {name} must be above 0 mm, not {size!r}")
