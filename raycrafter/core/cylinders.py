"""Cylindrical lenses, turned by 0 or 90 degrees about the axis (#365, #403): their geometry
and rules.

A cylindrical surface (``LensSurface.is_cylinder``) has its curve in its own y-z section and
none in its own x-z section. A cylindrical or rectangular lens may be turned about the axis by
``PlacedLens.rotation_deg``, 0 or 90 degrees only (Rob's decision, #403), from +x towards +y. A
cylinder made with its power in its own y has it in y at 0 degrees and in x at 90
(``power_axis``, ``power_angle_deg``).

**Sections.** So the bench's x-z and y-z sections are each exactly one section of every lens:
a cylinder's curve or a flat (``side_section``). The paraxial trace sees each cylinder as its
section along y (``optic_builder``) or, for the x section, the design turned by a quarter turn
(``cylinder_focus``). A turn to any other angle would couple x and y, so that no section has
paraxial numbers of its own; it is refused.

**Analyses.** The bench is otherwise rotationally symmetric. With a cylinder on it, what is
traced ray by ray (spots, ray fans, footprints, autofocus, ...) is right, and so are the
wavefront, PSF, MTF and encircled energy, with their pupil laid out on the reference sphere
(``cylinder_wavefront``, #400). Checked in the audit of #365: a cut spot is measured by a plain
grid over its light (``spots.refit_sparse_spots``); a rectangle is the clear opening of the
footprint diagram and the back aperture (``back_aperture.clear_rectangle_half_sides_mm``); the
collimated output is given for each section (``collimation``); a line focus counts as a focus
(``key_planes.foci``). Field curvature is that of the two sections (a section with no power
has no curve) and distortion that of the y-z section, with the grid's ideal points scaled by
each section's own focal length, as Zemax's (#401). What assumes symmetry about the axis or
one paraxial section (image simulation, Seidel sums, the teaching overlays), the star test and
the eyepiece view are refused with ``CYLINDER_REASON`` (``NOT_FOR_CYLINDERS``,
``cylinder_reason``): Rob's decision (2026-12-20, #401, #452). The effective and back focal lengths and the f-number are
given for both sections (``cylinder_focus``); any other single paraxial number (focal points,
pupils) is that of the y-z section, the one the side view shows (#404), and so are the rays
through focus (labelled "height in y").

It has no Qt code and does not use Optiland.
"""

from __future__ import annotations

import copy
import math
from dataclasses import replace

from raycrafter.core.prescription import LensSurface
from raycrafter.core.state import AnyElement, OpticalState, PlacedAperture, PlacedLens

CYLINDER_REASON = "Not for cylindrical lenses"
QUARTER_TURN_DEG = 90.0
# How far from a multiple of 90 degrees a turn may be and still count as one (rounding only).
TURN_TOLERANCE_DEG = 1e-9
# The analyses (plot names, ``report.figures.PLOT_KINDS``) that assume symmetry about the axis
# or one paraxial section, so are refused for a design with a cylindrical lens (#401, #452: the
# image simulation traces one radius of the picture and turns it; Seidel sums have no meaning
# without that symmetry; Zernike terms, #504, are fitted about a round reference); the star
# test, a telescope's, is left out too (its spots follow the rays' own directions), and the
# eyepiece view, whose pupil is found with the teaching overlays' entrance pupil.
NOT_FOR_CYLINDERS = (
    "image_simulation",
    "seidel",
    "zernike",
    "zernike_triangle",
    "teaching",
    "star_test",
    "eyepiece_view",
)


def has_cylinders(state: OpticalState) -> bool:
    """True if a lens on the bench has a cylindrical surface."""
    return any(lens.is_cylindrical for lens in state.lenses)


def is_shaped(lens: PlacedLens) -> bool:
    """True for a lens that is cylindrical or rectangular: one whose turn matters."""
    return lens.is_cylindrical or lens.rectangle_mm is not None


def has_shaped_openings(state: OpticalState) -> bool:
    """True if a lens on the bench is cylindrical or rectangular (``is_shaped``) or an aperture
    is rectangular (#23): the design is then not the same all round the axis."""
    return any(is_shaped(lens) for lens in state.lenses) or any(
        isinstance(element, PlacedAperture) and element.rectangle_mm is not None
        for element in state.elements
    )


def cylinder_reason(state: OpticalState, kind: str) -> str:
    """Why an analysis (by its plot name) is refused for a design with a cylindrical lens; ""
    if it is not, or there is none. The ``compute_`` function of each analysis of
    ``NOT_FOR_CYLINDERS`` asks it, so that every front end agrees."""
    if kind in NOT_FOR_CYLINDERS and has_cylinders(state):
        return CYLINDER_REASON
    return ""


def is_quarter_turned(lens: PlacedLens) -> bool:
    """True for a lens turned by 90 degrees: its own y lies along the bench's x."""
    return lens.rotation_deg == QUARTER_TURN_DEG


def power_axis(lens: PlacedLens) -> str:
    """The bench's axis along which a cylindrical lens has its power, "y" or "x", for a
    cylinder made with its power in its own y; "" for a lens that is not cylindrical."""
    if not lens.is_cylindrical:
        return ""
    return "x" if is_quarter_turned(lens) else "y"


def power_angle_deg(lens: PlacedLens) -> float:
    """The direction of a cylindrical lens's power about the axis, in degrees from +x towards
    +y: 90 (along y) unturned, 0 (along x) turned by 90 degrees."""
    return 0.0 if is_quarter_turned(lens) else 90.0


def checked_rotation_deg(rotation_deg: float) -> float:
    """The turn as it is kept, 0 or 90 degrees. Any multiple of 90 degrees is taken (a lens
    turned half a turn is the same lens), so -90 and 270 are kept as 90.

    Raises
    ------
    ValueError
        If it is not a multiple of 90 degrees (see the module docstring).
    """
    if not math.isfinite(rotation_deg):
        raise ValueError(f"A lens is turned by a finite angle, not {rotation_deg!r}")
    turn_deg = float(rotation_deg) % 180.0
    for kept_deg in (0.0, QUARTER_TURN_DEG, 180.0):
        if abs(turn_deg - kept_deg) <= TURN_TOLERANCE_DEG:
            return kept_deg % 180.0
    raise ValueError(
        f"A cylindrical or rectangular lens is turned by 0° or 90° only, not {rotation_deg:g}°"
    )


def set_lens_rotation(state: OpticalState, index: int, rotation_deg: float) -> None:
    """Turn a cylindrical or rectangular lens about the axis by ``rotation_deg``: 0 or 90
    degrees, from +x towards +y (``checked_rotation_deg``).

    Raises
    ------
    IndexError
        If there is no element ``index``.
    ValueError
        If the element is not a lens that is cylindrical or rectangular (a round lens of
        revolution looks the same however it is turned), it is a window (whose width and height
        are set instead, ``windows.set_window``), or the angle is not 0 or 90 degrees,
        or a tilted rectangular plate, turned, would reach a neighbour (#438; nothing
        changes).
    """
    element = state.elements[index]
    if not isinstance(element, PlacedLens) or not is_shaped(element):
        raise ValueError("Only a cylindrical or rectangular lens can be turned about the axis")
    if element.cube is not None:
        raise ValueError("A beam splitter cube is not turned: choose the side its light leaves by")
    if element.window is not None:
        raise ValueError("A rectangular window is not turned: swap its width and height instead")
    turn_deg = checked_rotation_deg(rotation_deg)
    before = copy.copy(element)
    element.rotation_deg = turn_deg
    if element.is_tilted:  # turned, its rim reaches further along the axis, or less far
        from raycrafter.core import gaps  # gaps needs what needs this module

        if gaps.turning_reaches_a_neighbour(state, index, before):
            element.rotation_deg = before.rotation_deg
            raise ValueError(
                "There is no room to turn the tilted plate: its rim would reach a neighbour"
            )


def _section_surface(surface: LensSurface, along_own_y: bool) -> LensSurface:
    """A surface's section along its own y (a cylinder's curve) or its own x (a cylinder's
    flat), as a surface of revolution. A surface of revolution is its own section."""
    if not surface.is_cylinder:
        return surface
    if along_own_y:
        return replace(surface, is_cylinder=False)
    return replace(surface, radius=math.inf, conic=0.0, aspheric_coefficients=(), is_cylinder=False)


def side_section(lens: PlacedLens) -> PlacedLens:
    """The lens as the side view shows it: a round lens of revolution whose profile is its y-z
    section, as far as it reaches along y (half its rectangle's side along y). What the side
    view, the report and the gap media draw. A lens of revolution that is round is returned as
    it is."""
    if not is_shaped(lens):
        return lens
    along_own_y = not is_quarter_turned(lens)
    semi_aperture = lens.semi_aperture
    if lens.rectangle_mm is not None:
        width_mm, height_mm = lens.rectangle_mm
        semi_aperture = (height_mm if along_own_y else width_mm) / 2.0
    return replace(
        lens,
        surfaces=[_section_surface(surface, along_own_y) for surface in lens.surfaces],
        semi_aperture=semi_aperture,
        rotation_deg=0.0,
        rectangle_mm=None,
    )


def quarter_turned(element: AnyElement) -> AnyElement:
    """A cylindrical or rectangular lens turned by a further quarter turn (0 to 90 degrees and
    90 to 0, the same as 180), so that its y-z section is its x-z section where it was, and a
    rectangular aperture with its sides swapped; any other element as it is (a round lens is the
    same turned)."""
    if isinstance(element, PlacedAperture) and element.rectangle_mm is not None:
        width_mm, height_mm = element.rectangle_mm
        return replace(element, rectangle_mm=(height_mm, width_mm))
    if isinstance(element, PlacedLens) and is_shaped(element):
        return replace(element, rotation_deg=QUARTER_TURN_DEG - element.rotation_deg)
    return element


def x_section_state(state: OpticalState) -> OpticalState:
    """A copy of the design with every cylindrical or rectangular lens, and every rectangular
    aperture, turned by a further quarter turn (``quarter_turned``): its y-z section is the
    design's x-z section. For the paraxial trace, the f-number and the focal points (#404):
    nothing else of the design (its fields, say) is turned."""
    return replace(state, elements=[quarter_turned(element) for element in state.elements])


def check_rectangle(width_mm: float, height_mm: float) -> None:
    """ValueError unless both sides of a rectangular lens or window are finite and above 0 mm."""
    for name, size in (("width", width_mm), ("height", height_mm)):
        if not (math.isfinite(size) and size > 0.0):
            raise ValueError(f"A rectangular lens's {name} must be above 0 mm, not {size!r}")


def rectangle_of_sides(
    width_mm: float | None,
    height_mm: float | None,
    kept_mm: tuple[float, float] | None = None,
    what: str = "window",
) -> tuple[float, float]:
    """The rectangle (width, height) a user asks for; a side left out (None) is that of
    ``kept_mm``, what the element ("window" or "aperture") has now. ValueError if it has none."""
    kept_width_mm, kept_height_mm = kept_mm or (None, None)
    width_mm = kept_width_mm if width_mm is None else width_mm
    height_mm = kept_height_mm if height_mm is None else height_mm
    if width_mm is None or height_mm is None:
        raise ValueError(f"A rectangular {what} needs both a width and a height")
    return float(width_mm), float(height_mm)
