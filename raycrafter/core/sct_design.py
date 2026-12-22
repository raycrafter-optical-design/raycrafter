"""Designing a Schmidt-Cassegrain telescope (SCT) from its aperture and focal ratios (#421).

The classic amateur SCT: a thin Schmidt corrector plate at the front, the aperture stop; a
spherical primary mirror behind it; a convex spherical secondary held on the back of the
corrector, which sends the light back through a hole in the primary to a focus behind it. Both
mirrors are spheres, as in the commercial telescopes: the corrector alone corrects their
spherical aberration. Their coma is left as it is, and shows.

The user gives the clear aperture D, the primary's focal ratio N1, the system's focal ratio N,
the back focus b (from the primary's vertex to the focus behind it) and the diameter of the
field to be fully lit at the focus. Two variants show what each part does:

- **Corrector** ``ASPHERE`` (the Schmidt plate) or ``FLAT_PLATE``: a window of the same glass and
  thickness, which leaves the mirrors' spherical aberration as it is.
- **Secondary** ``CONVEX`` (the classic design), ``FLAT_SAME_PRIMARY`` (a flat secondary on the
  same primary, at the same place: the focus falls inside the tube, in front of the primary,
  and the focal length is the primary's) or ``FLAT_SLOWER_PRIMARY`` (a flat secondary done
  properly: a slower primary, so that the focus still comes out behind it, with the same tube).

Layout
------
With the primary's focal length f1 = N1 D and the secondary's magnification m = N / N1, the
two-mirror formulae (thin, paraxial) put the secondary

    d = (m f1 - b) / (m + 1)

in front of the primary. The primary's focus is p = f1 - d behind the secondary, which images
it d + b behind itself, magnified m = (d + b) / p; its radius is 2 p (d + b) / (d + b - p),
convex. A flat secondary at the same place sends the primary's focus to p in front of itself,
d - p in front of the primary: inside the tube. A flat secondary on a slower primary at the same
d brings the focus to b behind the primary if f1 = 2 d + b.

The corrector is ``CORRECTOR_GLASS``, D / 50 thick (``CORRECTOR_THICKNESS_SHARE``, at least
``CORRECTOR_THICKNESS_FLOOR_MM``). The secondary's vertex is ``SECONDARY_GAP_MM`` behind the
corrector's back. RayCrafter traces one straight path, so unfolded, along the light:

    corrector (z = 0 to t, the stop) -> secondary's shadow (the obstruction, z = t + g) ->
    primary (d further) -> secondary (d further) -> focus.

The secondary is held by the corrector, so its shadow has no spider vanes.

Design
------
The corrector's front is a sphere, its back an even asphere of terms in r^4, r^6 and r^8 on a
flat base (``CORRECTOR_TERMS``). Its front sphere is the Schmidt plate's weak r^2 term, which
sets the neutral zone where the plate has no power (an r^2 term on the asphere would do the
same, but Optiland's paraxial trace ignores it: ``prescription.unsupported_asphere_reason``).
These are solved by least squares on a real-ray trace of our own in the meridional plane
(``_Trace``), as ``objective_design`` does for refractors: rays parallel to the axis, in rings
of equal area across the annulus the secondary leaves, meet the image as near the axis as they
can, at the d line and (with half the weight) at the C and F lines. Also free:

- for the convex secondary, its radius and the spacing d, which hold the focal length at N D
  and the focus at b behind the primary against the plate's small power;
- for the flat secondary on the same primary, the image distance;
- for the slower primary, its radius, which holds the focus at b behind the primary.

A flat plate has no power, so the two-mirror formulae are exact for it and nothing is solved.
The image is then put at the d line's best focus (least RMS spot), as for the refractor
(``objective_design``): with a flat plate, far from the paraxial focus.

The mirrors are as wide as the beams need to fully light the field asked for, at its edge
(``_Trace.footprint_mm``): the secondary, and so the central obstruction, grows with the field.

The primary's hole (#456)
-------------------------
The hole is as wide as the secondary's shadow (Rob, #456), so that it takes no more of the light
coming in than the secondary already does, and clips as little as it can on the way back. The
fully lit field's light crosses the primary's vertex plane at most about
h + (s - h) b / (d + b) from the axis, with h half the field and s the secondary's
semi-aperture; only where h is more than s does it need more than the shadow, and then the hole
is as wide as the light needs and the results warn. It is two elements: an obstruction
just in front of the primary (the light coming in that lands on the hole is not reflected) and
a set aperture where the unfolded path crosses the primary again. A focus inside the tube has
no hole, as no light goes through the primary there.

This module has no Qt code.
"""

from __future__ import annotations

import functools
import math
from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares

from raycrafter.core import fold_mirrors, obstructions
from raycrafter.core.glass_path import refractive_index
from raycrafter.core.materials import AIR
from raycrafter.core.objective_design import C_LINE_NM, D_LINE_NM, F_LINE_NM
from raycrafter.core.prescription import LensSurface
from raycrafter.core.state import (
    AnyElement,
    ObstructionShape,
    PlacedAperture,
    PlacedLens,
)

# The corrector and secondary choices (their names are saved in files: never rename them).
ASPHERE = "asphere"
FLAT_PLATE = "flat"
CORRECTORS = {ASPHERE: "Schmidt asphere", FLAT_PLATE: "Flat plate"}
CONVEX = "convex"
FLAT_SAME_PRIMARY = "flat_same_primary"
FLAT_SLOWER_PRIMARY = "flat_slower_primary"
SECONDARIES = {
    CONVEX: "Convex",
    FLAT_SAME_PRIMARY: "Flat, same primary",
    FLAT_SLOWER_PRIMARY: "Flat, slower primary",
}

CORRECTOR_GLASS = "N-BK7"
CORRECTOR_THICKNESS_SHARE = 1.0 / 50.0
CORRECTOR_THICKNESS_FLOOR_MM = 4.0
CORRECTOR_TERMS = (4, 6, 8)  # the powers of r of the asphere's terms
SECONDARY_GAP_MM = 1.0  # from the corrector's back vertex to the secondary's vertex
# A secondary wider than this share of D would leave too little light to call a telescope.
LARGEST_SECONDARY_SHARE = 0.8

# The merit: on-axis rays in rings of equal area across the annulus the secondary leaves; C and
# F count half as much as d; the focal length (as a share of N D, in per cent) is a constraint.
_RING_COUNT = 12
_REPORT_RING_COUNT = 32
_SIDE_LINE_WEIGHT = 0.5
_FOCAL_LENGTH_WEIGHT = 100.0
_FAILED_RESIDUAL = 10.0  # mm, for a ray that misses a surface
_SOLVE_TOLERANCE = 1e-12
_NEWTON_STEPS = 8  # to find where a ray meets a surface
_PARAXIAL_HEIGHT_SHARE = 1e-4  # of D: the height of the ray that stands for a paraxial one
_FAN_RAYS = 41  # across the pupil, for the mirrors' sizes
HOLE_LABEL = "Primary's hole"
_HOLE_CLEARANCE_MM = 0.5  # the hole's obstruction stands this far in front of the face's rim
_LEAST_BACK_FOCUS_FOR_APERTURE_MM = 1.0  # nearer, the aperture would sit on the image
_SEMI_APERTURE_STEP_MM = 0.1
_START_Z_MM = -10.0  # where rays are launched, in front of the corrector


@dataclass(frozen=True)
class SctDesign:
    """A designed SCT: its corrector and mirrors, and what they give.

    Lengths are in mm. Radii follow ``PlacedMirror``: positive for a concave mirror.

    Attributes
    ----------
    diameter_mm : float
        D, the corrector's clear aperture: the aperture stop.
    corrector, secondary : str
        The choices (``CORRECTORS``, ``SECONDARIES``).
    corrector_thickness_mm : float
        The corrector's centre thickness.
    corrector_front_radius_mm : float
        Of its front sphere; infinite for a flat front.
    corrector_coefficients : tuple of float
        Its back surface's coefficients of r^4, r^6 and r^8 (mm^-3, mm^-5, mm^-7); zeros for a
        flat plate.
    primary_radius_mm : float
        The primary's (positive: concave).
    secondary_radius_mm : float or None
        The secondary's (negative: convex); None for a flat one.
    spacing_mm : float
        d, from the primary's vertex to the secondary's.
    image_distance_mm : float
        From the secondary's vertex to the image (the d line's best focus).
    focal_length_mm : float
        The paraxial focal length at the d line.
    primary_semi_aperture_mm, secondary_semi_aperture_mm : float
        Half the mirrors' diameters: wide enough to fully light the field.
    hole_semi_aperture_mm : float
        Half the diameter of the primary's central hole (module docstring); 0 for a focus
        inside the tube, which has none.
    field_diameter_mm : float
        The field fully lit, at the focus.
    rms_spot_um : float
        The RMS radius of the spot on the axis at the image, C, d and F together.
    rms_spot_d_um : float
        The same at the d line alone.
    """

    diameter_mm: float
    corrector: str
    secondary: str
    corrector_thickness_mm: float
    corrector_front_radius_mm: float
    corrector_coefficients: tuple[float, float, float]
    primary_radius_mm: float
    secondary_radius_mm: float | None
    spacing_mm: float
    image_distance_mm: float
    focal_length_mm: float
    primary_semi_aperture_mm: float
    secondary_semi_aperture_mm: float
    hole_semi_aperture_mm: float
    field_diameter_mm: float
    rms_spot_um: float
    rms_spot_d_um: float

    @property
    def focal_ratio(self) -> float:
        """The system's focal ratio: focal length over D."""
        return self.focal_length_mm / self.diameter_mm

    @property
    def primary_focal_ratio(self) -> float:
        """The primary's focal ratio: half its radius over D."""
        return 0.5 * self.primary_radius_mm / self.diameter_mm

    @property
    def back_focus_mm(self) -> float:
        """From the primary's vertex to the image, behind it; negative if the image is in front
        of the primary, inside the tube."""
        return self.image_distance_mm - self.spacing_mm

    @property
    def focus_inside_tube(self) -> bool:
        """True if the image is in front of the primary, where no eyepiece can reach it."""
        return self.back_focus_mm < 0.0

    @property
    def obstruction_share(self) -> float:
        """The secondary's diameter as a share of D: the central obstruction ratio."""
        return self.secondary_semi_aperture_mm / (0.5 * self.diameter_mm)

    @property
    def hole_wider_than_secondary(self) -> bool:
        """True if the primary's hole takes light outside the secondary's shadow."""
        return self.hole_semi_aperture_mm > self.secondary_semi_aperture_mm

    @property
    def has_return_aperture(self) -> bool:
        """True if the elements hold the aperture where the light goes back through the hole."""
        return (
            self.hole_semi_aperture_mm > 0.0
            and self.back_focus_mm >= _LEAST_BACK_FOCUS_FOR_APERTURE_MM
        )

    @property
    def focus_behind_last_element_mm(self) -> float:
        """From the last element (the aperture in the hole, else the secondary) to the image."""
        return self.back_focus_mm if self.has_return_aperture else self.image_distance_mm

    @property
    def secondary_z_mm(self) -> float:
        """Where the secondary's vertex is, from the corrector's front (the tube's front)."""
        return self.corrector_thickness_mm + SECONDARY_GAP_MM

    @property
    def tube_length_mm(self) -> float:
        """From the corrector's front to the primary's vertex."""
        return self.secondary_z_mm + self.spacing_mm

    def elements(self) -> list[AnyElement]:
        """The corrector (z = 0, the stop), the secondary's shadow, the primary's hole, the
        primary, the secondary and the hole again, unfolded along the light (module
        docstring)."""
        front = LensSurface(
            radius=self.corrector_front_radius_mm,
            thickness_after=self.corrector_thickness_mm,
            material_after=CORRECTOR_GLASS,
        )
        # The asphere's coefficients start at r^2, which is 0 (module docstring).
        back = LensSurface(
            radius=math.inf,
            thickness_after=0.0,
            material_after=AIR,
            aspheric_coefficients=(0.0, *self.corrector_coefficients),
        )
        label = "Schmidt corrector" if self.corrector == ASPHERE else "Flat corrector plate"
        corrector = PlacedLens(
            part_number=f"{label}, {CORRECTOR_GLASS}",
            surfaces=[front, back],
            semi_aperture=0.5 * self.diameter_mm,
            z=0.0,
            is_negative=False,
        )
        secondary_diameter_mm = 2.0 * self.secondary_semi_aperture_mm
        shadow = obstructions.make_obstruction(
            self.secondary_z_mm,
            shape=ObstructionShape.ROUND,
            diameter_mm=secondary_diameter_mm,
            vane_count=0,
            label="Secondary's shadow",
        )
        primary_z = self.tube_length_mm
        primary = fold_mirrors.make_mirror(
            primary_z,
            radius_mm=self.primary_radius_mm,
            conic=0.0,
            diameter_mm=2.0 * self.primary_semi_aperture_mm,
            label="Primary",
        )
        if self.secondary_radius_mm is None:
            secondary = fold_mirrors.make_mirror(
                primary_z + self.spacing_mm,
                incidence_deg=0.0,
                diameter_mm=secondary_diameter_mm,
                shape="round",
                label="Secondary",
            )
        else:
            secondary = fold_mirrors.make_mirror(
                primary_z + self.spacing_mm,
                radius_mm=self.secondary_radius_mm,
                conic=0.0,
                diameter_mm=secondary_diameter_mm,
                label="Secondary",
            )
        if self.hole_semi_aperture_mm == 0.0:
            return [corrector, shadow, primary, secondary]
        hole_diameter_mm = 2.0 * self.hole_semi_aperture_mm
        rim_sag_mm = float(fold_mirrors.face_sag_mm(primary, self.primary_semi_aperture_mm))
        hole = obstructions.make_obstruction(
            primary_z - rim_sag_mm - _HOLE_CLEARANCE_MM,
            shape=ObstructionShape.ROUND,
            diameter_mm=hole_diameter_mm,
            vane_count=0,
            label=HOLE_LABEL,
        )
        elements: list[AnyElement] = [corrector, shadow, hole, primary, secondary]
        if self.has_return_aperture:
            elements.append(
                PlacedAperture(
                    z=primary_z + 2.0 * self.spacing_mm,
                    diameter_mm=hole_diameter_mm,
                    label=HOLE_LABEL,
                )
            )
        return elements


@dataclass(frozen=True)
class Layout:
    """The two-mirror layout from the paraxial formulae (module docstring), lengths in mm."""

    primary_focal_length_mm: float
    spacing_mm: float
    primary_focus_behind_secondary_mm: float
    secondary_radius_mm: float  # negative: convex

    @property
    def flat_focus_in_front_of_primary_mm(self) -> float:
        """Where a flat secondary at this place puts the primary's focus: d - p in front of the
        primary."""
        return self.spacing_mm - self.primary_focus_behind_secondary_mm


def two_mirror_layout(
    diameter_mm: float, primary_ratio: float, focal_ratio: float, back_focus_mm: float
) -> Layout:
    """The classic SCT's mirrors from the two-mirror formulae (module docstring).

    Raises
    ------
    ValueError
        If the inputs make no Cassegrain: the system slower than the primary, and the focus
        behind a secondary between the primary and its focus.
    """
    if focal_ratio <= primary_ratio:
        raise ValueError(
            f"The system focal ratio, f/{focal_ratio:g}, must be slower than the primary's, "
            f"f/{primary_ratio:g}: the convex secondary lengthens the focal length"
        )
    primary_focal_mm = primary_ratio * diameter_mm
    magnification = focal_ratio / primary_ratio
    if back_focus_mm >= magnification * primary_focal_mm:
        raise ValueError(
            f"A back focus of {back_focus_mm:g} mm puts the secondary behind the primary: make "
            "it shorter"
        )
    spacing_mm = (magnification * primary_focal_mm - back_focus_mm) / (magnification + 1.0)
    to_focus_mm = primary_focal_mm - spacing_mm
    image_mm = spacing_mm + back_focus_mm
    return Layout(
        primary_focal_length_mm=primary_focal_mm,
        spacing_mm=spacing_mm,
        primary_focus_behind_secondary_mm=to_focus_mm,
        secondary_radius_mm=-2.0 * to_focus_mm * image_mm / (image_mm - to_focus_mm),
    )


def corrector_thickness_mm(diameter_mm: float) -> float:
    """The corrector's thickness: ``CORRECTOR_THICKNESS_SHARE`` of D, at least the floor."""
    return max(CORRECTOR_THICKNESS_FLOOR_MM, CORRECTOR_THICKNESS_SHARE * diameter_mm)


@functools.lru_cache(maxsize=64)
def design_sct(
    diameter_mm: float,
    primary_ratio: float,
    focal_ratio: float,
    back_focus_mm: float,
    field_diameter_mm: float,
    corrector: str = ASPHERE,
    secondary: str = CONVEX,
) -> SctDesign:
    """Design the SCT these inputs describe, as the module docstring says. Remembered for the
    last few inputs: the window asks again for the same design to draw, place and describe it.

    Raises
    ------
    ValueError
        For a choice that does not exist, inputs that make no telescope (``two_mirror_layout``)
        or a secondary nearly as wide as the aperture.
    """
    if corrector not in CORRECTORS:
        raise ValueError(f"The corrector must be one of {', '.join(CORRECTORS)}, not {corrector!r}")
    if secondary not in SECONDARIES:
        raise ValueError(
            f"The secondary must be one of {', '.join(SECONDARIES)}, not {secondary!r}"
        )
    if field_diameter_mm < 0.0:
        raise ValueError("The illuminated field cannot be negative")
    layout = two_mirror_layout(diameter_mm, primary_ratio, focal_ratio, back_focus_mm)
    trace = _Trace(diameter_mm, corrector_thickness_mm(diameter_mm), layout.spacing_mm)
    if secondary == CONVEX:
        trace.secondary_curvature = 1.0 / layout.secondary_radius_mm
        trace.primary_curvature = -0.5 / layout.primary_focal_length_mm
        image_z = trace.primary_z + back_focus_mm
    elif secondary == FLAT_SAME_PRIMARY:
        trace.primary_curvature = -0.5 / layout.primary_focal_length_mm
        image_z = trace.primary_z - layout.flat_focus_in_front_of_primary_mm
    else:  # a slower primary at the same spacing: f1 = 2 d + b
        trace.primary_curvature = -0.5 / (2.0 * layout.spacing_mm + back_focus_mm)
        image_z = trace.primary_z + back_focus_mm
    if corrector == ASPHERE:
        image_z = _solve(trace, secondary, image_z, focal_ratio * diameter_mm)
    _check_paraxial(trace)
    image_z = trace.best_focus_z(image_z)
    secondary_semi_mm, primary_semi_mm, hole_semi_mm = trace.footprint_mm(field_diameter_mm)
    if image_z < trace.primary_z:  # the focus is inside the tube: nothing goes through
        hole_semi_mm = 0.0
    else:  # as wide as the shadow, wider only where the fully lit field's light needs it
        hole_semi_mm = max(hole_semi_mm, secondary_semi_mm)
    if secondary_semi_mm > LARGEST_SECONDARY_SHARE * 0.5 * diameter_mm:
        raise ValueError(
            f"The secondary would be {200.0 * secondary_semi_mm / diameter_mm:.0f} % of the "
            "aperture: make the illuminated field smaller or the system focal ratio slower"
        )
    return SctDesign(
        diameter_mm=diameter_mm,
        corrector=corrector,
        secondary=secondary,
        corrector_thickness_mm=trace.thickness_mm,
        corrector_front_radius_mm=(
            math.inf if trace.front_curvature == 0.0 else 1.0 / trace.front_curvature
        ),
        corrector_coefficients=(
            float(trace.coefficients[0]),
            float(trace.coefficients[1]),
            float(trace.coefficients[2]),
        ),
        primary_radius_mm=-1.0 / trace.primary_curvature,
        secondary_radius_mm=(
            None if trace.secondary_curvature == 0.0 else 1.0 / trace.secondary_curvature
        ),
        spacing_mm=trace.spacing_mm,
        image_distance_mm=image_z - trace.secondary_z,
        focal_length_mm=trace.paraxial(D_LINE_NM)[0],
        primary_semi_aperture_mm=primary_semi_mm,
        secondary_semi_aperture_mm=secondary_semi_mm,
        hole_semi_aperture_mm=hole_semi_mm,
        field_diameter_mm=field_diameter_mm,
        rms_spot_um=1000.0 * trace.rms_spot_mm(image_z, (F_LINE_NM, D_LINE_NM, C_LINE_NM)),
        rms_spot_d_um=1000.0 * trace.rms_spot_mm(image_z, (D_LINE_NM,)),
    )


def _solve(trace: _Trace, secondary: str, image_z: float, focal_length_mm: float) -> float:
    """Solve the corrector and the free mirror settings (module docstring), in place on
    ``trace``; the image's z in the trace's axes (fixed, or solved for the flat secondary on
    the same primary)."""
    radius_mm = 0.5 * trace.diameter_mm
    start_spacing_mm = trace.spacing_mm
    start_primary = trace.primary_curvature
    start_secondary = trace.secondary_curvature
    back_focus_mm = image_z - trace.primary_z
    rings = trace.rings(_RING_COUNT)

    # Each unknown scaled to about 1 mm of effect: the corrector's terms as their sag at the rim.
    def apply(unknowns: np.ndarray) -> float:
        trace.front_curvature = 2.0 * unknowns[0] / radius_mm**2
        trace.coefficients = np.array(
            [
                unknowns[1 + number] / radius_mm**power
                for number, power in enumerate(CORRECTOR_TERMS)
            ]
        )
        extra = unknowns[4:]
        if secondary == CONVEX:
            trace.secondary_curvature = start_secondary * (1.0 + extra[0])
            trace.spacing_mm = start_spacing_mm + extra[1]
            return trace.primary_z + back_focus_mm
        if secondary == FLAT_SAME_PRIMARY:
            return image_z + extra[0]
        trace.primary_curvature = start_primary * (1.0 + extra[0])
        return trace.primary_z + back_focus_mm

    def residuals(unknowns: np.ndarray) -> np.ndarray:
        image = apply(unknowns)
        parts = []
        if secondary == CONVEX:
            efl_mm = trace.paraxial(D_LINE_NM)[0]
            parts.append([_FOCAL_LENGTH_WEIGHT * (efl_mm - focal_length_mm) / focal_length_mm])
        for wavelength_nm, weight in (
            (D_LINE_NM, 1.0),
            (C_LINE_NM, _SIDE_LINE_WEIGHT),
            (F_LINE_NM, _SIDE_LINE_WEIGHT),
        ):
            parts.append(weight * trace.heights_at(image, rings, 0.0, wavelength_nm))
        values = np.concatenate([np.atleast_1d(part) for part in parts])
        return np.where(np.isfinite(values), values, _FAILED_RESIDUAL)

    extra_count = 2 if secondary == CONVEX else 1
    scales = [1e-2, 1e-2, 1e-3, 1e-4] + ([1e-3, 1.0] if secondary == CONVEX else [1e-3])
    if secondary == FLAT_SAME_PRIMARY:
        scales[-1] = 1.0
    result = least_squares(
        residuals,
        np.zeros(4 + extra_count),
        x_scale=scales,
        xtol=_SOLVE_TOLERANCE,
        ftol=_SOLVE_TOLERANCE,
    )
    if not np.all(np.isfinite(result.fun)) or np.any(result.fun == _FAILED_RESIDUAL):
        raise ValueError("No corrector could be designed for these inputs")
    return apply(result.x)


def _check_paraxial(trace: _Trace) -> None:
    """Raise ValueError if the trace has no real focus."""
    focal_length_mm, _ = trace.paraxial(D_LINE_NM)
    if not math.isfinite(focal_length_mm) or focal_length_mm <= 0.0:
        raise ValueError("These inputs give no real image")


class _Trace:
    """A real-ray trace of the SCT in the meridional plane, folded as the telescope is.

    z runs from the corrector's front (z = 0) towards the primary; y is up. Each surface is
    z = z_vertex + sag(y), the sag that of a sphere of signed curvature (positive: centre of
    curvature towards +z) plus the asphere's terms. The light goes +z through the corrector to
    the primary, -z back to the secondary, and +z again to the image. The rays are found by
    Newton's method on each surface and refracted (Snell's law) or reflected there.
    """

    def __init__(self, diameter_mm: float, thickness_mm: float, spacing_mm: float) -> None:
        self.diameter_mm = diameter_mm
        self.thickness_mm = thickness_mm
        self.spacing_mm = spacing_mm
        self.front_curvature = 0.0
        self.coefficients = np.zeros(len(CORRECTOR_TERMS))
        self.primary_curvature = 0.0  # negative: concave towards the light coming in
        self.secondary_curvature = 0.0  # negative: convex towards the light from the primary
        self._index = {
            wavelength: float(refractive_index(CORRECTOR_GLASS, wavelength)[0])
            for wavelength in (F_LINE_NM, D_LINE_NM, C_LINE_NM)
        }

    @property
    def secondary_z(self) -> float:
        """The secondary's vertex (mm)."""
        return self.thickness_mm + SECONDARY_GAP_MM

    @property
    def primary_z(self) -> float:
        """The primary's vertex (mm)."""
        return self.secondary_z + self.spacing_mm

    def rings(self, count: int) -> np.ndarray:
        """Heights in the pupil of ``count`` rings of equal area across the annulus the
        secondary leaves on the axis (its share estimated paraxially)."""
        primary_focal_mm = -0.5 / self.primary_curvature
        inner = (primary_focal_mm - self.spacing_mm) / primary_focal_mm
        shares = inner**2 + (1.0 - inner**2) * (np.arange(count) + 0.5) / count
        return 0.5 * self.diameter_mm * np.sqrt(shares)

    def trace(
        self, heights: np.ndarray, angle_rad: float, wavelength_nm: float
    ) -> tuple[np.ndarray, ...]:
        """Trace rays parallel at ``angle_rad`` to the axis, crossing the corrector's front plane
        at ``heights``: (y, z, direction y, direction z) at the secondary, and the heights at the
        primary and at the secondary."""
        index = self._index[wavelength_nm]
        heights = np.asarray(heights, dtype=float)
        direction_y = np.full_like(heights, math.sin(angle_rad))
        direction_z = np.full_like(heights, math.cos(angle_rad))
        y = heights + _START_Z_MM * math.tan(angle_rad)
        z = np.full_like(heights, _START_Z_MM)
        no_terms = np.zeros(0)
        surfaces = (
            (0.0, self.front_curvature, no_terms, (1.0, index)),
            (self.thickness_mm, 0.0, self.coefficients, (index, 1.0)),
            (self.primary_z, self.primary_curvature, no_terms, None),
            (self.secondary_z, self.secondary_curvature, no_terms, None),
        )
        heights_on = []
        for vertex_z, curvature, terms, indices in surfaces:
            y, z, normal_y, normal_z = _meet(
                y, z, direction_y, direction_z, vertex_z, curvature, terms
            )
            heights_on.append(y)
            if indices is None:
                direction_y, direction_z = _reflect(direction_y, direction_z, normal_y, normal_z)
            else:
                direction_y, direction_z = _refract(
                    direction_y, direction_z, normal_y, normal_z, *indices
                )
        return y, z, direction_y, direction_z, heights_on[2], heights_on[3]

    def heights_at(
        self, image_z: float, heights: np.ndarray, angle_rad: float, wavelength_nm: float
    ) -> np.ndarray:
        """Where the rays cross the plane ``image_z`` (mm from the axis)."""
        y, z, direction_y, direction_z, _, _ = self.trace(heights, angle_rad, wavelength_nm)
        return y + (image_z - z) * direction_y / direction_z

    def paraxial(self, wavelength_nm: float) -> tuple[float, float]:
        """(The focal length, the paraxial focus's z), from a ray very near the axis (mm)."""
        height = _PARAXIAL_HEIGHT_SHARE * self.diameter_mm
        y, z, direction_y, direction_z, _, _ = self.trace(np.array([height]), 0.0, wavelength_nm)
        slope = direction_y[0] / direction_z[0]
        return -height / slope, z[0] - y[0] / slope

    def best_focus_z(self, near_z: float) -> float:
        """The z of the d line's least RMS spot on the axis (the rays' heights change linearly
        with z, so it is found in one step from any z)."""
        rings = self.rings(_REPORT_RING_COUNT)
        y, z, direction_y, direction_z, _, _ = self.trace(rings, 0.0, D_LINE_NM)
        slopes = direction_y / direction_z
        heights = y + (near_z - z) * slopes
        return near_z - float(np.sum(heights * slopes) / np.sum(slopes**2))

    def rms_spot_mm(self, image_z: float, wavelengths_nm: tuple[float, ...]) -> float:
        """The RMS radius of the spot on the axis at ``image_z``, these wavelengths together."""
        rings = self.rings(_REPORT_RING_COUNT)
        heights = np.concatenate(
            [self.heights_at(image_z, rings, 0.0, nm) for nm in wavelengths_nm]
        )
        return float(np.sqrt(np.mean(heights**2)))

    def footprint_mm(self, field_diameter_mm: float) -> tuple[float, float, float]:
        """The semi-apertures of the secondary, the primary and the primary's hole that pass
        every ray of a field of this diameter at the focus, fully lit: meridional fans across the whole pupil on the
        axis and at the field's edge, either side (rounded up to ``_SEMI_APERTURE_STEP_MM``)."""
        focal_length_mm, _ = self.paraxial(D_LINE_NM)
        edge_rad = math.atan(0.5 * field_diameter_mm / focal_length_mm)
        heights = np.linspace(-0.5, 0.5, _FAN_RAYS) * self.diameter_mm
        on_secondary, on_primary, in_hole = [], [], []
        for angle_rad in (0.0, edge_rad, -edge_rad):
            for wavelength_nm in (F_LINE_NM, D_LINE_NM, C_LINE_NM):
                y, z, direction_y, direction_z, primary, secondary = self.trace(
                    heights, angle_rad, wavelength_nm
                )
                # Back from the secondary to the primary's vertex plane: the hole.
                in_hole.append(np.abs(y + (self.primary_z - z) * direction_y / direction_z))
                on_primary.append(np.abs(primary))
                on_secondary.append(np.abs(secondary))
        step = _SEMI_APERTURE_STEP_MM
        return (
            step * math.ceil(np.max(on_secondary) / step),
            step * math.ceil(np.max(on_primary) / step),
            step * math.ceil(np.max(in_hole) / step),
        )


def _sag(curvature: float, terms: np.ndarray, heights: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """A surface's sag and its slope dz/dy at these heights (NaN beyond a sphere's reach)."""
    root = np.sqrt(1.0 - (curvature * heights) ** 2)
    sag = curvature * heights**2 / (1.0 + root)
    slope = curvature * heights / root
    for power, coefficient in zip(CORRECTOR_TERMS, terms, strict=False):
        sag = sag + coefficient * heights**power
        slope = slope + power * coefficient * heights ** (power - 1)
    return sag, slope


def _meet(
    y: np.ndarray,
    z: np.ndarray,
    direction_y: np.ndarray,
    direction_z: np.ndarray,
    vertex_z: float,
    curvature: float,
    terms: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Where rays meet the surface z = vertex_z + sag(y), and its unit normal there (pointing
    +z): Newton's method from the vertex plane."""
    distance = (vertex_z - z) / direction_z
    for _ in range(_NEWTON_STEPS):
        sag, slope = _sag(curvature, terms, y + distance * direction_y)
        error = z + distance * direction_z - vertex_z - sag
        distance = distance - error / (direction_z - slope * direction_y)
    y_on = y + distance * direction_y
    _, slope = _sag(curvature, terms, y_on)
    length = np.sqrt(1.0 + slope**2)
    return y_on, z + distance * direction_z, -slope / length, 1.0 / length


def _refract(
    direction_y: np.ndarray,
    direction_z: np.ndarray,
    normal_y: np.ndarray,
    normal_z: np.ndarray,
    index_before: float,
    index_after: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Snell's law in vector form: the direction after the surface."""
    cosine = direction_y * normal_y + direction_z * normal_z
    sign = np.sign(cosine)  # turn the normal to the side the light goes
    normal_y, normal_z, cosine = sign * normal_y, sign * normal_z, sign * cosine
    ratio = index_before / index_after
    cosine_after = np.sqrt(1.0 - ratio**2 * (1.0 - cosine**2))
    bend = cosine_after - ratio * cosine
    return ratio * direction_y + bend * normal_y, ratio * direction_z + bend * normal_z


def _reflect(
    direction_y: np.ndarray, direction_z: np.ndarray, normal_y: np.ndarray, normal_z: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """The direction after a mirror."""
    dot = direction_y * normal_y + direction_z * normal_z
    return direction_y - 2.0 * dot * normal_y, direction_z - 2.0 * dot * normal_z
