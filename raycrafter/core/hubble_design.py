"""The Hubble Space Telescope's optics, as flown and corrected (#422): prescription and focus.

The HST's Optical Telescope Assembly is a Ritchey-Chretien Cassegrain: a 2.4 m concave
hyperboloid primary and a convex hyperboloid secondary, at f/24. Its primary was polished to the
wrong conic constant, which gave the telescope the spherical aberration that COSTAR and the
later instruments' own optics corrected. Neither is part of this model: it is the telescope
alone, in vacuum (no atmosphere).

Source of the numbers
---------------------
J. L. Allen (chairman) et al., *The Hubble Space Telescope Optical Systems Failure Report*,
NASA, November 1990 (NASA Technical Memorandum, NTRS 19910003124), Appendix E, Table E-1
("OTA paraxial design parameters") and Table E-2 ("OTA paraxial as-built parameters"). The
report itself says the as-built figures are preliminary (its Appendix E, closing paragraphs).
The same values are in the review by M. D. Lallo, "Experience with the Hubble Space Telescope:
20 years of an archetype", *Optical Engineering* 51, 011011 (2012), arXiv:1203.0002, Table 1,
which also gives the mirrors' diameters (secondary 281 mm) and the central obscuration (33 %
by diameter), used here. Values as the report prints them:

=====================  ==============  ==============
                       E-1 (design)    E-2 (as built)
=====================  ==============  ==============
primary radius (mm)    11040.0         11041.70
primary conic          -1.0022985      -1.013236
secondary radius (mm)  1358.0          1358.065
secondary conic        -1.496          -1.496
separation (mm)        4906.072        4906.888
focus behind primary   1500.0 (set by the instruments)
system f-number        24.00125        24.00666
=====================  ==============  ==============

"Original" is Table E-2 as it is. "Corrected" is Table E-2 with the primary's conic changed to
Table E-1's intended one: the report's own observation (2) is that the as-built parts with the
design conic would have been ideal. The image is at the best focus of the wavefront (the
position that minimises its RMS error), as the report's observation (8) puts it, not at the
nominal 1500 mm.

The primary's central hole is 0.6 m across: the European Space Agency's rounded figure
(sci.esa.int, "Hubble primary mirror": "a two-foot (0.6 m) hole"), as neither report above
gives it. It is inside the 33 % obstruction.

The model
---------
The telescope is traced unfolded, as everything is on RayCrafter's one straight path, the
light going first past the obstruction (the secondary and its baffle, z = 0), to the primary
(the stop, one spacing behind), back to the secondary (a spacing further), and through the
primary's hole to the image. The hole is two elements, as for the Schmidt-Cassegrain (#456): an
obstruction just in front of the primary and an aperture where the light goes back through it.
``_trace`` follows rays parallel to the axis through the two exact conics, in the
meridional plane: from them come the effective focal length and the wavefront on the axis, by
integrating the rays' transverse aberration (the relation dW/dh = -TA / f, exact to a tenth of
a per cent at f/24).

The four vanes of the spider are not modelled: their width is not in the sources above.

This module has no Qt code.
"""

from __future__ import annotations

import functools
import math
from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize_scalar

from raycrafter.core import fold_mirrors, obstructions
from raycrafter.core.state import AnyElement, ObstructionShape, PlacedAperture

# The mirror choices (their names are saved in files: never rename them).
ORIGINAL = "original"
CORRECTED = "corrected"
MIRRORS = {ORIGINAL: "Original (as flown)", CORRECTED: "Corrected"}

# Allen et al. 1990, Table E-2 (as built) and E-1 (the primary's intended conic).
PRIMARY_RADIUS_MM = 11041.70
SECONDARY_RADIUS_MM = 1358.065
SEPARATION_MM = 4906.888
AS_BUILT_PRIMARY_CONIC = -1.013236
DESIGN_PRIMARY_CONIC = -1.0022985
SECONDARY_CONIC = -1.496
BACK_FOCUS_MM = 1500.0  # the nominal focus behind the primary's vertex (the instruments')
# Lallo 2012, Table 1.
APERTURE_MM = 2400.0
SECONDARY_DIAMETER_MM = 281.0
HOLE_DIAMETER_MM = 600.0  # the primary's central hole (module docstring)
HOLE_LABEL = "Primary's hole"
_HOLE_CLEARANCE_MM = 0.5  # the hole's obstruction stands this far in front of the face's rim
OBSTRUCTION_SHARE = 0.33  # of the diameter
TEST_WAVELENGTH_NM = 632.8  # at which the report states the flaw in waves

_RAY_COUNT = 400  # across the annulus, for the wavefront
_PARAXIAL_HEIGHT_SHARE = 1e-4  # of the aperture: the ray that stands for a paraxial one


@dataclass(frozen=True)
class HubbleDesign:
    """The telescope for one mirror choice, and what its rays give.

    Lengths are in mm. Radii follow ``PlacedMirror``: positive for a concave mirror.

    Attributes
    ----------
    mirror : str
        ``ORIGINAL`` or ``CORRECTED``.
    primary_conic : float
        The primary's conic constant.
    focal_length_mm : float
        The effective focal length (paraxial).
    image_distance_mm : float
        From the secondary's vertex to the image: the wavefront's best focus.
    rms_wavefront_nm : float
        The RMS wavefront error on the axis at the image, over the unobstructed pupil.
    """

    mirror: str
    primary_conic: float
    focal_length_mm: float
    image_distance_mm: float
    rms_wavefront_nm: float

    @property
    def focal_ratio(self) -> float:
        """The system's focal ratio: focal length over the aperture."""
        return self.focal_length_mm / APERTURE_MM

    @property
    def back_focus_mm(self) -> float:
        """From the primary's vertex to the image (the instruments' is 1500 mm)."""
        return self.image_distance_mm - SEPARATION_MM

    @property
    def obstruction_diameter_mm(self) -> float:
        """The central obstruction's diameter."""
        return OBSTRUCTION_SHARE * APERTURE_MM

    def elements(self) -> list[AnyElement]:
        """The obstruction (z = 0), the primary's hole, the primary (the stop), the secondary
        and the hole again, unfolded along the light (module docstring)."""
        shadow = obstructions.make_obstruction(
            0.0,
            shape=ObstructionShape.ROUND,
            diameter_mm=self.obstruction_diameter_mm,
            vane_count=0,
            label="Secondary baffle",
        )
        primary = fold_mirrors.make_mirror(
            SEPARATION_MM,
            radius_mm=PRIMARY_RADIUS_MM,
            conic=self.primary_conic,
            diameter_mm=APERTURE_MM,
            label="Primary",
        )
        secondary = fold_mirrors.make_mirror(
            2.0 * SEPARATION_MM,
            radius_mm=-SECONDARY_RADIUS_MM,
            conic=SECONDARY_CONIC,
            diameter_mm=SECONDARY_DIAMETER_MM,
            label="Secondary",
        )
        rim_sag_mm = float(fold_mirrors.face_sag_mm(primary, 0.5 * APERTURE_MM))
        hole = obstructions.make_obstruction(
            SEPARATION_MM - rim_sag_mm - _HOLE_CLEARANCE_MM,
            shape=ObstructionShape.ROUND,
            diameter_mm=HOLE_DIAMETER_MM,
            vane_count=0,
            label=HOLE_LABEL,
        )
        back = PlacedAperture(z=3.0 * SEPARATION_MM, diameter_mm=HOLE_DIAMETER_MM, label=HOLE_LABEL)
        return [shadow, hole, primary, secondary, back]


def primary_conic(mirror: str) -> float:
    """The primary's conic constant for ``mirror``.

    Raises
    ------
    ValueError
        If ``mirror`` is neither ``ORIGINAL`` nor ``CORRECTED``.
    """
    if mirror == ORIGINAL:
        return AS_BUILT_PRIMARY_CONIC
    if mirror == CORRECTED:
        return DESIGN_PRIMARY_CONIC
    raise ValueError(f"The mirror must be one of {', '.join(MIRRORS)}, not {mirror!r}")


@functools.lru_cache(maxsize=8)
def design_hubble(mirror: str) -> HubbleDesign:
    """The telescope with the original or the corrected primary (remembered).

    Raises
    ------
    ValueError
        If ``mirror`` is neither ``ORIGINAL`` nor ``CORRECTED``.
    """
    conic = primary_conic(mirror)
    heights_mm, transverse_mm, slopes = _trace(conic)
    focal_length_mm = _paraxial_focal_length_mm(conic)
    nominal_image_mm = SEPARATION_MM + BACK_FOCUS_MM  # from the secondary, unfolded
    refocus_mm = _best_refocus_mm(heights_mm, transverse_mm, slopes, focal_length_mm)
    wavefront_mm = _wavefront_mm(heights_mm, transverse_mm, slopes, focal_length_mm, refocus_mm)
    return HubbleDesign(
        mirror=mirror,
        primary_conic=conic,
        focal_length_mm=focal_length_mm,
        image_distance_mm=nominal_image_mm + refocus_mm,
        rms_wavefront_nm=1e6 * math.sqrt(_area_variance(heights_mm, wavefront_mm)),
    )


def _meet(
    point: tuple[float, float],
    direction: tuple[float, float],
    vertex_z_mm: float,
    radius_mm: float,
    conic: float,
) -> tuple[float, float]:
    """Where a ray (height y, z) going the way ``direction`` first meets a conic mirror whose
    vertex is at ``vertex_z_mm`` and whose centre of curvature is towards -z (both mirrors').

    Uses z' = vertex - z, the distance towards the centre, in which the surface is
    y^2 + (1 + K) z'^2 - 2 R z' = 0; the first positive root along the ray is on the mirror.
    """
    y0, z0 = point
    dy, dz = direction
    kk = 1.0 + conic
    zl0 = vertex_z_mm - z0
    a = dy * dy + kk * dz * dz
    b = 2.0 * y0 * dy - 2.0 * kk * zl0 * dz + 2.0 * radius_mm * dz
    c = y0 * y0 + kk * zl0 * zl0 - 2.0 * radius_mm * zl0
    roots = np.roots([a, b, c]) if abs(a) > 1e-14 else np.array([-c / b])
    t = min(root.real for root in roots if abs(root.imag) < 1e-9 and root.real > 1e-9)
    return y0 + t * dy, z0 + t * dz


def _reflect(
    direction: tuple[float, float],
    hit: tuple[float, float],
    vertex_z_mm: float,
    radius_mm: float,
    conic: float,
) -> tuple[float, float]:
    """The direction after reflection at ``hit`` on the same conic as ``_meet``."""
    y, z = hit
    zl = vertex_z_mm - z
    normal = np.array([2.0 * y, -(2.0 * (1.0 + conic) * zl - 2.0 * radius_mm)])
    normal /= np.hypot(*normal)
    incoming = np.array(direction)
    out = incoming - 2.0 * np.dot(incoming, normal) * normal
    return float(out[0]), float(out[1])


def _ray(height_mm: float, conic: float) -> tuple[float, float]:
    """A ray parallel to the axis at ``height_mm`` of the entrance pupil: its height and slope
    dy/dz at the nominal image plane (z = separation + back focus, from the secondary at 0)."""
    z_secondary = 0.0
    z_primary = SEPARATION_MM
    point, direction = (height_mm, -10.0), (0.0, 1.0)
    point = _meet(point, direction, z_primary, PRIMARY_RADIUS_MM, conic)
    direction = _reflect(direction, point, z_primary, PRIMARY_RADIUS_MM, conic)
    point = _meet(point, direction, z_secondary, SECONDARY_RADIUS_MM, SECONDARY_CONIC)
    direction = _reflect(direction, point, z_secondary, SECONDARY_RADIUS_MM, SECONDARY_CONIC)
    image_z = SEPARATION_MM + BACK_FOCUS_MM
    travel = (image_z - point[1]) / direction[1]
    return point[0] + travel * direction[0], direction[0] / direction[1]


def _trace(conic: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Rays across the unobstructed pupil (equal steps in height): their heights, their heights
    at the nominal image plane and their slopes there."""
    inner = 0.5 * OBSTRUCTION_SHARE * APERTURE_MM
    heights = np.linspace(inner, 0.5 * APERTURE_MM, _RAY_COUNT)
    traced = np.array([_ray(float(height), conic) for height in heights])
    return heights, traced[:, 0], traced[:, 1]


def _paraxial_focal_length_mm(conic: float) -> float:
    """The effective focal length: the height of a ray close to the axis over its image-space
    slope's size."""
    height = _PARAXIAL_HEIGHT_SHARE * APERTURE_MM
    _, slope = _ray(height, conic)
    return height / abs(slope)


def _wavefront_mm(
    heights_mm: np.ndarray,
    transverse_mm: np.ndarray,
    slopes: np.ndarray,
    focal_length_mm: float,
    refocus_mm: float,
) -> np.ndarray:
    """The wavefront error (mm) across the pupil with the image plane ``refocus_mm`` further
    along: W(h) = -(1/f) integral of the transverse aberration (module docstring)."""
    transverse = transverse_mm + refocus_mm * slopes
    steps = np.diff(heights_mm) * 0.5 * (transverse[1:] + transverse[:-1])
    return -np.concatenate([[0.0], np.cumsum(steps)]) / focal_length_mm


def _area_variance(heights_mm: np.ndarray, values: np.ndarray) -> float:
    """The variance of ``values`` over the annulus, each height weighted by its ring's area."""
    weights = heights_mm / heights_mm.sum()
    mean = float(np.sum(weights * values))
    return float(np.sum(weights * (values - mean) ** 2))


def _best_refocus_mm(
    heights_mm: np.ndarray, transverse_mm: np.ndarray, slopes: np.ndarray, focal_length_mm: float
) -> float:
    """How far to move the image plane from the nominal one for the least RMS wavefront."""

    def variance(refocus_mm: float) -> float:
        wavefront = _wavefront_mm(heights_mm, transverse_mm, slopes, focal_length_mm, refocus_mm)
        return _area_variance(heights_mm, wavefront)

    return float(minimize_scalar(variance, bracket=(-20.0, 20.0), tol=1e-12).x)


def wavelengths_of_error(design: HubbleDesign, wavelength_nm: float = TEST_WAVELENGTH_NM) -> float:
    """The RMS wavefront error in waves of ``wavelength_nm`` (the report's 0.4 waves at 632.8 nm
    for the telescope as flown)."""
    return design.rms_wavefront_nm / wavelength_nm


def airy_radius_arcsec(wavelength_nm: float) -> float:
    """The Airy disc's angular radius, 1.22 lambda / D (arcsec), unobstructed."""
    return math.degrees(1.22 * wavelength_nm * 1e-6 / APERTURE_MM) * 3600.0
