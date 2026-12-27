"""A paraxial lens with aberrations (#323): a perfect thin lens plus five Seidel terms, for teaching.

The lens focuses as a paraxial lens does (Optiland's thin lens), then adds a wavefront error

    W = W040 rho^4 + W131 H rho^3 cos(theta) + W222 H^2 rho^2 cos^2(theta)
        + W220 H^2 rho^2 + W311 H^3 rho cos(theta)

where the ray crosses it. rho is the ray's height on the lens over its semi-aperture. H is the
ray's field: the tangent of its field angle over that of the lens's full field
(``LensAberrations.full_field_deg``). The field angle is the ray's slope less the slope that the
light from the axis has at the same point, c (x, y), where c is the vergence of the axial beam
arriving at the lens (``AberratedThinLens.arriving_vergence_per_mm``: its marginal ray's slope
over its height there, set by ``set_arriving_vergences`` from the paraxial trace of the
selected field). So it is the angle of the beam itself, as seen from the lens's centre:

- light from infinity (c = 0): the ray's own angle, the angle of its collimated beam;
- light from a point at a finite distance in front (an object, or an earlier image): the angle
  of the line from that point to the lens's centre;
- light converging on a point behind (behind another lens): the angle of the line from the
  lens's centre to that point.

The axial beam has H = 0 whether it is collimated, converging or diverging, and all the rays of
one field share one H (to first order), as they do at a lens with collimated light. Without this,
H would pick up the beam's own convergence (c times the height), so a lens behind a powered lens
would give even its axial beam field terms, and two lenses with opposite terms in contact behind
one with power would not cancel (#323).

Both are vectors across the lens, the pupil point p = r / a and the field point
t = (field slope in x, in y) / tan(full field), and theta is the angle between them, so a field in
x, in y or in between works alike: rho^2 = p.p, H rho cos(theta) = t.p, H^2 = t.t,

    W = W040 (p.p)^2 + W131 (t.p)(p.p) + W222 (t.p)^2 + W220 (t.t)(p.p) + W311 (t.t)(t.p).

The coefficients are lengths (um, a fixed optical path difference); the editor shows them in
waves at the selected field's wavelength, so a coefficient is fewer waves at a longer wavelength.

Signs are Welford's and Zemax's, those of ``raycrafter.core.seidel``: a positive W040 is the
undercorrected spherical aberration of a simple positive lens (the rim focuses short). The lens
adds the optical path -W to a ray (Optiland's OPD, which ``seidel`` measures as -W040 at the rim
of a real lens), and turns its optical direction cosines by the gradient of that path,
n' (L, M) += -grad W (at the ray's field), so the rays stay normal to the wavefront and the
transverse aberration at the focus is -(f / n') grad W, the textbook relation. The five terms
add: W is their sum, and so are the ray deviations. Spot sizes, RMS wavefront and Strehl ratios
do not add: they are squares of W, with cross terms (spherical aberration is partly balanced by
defocus, coma by tilt).

The read-back is exact when the lens is the stop: then a field's rays all share one H (the
field) and cross the whole lens (rho is the pupil), whatever the object distance. With
the stop elsewhere a field's rays cross the lens off centre, so the terms mix into one another (the
stop-shift effect: spherical aberration away from the stop brings coma, astigmatism and
distortion with it). ``seidel_terms_mm`` works out that mixing to third order from the paraxial
rays, for the Seidel analysis. The perfect lens under the terms adds no Seidel terms of its own:
Optiland's thin lens images every object plane perfectly (its slopes change linearly with
height), so its rays have none.

With fields of different vergences (beams converging differently) only the selected field's
axial beam sets c, as only it sets Optiland's paraxial system (``optic_builder.build_optic``);
the other fields' axial beams then have a small H.

It has no Qt code.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from optiland.interactions.thin_lens_interaction_model import ThinLensInteractionModel

from raycrafter.core.plate_tilt import first_vertex_local_z
from raycrafter.core.state import LensAberrations, ObjectPoint, OpticalState, PlacedLens

TERM_NAMES = ("W040", "W131", "W222", "W220", "W311")
TERM_TITLES = {
    "W040": "spherical",
    "W131": "coma",
    "W222": "astigmatism",
    "W220": "field curvature",
    "W311": "distortion",
}
UM_PER_MM = 1000.0
# The axial beam's height on a lens, relative to its largest, below which it is taken to be
# focused on the lens (``set_arriving_vergences``)
FOCUSED_ON_LENS = 1e-9


def check_aberrations(aberrations: LensAberrations) -> None:
    """Refuse a full field that is not between 0 and 90 degrees, or a coefficient that is not a
    number.

    Raises
    ------
    ValueError
        Saying what is wrong.
    """
    full_field_deg = aberrations.full_field_deg
    if not (math.isfinite(full_field_deg) and 0.0 < full_field_deg < 90.0):
        raise ValueError(
            f"The full field of a lens with aberrations must be above 0 and below 90 degrees, "
            f"not {full_field_deg:g}"
        )
    for name, value in zip(TERM_NAMES, aberrations.coefficients_um()):
        if not math.isfinite(value):
            raise ValueError(f"{name} must be a number, not {value}")


def waves(length_um: float, wavelength_nm: float) -> float:
    """A length (um) in waves of ``wavelength_nm``."""
    return length_um * UM_PER_MM / wavelength_nm


def length_um(wave_count: float, wavelength_nm: float) -> float:
    """``wave_count`` waves of ``wavelength_nm``, in um."""
    return wave_count * wavelength_nm / UM_PER_MM


def from_waves(
    coefficients_waves: dict[str, float], full_field_deg: float, wavelength_nm: float
) -> LensAberrations:
    """The aberrations with these coefficients in waves of ``wavelength_nm`` (keyed by
    ``TERM_NAMES``; a term left out is 0)."""
    lengths = {
        f"{name.lower()}_um": length_um(coefficients_waves.get(name, 0.0), wavelength_nm)
        for name in TERM_NAMES
    }
    return LensAberrations(full_field_deg=full_field_deg, **lengths)


def petzval_um(aberrations: LensAberrations) -> float:
    """The Petzval part of the field curvature, W220P = W220 - W222 / 2 (um).

    Welford's W220 (sagittal) = (S3 + S4) / 4 and W222 = S3 / 2, so S4 / 4 = W220 - W222 / 2:
    the curvature of the image with the astigmatism taken out.
    """
    return aberrations.w220_um - aberrations.w222_um / 2.0


def seidel_sums_mm(aberrations: LensAberrations) -> tuple[float, float, float, float, float]:
    """The lens's own Seidel sums S1 to S5 (mm, as Zemax gives them), at its own aperture and
    full field: S1 = 8 W040, S2 = 2 W131, S3 = 2 W222, S4 = 4 W220 - 2 W222, S5 = 2 W311."""
    w040, w131, w222, w220, w311 = (value / UM_PER_MM for value in aberrations.coefficients_um())
    return (8.0 * w040, 2.0 * w131, 2.0 * w222, 4.0 * w220 - 2.0 * w222, 2.0 * w311)


def _scaled_coefficients_mm(aberrations: LensAberrations) -> np.ndarray:
    return np.asarray(aberrations.coefficients_um(), dtype=float) / UM_PER_MM


def field_slopes(
    x_mm: Any, y_mm: Any, slope_x: Any, slope_y: Any, vergence_per_mm: float
) -> tuple[np.ndarray, np.ndarray]:
    """The field slopes of rays crossing the lens at (x, y) with slopes (L / N, M / N): their
    slopes less those of the axial beam's rays through the same points, which arrive with
    ``vergence_per_mm`` (its marginal ray's slope over its height; see the module docstring)."""
    return (
        np.asarray(slope_x, dtype=float) - vergence_per_mm * np.asarray(x_mm, dtype=float),
        np.asarray(slope_y, dtype=float) - vergence_per_mm * np.asarray(y_mm, dtype=float),
    )


def wavefront_mm(
    aberrations: LensAberrations,
    semi_aperture_mm: float,
    x_mm: Any,
    y_mm: Any,
    field_slope_x: Any,
    field_slope_y: Any,
) -> np.ndarray:
    """W (mm) for rays crossing the lens at (x, y) with field slopes ``field_slopes`` gives."""
    w040, w131, w222, w220, w311 = _scaled_coefficients_mm(aberrations)
    pp, tp, tt = _products(aberrations, semi_aperture_mm, x_mm, y_mm, field_slope_x, field_slope_y)[
        :3
    ]
    return w040 * pp**2 + w131 * tp * pp + w222 * tp**2 + w220 * tt * pp + w311 * tt * tp


def wavefront_gradient(
    aberrations: LensAberrations,
    semi_aperture_mm: float,
    x_mm: Any,
    y_mm: Any,
    field_slope_x: Any,
    field_slope_y: Any,
) -> tuple[np.ndarray, np.ndarray]:
    """dW/dx and dW/dy (mm per mm) at fixed field slopes (see ``wavefront_mm``): the rays of one
    field share them."""
    w040, w131, w222, w220, w311 = _scaled_coefficients_mm(aberrations)
    pp, tp, tt, (px, py), (tx, ty) = _products(
        aberrations, semi_aperture_mm, x_mm, y_mm, field_slope_x, field_slope_y
    )
    # d/dp of each term: 4 (p.p) p; t (p.p) + 2 (t.p) p; 2 (t.p) t; 2 (t.t) p; (t.t) t
    along_p = 4.0 * w040 * pp + 2.0 * w131 * tp + 2.0 * w220 * tt
    along_t = w131 * pp + 2.0 * w222 * tp + w311 * tt
    return (
        (along_p * px + along_t * tx) / semi_aperture_mm,
        (along_p * py + along_t * ty) / semi_aperture_mm,
    )


def _products(
    aberrations: LensAberrations,
    semi_aperture_mm: float,
    x_mm: Any,
    y_mm: Any,
    field_slope_x: Any,
    field_slope_y: Any,
) -> tuple:
    """p.p, t.p, t.t and the vectors p and t (see the module docstring)."""
    tan_full_field = math.tan(math.radians(aberrations.full_field_deg))
    px = np.asarray(x_mm, dtype=float) / semi_aperture_mm
    py = np.asarray(y_mm, dtype=float) / semi_aperture_mm
    tx = np.asarray(field_slope_x, dtype=float) / tan_full_field
    ty = np.asarray(field_slope_y, dtype=float) / tan_full_field
    return px * px + py * py, tx * px + ty * py, tx * tx + ty * ty, (px, py), (tx, ty)


class AberratedThinLens(ThinLensInteractionModel):
    """Optiland's thin lens, then the wavefront error of a ``LensAberrations`` (see the module
    docstring). Paraxial rays see only the thin lens: the terms are third order.

    ``arriving_vergence_per_mm`` is the vergence c of the axial beam arriving at the lens (its
    marginal ray's slope over its height there; 0 for collimated light), which
    ``set_arriving_vergences`` sets once the system is built. The extra keyword arguments are
    what ``to_dict`` gives, so that Optiland can copy a system holding one.
    """

    def __init__(
        self,
        parent_surface: Any,
        focal_length: float,
        is_reflective: bool = False,
        coating: Any = None,
        bsdf: Any = None,
        semi_aperture_mm: float = 1.0,
        aberrations: dict | None = None,
        arriving_vergence_per_mm: float = 0.0,
    ) -> None:
        super().__init__(parent_surface, focal_length, is_reflective, coating, bsdf)
        self.semi_aperture_mm = float(semi_aperture_mm)
        self.aberrations = LensAberrations(**(aberrations or {}))
        self.arriving_vergence_per_mm = float(arriving_vergence_per_mm)

    def to_dict(self) -> dict:
        data = super().to_dict()
        data["semi_aperture_mm"] = self.semi_aperture_mm
        data["aberrations"] = vars(self.aberrations).copy()
        data["arriving_vergence_per_mm"] = self.arriving_vergence_per_mm
        return data

    def interact_real_rays(self, rays: Any) -> Any:
        """Bend the rays as the thin lens does, then turn each by -grad W / n' and add -W to
        its optical path. A ray the terms would turn beyond 90 degrees is stopped."""
        x, y = np.array(rays.x, dtype=float), np.array(rays.y, dtype=float)
        direction_z = np.asarray(rays.N, dtype=float)
        slope_x, slope_y = field_slopes(
            x,
            y,
            np.asarray(rays.L, dtype=float) / direction_z,
            np.asarray(rays.M, dtype=float) / direction_z,
            self.arriving_vergence_per_mm,
        )
        rays = super().interact_real_rays(rays)
        if not any(self.aberrations.coefficients_um()):
            return rays  # exactly the plain paraxial lens
        index_after = np.asarray(self.material_post.n(rays.w), dtype=float)
        gradient_x, gradient_y = wavefront_gradient(
            self.aberrations, self.semi_aperture_mm, x, y, slope_x, slope_y
        )
        cos_x = np.asarray(rays.L, dtype=float) - gradient_x / index_after
        cos_y = np.asarray(rays.M, dtype=float) - gradient_y / index_after
        cos_z_squared = 1.0 - cos_x**2 - cos_y**2
        turned_back = ~(cos_z_squared > 0.0)
        cos_z = np.sqrt(np.where(turned_back, 1.0, cos_z_squared))
        rays.L = np.where(turned_back, 0.0, cos_x)
        rays.M = np.where(turned_back, 0.0, cos_y)
        rays.N = cos_z * np.sign(np.asarray(rays.N, dtype=float))
        rays.i = np.where(turned_back, 0.0, rays.i)
        rays.opd = rays.opd - wavefront_mm(
            self.aberrations, self.semi_aperture_mm, x, y, slope_x, slope_y
        )
        return rays


def give_aberrations(surface: Any, lens: PlacedLens) -> None:
    """Make the Optiland paraxial surface of ``lens`` (built by ``optic_builder``) add its
    aberrations: its thin lens becomes an ``AberratedThinLens``."""
    assert lens.aberrations is not None and lens.paraxial_focal_length_mm is not None
    plain = surface.interaction_model
    surface.interaction_model = AberratedThinLens(
        surface,
        lens.paraxial_focal_length_mm,
        plain.is_reflective,
        plain.coating,
        plain.bsdf,
        semi_aperture_mm=lens.semi_aperture,
        aberrations=vars(lens.aberrations).copy(),
    )


def set_arriving_vergences(optic: Any, state: OpticalState) -> None:
    """Give each paraxial lens with aberrations in ``optic`` (built from ``state`` by
    ``optic_builder``) the vergence of the axial beam arriving at it, from a paraxial trace of
    the selected field's axial beam through what is in front: a beam's own vergence about its
    centre, or the rays of an object point on the axis at the source plane.

    Every build calls it, so a change in front of the lens (a lens moved or changed, a field
    changed, a tolerance's errors of lens and spacing) is seen. Misalignments are not: the
    paraxial trace knows only centred surfaces. Where the axial beam crosses the lens at a
    point (an image on the lens), its vergence is left at 0, so H is the ray's own angle.
    """
    lenses = [
        number
        for number, surface in enumerate(optic.surfaces.surfaces)
        if isinstance(surface.interaction_model, AberratedThinLens)
    ]
    if not lenses:
        return
    light = state.selected_field
    deeper_mm = 0.0
    if isinstance(light, ObjectPoint):  # a ray from the axial object point
        start_height, start_slope = 0.0, 1.0
        if light.in_tissue is not None:  # deeper than the source plane by what it looks to be
            above = optic.surfaces.surfaces[0].material_post
            index_above = float(np.ravel(above.n(light.wavelength_um))[0])
            deeper_mm = light.in_tissue.apparent_depth_mm(index_above)
    else:  # a ray of the beam 1 mm from its centre
        start_height, start_slope = 1.0, -light.vergence_dioptres / 1000.0
    first_surface_z = first_vertex_local_z(state, optic)
    start_z = first_surface_z - (state.first_surface_z() - state.source_z) - deeper_mm
    heights, slopes = (
        np.asarray(values, dtype=float).ravel()
        for values in optic.paraxial.trace_generic(
            start_height, start_slope, start_z, light.wavelength_nm / 1000.0
        )
    )
    largest_height = float(np.abs(heights).max())
    for number in lenses:
        height = heights[number]
        model = optic.surfaces.surfaces[number].interaction_model
        on_the_lens = abs(height) <= FOCUSED_ON_LENS * largest_height
        model.arriving_vergence_per_mm = 0.0 if on_the_lens else slopes[number - 1] / height


def paraxial_field_slope(marginal: tuple[float, float], chief: tuple[float, float]) -> float:
    """The field slope (``field_slopes``) of a design's paraxial chief ray at the lens, from its
    marginal and chief rays there, (height mm, slope arriving): ubar - (u / h) hbar, the slope
    of the light of the design's largest field seen from the lens's centre. It is ubar at the
    stop (hbar = 0); with u / h taken as 0 where the marginal ray is focused on the lens (its
    height FOCUSED_ON_LENS of the chief ray's or less), as in the trace. The H of the largest
    field is this over tan(full field).
    """
    (height, slope), (chief_height, chief_slope) = marginal, chief
    focused = abs(height) <= FOCUSED_ON_LENS * abs(chief_height)
    vergence = 0.0 if focused else slope / height
    return float(chief_slope - vergence * chief_height)


def seidel_terms_mm(
    aberrations: LensAberrations,
    semi_aperture_mm: float,
    marginal: tuple[float, float],
    chief: tuple[float, float],
) -> np.ndarray:
    """The lens's S1 to S5 (mm, Welford's) in a design, from its paraxial marginal and chief rays
    there: (height mm, slope arriving).

    A ray of the design's pupil point p and field point F crosses the lens at r = h p + hbar F
    with slope u p + ubar F (to first order). Its field slope (``field_slopes``, with the
    arriving vergence c = u / h) is (ubar - c hbar) F: the pupil drops out, so the lens's t is
    the design's field scaled by L / (h tan full field), L = ubar h - u hbar being the Lagrange
    invariant over n. Put into W, each product of the lens's p.p, t.p and t.t is a quadratic in
    P = p.p, X = p.F and Q = F.F; the design's W040, W131, W222, W220 and W311 are the
    coefficients of P^2, P X, X^2, P Q and X Q (Q^2 is a piston). With the lens as the stop
    (hbar = 0) they are the lens's own, scaled by (h / a) and (ubar / tan full field) to the
    design's pupil and field, whatever the object distance.
    """
    height, chief_height = marginal[0], chief[0]
    tan_full_field = math.tan(math.radians(aberrations.full_field_deg))
    h, hbar = height / semi_aperture_mm, chief_height / semi_aperture_mm
    field = paraxial_field_slope(marginal, chief) / tan_full_field  # t = field F
    # Each product as its coefficients of (P, X, Q)
    pp = np.array([h * h, 2.0 * h * hbar, hbar * hbar])
    tp = np.array([0.0, h * field, hbar * field])
    tt = np.array([0.0, 0.0, field * field])

    def times(first: np.ndarray, second: np.ndarray) -> np.ndarray:
        """Coefficients of P^2, P X, X^2, P Q and X Q in the product of two."""
        (a1, b1, c1), (a2, b2, c2) = first, second
        return np.array([a1 * a2, a1 * b2 + b1 * a2, b1 * b2, a1 * c2 + c1 * a2, b1 * c2 + c1 * b2])

    w040, w131, w222, w220, w311 = _scaled_coefficients_mm(aberrations)
    design = (
        w040 * times(pp, pp)
        + w131 * times(tp, pp)
        + w222 * times(tp, tp)
        + w220 * times(tt, pp)
        + w311 * times(tt, tp)
    )
    s1, s2, s3 = 8.0 * design[0], 2.0 * design[1], 2.0 * design[2]
    return np.array([s1, s2, s3, 4.0 * design[3] - s3, 2.0 * design[4]])
