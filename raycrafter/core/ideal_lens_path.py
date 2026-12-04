"""WORKAROUND: the optical path through an ideal (paraxial) lens, for the wavefront.

Optiland issue: https://github.com/optiland/optiland/issues/1248 (see ``optiland_fix.md``).
Delete this module, and its one use in ``wavefront.trace_wavefronts``, once a release
computes the path rightly.

Optiland bends rays through an ideal lens as Zemax's Paraxial surface does, in optical slopes:
n' (slope after) = n (slope before) - (x, y) / f, where n and n' are the indices in front of
and behind the lens and f is its focal length in air (#186). It adds the path
f - sqrt(x^2 + y^2 + f^2), which depends only on where a ray crosses the lens. That is right
only for light coming from, or going to, the point on the axis one focal length away: off the
axis, for a finite object, or in a medium the wavefront comes out many waves wrong.

What the lens must add is fixed by the bending (Zemax's OPD mode 1, "integrates the actual
phase introduced by the surface"; RayCrafter's ZMX files ask for it). A ray changes its optical
direction cosines (n L, n M) to (n' L', n' M') at the point (x, y) it crosses the lens, and the
phase added between two points of the lens is the line integral of that change,

    path(x, y) = integral from the origin to (x, y) of (n' L' - n L) . dr,

along the straight line between them. The origin is the lens's own axis point (its vertex,
where a Paraxial surface's phase is zero) where the beam covers it, else the middle of the beam
(behind a beam expander the beam can be well off the axis; the line from the vertex then runs
through slopes no ray gives, and its phase is 0.11 waves off Zemax's per-ray OPD of a Galilean
telescope, against 0.02 from the middle). The rays are those of the field's wave: the slopes
they arrive with, (s_x, s_y) at (x, y), are fitted by a polynomial in x and y and evaluated
along each line by Gauss-Legendre quadrature, so no ray is traced again. The polynomial's
degree is the lowest one that follows the slopes to ``SLOPE_TOLERANCE_MM``, at most
``POLYNOMIAL_DEGREE``: a telescope's slopes need 4, an aberrated beam into an F/0.6 lens (18
waves of spherical aberration) 10 to 14. A spherical or plane wave (the slopes are linear in x
and y) gives the path of a perfect image of the point it came from, and an aberrated one the
path of the wave the bent rays make. On the axis with parallel light it is Optiland's own
formula.

Once the arriving light is aberrated the bent rays are not normal to a wavefront: the change in
direction cosines has a curl, so the phase the lens adds depends on the line it is integrated
along. Zemax's line is not documented. Measured against its per-ray OPD (mode 1) of the probe
design ``ideal_lens_behind_aberrated_singlet`` (0, 5 and 10 deg; Zemax's OPD there is 58, 52
and 42 waves rms): straight lines from the vertex leave 0.0001, 0.03 and 0.24 waves rms,
straight lines from the chief ray or the beam's middle 0.0001, 0.07 and 0.30, lines along x
then y, or y then x, 1 to 3 waves, and a line along the pupil's radius (real rays traced along
it) 0.07 and 0.28; no starting point of straight lines makes it match. That is Zemax's path
(#233), not the fit of the slopes: degrees 10 and 14 give the same. Zemax's own numbers at the
lens (its ``rays_at_paraxial_surface_3.csv``, the intercepts, the directions and the paths
before and after it of every ray) confirm the bending rule above exactly and show that the
phase it adds has a gradient equal to the change in direction cosines (to 1e-7 on the axis, 2e-4
to 7e-4 off it), is zero at the chief ray, and is no local formula of a ray's intercept and
direction; but it is none of the path integrals tried, nor the least-squares potential, to better
than 0.03 and 0.24 waves. See ``agent_docs/analyses.md``.

The correction is worked out from the traced rays, so Optiland itself is not changed. Only
RayCrafter's wavefront uses it; the MTF, which Optiland computes, is still wrong off axis.

It has no Qt code.
"""

from __future__ import annotations

import numpy as np
from optiland.optic import Optic

from raycrafter.core.state import OpticalState, PlacedLens

# The highest degree of the polynomial fitted to the slopes the rays arrive with. The fit is
# lower where the slopes are followed already, and where there are too few rays for it.
POLYNOMIAL_DEGREE = 16
# A fit follows the slopes when (their rms residual) x (the beam's radius) is below this: the
# phase it leaves wrong is about that long (1e-7 mm is 2e-4 waves at 555 nm).
SLOPE_TOLERANCE_MM = 1e-7
RAYS_PER_TERM = 3  # a polynomial is fitted to at least this many rays for each of its terms
MIN_RAYS = 3  # a group with fewer rays than this is left alone
# Gauss-Legendre nodes and weights on 0 to 1, for the line integral along each ray's line.
QUADRATURE_NODES = 16
_NODES_ON_MINUS_ONE_TO_ONE, _WEIGHTS_ON_MINUS_ONE_TO_ONE = np.polynomial.legendre.leggauss(
    QUADRATURE_NODES
)
_NODES = (_NODES_ON_MINUS_ONE_TO_ONE + 1.0) / 2.0
_WEIGHTS = _WEIGHTS_ON_MINUS_ONE_TO_ONE / 2.0


def ideal_lens_surfaces(state: OpticalState) -> list[tuple[int, float]]:
    """(surface number, focal length in mm) of every ideal lens of the design."""
    return [
        (state.surface_range(index)[0], element.paraxial_focal_length_mm)
        for index, element in enumerate(state.elements)
        if isinstance(element, PlacedLens) and element.paraxial_focal_length_mm is not None
    ]


def path_correction(
    state: OpticalState,
    optic: Optic,
    groups: list[slice],
    arrived: np.ndarray,
    wavelengths_nm: list[float] | None = None,
) -> np.ndarray:
    """What to add (mm) to each ray's optical path, from the most recent trace of ``optic``.

    Parameters
    ----------
    state : OpticalState
        The bench ``optic`` was built from.
    optic : optiland.optic.Optic
        Its surfaces hold where every ray of the trace crossed them and which way it went.
    groups : list of slice
        The rays of each field: the slopes of each are fitted as one wave.
    arrived : numpy.ndarray
        Boolean: the rays to fit to (those that get through).
    wavelengths_nm : list of float, optional
        Each group's wavelength, for the indices of the media either side of a lens; all in
        air if left out.

    Returns
    -------
    numpy.ndarray
        One value for each ray; zeros where there is no ideal lens.
    """
    correction = np.zeros(arrived.size)
    if wavelengths_nm is None:
        wavelengths_nm = [float("nan")] * len(groups)
    for surface, focal_length_mm in ideal_lens_surfaces(state):
        lens_surface = optic.surfaces.surfaces[surface]
        # Across the lens's own axis: a lens decentred for tolerancing (``perturbation``) has
        # its vertex off the bench's. (Its tilt, minutes of arc, is not taken out.)
        x = np.asarray(optic.surfaces.x[surface], dtype=float) - float(lens_surface.geometry.cs.x)
        y = np.asarray(optic.surfaces.y[surface], dtype=float) - float(lens_surface.geometry.cs.y)
        # The direction after the surface in front is the direction the ray arrives with.
        direction_z = np.asarray(optic.surfaces.N[surface - 1], dtype=float)
        slope_x = np.asarray(optic.surfaces.L[surface - 1], dtype=float) / direction_z
        slope_y = np.asarray(optic.surfaces.M[surface - 1], dtype=float) / direction_z
        optilands = focal_length_mm - np.sign(focal_length_mm) * np.sqrt(
            x**2 + y**2 + focal_length_mm**2
        )
        for rays, wavelength_nm in zip(groups, wavelengths_nm):
            fitted = arrived[rays] & np.isfinite(slope_x[rays]) & np.isfinite(x[rays])
            if fitted.sum() < MIN_RAYS:
                continue
            before, after = _indices(lens_surface, wavelength_nm)
            needed = _path_added(
                x[rays],
                y[rays],
                slope_x[rays],
                slope_y[rays],
                fitted,
                focal_length_mm,
                before,
                after,
            )
            correction[rays] += needed - optilands[rays]
    return np.where(np.isfinite(correction), correction, 0.0)


def _indices(surface, wavelength_nm: float) -> tuple[float, float]:
    """The refractive indices in front of and behind a surface (1, 1 for no wavelength)."""
    if not np.isfinite(wavelength_nm):
        return 1.0, 1.0
    wavelength_um = wavelength_nm * 1e-3
    before, after = (
        float(np.ravel(np.asarray(material.n(wavelength_um), dtype=float))[0])
        for material in (surface.material_pre, surface.material_post)
    )
    return before, after


def _terms(u: np.ndarray, v: np.ndarray, degree: int) -> np.ndarray:
    """The products T_i(u) T_j(v) of Chebyshev polynomials with i + j <= degree, one column each
    (n x terms): a basis that stays well conditioned at the high degrees of an aberrated beam
    (u and v are within -1 to 1)."""
    in_u = np.polynomial.chebyshev.chebvander(u, degree)
    in_v = np.polynomial.chebyshev.chebvander(v, degree)
    return np.stack(
        [in_u[:, i] * in_v[:, j] for i in range(degree + 1) for j in range(degree + 1 - i)],
        axis=-1,
    )


def _degree_for(ray_count: int) -> int:
    """The highest polynomial degree (up to ``POLYNOMIAL_DEGREE``) that this many rays fix."""
    for degree in range(POLYNOMIAL_DEGREE, 1, -1):
        if ray_count >= RAYS_PER_TERM * (degree + 1) * (degree + 2) // 2:
            return degree
    return 1


def _fit_slopes(
    u: np.ndarray, v: np.ndarray, slope_x: np.ndarray, slope_y: np.ndarray, radius_mm: float
) -> tuple[int, np.ndarray, np.ndarray]:
    """The lowest-degree polynomial in (u, v) that follows the slopes to ``SLOPE_TOLERANCE_MM``
    (or the highest one the rays fix): its degree and the coefficients for each slope."""
    highest = _degree_for(u.size)
    for degree in range(1, highest + 1):
        terms = _terms(u, v, degree)
        fit_x, *_ = np.linalg.lstsq(terms, slope_x, rcond=None)
        fit_y, *_ = np.linalg.lstsq(terms, slope_y, rcond=None)
        residual = np.sqrt(np.mean((terms @ fit_x - slope_x) ** 2 + (terms @ fit_y - slope_y) ** 2))
        if residual * radius_mm < SLOPE_TOLERANCE_MM:
            break
    return degree, fit_x, fit_y


def _path_added(
    x: np.ndarray,
    y: np.ndarray,
    slope_x: np.ndarray,
    slope_y: np.ndarray,
    fitted: np.ndarray,
    focal_length_mm: float,
    before: float,
    after: float,
) -> np.ndarray:
    """The path (mm) an ideal lens adds at each (x, y), from the origin of the module docstring:
    the line integral of the change in direction cosines, for rays arriving with these slopes
    (those ``fitted`` are used to fit the slopes' polynomial)."""
    middle_x, middle_y = float(x[fitted].mean()), float(y[fitted].mean())
    radius = float(np.max(np.hypot(x[fitted] - middle_x, y[fitted] - middle_y)))
    radius = radius if radius > 0.0 else 1.0
    # The origin: the lens's axis point if the beam covers it, else the middle of the beam (a
    # line from the axis point across rays that are not there would be outside the fitted slopes).
    covers_the_vertex = np.hypot(middle_x, middle_y) <= radius
    origin_x, origin_y = (0.0, 0.0) if covers_the_vertex else (middle_x, middle_y)

    def terms_at(at_x: np.ndarray, at_y: np.ndarray, degree: int) -> np.ndarray:
        return _terms((at_x - middle_x) / radius, (at_y - middle_y) / radius, degree)

    u, v = (x[fitted] - middle_x) / radius, (y[fitted] - middle_y) / radius
    degree, fit_x, fit_y = _fit_slopes(u, v, slope_x[fitted], slope_y[fitted], radius)
    across_x, across_y = x - origin_x, y - origin_y
    path = np.zeros(x.size)
    for fraction, weight in zip(_NODES, _WEIGHTS):
        at_x, at_y = origin_x + fraction * across_x, origin_y + fraction * across_y
        terms = terms_at(at_x, at_y, degree)
        arriving_x, arriving_y = terms @ fit_x, terms @ fit_y
        # n' (slope after) = n (slope before) - (x, y) / f; direction cosines are slope / norm.
        leaving_x = (before * arriving_x - at_x / focal_length_mm) / after
        leaving_y = (before * arriving_y - at_y / focal_length_mm) / after
        arriving_norm = np.sqrt(1.0 + arriving_x**2 + arriving_y**2)
        leaving_norm = np.sqrt(1.0 + leaving_x**2 + leaving_y**2)
        change_x = after * leaving_x / leaving_norm - before * arriving_x / arriving_norm
        change_y = after * leaving_y / leaving_norm - before * arriving_y / arriving_norm
        path += weight * (change_x * across_x + change_y * across_y)
    return path
