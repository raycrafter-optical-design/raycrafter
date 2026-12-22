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
along each line by Gauss-Legendre quadrature. The polynomial's degree is the lowest one that
follows the slopes to ``SLOPE_TOLERANCE_MM``, at most ``POLYNOMIAL_DEGREE``: a telescope's slopes
need 4, an aberrated beam into an F/0.6 lens (18 waves of spherical aberration) 10 to 14.

The fit is to RayCrafter's own sampling of each field (``SAMPLING_RINGS`` hexapolar rings across
its whole pupil, traced by ``slope_fits``), not to the rays the caller traces, so the phase of a
ray depends only on the design, its field and where the ray crosses the lens: not on which other
rays are traced with it (a sagittal fan alone gives the phase it has among the full set). A fit
is kept for each design and field (``REMEMBERED_FITS``). A spherical or plane wave (the slopes are linear in x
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

import threading
from collections import OrderedDict
from dataclasses import dataclass

import numpy as np
from optiland.optic import Optic

from raycrafter.core.field_launch import (
    pupil_points,
)
from raycrafter.core.ray_launch import (
    join_rays,
    launch_fields_reporting,
    trace_rays,
)
from raycrafter.core.state import AnyField, EvaluatedState, OpticalState, PlacedLens

# The highest degree of the polynomial fitted to the slopes the rays arrive with. The fit is
# lower where the slopes are followed already, and where there are too few rays for it.
POLYNOMIAL_DEGREE = 16
# A fit follows the slopes when (their rms residual) x (the beam's radius) is below this: the
# phase it leaves wrong is about that long (1e-7 mm is 2e-4 waves at 555 nm).
SLOPE_TOLERANCE_MM = 1e-7
RAYS_PER_TERM = 3  # a polynomial is fitted to at least this many rays for each of its terms
MIN_RAYS = 3  # a field with fewer rays than this at the lens is left alone
# The rays the slopes are fitted to: ``SAMPLING_RINGS`` hexapolar rings across each field's whole
# pupil (469 rays, enough for degree 16), whichever rays the caller traces.
SAMPLING_RINGS = 12
REMEMBERED_FITS = 64  # (design, field) pairs whose fits are kept (a field sweep has 33)
# Gauss-Legendre nodes and weights on 0 to 1, for the line integral along each ray's line.
QUADRATURE_NODES = 16
_NODES_ON_MINUS_ONE_TO_ONE, _WEIGHTS_ON_MINUS_ONE_TO_ONE = np.polynomial.legendre.leggauss(
    QUADRATURE_NODES
)
_NODES = (_NODES_ON_MINUS_ONE_TO_ONE + 1.0) / 2.0
_WEIGHTS = _WEIGHTS_ON_MINUS_ONE_TO_ONE / 2.0


@dataclass(frozen=True)
class SlopeFit:
    """The slopes a field's rays arrive at an ideal lens with, as polynomials in (x, y).

    Attributes
    ----------
    middle_x, middle_y, radius : float
        Where the fit's rays are centred on the lens and how far the furthest is (mm): the
        polynomials are in ((x - middle_x) / radius, (y - middle_y) / radius).
    coefficients_x, coefficients_y : numpy.ndarray
        The Chebyshev coefficients c[i, j] of T_i(u) T_j(v) (i + j <= degree, else 0) for the
        slope in x and in y.
    """

    middle_x: float
    middle_y: float
    radius: float
    coefficients_x: np.ndarray
    coefficients_y: np.ndarray

    @property
    def degree(self) -> int:
        return self.coefficients_x.shape[0] - 1

    def slopes(self, x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The fitted slopes (x, y) at points of the lens plane."""
        in_u = np.polynomial.chebyshev.chebvander((x - self.middle_x) / self.radius, self.degree)
        in_v = np.polynomial.chebyshev.chebvander((y - self.middle_y) / self.radius, self.degree)
        return (
            np.einsum("ni,ij,nj->n", in_u, self.coefficients_x, in_v),
            np.einsum("ni,ij,nj->n", in_u, self.coefficients_y, in_v),
        )

    def covers_the_vertex(self) -> bool:
        """Whether the lens's axis point is within the beam's radius of the beam's middle."""
        return bool(np.hypot(self.middle_x, self.middle_y) <= self.radius)


# What was fitted, for a design and a field: {lens surface number: SlopeFit or None}.
_fits: OrderedDict[tuple[str, str], dict[int, SlopeFit | None]] = OrderedDict()
_fits_lock = threading.Lock()  # the window's exact-spot pass traces on a thread of its own


def ideal_lens_surfaces(state: OpticalState) -> list[tuple[int, float]]:
    """(surface number, focal length in mm) of every ideal lens of the design. A datasheet
    objective (#355) is not one: its own interaction model gives its rays the path of a
    perfect objective (``objective_optiland``), which this would replace with Optiland's."""
    return [
        (state.surface_range(index)[0], element.paraxial_focal_length_mm)
        for index, element in enumerate(state.elements)
        if isinstance(element, PlacedLens)
        and element.paraxial_focal_length_mm is not None
        and element.objective is None
    ]


def path_correction(
    state: OpticalState,
    optic: Optic,
    lights: list[AnyField],
    groups: list[slice],
) -> np.ndarray:
    """What to add (mm) to each ray's optical path, from the most recent trace of ``optic``.

    The path a ray gets depends on where it crosses each ideal lens and on the field it belongs
    to, not on the other rays of the trace: the slopes are fitted to RayCrafter's own rays
    (``SAMPLING_RINGS``). They are traced here, so the records of ``optic`` after this call are
    of those rays, not of the caller's.

    Parameters
    ----------
    state : OpticalState
        The bench ``optic`` was built from.
    optic : optiland.optic.Optic
        Its surfaces hold where every ray of the trace crossed them.
    lights : list of BeamField, or list of ObjectPoint
        The fields of the trace; the wavelength of each sets the indices either side of a lens.
    groups : list of slice
        The rays of each field in the trace.

    Returns
    -------
    numpy.ndarray
        One value for each ray; zeros where there is no ideal lens.
    """
    size = max((group.stop for group in groups), default=0)
    correction = np.zeros(size)
    lenses = ideal_lens_surfaces(state)
    if not lenses:
        return correction
    # Read before the fits trace other rays.
    across = {
        surface: (
            np.asarray(optic.surfaces.x[surface], dtype=float)
            - float(optic.surfaces.surfaces[surface].geometry.cs.x),
            np.asarray(optic.surfaces.y[surface], dtype=float)
            - float(optic.surfaces.surfaces[surface].geometry.cs.y),
        )
        for surface, _ in lenses
    }
    fits = slope_fits(state, optic, lights)
    for surface, focal_length_mm in lenses:
        x, y = across[surface]
        lens_surface = optic.surfaces.surfaces[surface]
        optilands = focal_length_mm - np.sign(focal_length_mm) * np.sqrt(
            x**2 + y**2 + focal_length_mm**2
        )
        for rays, light, fitted in zip(groups, lights, fits):
            fit = fitted[surface]
            if fit is None:
                continue
            before, after = _indices(lens_surface, light.wavelength_nm)
            needed = _path_added(x[rays], y[rays], fit, focal_length_mm, before, after)
            correction[rays] += needed - optilands[rays]
    return np.where(np.isfinite(correction), correction, 0.0)


def slope_fits(
    state: OpticalState, optic: Optic, lights: list[AnyField]
) -> list[dict[int, SlopeFit | None]]:
    """For each field, the fit of the slopes at each ideal lens (None where too few rays reach
    the lens, or the field cannot be launched): from the cache where the design and field were
    fitted before, else from ``SAMPLING_RINGS`` hexapolar rings traced now."""
    keys = [(_design_key(state), repr(light)) for light in lights]
    with _fits_lock:
        known = {key: _fits[key] for key in keys if key in _fits}
    missing = [number for number, key in enumerate(keys) if key not in known]
    if missing:  # traced outside the lock, so that the other thread never waits for a fit
        fitted = _fit_fields(state, optic, [lights[number] for number in missing])
        known.update({keys[number]: fit for number, fit in zip(missing, fitted)})
    with _fits_lock:
        for key in keys:
            _fits[key] = known[key]
            _fits.move_to_end(key)
        while len(_fits) > REMEMBERED_FITS:
            _fits.popitem(last=False)
    return [known[key] for key in keys]


def _design_key(state: OpticalState) -> str:
    """What the traced rays depend on, as text: the design, and for a design cut off at its
    evaluation plane the whole design that aims its fields (not in the cut-off one's repr), and
    the settings of the fit."""
    whole = state.whole_design if isinstance(state, EvaluatedState) else None
    # The settings of the fit are part of it (a diagnostic may lower the highest degree).
    return repr(state) + repr(whole) + repr((POLYNOMIAL_DEGREE, SLOPE_TOLERANCE_MM, SAMPLING_RINGS))


def _fit_fields(
    state: OpticalState, optic: Optic, lights: list[AnyField]
) -> list[dict[int, SlopeFit | None]]:
    """Trace the sampling rays of each field to the end of ``optic`` and fit the slopes each
    arrives at every ideal lens with."""
    lenses = ideal_lens_surfaces(state)
    pupil_x, pupil_y = pupil_points("hexapolar", SAMPLING_RINGS)
    launched, unaimable = launch_fields_reporting(state, lights, optic, pupil_x, pupil_y)
    trace_rays(optic, join_rays(launched))
    fits: list[dict[int, SlopeFit | None]] = [{} for _ in lights]
    for surface, _ in lenses:
        lens_surface = optic.surfaces.surfaces[surface]
        x = np.asarray(optic.surfaces.x[surface], dtype=float) - float(lens_surface.geometry.cs.x)
        y = np.asarray(optic.surfaces.y[surface], dtype=float) - float(lens_surface.geometry.cs.y)
        # The direction after the surface in front is the direction the ray arrives with.
        direction_z = np.asarray(optic.surfaces.N[surface - 1], dtype=float)
        slope_x = np.asarray(optic.surfaces.L[surface - 1], dtype=float) / direction_z
        slope_y = np.asarray(optic.surfaces.M[surface - 1], dtype=float) / direction_z
        # Rays stopped in front of the lens give no slope; those only the lens or what is
        # behind it blocks do (the caller's rays that get through lie among them).
        reached = np.asarray(optic.surfaces.intensity[surface - 1], dtype=float) > 0
        usable = reached & np.isfinite(slope_x) & np.isfinite(slope_y) & np.isfinite(x * y)
        for number in range(len(lights)):
            rays = usable[number * pupil_x.size : (number + 1) * pupil_x.size]
            own = slice(number * pupil_x.size, (number + 1) * pupil_x.size)
            fits[number][surface] = (
                None
                if number in unaimable or rays.sum() < MIN_RAYS
                else fit_slopes(x[own][rays], y[own][rays], slope_x[own][rays], slope_y[own][rays])
            )
    return fits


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


def fit_slopes(x: np.ndarray, y: np.ndarray, slope_x: np.ndarray, slope_y: np.ndarray) -> SlopeFit:
    """The lowest-degree polynomial in x and y that follows the slopes the rays arrive with at
    (x, y) to ``SLOPE_TOLERANCE_MM`` (or the highest one the rays fix)."""
    middle_x, middle_y = float(x.mean()), float(y.mean())
    radius = float(np.max(np.hypot(x - middle_x, y - middle_y)))
    radius = radius if radius > 0.0 else 1.0
    u, v = (x - middle_x) / radius, (y - middle_y) / radius
    for degree in range(1, _degree_for(u.size) + 1):
        terms = _terms(u, v, degree)
        fit_x, *_ = np.linalg.lstsq(terms, slope_x, rcond=None)
        fit_y, *_ = np.linalg.lstsq(terms, slope_y, rcond=None)
        residual = np.sqrt(np.mean((terms @ fit_x - slope_x) ** 2 + (terms @ fit_y - slope_y) ** 2))
        if residual * radius < SLOPE_TOLERANCE_MM:
            break
    return SlopeFit(
        middle_x, middle_y, radius, _as_matrix(fit_x, degree), _as_matrix(fit_y, degree)
    )


def _as_matrix(coefficients: np.ndarray, degree: int) -> np.ndarray:
    """Coefficients in the order of ``_terms`` as the matrix c[i, j] (0 where i + j > degree)."""
    matrix = np.zeros((degree + 1, degree + 1))
    rows, columns = zip(*[(i, j) for i in range(degree + 1) for j in range(degree + 1 - i)])
    matrix[list(rows), list(columns)] = coefficients
    return matrix


def _path_added(
    x: np.ndarray,
    y: np.ndarray,
    fit: SlopeFit,
    focal_length_mm: float,
    before: float,
    after: float,
) -> np.ndarray:
    """The path (mm) an ideal lens adds at each (x, y), from the origin of the module docstring:
    the line integral of the change in direction cosines, for rays arriving with the slopes
    of ``fit``."""
    # The origin: the lens's axis point if the beam covers it, else the middle of the beam (a
    # line from the axis point across rays that are not there would be outside the fitted slopes).
    origin_x, origin_y = (0.0, 0.0) if fit.covers_the_vertex() else (fit.middle_x, fit.middle_y)
    across_x, across_y = x - origin_x, y - origin_y
    path = np.zeros(x.size)
    for fraction, weight in zip(_NODES, _WEIGHTS):
        at_x, at_y = origin_x + fraction * across_x, origin_y + fraction * across_y
        arriving_x, arriving_y = fit.slopes(at_x, at_y)
        # n' (slope after) = n (slope before) - (x, y) / f; direction cosines are slope / norm.
        leaving_x = (before * arriving_x - at_x / focal_length_mm) / after
        leaving_y = (before * arriving_y - at_y / focal_length_mm) / after
        arriving_norm = np.sqrt(1.0 + arriving_x**2 + arriving_y**2)
        leaving_norm = np.sqrt(1.0 + leaving_x**2 + leaving_y**2)
        change_x = after * leaving_x / leaving_norm - before * arriving_x / arriving_norm
        change_y = after * leaving_y / leaving_norm - before * arriving_y / arriving_norm
        path += weight * (change_x * across_x + change_y * across_y)
    return path
