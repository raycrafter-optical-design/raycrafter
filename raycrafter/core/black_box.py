"""A vendor's black-box lens, as a surrogate fitted to rays Zemax traced through it (#266).

Zemax traces a vendor's black box (a ``.ZBB`` file) without showing what is inside it, and no
other program can trace it. A *surrogate* stands in for it: per wavelength, polynomials that map
a ray on a plane in front of the lens (the *input plane*) to the ray leaving it on a plane behind
it (the *output plane*), with the optical path between them and where the lens blocks rays. The
surrogates are fitted, and checked against Zemax, in the evaluation repository (its #26 to #34);
the file format is its ``evaluation_tools/blackbox/FORMAT.md``. This module reads that format
and traces it: it fits nothing.

The lens is taken to be rotationally symmetric. A ray on the input plane is given by its point
``r = (x, y)`` (mm) and direction cosines ``d = (l, m)``; with ``u = r.r``, ``v = d.d`` and
``w = r.d`` (each scaled to the sampled domain)::

    position on the output plane   = A(u, v, w) r + B(u, v, w) d
    direction there                = C(u, v, w) r + D(u, v, w) d
    optical path between them      = E(u, v, w)
    the ray is blocked where         F(u, v, w) > 0, within the floor below

where ``A`` ... ``F`` are sums of products of Legendre polynomials. ``z`` in the file is measured
along the axis from the input plane.

In Optiland the lens is a flat surface with ``BlackBoxInteraction`` as its interaction model,
followed by a plain surface on the output plane. Optiland's paraxial trace ignores interaction
models; ``interaction_paraxial`` works round that.

A box can also be turned round on the bench (#299): rays arriving at its output plane are traced
back through the inverse of the map (``black_box_inverse``), a lossless lens being reciprocal.
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from dataclasses import dataclass, field
from functools import lru_cache
from itertools import product
from pathlib import Path
from typing import Any

import numpy as np
from optiland.interactions.base import BaseInteractionModel
from optiland.rays import RealRays
from optiland.surfaces import Surface

FORMAT_NAME = "blackbox-ray-transfer"
FORMAT_VERSION = 1
# A file whose wavelengths are fitted in separate bands (``Band``: Cousa's visible and infrared
# runs, which meet at 0.78 um). Version 1 readers refuse it rather than read one band.
FORMAT_VERSION_BANDS = 2
WAVELENGTH_TOLERANCE_UM = 1e-6  # closer than this is the file's own wavelength
# Between the file's wavelengths each coefficient is a least-squares sum of these powers of the
# wavelength in um, the shape of a glass's dispersion (as the evaluation fits and checks it).
INTERPOLATION_POWERS = (-8, -6, -4, -2, 0, 2, 4, 6)
INTERPOLATION_FEWEST = (
    12  # wavelengths a file (or a band of it) needs before anything is interpolated
)
POLYNOMIAL_CHUNK = 256  # rays evaluated together (``polynomial_values``)
DOMAIN_SLACK = 1e-9  # relative: a ray on the edge of the sampled domain is inside it
SPEED_OF_LIGHT_UM_PER_FS = 0.299792458


# ------------------------------------------------------------------ the polynomials


def exponents(order: int) -> list[tuple[int, ...]]:
    """Every combination of degrees in ``u``, ``v`` and ``w`` whose total is at most ``order``."""
    return [e for e in product(range(order + 1), repeat=3) if sum(e) <= order]


@lru_cache(maxsize=None)
def _exponent_columns(order: int) -> np.ndarray:
    """``exponents(order)`` as a (3, terms) array: the degree in ``u``, ``v``, ``w`` of each."""
    return np.array(exponents(order), dtype=int).reshape(-1, 3).T


def basis(points: np.ndarray, order: int) -> np.ndarray:
    """Products of Legendre polynomials at ``points`` (n, 3), in the order of ``exponents``."""
    degree_u, degree_v, degree_w = _exponent_columns(order)
    values = _legendre_values(points, order)
    return values[:, 0, degree_u] * values[:, 1, degree_v] * values[:, 2, degree_w]


def polynomial_values(points: np.ndarray, order: int, coefficients: np.ndarray) -> np.ndarray:
    """``basis(points, order) @ coefficients``, without making the whole basis at once.

    The same sums, worked out ``POLYNOMIAL_CHUNK`` rays at a time with the basis laid out one
    row per term, so that the products stay in the processor's cache: two to three times quicker
    for a few thousand rays, which a box turned round evaluates several times a trace (#302).
    ``coefficients`` is (terms,) or (terms, m); the result is (n,) or (n, m).
    """
    degree_u, degree_v, degree_w = _exponent_columns(order)
    # (degree, variable, ray): each term's row is gathered whole
    values = _legendre_values(points, order).transpose(2, 1, 0).copy()
    table = np.asarray(coefficients, dtype=float)
    weights = table.reshape(len(table), -1).T  # (m, terms)
    sums = np.empty((len(weights), len(points)))
    for first in range(0, len(points), POLYNOMIAL_CHUNK):
        rays = slice(first, first + POLYNOMIAL_CHUNK)
        terms = values[degree_u, 0, rays] * values[degree_v, 1, rays] * values[degree_w, 2, rays]
        sums[:, rays] = weights @ terms
    return sums[0] if table.ndim == 1 else sums.T


def basis_with_slopes(points: np.ndarray, order: int) -> tuple[np.ndarray, ...]:
    """``basis`` at ``points`` (n, 3), and its derivatives along each of the three variables:
    four (n, terms) arrays, so that one pass gives a polynomial's value and gradient."""
    degree_u, degree_v, degree_w = _exponent_columns(order)
    values = _legendre_values(points, order)
    slopes = _legendre_slopes(values)
    value_u, value_v, value_w = (
        values[:, 0, degree_u],
        values[:, 1, degree_v],
        values[:, 2, degree_w],
    )
    return (
        value_u * value_v * value_w,
        slopes[:, 0, degree_u] * value_v * value_w,
        value_u * slopes[:, 1, degree_v] * value_w,
        value_u * value_v * slopes[:, 2, degree_w],
    )


def _legendre_values(points: np.ndarray, order: int) -> np.ndarray:
    """The Legendre polynomials of degree 0 to ``order`` at each of ``points`` (n, 3): (n, 3,
    order + 1). The recurrence of ``numpy.polynomial.legendre.legvander``, for all three
    variables at once (a box turned round evaluates small batches often, #302)."""
    values = np.empty((*points.shape, order + 1))
    values[..., 0] = 1.0
    if order > 0:
        values[..., 1] = points
    for degree in range(2, order + 1):
        values[..., degree] = (
            values[..., degree - 1] * points * (2 * degree - 1)
            - values[..., degree - 2] * (degree - 1)
        ) / degree
    return values


def _legendre_slopes(values: np.ndarray) -> np.ndarray:
    """The derivatives of the Legendre polynomials whose values are ``values`` (..., degree + 1,
    from ``_legendre_values``), by ``P'(k+1) = P'(k-1) + (2k + 1) P(k)``."""
    slopes = np.zeros_like(values)
    if values.shape[-1] > 1:
        slopes[..., 1] = 1.0
    for k in range(1, values.shape[-1] - 1):
        slopes[..., k + 1] = slopes[..., k - 1] + (2 * k + 1) * values[..., k]
    return slopes


@dataclass(frozen=True)
class Domain:
    """The rays a surrogate was fitted to: within ``radius_mm`` of the axis on the input plane,
    and with ``sqrt(l**2 + m**2)`` at most ``sine``. Its polynomials mean nothing outside."""

    radius_mm: float
    sine: float

    def scaled(self, rays: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Position and direction scaled to the domain, and ``(2u - 1, 2v - 1, w)``.

        ``rays`` is (n, 4): ``x_mm, y_mm, l, m``.
        """
        r = rays[:, 0:2] / self.radius_mm
        d = rays[:, 2:4] / self.sine
        u, v, w = (r * r).sum(1), (d * d).sum(1), (r * d).sum(1)
        return r, d, np.column_stack([2 * u - 1, 2 * v - 1, w])

    def inside(self, rays: np.ndarray) -> np.ndarray:
        """Which rays (n, 4) lie in the domain."""
        radius_mm = np.hypot(rays[:, 0], rays[:, 1])
        sine = np.hypot(rays[:, 2], rays[:, 3])
        slack = 1.0 + DOMAIN_SLACK
        return (radius_mm <= self.radius_mm * slack) & (sine <= self.sine * slack)


@dataclass(frozen=True)
class RayTransfer:
    """The map from a ray on the input plane to the ray on the output plane, at one wavelength.

    ``coefficients`` holds ``position`` (A then B), ``direction`` (C then D) and ``path`` (E, mm),
    each over ``basis`` of total degree ``order``.
    """

    domain: Domain
    order: int
    coefficients: dict[str, np.ndarray]
    # What is worked out once from the coefficients and kept: the polynomials side by side
    # (``polynomials``), and for a box turned round the approximate inverse
    # (``black_box_inverse.approximate_inverse``).
    cache: dict[str, Any] = field(default_factory=dict, compare=False, repr=False)

    @property
    def polynomials(self) -> np.ndarray:
        """The coefficients as one (terms, 5) array, so that one product evaluates them all:
        the columns are A, B (position), C, D (direction) and E (path)."""
        if "polynomials" not in self.cache:
            position, direction = self.coefficients["position"], self.coefficients["direction"]
            self.cache["polynomials"] = np.column_stack(
                [*np.split(position, 2), *np.split(direction, 2), self.coefficients["path"]]
            )
        return self.cache["polynomials"]

    def __call__(self, rays: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The rays (n, 4) on the output plane, and the optical path to it (n,) in mm."""
        r, d, points = self.domain.scaled(rays)
        a, b, c, d_of, path = polynomial_values(points, self.order, self.polynomials).T
        position = a[:, None] * r + b[:, None] * d
        direction = c[:, None] * r + d_of[:, None] * d
        return np.hstack([position, direction]), path

    def with_jacobian(self, rays: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The rays (n, 4) on the output plane, as ``__call__`` gives them, and the (n, 4, 4)
        Jacobian of that map: ``jacobian[k, i, j]`` is d(out_i) / d(ray_j) for ray k, in mm and
        direction cosines. Exact, from the derivatives of the Legendre polynomials.

        With ``s = (2 r.r - 1, 2 d.d - 1, r.d)`` (r, d scaled to the domain), the position
        ``A(s) r + B(s) d`` has ``d/dr = A I + r (dA/dr)^T + d (dB/dr)^T``, where
        ``dA/dr = 4 A_u r + A_w d`` and ``dA/dd = 4 A_v d + A_w r``; the same for d/dd and for
        the direction (C, D).
        """
        r, d, points = self.domain.scaled(rays)
        value, slope_u, slope_v, slope_w = (
            terms @ self.polynomials[:, :4] for terms in basis_with_slopes(points, self.order)
        )
        # Gradients (n, polynomial, 2) of A, B, C, D with respect to r and to d
        along_r = 4.0 * slope_u[:, :, None] * r[:, None, :] + slope_w[:, :, None] * d[:, None, :]
        along_d = 4.0 * slope_v[:, :, None] * d[:, None, :] + slope_w[:, :, None] * r[:, None, :]
        identity = np.eye(2)
        out = np.empty((len(rays), 4))
        jacobian = np.empty((len(rays), 4, 4))
        for rows, (of_r, of_d) in ((slice(0, 2), (0, 1)), (slice(2, 4), (2, 3))):
            out[:, rows] = value[:, of_r, None] * r + value[:, of_d, None] * d
            for columns, along, own, scale in (
                (slice(0, 2), along_r, of_r, self.domain.radius_mm),
                (slice(2, 4), along_d, of_d, self.domain.sine),
            ):
                block = value[:, own, None, None] * identity
                block = block + r[:, :, None] * along[:, of_r, None, :]
                block = block + d[:, :, None] * along[:, of_d, None, :]
                jacobian[:, rows, columns] = block / scale
        return out, jacobian

    def paraxial_matrix(self) -> np.ndarray:
        """``[[A, B], [C, D]]`` on the axis: ``(r_out, d_out) = matrix (r, d)``, lengths in mm."""
        on_axis = basis(np.array([[-1.0, -1.0, 0.0]]), self.order)[0]  # u = v = w = 0
        a, b, c, d = on_axis @ self.polynomials[:, :4]
        radius_mm, sine = self.domain.radius_mm, self.domain.sine
        return np.array([[a / radius_mm, b / sine], [c / radius_mm, d / sine]])


@dataclass(frozen=True)
class Clipping:
    """Where the lens blocks rays, at one wavelength: ``F > 0``, but only where the scaled
    invariants are at or above ``floor`` (far from every blocked ray sampled, ``F`` is not
    held by the data)."""

    domain: Domain
    order: int
    coefficients: np.ndarray
    floor: np.ndarray

    def blocked(self, rays: np.ndarray) -> np.ndarray:
        """Which of ``rays`` (n, 4) the lens blocks."""
        points = self.domain.scaled(rays)[2]
        where_seen = (points >= self.floor).all(1)
        return where_seen & (polynomial_values(points, self.order, self.coefficients) > 0)


# ------------------------------------------------------------------ the file


@dataclass(frozen=True)
class Band:
    """A run of the file's wavelengths, ``low_um`` to ``high_um`` (the ends included), that are
    interpolated on their own with ``powers`` of the wavelength (``interpolate``). Bands may meet
    at a wavelength they share (Cousa's two at 0.78 um): it is a wavelength of the file itself, and
    the lower band is the one that holds it (``Surrogate.band_holding``). A wavelength between two
    bands that leave a gap is in neither: the file says nothing about it."""

    low_um: float
    high_um: float
    powers: tuple[int, ...] = INTERPOLATION_POWERS

    def holds(self, wavelength_um: float) -> bool:
        """Whether ``wavelength_um`` is within the band, to ``WAVELENGTH_TOLERANCE_UM``."""
        slack_um = WAVELENGTH_TOLERANCE_UM
        return self.low_um - slack_um <= wavelength_um <= self.high_um + slack_um


@dataclass(frozen=True)
class SurrogateWavelength:
    """The surrogate at one wavelength (um)."""

    um: float
    transfer: RayTransfer
    clipping: Clipping


@dataclass(frozen=True)
class Surrogate:
    """A black-box lens as read from a surrogate file.

    Attributes
    ----------
    name : str
        The lens, e.g. "LSM54-850".
    provenance : str
        How it was made (what was sampled, by what).
    source : dict
        Where the fit came from, as the packaged records hold it: the vendor archive's file
        name (``archive``, no hash), the OpticStudio version that traced the rays
        (``opticstudio``), and the fit's checks (``domain_sampled``,
        ``interpolation_leave_one_out``, ``zemax_reference_rays``).
    domain : Domain
        The rays it was fitted to, on the input plane.
    lens_front_z_mm, output_plane_z_mm, image_z_mm : float
        Along the axis from the input plane: the front of the lens's body, the plane rays leave
        it on, and the image of the vendor's file it was sampled from.
    wavelengths : tuple of SurrogateWavelength
        The wavelengths it was fitted at, in increasing order.
    input_stop_radius_mm : float or None
        The vendor file's own stop on the input plane (mm), if it has one: a ray farther from
        the axis than this is stopped. The fit was made with that stop widened, so the file
        does not hold it; ``lenscatalog.whitebox`` supplies it for the packaged boxes (#294).
    vendor_field_deg : float or None
        The largest field angle (degrees) of the vendor's own file, if the fit goes beyond it
        (the SL50-2P2's fit goes to 16.5 degrees, the vendor's file to 11.5): the fit is
        extrapolated between the two (``black_box_notes``, #575). None where it is not known.
    bands : tuple of Band or None
        The separate runs of wavelengths the file is interpolated in (format version 2: Cousa's
        visible and infrared, which meet at 0.78 um), each with its own powers. None: one band of
        every wavelength (version 1). A wavelength in a gap between bands, if a file has one,
        is refused, never interpolated.
    """

    name: str
    provenance: str
    source: dict[str, Any]
    domain: Domain
    lens_front_z_mm: float
    output_plane_z_mm: float
    image_z_mm: float
    wavelengths: tuple[SurrogateWavelength, ...]
    input_stop_radius_mm: float | None = None
    vendor_field_deg: float | None = None
    bands: tuple[Band, ...] | None = None
    _interpolated: dict[float, SurrogateWavelength] = field(
        default_factory=dict, compare=False, repr=False
    )
    _path_fit: dict[int, np.ndarray] = field(default_factory=dict, compare=False, repr=False)

    @property
    def wavelength_range_um(self) -> tuple[float, float]:
        """The shortest and longest wavelength (um) it can trace (with bands, see
        ``wavelength_bands_um`` for what lies between)."""
        return self.wavelengths[0].um, self.wavelengths[-1].um

    @property
    def body_length_mm(self) -> float:
        """From the front of the lens's body to the output plane (mm)."""
        return self.output_plane_z_mm - self.lens_front_z_mm

    @property
    def fitted_bands(self) -> tuple[Band, ...]:
        """The bands the file is interpolated in: ``bands``, or one of every wavelength."""
        if self.bands is not None:
            return self.bands
        return (Band(self.wavelengths[0].um, self.wavelengths[-1].um),)

    @property
    def wavelength_bands_um(self) -> tuple[tuple[float, float], ...]:
        """The ``(low, high)`` wavelengths (um) the file covers, with bands that meet joined into
        one; more than one means a gap."""
        covered: list[tuple[float, float]] = []
        for band in self.fitted_bands:
            if covered and band.low_um <= covered[-1][1] + WAVELENGTH_TOLERANCE_UM:
                covered[-1] = (covered[-1][0], band.high_um)
            else:
                covered.append((band.low_um, band.high_um))
        return tuple(covered)

    def range_text(self) -> str:
        """The wavelengths it covers, as a user reads them: "from 405 to 1300 nm", or if the bands
        leave a gap "from 405 to 780 nm and from 800 to 1300 nm"."""
        return " and ".join(
            f"from {1000 * low:g} to {1000 * high:g} nm" for low, high in self.wavelength_bands_um
        )

    def band_holding(self, wavelength_um: float) -> Band | None:
        """The band that holds ``wavelength_um`` (the lower one, at a wavelength two bands share);
        None in a gap or outside the file's range."""
        for band in self.fitted_bands:
            if band.holds(wavelength_um):
                return band
        return None

    def band_wavelengths(self, band: Band) -> tuple[SurrogateWavelength, ...]:
        """The file's own wavelengths that lie in ``band``."""
        return tuple(entry for entry in self.wavelengths if band.holds(entry.um))

    def covers(self, wavelength_um) -> np.ndarray:
        """Which of the wavelengths (um) are in a band (False in a gap, or outside the file)."""
        wavelengths = np.atleast_1d(np.asarray(wavelength_um, dtype=float))
        return np.array([self.band_holding(um) is not None for um in wavelengths], dtype=bool)

    def at(self, wavelength_um: float) -> SurrogateWavelength:
        """The surrogate at ``wavelength_um``: the file's own entry, or one interpolated.

        Raises
        ------
        ValueError
            If the file has no such wavelength and cannot interpolate it: it lies outside the
            file's wavelengths or in the gap between two bands, or its band has fewer than
            ``INTERPOLATION_FEWEST`` wavelengths.
        """
        for entry in self.wavelengths:
            if abs(entry.um - wavelength_um) <= WAVELENGTH_TOLERANCE_UM:
                return entry
        if wavelength_um in self._interpolated:
            return self._interpolated[wavelength_um]
        band = self.band_holding(wavelength_um)
        in_band = () if band is None else self.band_wavelengths(band)
        if band is None or len(in_band) < INTERPOLATION_FEWEST:
            raise ValueError(
                f"the black box {self.name} has no data at {wavelength_um * 1000:g} nm "
                f"(it covers {self.range_text()})"
            )
        entry = interpolate(in_band, wavelength_um, band.powers)
        self._interpolated[wavelength_um] = entry
        return entry

    @property
    def has_group_delay(self) -> bool:
        """True if a band of the file has enough wavelengths to give a GDD (as it needs to
        interpolate)."""
        return any(
            len(self.band_wavelengths(band)) >= INTERPOLATION_FEWEST for band in self.fitted_bands
        )

    def group_delay_dispersion_fs2(self, ray: Iterable[float], wavelength_um) -> np.ndarray:
        """The group delay dispersion (fs^2) the lens adds to a ray, at each wavelength (um).

        ``ray`` is ``(x_mm, y_mm, l, m)`` on the input plane. The lens's optical path ``E`` is
        the phase path ``P(wavelength)`` from the input plane to the output plane, as
        ``n L`` is a glass's, so the GDD is that of glass:
        ``wavelength^3 / (2 pi c^2) d2P/dwavelength^2``. The second derivative is that of the
        same sum of powers of the wavelength that interpolates the file (``interpolate``), of
        the band that holds the wavelength (each band has its own), taken exactly. Air, which
        does not disperse enough to matter, is in the path.

        NaN where there is no answer: a ray outside the sampled domain, a wavelength outside
        the file's or in the gap between its bands, or a band with too few wavelengths
        (``has_group_delay``).
        """
        wavelengths = np.atleast_1d(np.asarray(wavelength_um, dtype=float))
        gdd = np.full(wavelengths.shape, np.nan)
        incoming = np.array([list(ray)], dtype=float)
        if not self.has_group_delay or not self.domain.inside(incoming)[0]:
            return gdd
        order = self.wavelengths[0].transfer.order
        terms = basis(self.domain.scaled(incoming)[2], order)[0]
        taken = np.zeros(wavelengths.shape, dtype=bool)  # by a lower band: the shared wavelength
        for number, band in enumerate(self.fitted_bands):
            in_band = self.band_wavelengths(band)
            wanted = np.array([band.holds(um) for um in wavelengths], dtype=bool) & ~taken
            taken |= wanted
            if len(in_band) < INTERPOLATION_FEWEST or not wanted.any():
                continue
            if number not in self._path_fit:
                sampled = np.array([entry.um for entry in in_band])
                table = np.array([entry.transfer.coefficients["path"] for entry in in_band])
                powers = np.column_stack([sampled**p for p in band.powers])
                self._path_fit[number] = np.linalg.lstsq(powers, table, rcond=None)[0]
            um = wavelengths[wanted]
            curvature = np.column_stack([p * (p - 1) * um ** (p - 2.0) for p in band.powers])
            d2_path_um = 1e3 * (curvature @ self._path_fit[number] @ terms)  # mm/um^2 -> um/um^2
            gdd[wanted] = um**3 / (2.0 * np.pi * SPEED_OF_LIGHT_UM_PER_FS**2) * d2_path_um
        return gdd

    def drawn_semi_aperture_mm(self, wavelength_um: float) -> float:
        """How wide (half, mm) to draw the box: the widest the fitted beam is, on the input
        plane or where its edge rays leave the output plane. Only for a box that blocks none of
        those rays: a fit over a wider range has its drawn size in
        ``whitebox.BOX_DRAWN_SEMI_APERTURE_MM``."""
        radius, sine = self.domain.radius_mm, self.domain.sine
        edges = np.array(
            [[0.0, y, 0.0, m] for y in (-radius, 0.0, radius) for m in (-sine, 0.0, sine)]
        )
        out, _ = self.at(wavelength_um).transfer(edges)
        return float(max(radius, np.nanmax(np.abs(out[:, 1]))))

    def paraxial(self, wavelength_um: float) -> dict[str, float]:
        """First-order numbers at ``wavelength_um`` (z from the input plane, mm), from the fit's
        own on-axis matrix."""
        (a, b), (c, d) = self.at(wavelength_um).transfer.paraxial_matrix()
        focal_length = -1.0 / c
        back_focus_z = self.output_plane_z_mm - a / c
        front_focus_z = d / c
        return {
            "effective_focal_length_mm": float(focal_length),
            "back_focal_point_z_mm": float(back_focus_z),
            "front_focal_point_z_mm": float(front_focus_z),
            "rear_principal_plane_z_mm": float(back_focus_z - focal_length),
            "front_principal_plane_z_mm": float(front_focus_z + focal_length),
        }


def check_black_box_wavelengths(elements: Iterable[Any], wavelengths_nm: Iterable[float]) -> None:
    """Refuse beams of a wavelength a black box among ``elements`` has no data for.

    Raises
    ------
    ValueError
        Naming the box, the wavelengths it covers and the beam's.
    """
    # Imported here: the catalogue is imported by ``raycrafter.core`` as that loads
    from raycrafter.lenscatalog import whitebox

    wanted_nm = list(wavelengths_nm)
    for element in elements:
        part_number = getattr(element, "black_box", None)  # apertures and mirrors have none
        if part_number is None:
            continue
        surrogate = whitebox.surrogate(part_number)
        name = whitebox.expander_of(part_number) or f"black box {element.name}"
        for nm in wanted_nm:
            um = nm / 1000.0
            band = surrogate.band_holding(um)
            if band is None:
                low_um, high_um = surrogate.wavelength_range_um
                in_gap = low_um < um < high_um  # inside the range but between two bands
                raise ValueError(
                    f"The {name} is known only {surrogate.range_text()}, "
                    f"and a beam is at {nm:g} nm{' (in the gap between its bands)' if in_gap else ''}"
                )
            # With too few wavelengths to interpolate between (``Surrogate.at``), only the
            # file's own will do: refused here, not in the middle of a trace.
            held_um = [entry.um for entry in surrogate.band_wavelengths(band)]
            held_exactly = any(abs(held - um) <= WAVELENGTH_TOLERANCE_UM for held in held_um)
            if len(held_um) < INTERPOLATION_FEWEST and not held_exactly:
                known = ", ".join(f"{held * 1000:g}" for held in held_um)
                raise ValueError(
                    f"The {name} is known only at {known} nm, and a beam is at {nm:g} nm"
                )


def black_box_medium_problem(state: Any) -> str | None:
    """Why a black box on the bench cannot have the media round it, or None if all is well.

    A surrogate was fitted in air, so a box must have air on both sides (#270): no immersion
    medium in the gap in front of it or behind it. The first problem found is described.
    """
    from raycrafter.core import materials  # not at the top: ``materials`` is a heavier import

    for index, element in enumerate(state.elements):
        if getattr(element, "black_box", None) is None:
            continue
        in_front = state.medium_at_source() if index == 0 else state.medium_behind(index - 1)
        for side, medium in (("in front of", in_front), ("behind", element.medium_after)):
            if medium != materials.AIR:
                return (
                    f"The black box {element.name} needs air on both sides, but the gap {side} "
                    f"it holds {materials.material_label(medium)}"
                )
    return None


def check_black_box_media(state: Any) -> None:
    """Refuse a bench with a black box beside an immersion medium (``black_box_medium_problem``).

    Raises
    ------
    ValueError
        Naming the box and the medium.
    """
    problem = black_box_medium_problem(state)
    if problem is not None:
        raise ValueError(problem)


def interpolate(
    wavelengths: tuple[SurrogateWavelength, ...],
    wavelength_um: float,
    interpolation_powers: tuple[int, ...] = INTERPOLATION_POWERS,
) -> SurrogateWavelength:
    """The ray transfer between sampled wavelengths (those of one band); the clipping is the
    nearest one's. Each coefficient is the least-squares sum of ``um**p`` for ``p`` in
    ``interpolation_powers``."""

    def powers(um: np.ndarray) -> np.ndarray:
        return np.column_stack([um**p for p in interpolation_powers])

    sampled = np.array([entry.um for entry in wavelengths])
    wanted = powers(np.array([wavelength_um]))[0]
    first = wavelengths[0].transfer
    coefficients = {}
    for key in first.coefficients:
        table = np.array([entry.transfer.coefficients[key] for entry in wavelengths])
        coefficients[key] = wanted @ np.linalg.lstsq(powers(sampled), table, rcond=None)[0]
    nearest = wavelengths[int(np.argmin(np.abs(sampled - wavelength_um)))]
    transfer = RayTransfer(first.domain, first.order, coefficients)
    return SurrogateWavelength(wavelength_um, transfer, nearest.clipping)


def surrogate_from_dict(content: dict[str, Any]) -> Surrogate:
    """A surrogate from the contents of its file (JSON).

    Raises
    ------
    ValueError
        If it is not a surrogate file of a version this reads.
    """
    version = content.get("version")
    if content.get("format") != FORMAT_NAME or version not in (
        FORMAT_VERSION,
        FORMAT_VERSION_BANDS,
    ):
        raise ValueError(
            f"not a {FORMAT_NAME} file of version {FORMAT_VERSION} or {FORMAT_VERSION_BANDS}"
        )
    bands = _bands_from_dict(content, version)
    domain = Domain(float(content["domain"]["radius_mm"]), float(content["domain"]["sine"]))
    wavelengths = []
    for entry in content["wavelengths"]:
        transfer, clipping = entry["transfer"], entry["clipping"]
        coefficients = {key: np.array(transfer[key]) for key in ("position", "direction", "path")}
        wavelengths.append(
            SurrogateWavelength(
                um=float(entry["um"]),
                transfer=RayTransfer(domain, int(transfer["order"]), coefficients),
                clipping=Clipping(
                    domain,
                    int(clipping["order"]),
                    np.array(clipping["coefficients"]),
                    np.array(clipping["floor"]),
                ),
            )
        )
    geometry = content["geometry"]
    return Surrogate(
        name=content["name"],
        provenance=content.get("provenance", ""),
        source=content.get("source", {}),
        domain=domain,
        lens_front_z_mm=float(geometry["lens_front_z_mm"]),
        output_plane_z_mm=float(geometry["output_plane_z_mm"]),
        image_z_mm=float(geometry["image_z_mm"]),
        wavelengths=tuple(sorted(wavelengths, key=lambda entry: entry.um)),
        bands=bands,
    )


def _bands_from_dict(content: dict[str, Any], version: int) -> tuple[Band, ...] | None:
    """The bands of a surrogate file (``interpolation.bands``), None for one band (version 1).

    Raises
    ------
    ValueError
        If a version 2 file has no bands, or its bands overlap (they may meet at one wavelength).
    """
    if version == FORMAT_VERSION:
        return None
    entries = content.get("interpolation", {}).get("bands")
    if not entries:
        raise ValueError(f"a version {FORMAT_VERSION_BANDS} file needs interpolation bands")
    bands = sorted(
        (
            Band(float(e["um"][0]), float(e["um"][1]), tuple(int(p) for p in e["powers"]))
            for e in entries
        ),
        key=lambda band: band.low_um,
    )
    for lower, upper in zip(bands, bands[1:]):
        if upper.low_um < lower.high_um - WAVELENGTH_TOLERANCE_UM:
            raise ValueError("the interpolation bands of the file overlap")
    return tuple(bands)


def read_surrogate(path: Path) -> Surrogate:
    """Read a surrogate file (see ``surrogate_from_dict``)."""
    try:
        return surrogate_from_dict(json.loads(path.read_text(encoding="utf-8")))
    except ValueError as error:
        raise ValueError(f"{path.name}: {error}") from error


# ------------------------------------------------------------------ in Optiland


class BlackBoxInteraction(BaseInteractionModel):
    """What a black box does to a ray arriving at its surface in Optiland.

    The surface stands ``input_offset_mm`` behind the surrogate's input plane, in air (on the
    bench: at the front of the lens's body). A ray arriving there is first followed back in a
    straight line to the input plane, where the surrogate takes it. The emerging ray is handed on
    **referred back to this surface's plane** (the point from which a straight line gives the
    ray on the output plane), with its optical path reduced to match, so that Optiland's
    ordinary propagation to the next surface, a plain one on the output plane, arrives at the
    right point with the right path.

    A ray the lens blocks keeps its numbers with its intensity set to zero, as at an Optiland
    aperture. So does a ray beyond the box's input stop (``Surrogate.input_stop_radius_mm``,
    #294), on the input plane: it goes straight on, if the surrogate has no numbers for it.
    A ray outside the sampled domain that the stop does not stop, about which the surrogate
    says nothing, becomes NaN: it is not traced, and is not counted as blocked by the lens.

    A box turned round (``reverse``, #299) is met output plane first: the surface is the
    surrogate's output plane (``input_offset_mm`` is then its distance from the input plane,
    ``output_plane_z_mm``), and a ray there is the reverse of one the box sent out, found by
    ``black_box_inverse``. It leaves on the input plane, going the other way, with the optical
    path the forward ray had. A ray for which there is no such forward ray (outside the sampled
    domain), or which the box blocks, or beyond the input stop, is stopped (intensity 0) and
    carried straight on, never NaN: a reversed box takes light from any angle, as a point
    source emits, and only some of it can get through. Those of them whose forward ray would
    lie outside the sampled domain where the input stop would not stop it are marked in
    ``outside_fit`` (``black_box_inverse.beyond_fit``): the surrogate cannot say whether the
    lens passes them, so the loss is reported, not passed off as vignetting.
    """

    def __init__(
        self,
        parent_surface: Any,
        surrogate: Surrogate,
        input_offset_mm: float,
        reverse: bool = False,
    ) -> None:
        super().__init__(parent_surface=parent_surface, is_reflective=False)
        self.surrogate = surrogate
        self.input_offset_mm = float(input_offset_mm)
        self.reverse = bool(reverse)
        # Where the rays of the latest trace met this surface, in its own coordinates (x, y, z,
        # mm), before they were replaced by the emerging ones (``BlackBoxSurface``).
        self.arrival_local: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None
        # The rays of the latest trace on the surrogate's input plane (n, 4: x, y, l, m), as
        # the surrogate takes them (for a box turned round, the forward ray that is the reverse
        # of the one that went through): what its path, and so its GDD, is worked out for
        # (``glass_path``, #289).
        self.input_rays: np.ndarray | None = None
        # Which rays of the latest trace the surrogate can say nothing about, as they are
        # outside the beam it was fitted to (``black_box_notes``): NaN forwards; turned round,
        # stopped like the rays the box cannot pass, but not the lens's doing either.
        self.outside_fit: np.ndarray | None = None

    def to_dict(self) -> dict[str, Any]:
        """Optiland asks every interaction model for one (to copy a system); the surrogate is
        held by reference, so only its name is given."""
        return {
            "type": type(self).__name__,
            "black_box": self.surrogate.name,
            "reverse": self.reverse,
        }

    @property
    def entry_distance_mm(self) -> float:
        """From this surface, ahead along the ray, to the plane the surrogate takes rays on
        (mm): the input plane, or for a box turned round the output plane, which is here."""
        return 0.0 if self.reverse else -self.input_offset_mm

    @property
    def referred_length_mm(self) -> float:
        """From this surface, ahead along the ray, to the plane the rays leave the surrogate on
        (mm): the output plane, or for a box turned round the input plane."""
        if self.reverse:
            return self.input_offset_mm
        return self.surrogate.output_plane_z_mm - self.input_offset_mm

    def interact_real_rays(self, rays: Any) -> Any:
        """Replace each ray by the emerging one, referred to this surface's plane.

        Raises
        ------
        ValueError
            If a ray travels backwards (against the way the box faces).
        """
        length = self.referred_length_mm
        self.arrival_local = tuple(np.array(getattr(rays, name), dtype=float) for name in "xyz")
        direction_z = np.asarray(rays.N, dtype=float)
        if np.any(direction_z[np.isfinite(direction_z)] <= 0):
            raise ValueError(
                f"the black box {self.surrogate.name} can only be traced from front to back"
            )
        # on, in a straight line in air, to the plane where the surrogate takes rays
        entry = self.entry_distance_mm
        on_x = np.asarray(rays.x, dtype=float) + entry * np.asarray(rays.L) / direction_z
        on_y = np.asarray(rays.y, dtype=float) + entry * np.asarray(rays.M) / direction_z
        rays.opd = rays.opd + entry / direction_z
        arriving = np.column_stack([on_x, on_y, rays.L, rays.M]).astype(float)
        wavelengths = np.broadcast_to(np.asarray(rays.w, dtype=float), len(arriving))
        if self.reverse:
            out, path, blocked = self._reversed(arriving, wavelengths)
        else:
            out, path, blocked = self._forward(arriving, wavelengths)
        cos_z = np.sqrt(1.0 - (out[:, 2:] ** 2).sum(1))
        rays.x = out[:, 0] - length * out[:, 2] / cos_z
        rays.y = out[:, 1] - length * out[:, 3] / cos_z
        rays.L, rays.M, rays.N = out[:, 2], out[:, 3], cos_z
        rays.opd = rays.opd + path - length / cos_z
        rays.i = np.where(blocked, 0.0, rays.i)
        return rays

    def _forward(
        self, incoming: np.ndarray, wavelengths: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """The rays (n, 4) leaving the output plane, their paths and which are blocked, for
        ``incoming`` rays on the input plane."""
        self.input_rays = incoming.copy()
        out = np.full_like(incoming, np.nan)
        path = np.full(len(incoming), np.nan)
        blocked = np.zeros(len(incoming), bool)
        inside = self.surrogate.domain.inside(incoming)
        for um in np.unique(wavelengths[inside]):
            chosen = inside & (wavelengths == um)
            entry = self.surrogate.at(float(um))
            out[chosen], path[chosen] = entry.transfer(incoming[chosen])
            blocked[chosen] = entry.clipping.blocked(incoming[chosen])
        stop = self.surrogate.input_stop_radius_mm
        if stop is not None:
            stopped = np.hypot(incoming[:, 0], incoming[:, 1]) > stop
            blocked |= stopped
            self._carry_straight_on(stopped & ~inside, incoming, out, path)
        self.outside_fit = np.isfinite(incoming).all(1) & ~np.isfinite(out[:, 2])
        return out, path, blocked

    def _reversed(
        self, arriving: np.ndarray, wavelengths: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """The rays (n, 4) leaving the input plane, their paths and which are stopped, for
        ``arriving`` rays on the output plane (``black_box_inverse``)."""
        count = len(arriving)
        # The forward ray whose image is the reverse of each arriving ray (its transverse
        # direction reversed), and so its path and clipping
        reverse_of = arriving * np.array([1.0, 1.0, -1.0, -1.0])
        forward = np.full((count, 4), np.nan)
        path = np.full(count, np.nan)
        found = np.zeros(count, bool)
        blocked = np.zeros(count, bool)
        usable = np.isfinite(arriving).all(1)
        self.outside_fit = np.zeros(count, bool)
        # Imported here: ``black_box_inverse`` evaluates this module's polynomials
        from raycrafter.core.black_box_inverse import beyond_fit, solve_input_ray

        stop = self.surrogate.input_stop_radius_mm
        for um in np.unique(wavelengths[usable]):
            chosen = usable & (wavelengths == um)
            entry = self.surrogate.at(float(um))
            forward[chosen], path[chosen], found[chosen] = solve_input_ray(
                entry.transfer, reverse_of[chosen], entry.clipping
            )
            blocked[chosen] = found[chosen] & entry.clipping.blocked(forward[chosen])
            # Of the rays with no solution, those whose forward ray would be outside the fit
            unsolved = np.flatnonzero(chosen & ~found)
            self.outside_fit[unsolved] = beyond_fit(
                entry.transfer, reverse_of[unsolved], entry.clipping, stop
            )
        if stop is not None:
            with np.errstate(invalid="ignore"):
                blocked |= found & (np.hypot(forward[:, 0], forward[:, 1]) > stop)
        self.input_rays = forward.copy()
        out = np.column_stack([forward[:, 0:2], -forward[:, 2:4]])
        # No solution: stopped, and carried straight on through the body, not NaN
        lost = usable & ~found
        self._carry_straight_on(lost, arriving, out, path)
        return out, path, blocked | lost

    def _carry_straight_on(
        self, which: np.ndarray, incoming: np.ndarray, out: np.ndarray, path: np.ndarray
    ) -> None:
        """Give the ``which`` rays, stopped where the surrogate takes rays, a straight line to
        where they leave it (in ``out`` and ``path``). The fit has no numbers for them (they
        are outside its domain), but they are stopped, not lost, so they must not be NaN."""
        slopes = incoming[which, 2:]
        cos_z = np.sqrt(1.0 - (slopes**2).sum(1))
        length_mm = self.surrogate.output_plane_z_mm  # the same distance either way round
        out[which] = np.column_stack(
            [incoming[which, 0:2] + length_mm * slopes / cos_z[:, None], slopes]
        )
        path[which] = length_mm / cos_z

    def paraxial_matrix(self, wavelength_um: float) -> np.ndarray:
        """The 2x2 matrix ``(y, u)`` -> ``(y, u)`` of the box on this surface's plane: on to the
        plane the surrogate takes rays on, the fit's on-axis matrix, and back from where they
        leave it.

        Turned round, the box's matrix ``[[a, b], [c, d]]`` is ``[[d, b], [c, a]]``: in the
        slopes of rays going the other way (their sign flipped) it is the inverse, and its
        determinant is 1 (air on both sides).
        """
        to_entry = np.array([[1.0, self.entry_distance_mm], [0.0, 1.0]])
        from_exit = np.array([[1.0, -self.referred_length_mm], [0.0, 1.0]])
        box = self.surrogate.at(wavelength_um).transfer.paraxial_matrix()
        if self.reverse:
            (a, b), (c, d) = box
            box = np.array([[d, b], [c, a]])
        return from_exit @ box @ to_entry

    def interact_paraxial_rays(self, rays: Any) -> Any:
        """Paraxial rays through the box's matrix (``paraxial_matrix``)."""
        um = float(np.ravel(rays.w)[0]) if np.size(rays.w) else float(rays.w)
        (a, b), (c, d) = self.paraxial_matrix(um)
        height, slope = rays.y, rays.u
        rays.y, rays.u = a * height + b * slope, c * height + d * slope
        return rays

    def flip(self) -> None:
        """Not available: turn a box round on the bench (``PlacedLens.flipped``), which builds
        a surface of the other kind."""
        raise NotImplementedError("a black box is turned round on the bench, not in Optiland")


class BlackBoxSurface(Surface):
    """The front of a black box's body in Optiland: a flat surface that records, as the place
    each ray met it, where it arrived rather than the referred-back point it leaves from.

    ``BlackBoxInteraction`` hands the emerging ray on from a point on this surface's plane
    chosen so that a straight line reaches the output plane right. That point can be far from
    where the incoming ray met the plane (millimetres, for a scan lens at a wide field). What
    reads the trace (the layout's ray paths, the footprint diagram) takes a surface's recorded
    points as where rays met it, so they are the arrivals. The recorded directions are those
    leaving, as on any other surface. ``optic_builder`` makes the box's front one of these.
    """

    def _record_real(self, rays: RealRays) -> None:
        """Record as Optiland does, then put the arrivals in place of the positions."""
        super()._record_real(rays)
        arrival = getattr(self.interaction_model, "arrival_local", None)
        if arrival is None:
            return
        x, y, z = arrival
        count = np.size(x)
        # A probe in this surface's coordinates, taken to global ones as the rays were.
        probe = RealRays(x, y, z, np.zeros(count), np.zeros(count), np.ones(count), 1.0, 1.0)
        self.geometry.globalize(probe)
        self.x, self.y, self.z = (np.array(getattr(probe, name), dtype=float) for name in "xyz")


def is_black_box(surface: Any) -> bool:
    """Whether an Optiland surface is a black box."""
    return isinstance(getattr(surface, "interaction_model", None), BlackBoxInteraction)
