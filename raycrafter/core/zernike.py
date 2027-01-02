"""The first 21 Zernike terms of the selected field's wavefront (#504).

The wavefront is the one the Wavefront map shows (``wavefront_map``): each ray's optical path
difference from the chief ray, in waves, on the reference sphere centred where the chief ray
meets the evaluation plane, or against a plane wave for a collimated output. Tilt and defocus
are left in, so terms 2 to 4 say where the image is and how far it is out of focus, as in Zemax.
The sign is Zemax's (``wavefront_map.zemax_sign_opd_waves``, #505).

Convention: Noll's order, RMS-normalised, as Zemax's "Zernike Standard Coefficients". Term j has
radial order n and azimuthal order m; an even j goes with cos(m theta) and an odd j with
sin(m theta), theta measured from pupil x towards pupil y (y is the side view's plane). Each
polynomial has an RMS of 1 over the unit disc, so a coefficient is that term's own RMS in waves,
and the squares of terms 2 to 21 and of the residual (what 21 terms leave out) add up to the
square of the RMS about the mean.

Pupil coordinates are those of the entrance pupil, as fractions of its radius (``wavefront``).
The terms are independent of one another only over a whole disc, so a pupil cut anywhere
(vignetting, an aperture, a central obstruction, vanes) or not round (a scanner's face with
corners, overfilled) is refused, not fitted: on a disc with a
piece missing the coefficients would mislead. So are a cylindrical lens (its wavefront has its
own reference), a wavefront that jumps from ray to ray, and a light guide.

Each coefficient is the integral of the wavefront times its polynomial over the pupil, summed
at the polar Gauss-Legendre points of
``pupil_quadrature`` (the points the RMS wavefront of an uncut pupil is integrated over,
``wavefront.with_quadrature``), which is exact for these polynomials. The fit is of the shape
of the wavefront: each point counts by its area alone, whatever the beam profile.

It has no Qt code.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from math import factorial

import numpy as np

from raycrafter.core.cylinders import cylinder_reason
from raycrafter.core.light_guide import light_guide_reason
from raycrafter.core.state import OpticalState
from raycrafter.core.wavefront import SWEEP_PUPIL_SAMPLES, trace_wavefronts, with_quadrature
from raycrafter.core.wavefront_map import zemax_sign_opd_waves

TERM_COUNT = 21  # Noll 1 to 21: radial orders 0 to 5

CUT_PUPIL_REASON = "Zernike terms need the whole pupil: some of this field's light is cut off"
SCANNER_FACE_REASON = (
    "Zernike terms need a round pupil: this beam has the shape of the scanner's face, "
    "which it overfills"
)
JUMPS_REASON = "The wavefront jumps from ray to ray: Zernike terms cannot describe it"
NOT_TRACED_REASON = "The rays for the Zernike fit could not all be traced"

# The name of each family of terms, by (radial order, |azimuthal order|).
_FAMILY_NAMES = {
    (0, 0): "Piston",
    (1, 1): "Tilt",
    (2, 0): "Defocus",
    (2, 2): "Astigmatism",
    (3, 1): "Coma",
    (3, 3): "Trefoil",
    (4, 0): "Spherical",
    (4, 2): "Secondary astigmatism",
    (4, 4): "Quadrafoil",
    (5, 1): "Secondary coma",
    (5, 3): "Secondary trefoil",
    (5, 5): "Pentafoil",
}


@dataclass(frozen=True)
class ZernikeTerm:
    """One Zernike polynomial: its Noll index, orders and name."""

    noll_index: int
    radial_order: int  # n
    azimuthal_order: int  # m: positive with cos(m theta), negative with sin(|m| theta)
    name: str


@dataclass
class ZernikeResult:
    """The selected field's wavefront as Zernike coefficients (waves, Noll 1 to 21)."""

    field_index: int
    wavelength_nm: float
    coefficients_waves: np.ndarray = field(default_factory=lambda: np.empty(0))
    rms_waves: float = float("nan")  # about the mean: terms 2 to 21 and the residual together
    rms_without_tilt_waves: float = float("nan")  # terms 4 to 21 and the residual
    residual_rms_waves: float = float("nan")  # what the 21 terms leave out
    collimated: bool = False  # compared with a plane wave
    unavailable_reason: str = ""

    @property
    def terms(self) -> list[ZernikeTerm]:
        """The terms the coefficients belong to, in order."""
        return zernike_terms()

    def to_dict(self) -> dict:
        """The result as plain values, for agents and scripts."""
        if self.unavailable_reason:
            return {"field": self.field_index, "note": self.unavailable_reason}
        return {
            "field": self.field_index,
            "wavelength_nm": self.wavelength_nm,
            "convention": "Noll order, RMS-normalised (Zemax Zernike Standard)",
            "terms": [
                {
                    "j": term.noll_index,
                    "n": term.radial_order,
                    "m": term.azimuthal_order,
                    "name": term.name,
                    "waves": round(float(value), 6) + 0.0,  # no "-0.0"
                }
                for term, value in zip(self.terms, self.coefficients_waves)
            ],
            "rms_waves": round(self.rms_waves, 6),
            "rms_without_tilt_waves": round(self.rms_without_tilt_waves, 6),
            "residual_rms_waves": round(self.residual_rms_waves, 6),
            "collimated": self.collimated,
            "note": "",
        }


def zernike_text(result: ZernikeResult) -> str:
    """One line for a plot's title: the RMS about the mean and what the 21 terms leave out."""
    return (
        f"RMS {result.rms_waves:.2g} λ, residual {result.residual_rms_waves:.1g} λ"
        if not result.unavailable_reason
        else "No Zernike terms"
    )


def zernike_terms(count: int = TERM_COUNT) -> list[ZernikeTerm]:
    """The first ``count`` Zernike terms in Noll's order.

    Row n holds the terms of radial order n, by increasing |m|; each |m| > 0 has two terms, the
    even index going with cos (m > 0) and the odd one with sin (m < 0)."""
    terms: list[ZernikeTerm] = []
    radial_order = 0
    while len(terms) < count:
        index = radial_order * (radial_order + 1) // 2 + 1  # the row's first Noll index
        for size in range(radial_order % 2, radial_order + 1, 2):
            if size == 0:
                orders = [(index, 0)]
            else:
                # The pair (index, index + 1): the even one is the cos term.
                cosine_index = index if index % 2 == 0 else index + 1
                sine_index = index + 1 if index % 2 == 0 else index
                orders = sorted([(cosine_index, size), (sine_index, -size)])
            for noll_index, azimuthal_order in orders:
                terms.append(
                    ZernikeTerm(
                        noll_index,
                        radial_order,
                        azimuthal_order,
                        _term_name(radial_order, azimuthal_order),
                    )
                )
            index += len(orders)
        radial_order += 1
    return terms[:count]


def kind_of_term(term: ZernikeTerm) -> str:
    """The aberration a term is one direction of, e.g. "Astigmatism"."""
    return _FAMILY_NAMES[(term.radial_order, abs(term.azimuthal_order))]


def _term_name(radial_order: int, azimuthal_order: int) -> str:
    """A term's name: its family, and for m != 0 which of the pair it is."""
    family = _FAMILY_NAMES[(radial_order, abs(azimuthal_order))]
    if azimuthal_order == 0:
        return family
    if abs(azimuthal_order) == 1:  # tilt and coma point along x (cos) or y (sin)
        return f"{family} {'x' if azimuthal_order > 0 else 'y'}"
    if abs(azimuthal_order) == 2:  # astigmatism along x and y, or at 45 degrees
        return f"{family} {'0°' if azimuthal_order > 0 else '45°'}"
    trig = "cos" if azimuthal_order > 0 else "sin"
    return f"{family} ({trig} {abs(azimuthal_order)}θ)"


def zernike_values(term: ZernikeTerm, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """The RMS-normalised polynomial of ``term`` at points (x, y) of the unit pupil."""
    n, m = term.radial_order, abs(term.azimuthal_order)
    radius = np.hypot(x, y)
    angle = np.arctan2(y, x)
    radial = np.zeros_like(radius)
    for k in range((n - m) // 2 + 1):
        radial += (
            (-1) ** k
            * factorial(n - k)
            / (factorial(k) * factorial((n + m) // 2 - k) * factorial((n - m) // 2 - k))
            * radius ** (n - 2 * k)
        )
    if m == 0:
        return np.sqrt(n + 1.0) * radial
    around = np.cos(m * angle) if term.azimuthal_order > 0 else np.sin(m * angle)
    return np.sqrt(2.0 * (n + 1.0)) * radial * around


def compute_zernike(state: OpticalState) -> ZernikeResult:
    """The first 21 Zernike coefficients of the selected field's wavefront (see the module
    docstring), or the reason they cannot be worked out."""
    light = state.selected_field
    result = ZernikeResult(state.selected_field_index, light.wavelength_nm)
    # A cylindrical lens's wavefront has its own reference (``cylinder_wavefront``).
    result.unavailable_reason = light_guide_reason(state, "zernike") or cylinder_reason(
        state, "zernike"
    )
    if result.unavailable_reason:
        return result
    # The grid only finds out whether the pupil is whole and the wavefront smooth; the fit is
    # over the quadrature points.
    (wave,) = trace_wavefronts(state, [light], SWEEP_PUPIL_SAMPLES)
    if wave.unavailable_reason:
        result.unavailable_reason = wave.unavailable_reason
        return result
    if wave.some_rays_cut:
        result.unavailable_reason = CUT_PUPIL_REASON if wave.light_is_cut else SCANNER_FACE_REASON
        return result
    if wave.is_collimated and not wave.has_image:  # as the Wavefront map
        wave, result.collimated = wave.against_plane_wave(), True
    if not wave.has_no_jumps:
        result.unavailable_reason = JUMPS_REASON
        return result
    (wave,) = with_quadrature(state, [light], [wave])
    if wave.quadrature is None:
        result.unavailable_reason = NOT_TRACED_REASON
        return result

    points, share = wave.quadrature, wave.quadrature_share
    opd_waves = zemax_sign_opd_waves(points)
    terms = zernike_terms()
    polynomials = np.array([zernike_values(term, points.pupil_x, points.pupil_y) for term in terms])
    # The polynomials are orthonormal over the disc and the quadrature is exact for their
    # products, so each coefficient is the projection of the wavefront on its polynomial.
    result.coefficients_waves = polynomials @ (share * opd_waves)
    residual = opd_waves - result.coefficients_waves @ polynomials
    result.residual_rms_waves = float(np.sqrt(np.sum(share * residual**2)))
    mean = np.sum(share * opd_waves)
    result.rms_waves = float(np.sqrt(np.sum(share * (opd_waves - mean) ** 2)))
    result.rms_without_tilt_waves = float(
        np.sqrt(np.sum(result.coefficients_waves[3:] ** 2) + result.residual_rms_waves**2)
    )
    return result
