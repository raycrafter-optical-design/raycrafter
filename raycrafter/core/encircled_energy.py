"""Encircled energy (#229): the share of the light within a circle on the image plane, against
the circle's radius, as Zemax's "Enclosed Energy". It says what a pinhole, a fibre core or a
detector pixel of that size would collect.

Three curves, for the selected field at its wavelength:

- **Diffraction**: from the PSF (``wavefront``: the sum of the reference sphere's wavelets),
  about where the tilt of the wavefront puts the image (its centroid, near enough). The share
  is the PSF summed within the circle over the PSF summed over the whole plane. The whole is not
  summed (the picture would have to reach to infinity): by Parseval's theorem it is
  lambda^2 sum(w^2 / dS) / sum(w)^2 (``PupilWave.psf_total_over_peak_mm2``), with w each ray's
  weight in the PSF sum and dS the area of direction cosine space it stands for, so a curve
  still below 1 at its end means light outside it.
- **Geometric**: from where the same rays land, each counted by its brightness, about their
  centroid. Close to the diffraction curve once the spot is several Airy radii across.
- **Diffraction limit**: a perfect lens of the same NA with a uniform pupil,
  1 - J0(v)^2 - J1(v)^2 with v = 2 pi NA r / lambda (Born and Wolf, 8.5). Where the light has
  a hole in it (an obstruction and its vanes, #374), or a cylindrical lens may make the pupil
  an ellipse (#400, ``cylinder_wavefront``), or the image is curved and the PSF lies on its
  tilted tangent plane (#570, where a perfect lens's spot is an ellipse, #574), it is instead the
  curve of the same pupil with no aberrations, worked out as the diffraction curve is (on the
  tangent plane uniformly lit, as the Airy curve is, unless a hole or cylinder asks for the
  pupil as it is lit). Where a
  cylinder's light is not focused across a section (``cylinder_wavefront.NOT_FOCUSED_REASON``)
  there is none (an empty array).

A collimated output has no image, so none. Where the wavefront is too steep for the sum over
the rays (``wavefront.TOO_ABERRATED_PSF_REASON``) only the geometric curve is given, which is
then the better one.

It has no Qt code.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np
from scipy.special import j0, j1

from raycrafter.core import obstructions
from raycrafter.core.beam_profile import airy_note
from raycrafter.core.cylinder_wavefront import MIN_FRESNEL_NUMBER, NOT_FOCUSED_REASON
from raycrafter.core.light_guide import light_guide_reason
from raycrafter.core.pupil_density import grid_holes
from raycrafter.core.state import OpticalState
from raycrafter.core.tangent_plane import on_plane_mm
from raycrafter.core.wavefront import (
    FINE_PUPIL_SAMPLES,
    PSF_PUPIL_SAMPLES,
    TOO_ABERRATED_PSF_REASON,
    PupilWave,
    no_image_reason,
    trace_wavefronts,
    widest_without_aliasing_mm,
)

RADII = 200  # points along each curve out to its reach ...
NEAR_RADII = 800  # ... and within REACH_AIRY_RADII Airy radii of the centre (#472)
PIXELS = 256  # across the square the PSF is summed over
REACH_AIRY_RADII = 10.0  # the square reaches at least this many Airy radii from its centre ...
REACH_SPOT_RADII = 3.0  # ... and this many RMS radii of the geometric spot
SHARES = (0.5, 0.8)  # the radii quoted: of 50 % and 80 % of the light


@dataclass
class EncircledEnergyResult:
    """The share of the selected field's light within a radius of its image's centre."""

    field_index: int
    wavelength_nm: float
    radius_um: np.ndarray = field(default_factory=lambda: np.empty(0))
    diffraction: np.ndarray = field(default_factory=lambda: np.empty(0))  # empty if none
    geometric: np.ndarray = field(default_factory=lambda: np.empty(0))
    limit: np.ndarray = field(default_factory=lambda: np.empty(0))  # the perfect lens, if any
    airy_radius_um: float = float("nan")
    airy_note: str = ""  # see ``beam_profile.airy_note``
    notes: list[str] = field(default_factory=list)
    unavailable_reason: str = ""

    def radius_for_share_um(self, share: float, curve: str = "diffraction") -> float:
        """The radius (um) within which ``share`` of the light falls on one of the curves
        ("diffraction", "geometric" or "limit"); NaN if the curve does not reach it."""
        values = getattr(self, curve)
        if values.size == 0 or not np.nanmax(values) >= share:
            return float("nan")
        return float(np.interp(share, np.maximum.accumulate(values), self.radius_um))


def compute_encircled_energy(state: OpticalState) -> EncircledEnergyResult:
    """The encircled energy of the selected field (see the module docstring)."""
    light = state.selected_field
    result = EncircledEnergyResult(state.selected_field_index, light.wavelength_nm)
    result.unavailable_reason = light_guide_reason(state, "encircled_energy")
    if result.unavailable_reason:
        return result
    (wave,) = trace_wavefronts(state, [light], PSF_PUPIL_SAMPLES, vane_shares=True)
    reason = no_image_reason(wave)
    if reason:
        result.unavailable_reason = reason
        return result
    if not wave.is_resolved:
        (wave,) = trace_wavefronts(state, [light], FINE_PUPIL_SAMPLES, vane_shares=True)
    # A cylinder's section that the sum over the pupil cannot focus (#400) has no diffraction
    # curve, as a wavefront too steep for the rays has none.
    unfocused = wave.fresnel_number < MIN_FRESNEL_NUMBER
    diffracts = wave.is_resolved and not unfocused

    result.airy_radius_um = wave.shown_airy_radius_mm * 1000.0
    result.airy_note = airy_note(state)
    weights = wave.ray_light
    # Where the rays land, on a curved image along its tangent plane, as the PSF is (#570).
    landed_mm = on_plane_mm(wave.image_mm, wave.tangent, wave.chief_point_mm)
    centroid = np.average(landed_mm, axis=0, weights=weights)
    distances_mm = np.hypot(*(landed_mm - centroid).T)

    reach_mm = max(REACH_AIRY_RADII * wave.airy_radius_mm, REACH_SPOT_RADII * wave.spot_rms_mm)
    if diffracts:
        reach_mm = min(reach_mm, widest_without_aliasing_mm(wave))
    else:
        reach_mm = max(reach_mm, float(distances_mm.max()))
    # Fine near the centre as well as out to the reach (#472): where the spot is many Airy
    # radii across, a step of reach / RADII is near an Airy radius, and the perfect lens's
    # curve (or a sharp core in a wide halo) would rise within a point or two.
    near_mm = min(reach_mm, REACH_AIRY_RADII * wave.airy_radius_mm)
    radius_mm = np.union1d(np.linspace(0.0, reach_mm, RADII), np.linspace(0.0, near_mm, NEAR_RADII))
    result.radius_um = radius_mm * 1000.0

    order = np.argsort(distances_mm)
    shares = np.cumsum(weights[order]) / weights.sum()
    result.geometric = np.interp(radius_mm, distances_mm[order], shares, left=0.0)
    # The limit is a perfect lens's. Without an obstruction it is the Airy curve of the wave's
    # NA, uniformly lit. With one that leaves a hole in the light (#374) it is the pupil as
    # it is lit, with the same hole, vignetting and apodisation, but no aberrations; vanes
    # weighed into the cells (#413) count as a hole. Rays lost inside the pupil for another
    # reason (total internal reflection) keep the Airy curve.
    result.limit = _perfect_lens(radius_mm, wave)
    holes = wave.open_share.size or grid_holes(wave.row, wave.column).any()
    # A pupil on the reference sphere (a cylindrical lens, #400) may be an ellipse: the two
    # sections' NAs differ, and the Airy curve of the larger would be no limit.
    anamorphic = wave.has_cylinder and diffracts
    # On a curved image the PSF is on the tangent plane at P (#570), where a perfect lens's spot
    # is an ellipse: its local NA is n' sin(theta) cos(beta) along the tilt (beta the chief ray's
    # angle to the normal) and n' sin(theta) across it, and the Airy curve of either is no limit
    # (#574). The same pupil with no aberrations, summed on that plane, is.
    # It is lit uniformly, as the Airy curve is: with Gaussian light the limit would otherwise
    # change its meaning (and its 80 % radius by 7 %) between a flat image and one curved by
    # almost nothing.
    on_tangent_plane = wave.tangent is not None and diffracts
    if (obstructions.has_obstructions(state) and holes) or anamorphic:
        result.limit = _from_psf_near_and_far(_without_aberrations(wave), radius_mm, near_mm)
    elif on_tangent_plane:
        perfect = _without_aberrations(wave, uniformly_lit=True)
        result.limit = _from_psf_near_and_far(perfect, radius_mm, near_mm)
    if unfocused:  # no lens of its NA would be a limit: not drawn
        result.limit = np.empty(0)
        why = NOT_FOCUSED_REASON.split(". ")[0]
        result.notes.append(f"{why}: the geometric curve alone is given")
    elif diffracts:
        result.diffraction = _from_psf_near_and_far(wave, radius_mm, near_mm)
        if result.diffraction[-1] < 0.98:
            result.notes.append(
                f"{1.0 - result.diffraction[-1]:.0%} of the light falls beyond the largest "
                "radius the rays can resolve"
            )
    else:
        result.notes.append(f"{TOO_ABERRATED_PSF_REASON}: the geometric curve alone is given")
    return result


def _perfect_lens(radius_mm: np.ndarray, wave: PupilWave) -> np.ndarray:
    """The encircled energy of a perfect lens of the wave's NA, uniformly lit."""
    v = 2.0 * np.pi * wave.numerical_aperture * radius_mm / wave.wavelength_mm
    return 1.0 - j0(v) ** 2 - j1(v) ** 2


def _without_aberrations(wave: PupilWave, uniformly_lit: bool = False) -> PupilWave:
    """The same pupil, lit the same way, with every wave in step at P: a perfect lens's. With
    ``uniformly_lit`` every ray that carries light carries the same: a uniform pupil of the
    same shape (a Gaussian beam's limit on a flat image is the Airy curve of a uniform one)."""
    amplitude = (wave.amplitude > 0.0).astype(float) if uniformly_lit else wave.amplitude
    return replace(
        wave,
        phase_mm=np.zeros_like(wave.phase_mm),
        wavelet_l=np.empty(0),
        wavelet_m=np.empty(0),
        amplitude=amplitude,
    )


def _from_psf_near_and_far(wave: PupilWave, radius_mm: np.ndarray, near_mm: float) -> np.ndarray:
    """``_from_psf`` at each radius, from a PSF on a square of PIXELS reaching ``near_mm``
    within that radius and from one reaching the last radius beyond it: one square of the
    whole reach has pixels too coarse for the middle where it is many Airy radii (#472)."""
    shares = _from_psf(wave, radius_mm)
    near = radius_mm <= near_mm
    if near_mm < radius_mm[-1] and near.sum() > 1:
        shares[near] = _from_psf(wave, radius_mm[near])
    return shares


def _from_psf(wave: PupilWave, radius_mm: np.ndarray) -> np.ndarray:
    """The share of the PSF within each radius of its centre (see the module docstring).

    The PSF is worked out on a square grid and averaged over rings one pixel wide (each at the
    mean distance of its pixels), and that profile I(r) is integrated as 2 pi r I(r) dr.
    Counting whole pixels inside each circle instead gives a staircase near the centre, where
    a circle holds only a few of them: 3 % out at a third of the Airy radius.
    """
    reach_mm = float(radius_mm[-1])
    centre_x, centre_y = wave.psf_centre_mm()
    offsets = np.linspace(-reach_mm, reach_mm, PIXELS)
    intensity = wave.intensity(centre_x + offsets, centre_y + offsets).ravel()
    across, down = np.meshgrid(offsets, offsets)
    distances = np.hypot(across, down).ravel()

    pixel_mm = offsets[1] - offsets[0]
    ring = (distances / pixel_mm).astype(int)
    count = np.bincount(ring)
    has_pixels = count > 0
    ring_radius = np.bincount(ring, distances)[has_pixels] / count[has_pixels]
    ring_intensity = np.bincount(ring, intensity)[has_pixels] / count[has_pixels]
    # The middle itself, so the profile does not stop short of r = 0.
    at_centre = float(wave.intensity(np.array([centre_x]), np.array([centre_y]))[0, 0])
    ring_radius = np.append(0.0, ring_radius)
    ring_intensity = np.append(at_centre, ring_intensity)

    fine_mm = np.linspace(0.0, reach_mm, RADII * 20)
    profile = np.interp(fine_mm, ring_radius, ring_intensity)
    integrand = 2.0 * np.pi * fine_mm * profile
    steps = 0.5 * (integrand[1:] + integrand[:-1]) * np.diff(fine_mm)
    within = np.concatenate([[0.0], np.cumsum(steps)])
    return np.interp(radius_mm, fine_mm, within) / wave.psf_total_over_peak_mm2
