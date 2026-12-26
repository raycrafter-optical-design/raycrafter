"""The geometric MTF of a field: from where its rays land, not from its wavefront (#551).

Where the wavefront changes by more than ``pupil_wave.LARGEST_PHASE_STEP_WAVES`` from ray to ray,
the diffraction MTF (``mtf``) cannot be worked out from the grid of rays. The aberrations are
then many waves, and geometrical optics is a good guide to the image: a line is imaged as the
spot's rays projected across it (the line-spread function), and the MTF is the modulus of the
line-spread function's Fourier transform. That is Zemax's Geometric MTF. Here the transform is
summed over the rays themselves, with no histogram of the line-spread function:

    OTF(f) = sum_i w_i exp(-2 pi i f y_i) / sum_i w_i,

along y for the tangential MTF and along x for the sagittal. Each ray counts for the light it
carries, as a spot's rays do (its brightness times the share of its cell that spider vanes leave
open, ``PupilWave.ray_light``; every ray of the grid stands for the same area of the pupil).
Several wavelengths count equally, as in the polychromatic diffraction MTF, each ray where it
lands, so lateral colour counts. On a curved image the rays land on the surface, and their
positions are measured along the tangent plane at P (``PupilWave.tangent``, #570), as the
diffraction MTF and the diffraction limit are.

``mtf`` multiplies this by the diffraction limit of the same pupil, as Zemax's "Multiply by
diffraction limit" option does (its manual says it should always be used): a perfect lens's
geometric MTF alone is 1 at every frequency. Even so the geometric MTF over-estimates the
contrast of a lens whose aberrations are a wave or less; with many waves it is the MTF.

The sum stands for an integral over the pupil, so like the wavefront it must be sampled finely
enough: at frequency f, the phase f y must change by no more than
``LARGEST_STEP_CYCLES`` from one ray of the grid to the next. A few rays (at a rim, say) may
step further: the steps of all but ``UNSAMPLED_SHARE`` of the light set the highest frequency
given (``sampled_frequency``). Beyond it the curve is NaN.

It has no Qt code.
"""

from __future__ import annotations

import numpy as np

from raycrafter.core.pupil_wave import LARGEST_PHASE_STEP_WAVES, PupilWave
from raycrafter.core.tangent_plane import on_plane_mm

# The most the phase f y may change between neighbouring rays (cycles), as for the wavefront.
LARGEST_STEP_CYCLES = LARGEST_PHASE_STEP_WAVES
# The share of the light whose steps between rays may be larger (their cells' error is at most
# about this much of the transfer).
UNSAMPLED_SHARE = 0.01
# The curves are shown out to where both have faded below FADED for good, and a fifth further
# (``frequencies``). That is looked for out to SEARCH_RMS_RADII over the RMS spot radius (a
# Gaussian spot's MTF is exp(-2 pi^2 sigma^2 f^2), 5e-5 at 1 / the RMS radius; coma's falls
# more slowly), and the curves go out at least to SHORTEST_RMS_RADII over it.
FADED = 0.02
SEARCH_RMS_RADII = 8.0
SHORTEST_RMS_RADII = 1.0
MARGIN = 1.2


def frequencies(waves: list[PupilWave], cutoff: float, count: int) -> np.ndarray:
    """``count`` frequencies (cycles/mm) from 0 to the diffraction ``cutoff``, or less where the
    spot is large: to where the geometric MTF has faded for good (see ``FADED``). Where the
    rays cannot sample it that far (``sampled_frequency``), the curves stop short (NaN) and the
    frequencies still go a fifth past where they stop, so that the plot shows they do."""
    radius_mm = spot_rms_radius_mm(waves)
    reach = min(cutoff, SEARCH_RMS_RADII / radius_mm if radius_mm > 0.0 else np.inf)
    if not np.isfinite(reach):
        return np.linspace(0.0, cutoff, count)
    trial = np.linspace(0.0, reach, count)
    seen = np.fmax(transfer(waves, trial, 0), transfer(waves, trial, 1)) > FADED  # NaN: not
    last = trial[np.flatnonzero(seen)[-1]]
    shortest = SHORTEST_RMS_RADII / radius_mm if radius_mm > 0.0 else reach
    return np.linspace(0.0, min(reach, max(MARGIN * last, shortest)), count)


def spot_rms_radius_mm(waves: list[PupilWave]) -> float:
    """The RMS radius of the rays of all the waves, about their centroid, each wave's light
    counting equally (``_weights``)."""
    positions = np.concatenate(_landed_mm(waves))
    weights = _weights(waves)
    centroid = weights @ positions
    return float(np.sqrt(weights @ np.sum((positions - centroid) ** 2, axis=1)))


def farthest_ray_mm(waves: list[PupilWave], axis: int) -> float:
    """How far from the middle of the waves' light (``spot_rms_radius_mm``) its farthest ray
    lands, along ``axis`` (0: x, 1: y)."""
    positions = np.concatenate([landed[:, axis] for landed in _landed_mm(waves)])
    return float(np.max(np.abs(positions - _weights(waves) @ positions)))


def transfer(waves: list[PupilWave], frequency: np.ndarray, axis: int) -> np.ndarray:
    """The modulus of the geometric OTF along y (``axis`` 1, tangential) or x (0, sagittal) at
    each frequency (cycles/mm), 1 at zero frequency; NaN beyond ``sampled_frequency``."""
    positions = np.concatenate([landed[:, axis] for landed in _landed_mm(waves)])
    positions = positions - np.mean(positions)  # only for the rounding: the modulus is the same
    weights = _weights(waves)
    sampled = min(sampled_frequency(wave, axis) for wave in waves)
    modulation = np.full(len(frequency), np.nan)
    for index, f in enumerate(frequency):
        if f <= sampled:
            modulation[index] = abs(np.sum(weights * np.exp(-2j * np.pi * f * positions)))
    return modulation


def sampled_frequency(wave: PupilWave, axis: int) -> float:
    """The highest frequency (cycles/mm) along ``axis`` (0: x, 1: y) whose phase the grid of
    rays samples (see the module docstring); infinite with no step between rays at all."""
    rows, columns = wave.row.max() + 1, wave.column.max() + 1
    position = np.full((rows, columns), np.nan)
    light = np.zeros((rows, columns))
    position[wave.row, wave.column] = _landed_mm([wave])[0][:, axis]
    light[wave.row, wave.column] = wave.ray_light
    steps, shares = [], []
    for grid_axis in (0, 1):
        steps.append(np.abs(np.diff(position, axis=grid_axis)).ravel())
        # A step counts for the light of the two rays either side of it.
        moved = np.moveaxis(light, grid_axis, 0)
        shares.append(np.moveaxis(moved[1:] + moved[:-1], 0, grid_axis).ravel())
    step, share = np.concatenate(steps), np.concatenate(shares)
    kept = np.isfinite(step)
    step, share = step[kept], share[kept]
    if not step.size or share.sum() <= 0.0:
        return np.inf
    order = np.argsort(step)[::-1]  # largest first
    beyond = np.cumsum(share[order]) / share.sum()
    # The largest step once the light of the larger ones is no more than UNSAMPLED_SHARE.
    largest = step[order][np.searchsorted(beyond, UNSAMPLED_SHARE, side="right")]
    return LARGEST_STEP_CYCLES / largest if largest > 0.0 else np.inf


def _landed_mm(waves: list[PupilWave]) -> list[np.ndarray]:
    """Where each wave's rays land (mm, n x 2): on a curved image, along the axes of the first
    wave's tangent plane from its P (``tangent_plane.on_plane_mm``, #570), one plane for every
    wave so that lateral colour counts as it does in the diffraction MTF; on a flat one, x and
    y (``PupilWave.image_mm``)."""
    plane, origin_mm = waves[0].tangent, waves[0].chief_point_mm
    return [on_plane_mm(wave.image_mm, plane, origin_mm) for wave in waves]


def _weights(waves: list[PupilWave]) -> np.ndarray:
    """Each ray's share of the light, every wave's rays together adding up to the same."""
    return np.concatenate([wave.ray_light / wave.ray_light.sum() for wave in waves]) / len(waves)
