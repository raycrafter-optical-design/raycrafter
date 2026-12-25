"""The wavefront across the pupil, as a map and as fans (#229): Zemax's "Wavefront Map" and
"Optical Path" (OPD fan).

Both show the optical path difference (OPD) of each ray from the chief ray, in waves, on the
reference sphere centred where the chief ray meets the image plane (``wavefront``, which traces
the rays and describes the reference sphere). As in Zemax neither tilt nor defocus is taken
away, so the map is that of the current image plane: a tilt shows the image is not centred on
the chief ray, and a bowl that it is out of focus. A chief ray blocked by an aperture is still
the reference, as in Zemax (#235). A collimated output is compared with
a plane wave across the chief ray (``PupilWave.against_plane_wave``), as for its Strehl ratio.
The OPD has Zemax's sign, which is minus the rays' phase (``zemax_sign_opd_waves``, #505).

- ``compute_wavefront_map``: the selected field, a square grid of rays over the pupil.
- ``compute_opd_fan``: the selected field at every wavelength of the design's fields, a fan of
  rays along y (tangential) and one along x (sagittal) through the centre of the pupil.

Pupil coordinates are fractions of the entrance pupil's radius, after a beam's vignetting
factors (as the ray fan's, ``analysis.RayFanResult``).

It has no Qt code.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np

from raycrafter.core import scanners
from raycrafter.core.light_guide import light_guide_reason
from raycrafter.core.pupil_wave import PupilWave
from raycrafter.core.state import OpticalState
from raycrafter.core.wavefront import (
    PSF_PUPIL_SAMPLES,
    trace_pupil_points,
    trace_wavefronts,
    with_quadrature,
)

FAN_RAYS = 101  # along each fan, odd so that the middle one is the chief ray
MAP_PIXELS = PSF_PUPIL_SAMPLES  # rays across the pupil for the map


@dataclass
class WavefrontMapResult:
    """The selected field's optical path difference across the pupil (waves)."""

    field_index: int
    wavelength_nm: float
    # The grid: pupil x of each column, pupil y of each row, and the OPD (NaN where no light).
    pupil_x: np.ndarray = field(default_factory=lambda: np.empty(0))
    pupil_y: np.ndarray = field(default_factory=lambda: np.empty(0))
    opd_waves: np.ndarray = field(default_factory=lambda: np.empty((0, 0)))
    peak_to_valley_waves: float = float("nan")
    rms_waves: float = float("nan")  # about the mean, each ray counted by its amplitude (#244)
    # With piston and tilt taken away, as the Strehl ratio's (``PupilWave.rms_waves``).
    rms_without_tilt_waves: float = float("nan")
    collimated: bool = False  # compared with a plane wave
    unavailable_reason: str = ""


@dataclass
class OpdFanResult:
    """The selected field's optical path difference along two lines across the pupil, at every
    wavelength of the design (waves of each wavelength)."""

    field_index: int
    wavelengths_nm: list[float] = field(default_factory=list)
    pupil: np.ndarray = field(default_factory=lambda: np.empty(0))  # -1 to 1 along the y fan ...
    sagittal_pupil: np.ndarray = field(default_factory=lambda: np.empty(0))  # ... and the x fan
    # One row per wavelength, NaN where a ray is blocked.
    tangential_waves: np.ndarray = field(default_factory=lambda: np.empty((0, 0)))
    sagittal_waves: np.ndarray = field(default_factory=lambda: np.empty((0, 0)))
    collimated: bool = False
    unavailable_reason: str = ""


def zemax_sign_opd_waves(wave: PupilWave) -> np.ndarray:
    """Each ray's optical path difference from the chief ray, in waves, with Zemax's sign: minus
    the phase ``wavefront`` measures (#505). The magnitudes were always Zemax's; the sign was
    the opposite (a positive lens's spherical aberration at the paraxial focus is positive at the
    rim in Zemax, as W040 is). The PSF, Strehl ratio and MTF use the phase itself and do not depend on it."""
    return -wave.phase_mm / wave.wavelength_mm


def compute_wavefront_map(state: OpticalState) -> WavefrontMapResult:
    """The optical path difference of the selected field over a grid across its pupil."""
    light = state.selected_field
    result = WavefrontMapResult(state.selected_field_index, light.wavelength_nm)
    result.unavailable_reason = light_guide_reason(state, "wavefront_map")
    if result.unavailable_reason:
        return result
    (wave,) = trace_wavefronts(state, [light], MAP_PIXELS, edge_rays=True)
    wave, result.collimated, reason = _referenced(wave)
    if reason:
        result.unavailable_reason = reason
        return result
    # The RMS without tilt is integrated over its own points on an uncut pupil (#271).
    (wave,) = with_quadrature(state, [light], [wave])

    opd_waves = zemax_sign_opd_waves(wave)
    # The grid's columns and rows are evenly spaced in pupil x and y (``wavefront.pupil_grid``,
    # or a grid over the part of the pupil that gets light), so their places follow from the
    # rays' own.
    result.pupil_x = _grid_line(wave.column, wave.pupil_x)
    result.pupil_y = _grid_line(wave.row, wave.pupil_y)
    result.opd_waves = np.full((result.pupil_y.size, result.pupil_x.size), np.nan)
    result.opd_waves[wave.row, wave.column] = opd_waves

    weights = wave.amplitude  # Zemax's RMS wavefront counts the amplitude (#244)
    mean = np.average(opd_waves, weights=weights)
    result.peak_to_valley_waves = float(np.ptp(opd_waves))
    result.rms_waves = float(np.sqrt(np.average((opd_waves - mean) ** 2, weights=weights)))
    result.rms_without_tilt_waves = wave.rms_waves
    return result


def compute_opd_fan(state: OpticalState) -> OpdFanResult:
    """The optical path difference of the selected field along y and along x through the
    centre of the pupil, at each wavelength of the design's fields. Both fans cover the light there
    is where a scanner's face cuts the beam to its own outline (``scanners.fan_across_light``)."""
    selected = state.selected_field
    wavelengths = sorted({light.wavelength_nm for light in state.fields})
    result = OpdFanResult(state.selected_field_index, wavelengths)
    result.unavailable_reason = light_guide_reason(state, "opd_fan")
    if result.unavailable_reason:
        return result
    places = np.linspace(-1.0, 1.0, FAN_RAYS)
    launched_y, result.pupil = scanners.fan_across_light(state, selected, places, "y")
    launched_x, result.sagittal_pupil = scanners.fan_across_light(state, selected, places, "x")
    zeros = np.zeros(FAN_RAYS)
    # One trace: every wavelength, the y fan then the x fan.
    lights = [replace(selected, wavelength_nm=wavelength) for wavelength in wavelengths]
    pupil_x = np.concatenate([zeros, launched_x])
    pupil_y = np.concatenate([launched_y, zeros])
    waves = trace_pupil_points(state, lights, pupil_x, pupil_y)

    shape = (len(wavelengths), FAN_RAYS)
    result.tangential_waves = np.full(shape, np.nan)
    result.sagittal_waves = np.full(shape, np.nan)
    reasons = []
    for row, wave in enumerate(waves):
        wave, result.collimated, reason = _referenced(wave)
        if reason:
            reasons.append(reason)
            continue
        opd_waves = zemax_sign_opd_waves(wave)
        along_y = wave.row < FAN_RAYS
        result.tangential_waves[row, wave.row[along_y]] = opd_waves[along_y]
        result.sagittal_waves[row, wave.row[~along_y] - FAN_RAYS] = opd_waves[~along_y]
    if len(reasons) == len(waves):
        result.unavailable_reason = reasons[0]
    return result


def _referenced(wave: PupilWave) -> tuple[PupilWave, bool, str]:
    """The wave measured as the plots show it: against a plane wave if the output is
    collimated. Also whether it is, and why there is nothing to show ("" if there is)."""
    if wave.unavailable_reason:
        return wave, False, wave.unavailable_reason
    if wave.is_collimated and not wave.has_image:
        return wave.against_plane_wave(), True, ""
    return wave, False, ""


def _grid_line(index: np.ndarray, coordinate: np.ndarray) -> np.ndarray:
    """The coordinate of every place 0 ... max(index) along a grid line, from those of the
    rays at some of them (they are evenly spaced)."""
    count = int(index.max()) + 1
    if np.ptp(index) == 0:  # one column of rays: nothing to say how far apart they are
        return np.full(count, float(coordinate[0]))
    step, start = np.polyfit(index, coordinate, 1)
    return start + step * np.arange(count)
