"""The view through a telescope's eyepiece (#417): stars as the design and the seeing show them.

**What it needs.** A telescope instrument on the bench with an eyepiece (``eyepiece_setup``):
the view is of the sky in the eyepiece's circular field, the true field across it, so a design
with no eyepiece has none (``eyepiece_view_reason``). The picture is north up, east left, as a
star chart: the turns and flips the design's mirrors and lenses make are not applied.

**The telescope's pupil** (``telescope_pupil``) is traced once for a design: the light of a
star on the axis, as a distant scene sends it (``image_simulation.scene_lighting``), at red,
green and blue (``image_simulation.WHITE_WAVELENGTHS_NM``), on a grid of ``PUPIL_SAMPLES``
rays across the entrance pupil (``wavefront.trace_wavefronts``, with thin spider vanes weighed
into their cells, ``vane_shares``). Its wavefront error is taken against a plane wave where the
output is collimated (the eyepiece view, ``PupilWave.against_plane_wave``) or against the
reference sphere where the eye makes an image: so the eyepiece, focused at the d line, shows
the colour a refractor leaves, and the obstruction, vanes and aberrations of the whole design.
The same pupil serves every star near the middle of the field: off-axis aberrations are
ignored (the targets are a few arcminutes across at most).

The stars are drawn from it by ``sky_picture``.

It has no Qt code.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace

import numpy as np

from raycrafter.core import eyepieces
from raycrafter.core.cylinders import cylinder_reason
from raycrafter.core.image_simulation import WHITE_WAVELENGTHS_NM, scene_lighting
from raycrafter.core.instruments import KINDS
from raycrafter.core.light_guide import light_guide_reason
from raycrafter.core.overlays import compute_annotations
from raycrafter.core.seeing import ARCSEC_PER_RADIAN
from raycrafter.core.state import OpticalState
from raycrafter.core.wavefront import trace_wavefronts

PUPIL_SAMPLES = 129  # rays across the entrance pupil
BLUR_PERCENTILE = 99.0  # of the rays' angles: the geometric blur's radius
NO_TELESCOPE_REASON = "The eyepiece view needs a telescope (Instruments menu)"
NO_EYEPIECE_REASON = "The eyepiece view needs an eyepiece on the telescope"


@dataclass(frozen=True)
class EyepieceSetup:
    """What the eyepiece shows of the sky: its magnification and fields.

    Attributes
    ----------
    magnification : float
        Telescope focal length over eyepiece focal length.
    true_field_deg : float
        The width of sky across the field (degrees).
    apparent_field_deg : float
        The width of the field as the eye sees it (degrees).
    eyepiece : str
        The eyepiece, e.g. "Plössl 10 mm".
    aperture_mm : float
        The telescope's clear aperture.
    """

    magnification: float
    true_field_deg: float
    apparent_field_deg: float
    eyepiece: str
    aperture_mm: float

    def corner_lines(self) -> list[str]:
        """The lines in the view's corner: true and apparent field, magnification."""
        return [
            f"true field {_angle_text(self.true_field_deg)}",
            f"apparent field {self.apparent_field_deg:.0f}°",
            f"{self.magnification:.0f}× ({self.eyepiece})",
        ]


def _angle_text(degrees: float) -> str:
    """A small angle in degrees or arcminutes, e.g. "0.52°" or "31′"."""
    return f"{degrees:.2f}°" if degrees >= 1.0 else f"{60.0 * degrees:.0f}′"


def eyepiece_setup(state: OpticalState) -> EyepieceSetup | None:
    """The eyepiece of the first telescope on the bench that has one, or None. Cheap: no
    trace."""
    for instrument in state.instruments.values():
        kind = KINDS[instrument.kind]
        if not kind.is_telescope or kind.telescope_optics is None:
            continue
        eyepiece = eyepieces.eyepiece_of(instrument.inputs)
        if eyepiece is None:
            continue
        results = {result.name: result.value for result in kind.results(instrument.inputs)}
        return EyepieceSetup(
            magnification=float(results["magnification"]),
            true_field_deg=float(results["true_field_deg"]),
            apparent_field_deg=float(eyepiece.apparent_field_deg),
            eyepiece=eyepiece.label(),
            aperture_mm=float(kind.telescope_optics(instrument.inputs).aperture_mm),
        )
    return None


def eyepiece_view_reason(state: OpticalState) -> str:
    """Why there is no eyepiece view of this design ("" if there is): a light guide (#330), no
    telescope, no eyepiece on it, or a cylindrical lens (#365). Cheap: no trace."""
    if reason := light_guide_reason(state, "eyepiece_view"):
        return reason
    if not any(KINDS[instrument.kind].is_telescope for instrument in state.instruments.values()):
        return NO_TELESCOPE_REASON
    if eyepiece_setup(state) is None:
        return NO_EYEPIECE_REASON
    if reason := cylinder_reason(state, "eyepiece_view"):
        return reason
    return ""


# ------------------------------------------------------------------------ the pupil


@dataclass
class TelescopePupil:
    """The design's pupil for a star on the axis, at each wavelength (see the module docstring).

    ``amplitudes[n]`` and ``errors_waves[n]`` are the amplitude and the wavefront error (in
    waves of ``wavelengths_nm[n]``) over the grid of ``y_mm`` (rows) by ``x_mm`` (columns), in
    the entrance pupil; the sum of the amplitudes' squares is the share of the star's light that
    gets through.
    """

    setup: EyepieceSetup
    wavelengths_nm: tuple[float, ...] = ()
    x_mm: np.ndarray = field(default_factory=lambda: np.empty(0))
    y_mm: np.ndarray = field(default_factory=lambda: np.empty(0))
    amplitudes: list[np.ndarray] = field(default_factory=list)
    errors_waves: list[np.ndarray] = field(default_factory=list)
    entrance_pupil_mm: float = float("nan")  # its diameter
    fraction_through: float = float("nan")  # of the light, at the middle wavelength
    rms_waves: list[float] = field(default_factory=list)  # wavefront error at each wavelength
    blur_arcsec: float = 0.0  # radius of the geometric blur, on the sky
    notes: list[str] = field(default_factory=list)
    unavailable_reason: str = ""

    @property
    def spacing_mm(self) -> float:
        """Between neighbouring points of the grid."""
        return float(self.x_mm[1] - self.x_mm[0])

    def diffraction_arcsec(self, wavelength_nm: float) -> float:
        """lambda / D on the sky (arcsec)."""
        return wavelength_nm * 1e-6 / self.entrance_pupil_mm * ARCSEC_PER_RADIAN

    def field_at(
        self, channel: int, wavelength_nm: float, path_nm: np.ndarray | None = None
    ) -> np.ndarray:
        """The complex field over the grid at a wavelength in the channel's band: the design's
        error kept as an optical path, plus the seeing's ``path_nm`` (None: none)."""
        path = self.errors_waves[channel] * self.wavelengths_nm[channel]
        if path_nm is not None:
            path = path + path_nm
        return self.amplitudes[channel] * np.exp(2j * math.pi * path / wavelength_nm)


def telescope_pupil(state: OpticalState) -> TelescopePupil:
    """The design's pupil (see the module docstring); traced, for the slow path (0.1 to 0.5 s)."""
    reason = eyepiece_view_reason(state)
    setup = eyepiece_setup(state)
    if reason or setup is None:
        return TelescopePupil(
            setup=EyepieceSetup(1.0, 0.0, 0.0, "", 0.0),
            unavailable_reason=reason or NO_EYEPIECE_REASON,
        )
    lit, notes = scene_lighting(state)
    entrance = compute_annotations(lit).plane("entrance_pupil")
    if entrance is None or entrance.radius_mm is None:
        return TelescopePupil(setup=setup, unavailable_reason="The design has no entrance pupil")
    lights = [replace(lit.selected_field, wavelength_nm=nm) for nm in WHITE_WAVELENGTHS_NM]
    waves = trace_wavefronts(lit, lights, PUPIL_SAMPLES, vane_shares=True)
    for wave in waves:
        if wave.unavailable_reason:
            return TelescopePupil(setup=setup, unavailable_reason=wave.unavailable_reason)
    radius_mm = float(entrance.radius_mm)
    # The grid's points in the entrance pupil: pupil_x and pupil_y are fractions of its radius,
    # in step with the columns and rows.
    first = waves[0]
    x_mm = radius_mm * _along_grid(first.pupil_x, first.column)
    y_mm = radius_mm * _along_grid(first.pupil_y, first.row)
    amplitudes = []
    errors = []
    rms_waves = []
    slopes = []
    for wave in waves:
        compared = wave if wave.has_image else wave.against_plane_wave()
        error = compared.error_waves
        weights = compared.psf_ray_weights
        amplitude = np.zeros((y_mm.size, x_mm.size))
        amplitude[wave.row, wave.column] = weights
        amplitude *= math.sqrt(wave.fraction_through / float(np.sum(amplitude**2)))
        amplitudes.append(amplitude)
        error_grid = np.zeros_like(amplitude)
        error_grid[wave.row, wave.column] = error
        errors.append(error_grid)
        rms_waves.append(float(np.sqrt(np.average(error**2, weights=weights**2))))
        slopes.append(_slope_arcsec(error, wave.row, wave.column, x_mm, y_mm, wave.wavelength_nm))
    return TelescopePupil(
        setup=setup,
        wavelengths_nm=tuple(WHITE_WAVELENGTHS_NM),
        x_mm=x_mm,
        y_mm=y_mm,
        amplitudes=amplitudes,
        errors_waves=errors,
        entrance_pupil_mm=2.0 * radius_mm,
        fraction_through=float(waves[1].fraction_through),
        rms_waves=rms_waves,
        blur_arcsec=max(slopes),
        notes=notes,
    )


def _along_grid(fractions: np.ndarray, index: np.ndarray) -> np.ndarray:
    """The values of a straight line fitted to ``fractions`` against ``index``, at every place
    of the grid from 0 to the largest index."""
    slope, intercept = np.polyfit(index, fractions, 1)
    return intercept + slope * np.arange(index.max() + 1)


def _slope_arcsec(
    error_waves: np.ndarray,
    row: np.ndarray,
    column: np.ndarray,
    x_mm: np.ndarray,
    y_mm: np.ndarray,
    wavelength_nm: float,
) -> float:
    """The geometric blur's radius on the sky (arcsec): the ``BLUR_PERCENTILE`` of the
    wavefront's slope across the grid (a ray's angle is lambda times the slope in waves/mm)."""
    grid = np.full((y_mm.size, x_mm.size), np.nan)
    grid[row, column] = error_waves
    spacing_mm = x_mm[1] - x_mm[0]
    slopes = np.concatenate(
        [
            np.abs(np.diff(grid, axis=1)).ravel(),
            np.abs(np.diff(grid, axis=0)).ravel(),
        ]
    )
    slopes = slopes[np.isfinite(slopes)] / spacing_mm
    if not slopes.size:
        return 0.0
    angle_rad = float(np.percentile(slopes, BLUR_PERCENTILE)) * wavelength_nm * 1e-6
    return angle_rad * ARCSEC_PER_RADIAN


# ------------------------------------------------------------------------ the picture
