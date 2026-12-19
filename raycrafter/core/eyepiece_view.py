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

**A star's image** is the far field of that pupil times the seeing's phase (``seeing``): a
matrix Fourier transform from the pupil's grid to sky angles close enough to resolve the
diffraction pattern, summed into pixels wider than that or interpolated at the centres of
narrower ones (``_star_light``), so that the light is conserved however coarse the pixels. Its sky
angle is that of the entrance pupil's coordinates: angles at the eye are these times the
magnification. Each star is drawn in its own window (``_window_half_width_arcsec``): wide
enough for the Airy pattern's first rings, the seeing's halo and the design's geometric blur.

**Light and colour.** A star's light is 10^(-0.4 m) of its V magnitude, split between red,
green and blue as a black body at its colour temperature (from B - V, Ballesteros's formula,
EPL 97, 34008, 2012), relative to a white of ``WHITE_TEMPERATURE_K``. The picture is scaled so
that 1 is the in-focus peak of the brightest star with no seeing (``reference_peak``), so that
poor seeing dims the stars as it spreads them, and shown with an arcsinh stretch (``STRETCH``),
which keeps a faint companion visible beside a bright star, as the eye does.

It has no Qt code.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field, replace

import numpy as np

from raycrafter.core import eyepieces
from raycrafter.core.image_simulation import WHITE_WAVELENGTHS_NM, scene_lighting, to_srgb
from raycrafter.core.instruments import KINDS
from raycrafter.core.overlays import compute_annotations
from raycrafter.core.seeing import ARCSEC_PER_RADIAN, Seeing, seeing_arcsec, sub_exposure_times_s
from raycrafter.core.state import OpticalState
from raycrafter.core.wavefront import trace_wavefronts

PUPIL_SAMPLES = 129  # rays across the entrance pupil
# The pattern is worked out at sky angles this many lambda / D apart at most (Nyquist: 0.5), and
# at most this many times across a pixel (a coarse view of a large telescope).
SAMPLE_STEP = 0.35
# Each colour is the mean of its wavelength times these (a band about 15 % wide), so that the
# rings of white light are not three sharp coloured sets.
BAND = (0.93, 1.0, 1.07)
LARGEST_SUB_SAMPLES = 6
AIRY_WINDOW = 12.0  # a star's window reaches at least this many lambda / D from it
SEEING_WINDOW = 2.5  # ... and this many times the seeing's FWHM
BLUR_WINDOW = 1.5  # ... and this many times the geometric blur, plus 3 lambda / D
BLUR_PERCENTILE = 99.0  # of the rays' angles: the geometric blur's radius
WHITE_TEMPERATURE_K = 6500.0
STRETCH = 30.0  # of the arcsinh in ``EyepieceViewPicture.shown``
COLOURLESS_BELOW = 0.1  # of white: fainter light is shown with less colour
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
    """Why there is no eyepiece view of this design ("" if there is): no telescope, or no
    eyepiece on it. Cheap: no trace."""
    if not any(KINDS[instrument.kind].is_telescope for instrument in state.instruments.values()):
        return NO_TELESCOPE_REASON
    if eyepiece_setup(state) is None:
        return NO_EYEPIECE_REASON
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
    setup = eyepiece_setup(state)
    if setup is None:
        return TelescopePupil(
            setup=EyepieceSetup(1.0, 0.0, 0.0, "", 0.0),
            unavailable_reason=eyepiece_view_reason(state) or NO_EYEPIECE_REASON,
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


@dataclass(frozen=True)
class SkyStar:
    """A star of the view: where it is from the middle and how bright and what colour.

    Attributes
    ----------
    name : str
    x_arcsec, y_arcsec : float
        From the middle of the view: x to the west (right), y to the north (up).
    magnitude : float
        Its V magnitude.
    b_minus_v : float
        Its colour index B - V.
    """

    name: str
    x_arcsec: float
    y_arcsec: float
    magnitude: float
    b_minus_v: float

    @property
    def light(self) -> float:
        """Its light, relative to a star of magnitude 0."""
        return 10.0 ** (-0.4 * self.magnitude)


def colour_temperature_k(b_minus_v: float) -> float:
    """A star's colour temperature from B - V (Ballesteros 2012, see the module docstring)."""
    return 4600.0 * (1.0 / (0.92 * b_minus_v + 1.7) + 1.0 / (0.92 * b_minus_v + 0.62))


def colour_weights(b_minus_v: float, wavelengths_nm: Sequence[float]) -> np.ndarray:
    """How a star's light is shared between the wavelengths (mean 1): a black body at its
    colour temperature over one at ``WHITE_TEMPERATURE_K``."""
    temperature = colour_temperature_k(b_minus_v)
    weights = np.array(
        [_planck(nm, temperature) / _planck(nm, WHITE_TEMPERATURE_K) for nm in wavelengths_nm]
    )
    return weights / weights.mean()


def _planck(wavelength_nm: float, temperature_k: float) -> float:
    """A black body's radiance at a wavelength, to a constant factor."""
    second_constant_nm_k = 1.4388e7  # h c / k
    return wavelength_nm**-5 / math.expm1(second_constant_nm_k / (wavelength_nm * temperature_k))


@dataclass
class EyepieceViewPicture:
    """One frame of the view: the light at each pixel, red, green and blue.

    ``light`` has one row for each pixel down (north at the top) and one column for each pixel
    across (east at the left); 1 is the peak of the brightest star with no seeing.
    """

    light: np.ndarray  # pixels x pixels x 3
    width_arcsec: float
    field_radius_arcsec: float  # of the eyepiece's field stop on the sky

    @property
    def pixel_arcsec(self) -> float:
        """The width of a pixel on the sky."""
        return self.width_arcsec / self.light.shape[1]

    @property
    def shown(self) -> np.ndarray:
        """The picture as a screen shows it (sRGB, 0 to 1), black beyond the field stop. The
        brightness (the mean of the three) is stretched by arcsinh (``STRETCH``) and the colour
        kept, but faded in faint light (``COLOURLESS_BELOW``); a pixel brighter than white keeps
        its hue and is scaled down to fit."""
        brightness = self.light.mean(axis=2, keepdims=True)
        stretched = np.arcsinh(STRETCH * brightness) / np.arcsinh(STRETCH)
        with np.errstate(invalid="ignore", divide="ignore"):
            colour = np.where(brightness > 0.0, self.light * stretched / brightness, 0.0)
        # The eye sees little colour in faint light: below COLOURLESS_BELOW of white the colour
        # fades towards grey (as the square root of the light).
        saturation = np.sqrt(np.clip(brightness / COLOURLESS_BELOW, 0.0, 1.0))
        grey = colour.mean(axis=2, keepdims=True)
        colour = grey + saturation * (colour - grey)
        largest = colour.max(axis=2, keepdims=True)
        colour = np.where(largest > 1.0, colour / np.maximum(largest, 1.0), colour)
        pixels = self.light.shape[0]
        centres = (np.arange(pixels) - 0.5 * (pixels - 1)) * self.pixel_arcsec
        outside = np.hypot(*np.meshgrid(centres, centres)) > self.field_radius_arcsec
        colour[outside] = 0.0
        return to_srgb(colour)


def render_stars(
    pupil: TelescopePupil,
    stars: Sequence[SkyStar],
    width_arcsec: float,
    pixels: int,
    seeing: Seeing | None = None,
    frame: int = 0,
) -> EyepieceViewPicture:
    """A frame of the view of ``stars``: ``width_arcsec`` of sky across ``pixels``, centred on
    the middle of the view; with ``seeing``, frame ``frame`` of its animation (the eye's sum of
    its instants, ``seeing.sub_exposure_times_s``).

    Raises
    ------
    ValueError
        If the pupil has no picture to give (``TelescopePupil.unavailable_reason``).
    """
    if pupil.unavailable_reason:
        raise ValueError(pupil.unavailable_reason)
    pixel_arcsec = width_arcsec / pixels
    light = np.zeros((pixels, pixels, 3))
    times_s = sub_exposure_times_s(frame) if seeing is not None else np.zeros(1)
    for time_s in times_s:
        for star in stars:
            path_nm = None
            if seeing is not None:
                star_angle = (star.x_arcsec, star.y_arcsec)
                path_nm = seeing.path_nm(pupil.x_mm, pupil.y_mm, time_s, star_angle)
            weights = colour_weights(star.b_minus_v, pupil.wavelengths_nm)
            for channel in range(len(pupil.wavelengths_nm)):
                _add_star(
                    light[:, :, channel],
                    pupil,
                    channel,
                    star,
                    star.light * weights[channel] / times_s.size,
                    pixel_arcsec,
                    path_nm,
                    seeing,
                )
    brightest = max((star.light for star in stars), default=1.0)
    reference = brightest * reference_peak(pupil, pixel_arcsec)
    return EyepieceViewPicture(
        light=light / reference,
        width_arcsec=width_arcsec,
        field_radius_arcsec=0.5 * pupil.setup.true_field_deg * 3600.0,
    )


def reference_peak(pupil: TelescopePupil, pixel_arcsec: float) -> float:
    """The light in the brightest pixel of a star of light 1 (magnitude 0) at the middle
    wavelength with no seeing, centred on a pixel: the white of ``render_stars``."""
    middle = len(pupil.wavelengths_nm) // 2
    centre = np.zeros(1)
    return float(_star_light(pupil, middle, None, pixel_arcsec, centre, centre)[0, 0])


def _window_half_width_arcsec(
    pupil: TelescopePupil, wavelength_nm: float, seeing: Seeing | None
) -> float:
    """How far from a star its light is worked out (see the module docstring)."""
    diffraction = pupil.diffraction_arcsec(wavelength_nm)
    half_width = max(AIRY_WINDOW * diffraction, BLUR_WINDOW * pupil.blur_arcsec + 3 * diffraction)
    if seeing is not None:
        half_width = max(half_width, SEEING_WINDOW * seeing_arcsec(seeing.pickering))
    # Beyond half of lambda / spacing the pupil's grid would repeat the pattern.
    widest = 0.5 * wavelength_nm * 1e-6 / pupil.spacing_mm * ARCSEC_PER_RADIAN
    return min(half_width, widest)


def _add_star(
    channel_light: np.ndarray,
    pupil: TelescopePupil,
    channel: int,
    star: SkyStar,
    light: float,
    pixel_arcsec: float,
    path_nm: np.ndarray | None,
    seeing: Seeing | None,
) -> None:
    """Adds ``light`` of one star at one wavelength to the picture's channel, through the
    seeing's ``path_nm`` over the pupil (None: no seeing): in the pixels of its window that
    are in the picture."""
    pixels = channel_light.shape[0]
    half_width_arcsec = _window_half_width_arcsec(pupil, pupil.wavelengths_nm[channel], seeing)
    half_width_px = half_width_arcsec / pixel_arcsec
    # Where the star is, in pixels (columns from the left, rows down from the top).
    column_at = star.x_arcsec / pixel_arcsec + 0.5 * (pixels - 1)
    row_at = -star.y_arcsec / pixel_arcsec + 0.5 * (pixels - 1)
    columns = _pixels_within(column_at, half_width_px, pixels)
    rows = _pixels_within(row_at, half_width_px, pixels)
    if not columns.size or not rows.size:
        return
    window = _star_light(pupil, channel, path_nm, pixel_arcsec, columns - column_at, rows - row_at)
    channel_light[np.ix_(rows, columns)] += light * window


def _pixels_within(at: float, half_width: float, pixels: int) -> np.ndarray:
    """The pixels (of 0 to ``pixels`` - 1) whose centres are within ``half_width`` of
    ``at``."""
    first = max(0, math.ceil(at - half_width))
    last = min(pixels - 1, math.floor(at + half_width))
    return np.arange(first, last + 1)


def _star_light(
    pupil: TelescopePupil,
    channel: int,
    path_nm: np.ndarray | None,
    pixel_arcsec: float,
    columns_px: np.ndarray,
    rows_px: np.ndarray,
) -> np.ndarray:
    """The light of a star of light 1 in the pixels whose centres are ``columns_px`` right of
    it and ``rows_px`` below it (rows by columns).

    The light is the mean of the patterns at ``BAND`` times the channel's wavelength, as white
    light's rings blur into each other; each is worked out at sky angles no further apart than
    ``SAMPLE_STEP`` lambda / D:
    pixels wider than that are each sampled ``k`` times across and summed; narrower ones take
    the light of the amplitude interpolated (bicubic, ``_cubic_matrix``) at their centres,
    times their solid angle.
    """
    light = np.zeros((rows_px.size, columns_px.size))
    for factor in BAND:
        wavelength_nm = factor * pupil.wavelengths_nm[channel]
        pupil_field = pupil.field_at(channel, wavelength_nm, path_nm)
        light += _light_at_wavelength(
            pupil, pupil_field, wavelength_nm * 1e-6, pixel_arcsec, columns_px, rows_px
        )
    return light / len(BAND)


def _light_at_wavelength(
    pupil: TelescopePupil,
    pupil_field: np.ndarray,
    wavelength_mm: float,
    pixel_arcsec: float,
    columns_px: np.ndarray,
    rows_px: np.ndarray,
) -> np.ndarray:
    """``_star_light`` at one wavelength, for the pupil's complex field there."""
    pixel_rad = pixel_arcsec / ARCSEC_PER_RADIAN
    step_rad = SAMPLE_STEP * wavelength_mm / pupil.entrance_pupil_mm
    if pixel_rad >= step_rad:
        sub_samples = min(LARGEST_SUB_SAMPLES, math.ceil(pixel_rad / step_rad))
        within = (np.arange(sub_samples) + 0.5) / sub_samples - 0.5  # across a pixel
        across = (columns_px[:, None] + within[None, :]).ravel()
        down = (rows_px[:, None] + within[None, :]).ravel()
        # x right and y up on the sky, from the star; rows go down.
        amplitude = _pattern_amplitude(
            pupil, pupil_field, wavelength_mm, across * pixel_rad, -down * pixel_rad
        )
        density = _density(pupil, amplitude, wavelength_mm)
        sub_light = density * (pixel_rad / sub_samples) ** 2
        shape = (rows_px.size, sub_samples, columns_px.size, sub_samples)
        return sub_light.reshape(shape).sum(axis=(1, 3))
    samples_x = _samples_over(columns_px * pixel_rad, step_rad)
    samples_y = _samples_over(rows_px * pixel_rad, step_rad)
    amplitude = _pattern_amplitude(pupil, pupil_field, wavelength_mm, samples_x, -samples_y)
    # The amplitude is interpolated, not the light: it is smooth through the dark rings, where
    # the light's interpolation would dip below nothing.
    along_rows = _cubic_matrix(samples_y, rows_px * pixel_rad)
    along_columns = _cubic_matrix(samples_x, columns_px * pixel_rad)
    at_centres = along_rows @ amplitude @ along_columns.T
    return _density(pupil, at_centres, wavelength_mm) * pixel_rad**2


def _samples_over(places: np.ndarray, step: float) -> np.ndarray:
    """Even samples ``step`` apart reaching two steps beyond ``places`` either side."""
    first = math.floor(places.min() / step) - 2
    last = math.ceil(places.max() / step) + 2
    return np.arange(first, last + 1) * step


def _cubic_matrix(samples: np.ndarray, places: np.ndarray) -> np.ndarray:
    """The matrix that takes values at the even ``samples`` to their cubic convolution
    interpolation (Keys, a = -0.5) at ``places``, which lie at least one step inside."""
    step = samples[1] - samples[0]
    at = (places - samples[0]) / step
    first = np.floor(at).astype(int) - 1
    matrix = np.zeros((places.size, samples.size))
    for tap in range(4):
        distance = np.abs(at - (first + tap))
        weight = np.where(
            distance <= 1.0,
            1.5 * distance**3 - 2.5 * distance**2 + 1.0,
            -0.5 * distance**3 + 2.5 * distance**2 - 4.0 * distance + 2.0,
        )
        matrix[np.arange(places.size), first + tap] = weight
    return matrix


def _pattern_amplitude(
    pupil: TelescopePupil,
    pupil_field: np.ndarray,
    wavelength_mm: float,
    angle_x_rad: np.ndarray,
    angle_y_rad: np.ndarray,
) -> np.ndarray:
    """The far field of the pupil field (rows: ``angle_y_rad``, columns: ``angle_x_rad``), as
    a matrix Fourier transform."""
    along_x = np.exp(-2j * math.pi * np.outer(angle_x_rad, pupil.x_mm) / wavelength_mm)
    along_y = np.exp(-2j * math.pi * np.outer(angle_y_rad, pupil.y_mm) / wavelength_mm)
    return along_y @ pupil_field @ along_x.T


def _density(pupil: TelescopePupil, amplitude: np.ndarray, wavelength_mm: float) -> np.ndarray:
    """The light per steradian of a far field's amplitude: |A|^2 times the pupil cell's area
    over lambda^2 conserves the light (Parseval: it integrates to the sum of |field|^2, the
    light through)."""
    cell_mm2 = pupil.spacing_mm * float(pupil.y_mm[1] - pupil.y_mm[0])
    return np.abs(amplitude) ** 2 * cell_mm2 / wavelength_mm**2
