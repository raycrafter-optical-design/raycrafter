"""Stars drawn as the telescope's pupil and the seeing image them (#417): the eyepiece view's
picture.

**A star's image** is the far field of the design's pupil (``eyepiece_view.TelescopePupil``)
times the seeing's phase (``seeing``), as a matrix Fourier transform from the pupil's grid to
sky angles: the angles of the entrance pupil's coordinates (angles at the eye are these times
the magnification). Each star is worked out over its own window (``_window_half_width_arcsec``):
wide enough for the Airy pattern's first rings, the seeing's halo and the design's geometric
blur, and cut to the picture.

**Pixels.** Where the pixels are wider than ``SAMPLE_STEP`` lambda / D (a large telescope's
whole field), each is sampled ``k`` times across and the samples summed. Where they are
narrower (zoomed in), every star, wavelength and instant is added up on one grid of sky angles
``SAMPLE_STEP`` lambda / D apart, and that is interpolated at the pixels' centres once for each
colour (Lanczos, ``_lanczos_matrix``): the light of a pupil of width D varies no faster than
that grid resolves (its spectrum ends at D / lambda), so little is lost, and the work does not
grow with the pixels. Either way the light is conserved (Parseval, ``_density``).

**Colour.** A star's light is 10^(-0.4 m) of its V magnitude, split between red, green and blue
as a black body at its colour temperature (from B - V, Ballesteros's formula, EPL 97, 34008,
2012), relative to a white of ``WHITE_TEMPERATURE_K``. With no seeing, each colour is the mean
over ``BAND`` around its wavelength, so that the rings of white light blur into each other as
they do, not three sharp coloured sets; with seeing, the instants of a frame blur them, and
each colour is worked out at its wavelength alone.

**Seeing.** A frame with seeing is the mean of the eye's instants (``seeing.sub_exposure_times_s``).
Where the seeing allows (``_binning``), the pupil is binned 2 x 2 first: four times less work,
and the turbulence still has several points across r0.

**Shown.** The picture is scaled so that 1 is the peak of the brightest star: in focus with no
seeing (``reference_peak``), or with seeing the peak of its long-exposure blur, if lower
(``seeing_peak``). The eye adapts to the blur, so poor seeing spreads a star without darkening
it to nothing; a frame's speckles, sharper than the long exposure, rise above 1. It is shown
(``SkyPicture.shown``) with an arcsinh stretch, which keeps a faint companion visible beside a
bright star, as the eye does.

It has no Qt code.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, replace

import numpy as np
from scipy import ndimage, signal

from raycrafter.core.eyepiece_view import TelescopePupil
from raycrafter.core.image_simulation import to_srgb
from raycrafter.core.seeing import (
    ARCSEC_PER_RADIAN,
    Seeing,
    seeing_arcsec,
    sub_exposure_times_s,
)

# The pattern is worked out at sky angles this many lambda / D apart at most (the light's
# Nyquist step is 0.5).
SAMPLE_STEP = 0.2
LARGEST_SUB_SAMPLES = 6  # across a pixel wider than that
LANCZOS_LOBES = 3
# Without seeing, each colour is the mean of its wavelength times these (a band about 15 % wide).
BAND = (0.93, 1.0, 1.07)
AIRY_WINDOW = 12.0  # a star's window reaches at least this many lambda / D from it
SEEING_WINDOW = 2.5  # ... and this many times the seeing's FWHM
BLUR_WINDOW = 1.5  # ... and this many times the geometric blur, plus 3 lambda / D
POINTS_PER_R0 = 3.0  # the pupil is binned only if r0 still spans this many of its points
WHITE_TEMPERATURE_K = 6500.0
STRETCH = 10.0  # of the arcsinh in ``SkyPicture.shown``
COLOURLESS_BELOW = 0.1  # of white: fainter light is shown with less colour
# The colour of seeing and diffraction (coloured speckles and rings) is seen only on really
# bright stars: in full where the brightest star's magnitude is at most CHROMATIC_FULL_MAGNITUDE,
# none from CHROMATIC_NONE_MAGNITUDE (``SkyPicture.shown``).
CHROMATIC_FULL_MAGNITUDE = 0.0
CHROMATIC_NONE_MAGNITUDE = 1.0
# The colour is taken from the light smoothed by a Gaussian of this standard deviation: a
# share of the seeing's FWHM, or without seeing this many lambda / D (``SkyPicture.shown``).
COLOUR_SMOOTHING = 0.5
COLOUR_SMOOTHING_AIRY = 1.5
SRGB_TABLE_SIZE = 4096  # steps of linear light in ``SkyPicture.screen_bytes``'s table
SKY_SHOWN = 0.008  # the least shown inside the field (before sRGB): a dark sky, not black


# The sRGB curve as 8-bit values, for SRGB_TABLE_SIZE steps of linear light from 0 to 1.
_SRGB_BYTES = np.rint(255.0 * to_srgb(np.linspace(0.0, 1.0, SRGB_TABLE_SIZE))).astype(np.uint8)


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
class SkyPicture:
    """One frame of the view: the light at each pixel, red, green and blue.

    ``light`` has one row for each pixel down (north at the top) and one column for each pixel
    across (east at the left), centred on the middle of the view; 1 is the peak of the
    brightest star with no seeing.
    """

    light: np.ndarray  # rows x columns x 3
    pixel_arcsec: float
    field_radius_arcsec: float  # of the eyepiece's field stop on the sky
    # The stars' own colour is the light's smoothed by a Gaussian this wide (its standard
    # deviation; 0: not smoothed), and of the colour finer than that this share is shown,
    # 0 to 1 (``shown``).
    colour_smoothing_arcsec: float = 0.0
    chromatic_detail: float = 1.0
    stretch: float = STRETCH  # of the arcsinh in ``shown``; a planet's is gentler

    @property
    def width_arcsec(self) -> float:
        """The sky across the picture."""
        return self.pixel_arcsec * self.light.shape[1]

    @property
    def height_arcsec(self) -> float:
        """The sky down the picture."""
        return self.pixel_arcsec * self.light.shape[0]

    @property
    def shown(self) -> np.ndarray:
        """The picture as a screen shows it (sRGB, 0 to 1): the sky a dark grey (``SKY_SHOWN``),
        so that the field stop's edge is seen, and black beyond it. The brightness (the mean of
        the three) is stretched by arcsinh (``STRETCH``); a pixel brighter than white keeps its
        hue and is scaled down to fit.

        The colour is the stars' own, faded in faint light (below ``COLOURLESS_BELOW`` of white,
        as the square root of the light). Seeing and diffraction add colour of their own: each
        colour is worked out at one wavelength (or a narrow band), and the speckles and rings of
        486 nm and of 656 nm differ. The eye sees that only on really bright stars, so the
        stars' colour is taken from the light smoothed over the seeing or the Airy rings
        (``colour_smoothing_arcsec``), and only ``chromatic_detail`` of the finer colour is
        added back. A colour spread wider, as a refractor's halo, is kept."""
        return to_srgb(self._linear_shown())

    def screen_bytes(self) -> np.ndarray:
        """``shown`` as 8-bit values (rows x columns x 3, uint8), made with a table of the sRGB
        curve (``SRGB_TABLE_SIZE`` steps) instead of its power: quick enough for every frame."""
        steps = np.rint(self._linear_shown() * (SRGB_TABLE_SIZE - 1)).astype(np.intp)
        return _SRGB_BYTES[steps]

    def _linear_shown(self) -> np.ndarray:
        """``shown`` before the sRGB curve: light 0 to 1 on the screen."""
        # In single precision, and without boolean indexing: this runs for every frame.
        light = self.light.astype(np.float32)
        tiny = np.float32(1e-30)  # a black pixel gets hue 1 (grey)
        brightness = light.mean(axis=2, keepdims=True)
        if self.colour_smoothing_arcsec > 0.0:
            sigma_pixels = self.colour_smoothing_arcsec / self.pixel_arcsec
            smoothed = _smoothed(light, sigma_pixels)
            hue = (smoothed + tiny) / (smoothed.mean(axis=2, keepdims=True) + tiny)
            if self.chromatic_detail > 0.0:
                own_hue = hue
                hue = own_hue + np.float32(self.chromatic_detail) * (
                    (light + tiny) / (brightness + tiny) - own_hue
                )
        else:
            hue = (light + tiny) / (brightness + tiny)
        stretched = np.arcsinh(np.float32(self.stretch) * brightness) / np.float32(
            np.arcsinh(self.stretch)
        )
        # The eye sees little colour in faint light: below COLOURLESS_BELOW of white the colour
        # fades towards grey (as the square root of the light).
        saturation = np.sqrt(np.clip(brightness / np.float32(COLOURLESS_BELOW), 0.0, 1.0))
        colour = stretched * (1.0 + saturation * (hue - 1.0))
        colour /= np.maximum(colour.max(axis=2, keepdims=True), 1.0)  # hue kept, fitted
        rows, columns = light.shape[:2]
        across = (np.arange(columns) - 0.5 * (columns - 1)) * self.pixel_arcsec
        down = (np.arange(rows) - 0.5 * (rows - 1)) * self.pixel_arcsec
        outside = across[None, :] ** 2 + down[:, None] ** 2 > self.field_radius_arcsec**2
        colour = np.where(outside[..., None], np.float32(0.0), np.maximum(colour, SKY_SHOWN))
        return colour


def render_stars(
    pupil: TelescopePupil,
    stars: Sequence[SkyStar],
    pixel_arcsec: float,
    columns: int,
    rows: int,
    seeing: Seeing | None = None,
    frame: int = 0,
) -> SkyPicture:
    """A frame of the view of ``stars``: ``columns`` by ``rows`` pixels of ``pixel_arcsec``,
    centred on the middle of the view; with ``seeing``, frame ``frame`` of its animation.

    Raises
    ------
    ValueError
        If the pupil has no picture to give (``TelescopePupil.unavailable_reason``).
    """
    if pupil.unavailable_reason:
        raise ValueError(pupil.unavailable_reason)
    lit = [
        (star, star.light * colour_weights(star.b_minus_v, pupil.wavelengths_nm)) for star in stars
    ]
    light = _light(pupil, lit, pixel_arcsec, columns, rows, seeing, frame)
    brightest = max((star.light for star in stars), default=1.0)
    white = reference_peak(pupil, pixel_arcsec)
    if seeing is not None:
        white = min(white, seeing_peak(pupil, pixel_arcsec, seeing))
    brightest_magnitude = min((star.magnitude for star in stars), default=0.0)
    chromatic_detail = (CHROMATIC_NONE_MAGNITUDE - brightest_magnitude) / (
        CHROMATIC_NONE_MAGNITUDE - CHROMATIC_FULL_MAGNITUDE
    )
    return SkyPicture(
        light=light / (brightest * white),
        pixel_arcsec=pixel_arcsec,
        field_radius_arcsec=0.5 * pupil.setup.true_field_deg * 3600.0,
        colour_smoothing_arcsec=_colour_smoothing_arcsec(pupil, seeing),
        chromatic_detail=float(np.clip(chromatic_detail, 0.0, 1.0)),
    )


def render_object(
    pupil: TelescopePupil,
    object_light: np.ndarray,
    pixel_arcsec: float,
    seeing: Seeing | None = None,
    frame: int = 0,
    stretch: float = STRETCH,
) -> SkyPicture:
    """A frame of the view of an extended object (a planet): ``object_light`` (rows x columns
    x colour, the light in each pixel, centred on the view) blurred by the telescope's image of
    a star in the middle of the view, with the seeing's frame ``frame``.

    One image of a star serves the whole object: the design's aberrations change little across
    a planet, but the seeing does, as its high layer is seen through different air from one
    side of the disc to the other, so the real disc ripples where this one shimmers as a whole.
    The image of a star is light already summed over pixels, so the object is in effect blurred
    by one pixel more, which only matters where the pixels are as wide as the blur. 1 is the
    object's brightest pixel."""
    if pupil.unavailable_reason:
        raise ValueError(pupil.unavailable_reason)
    rows, columns = object_light.shape[:2]
    widest_arcsec = max(
        _window_half_width_arcsec(pupil, wavelength_nm, seeing)
        for wavelength_nm in pupil.wavelengths_nm
    )
    half = min(math.ceil(widest_arcsec / pixel_arcsec), max(rows, columns) // 2)
    centre = SkyStar("point", 0.0, 0.0, 0.0, 0.0)
    ones = np.ones(len(pupil.wavelengths_nm))
    star_image = _light(
        pupil, [(centre, ones)], pixel_arcsec, 2 * half + 1, 2 * half + 1, seeing, frame
    )
    light = np.stack(
        [
            signal.fftconvolve(object_light[:, :, channel], star_image[:, :, channel], mode="same")
            for channel in range(object_light.shape[2])
        ],
        axis=2,
    )
    white = float(object_light.mean(axis=2).max()) or 1.0
    return SkyPicture(
        light=np.maximum(light, 0.0) / white,
        pixel_arcsec=pixel_arcsec,
        field_radius_arcsec=0.5 * pupil.setup.true_field_deg * 3600.0,
        colour_smoothing_arcsec=_colour_smoothing_arcsec(pupil, seeing),
        chromatic_detail=0.0,  # the colour of speckles averages out over a disc
        stretch=stretch,
    )


def _colour_smoothing_arcsec(pupil: TelescopePupil, seeing: Seeing | None) -> float:
    """How far the colour is smoothed (``SkyPicture.shown``): over the seeing, or without it
    over the Airy pattern's rings, whose radii differ with the wavelength."""
    middle_nm = pupil.wavelengths_nm[len(pupil.wavelengths_nm) // 2]
    if seeing is None:
        return COLOUR_SMOOTHING_AIRY * pupil.diffraction_arcsec(middle_nm)
    return COLOUR_SMOOTHING * seeing_arcsec(seeing.pickering)


def _smoothed(light: np.ndarray, sigma_pixels: float) -> np.ndarray:
    """``light`` blurred by a Gaussian of ``sigma_pixels``, each colour alone. A wide blur is
    done on a picture shrunk by block means and then enlarged again (linear), which is as good
    for a blur this smooth and many times faster."""
    shrink = max(1, int(sigma_pixels // 3))
    rows, columns = light.shape[:2]
    if shrink > 1:
        rows_kept, columns_kept = rows // shrink * shrink, columns // shrink * shrink
        blocks = light[:rows_kept, :columns_kept].reshape(
            rows_kept // shrink, shrink, columns_kept // shrink, shrink, light.shape[2]
        )
        small = blocks.mean(axis=(1, 3))
    else:
        small = light
    small = ndimage.gaussian_filter(small, (sigma_pixels / shrink, sigma_pixels / shrink, 0))
    if shrink == 1:
        return small
    # Enlarged by linear interpolation along each axis, as two small matrices.
    along_rows = _linear_matrix(small.shape[0], rows, shrink)
    along_columns = _linear_matrix(small.shape[1], columns, shrink)
    return np.einsum("rs,sct,kc->rkt", along_rows, small, along_columns, optimize=True)


def _linear_matrix(blocks: int, pixels: int, shrink: int) -> np.ndarray:
    """Linear interpolation from block means (the centre of block b at pixel (b + 0.5) shrink
    - 0.5) to every pixel, held at the ends."""
    places = np.clip((np.arange(pixels) + 0.5) / shrink - 0.5, 0.0, blocks - 1.0)
    lower = (
        np.minimum(np.floor(places).astype(int), blocks - 2)
        if blocks > 1
        else np.zeros(pixels, int)
    )
    upper_share = places - lower
    matrix = np.zeros((pixels, blocks), dtype=np.float32)
    matrix[np.arange(pixels), lower] = 1.0 - upper_share
    if blocks > 1:
        matrix[np.arange(pixels), lower + 1] = upper_share
    return matrix


def reference_peak(pupil: TelescopePupil, pixel_arcsec: float) -> float:
    """The light in the pixel of a star of light 1 (magnitude 0) at the middle wavelength with
    no seeing, centred on the pixel: the white of ``render_stars``."""
    middle = len(pupil.wavelengths_nm) // 2
    weights = np.zeros(len(pupil.wavelengths_nm))
    weights[middle] = 1.0
    centre = SkyStar("reference", 0.0, 0.0, 0.0, 0.0)
    return float(_light(pupil, [(centre, weights)], pixel_arcsec, 1, 1, None, 0)[0, 0, middle])


def seeing_peak(pupil: TelescopePupil, pixel_arcsec: float, seeing: Seeing) -> float:
    """The light in the middle pixel of a star of light 1 blurred by the seeing over a long
    exposure: a Gaussian whose width (FWHM) adds the seeing's and the Airy disc's in quadrature,
    at the middle wavelength."""
    middle_nm = pupil.wavelengths_nm[len(pupil.wavelengths_nm) // 2]
    airy_fwhm_arcsec = 1.03 * pupil.diffraction_arcsec(middle_nm)
    fwhm_arcsec = math.hypot(seeing_arcsec(seeing.pickering), airy_fwhm_arcsec)
    sigma_arcsec = fwhm_arcsec / (2.0 * math.sqrt(2.0 * math.log(2.0)))
    return math.erf(pixel_arcsec / (2.0 * math.sqrt(2.0) * sigma_arcsec)) ** 2


def _light(
    pupil: TelescopePupil,
    lit: list[tuple[SkyStar, np.ndarray]],
    pixel_arcsec: float,
    columns: int,
    rows: int,
    seeing: Seeing | None,
    frame: int,
) -> np.ndarray:
    """The light of the stars (each with its light at each wavelength) in each pixel, rows by
    columns by colour (see the module docstring)."""
    light = np.zeros((rows, columns, len(pupil.wavelengths_nm)))
    times_s = sub_exposure_times_s(frame) if seeing is not None else np.zeros(1)
    band = (1.0,) if seeing is not None else BAND
    working = _binned(pupil, _binning(pupil, seeing))
    # The sky angles of the pixels' centres (arcsec): x to the right, y up; rows go down.
    pixel_x = (np.arange(columns) - 0.5 * (columns - 1)) * pixel_arcsec
    pixel_y = -(np.arange(rows) - 0.5 * (rows - 1)) * pixel_arcsec
    shortest_nm = min(pupil.wavelengths_nm) * min(band)
    step_arcsec = SAMPLE_STEP * pupil.diffraction_arcsec(shortest_nm)
    fine = pixel_arcsec < step_arcsec
    if fine:
        sample_x = _samples_over(pixel_x, step_arcsec)
        sample_y = _samples_over(pixel_y, step_arcsec)
        sums = np.zeros((len(pupil.wavelengths_nm), sample_y.size, sample_x.size))
    share = 1.0 / (times_s.size * len(band))
    for time_s in times_s:
        for star, star_light in lit:
            path_nm = None
            if seeing is not None:
                angle = (star.x_arcsec, star.y_arcsec)
                path_nm = seeing.path_nm(working.x_mm, working.y_mm, time_s, angle)
            for channel, channel_light in enumerate(star_light):
                if channel_light == 0.0:
                    continue
                for factor in band:
                    wavelength_nm = factor * pupil.wavelengths_nm[channel]
                    pupil_field = working.field_at(channel, wavelength_nm, path_nm)
                    half_width = _window_half_width_arcsec(working, wavelength_nm, seeing)
                    weight = share * channel_light
                    if fine:
                        near_x = np.abs(sample_x - star.x_arcsec) <= half_width
                        near_y = np.abs(sample_y - star.y_arcsec) <= half_width
                        if not near_x.any() or not near_y.any():
                            continue
                        amplitude = _pattern_amplitude(
                            working,
                            pupil_field,
                            wavelength_nm * 1e-6,
                            (sample_x[near_x] - star.x_arcsec) / ARCSEC_PER_RADIAN,
                            (sample_y[near_y] - star.y_arcsec) / ARCSEC_PER_RADIAN,
                        )
                        sums[channel][np.ix_(near_y, near_x)] += weight * _density(
                            working, amplitude, wavelength_nm * 1e-6
                        )
                    else:
                        _add_coarse(
                            light[:, :, channel],
                            working,
                            pupil_field,
                            wavelength_nm * 1e-6,
                            star,
                            weight,
                            pixel_arcsec,
                            pixel_x,
                            pixel_y,
                            half_width,
                        )
    if fine:
        # Per unit solid angle at the samples, to light in the pixels.
        along_rows = _lanczos_matrix(sample_y, pixel_y)
        along_columns = _lanczos_matrix(sample_x, pixel_x)
        pixel_sr = (pixel_arcsec / ARCSEC_PER_RADIAN) ** 2
        for channel, channel_sums in enumerate(sums):
            at_pixels = along_rows @ channel_sums @ along_columns.T
            light[:, :, channel] = np.maximum(at_pixels, 0.0) * pixel_sr
    return light


def _add_coarse(
    channel_light: np.ndarray,
    pupil: TelescopePupil,
    pupil_field: np.ndarray,
    wavelength_mm: float,
    star: SkyStar,
    weight: float,
    pixel_arcsec: float,
    pixel_x: np.ndarray,
    pixel_y: np.ndarray,
    half_width_arcsec: float,
) -> None:
    """Adds a star's light at one wavelength to coarse pixels (each wider than
    ``SAMPLE_STEP`` lambda / D): ``k`` sub-samples across each, summed."""
    near_x = np.flatnonzero(np.abs(pixel_x - star.x_arcsec) <= half_width_arcsec)
    near_y = np.flatnonzero(np.abs(pixel_y - star.y_arcsec) <= half_width_arcsec)
    if not near_x.size or not near_y.size:
        return
    pixel_rad = pixel_arcsec / ARCSEC_PER_RADIAN
    step_rad = SAMPLE_STEP * wavelength_mm / pupil.entrance_pupil_mm
    sub_samples = min(LARGEST_SUB_SAMPLES, max(1, math.ceil(pixel_rad / step_rad)))
    within = ((np.arange(sub_samples) + 0.5) / sub_samples - 0.5) * pixel_rad
    across = (
        (pixel_x[near_x] - star.x_arcsec)[:, None] / ARCSEC_PER_RADIAN + within[None, :]
    ).ravel()
    up = ((pixel_y[near_y] - star.y_arcsec)[:, None] / ARCSEC_PER_RADIAN - within[None, :]).ravel()
    amplitude = _pattern_amplitude(pupil, pupil_field, wavelength_mm, across, up)
    sub_light = _density(pupil, amplitude, wavelength_mm) * (pixel_rad / sub_samples) ** 2
    shape = (near_y.size, sub_samples, near_x.size, sub_samples)
    channel_light[np.ix_(near_y, near_x)] += weight * sub_light.reshape(shape).sum(axis=(1, 3))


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


def _samples_over(places: np.ndarray, step: float) -> np.ndarray:
    """Even samples ``step`` apart, on a grid through 0, reaching ``LANCZOS_LOBES`` steps
    beyond ``places`` either side."""
    first = math.floor(places.min() / step) - LANCZOS_LOBES
    last = math.ceil(places.max() / step) + LANCZOS_LOBES
    return np.arange(first, last + 1) * step


def _lanczos_matrix(samples: np.ndarray, places: np.ndarray) -> np.ndarray:
    """The matrix that takes values at the even ``samples`` to their Lanczos interpolation
    (``LANCZOS_LOBES`` lobes) at ``places``, which lie at least that many steps inside."""
    step = samples[1] - samples[0] if samples.size > 1 else 1.0
    distance = (places[:, None] - samples[None, :]) / step
    lobes = LANCZOS_LOBES
    kernel = np.where(np.abs(distance) < lobes, np.sinc(distance) * np.sinc(distance / lobes), 0.0)
    return kernel / kernel.sum(axis=1, keepdims=True)  # its weights add up to 1


def _pattern_amplitude(
    pupil: TelescopePupil,
    pupil_field: np.ndarray,
    wavelength_mm: float,
    angle_x_rad: np.ndarray,
    angle_y_rad: np.ndarray,
) -> np.ndarray:
    """The far field of the pupil field (rows: ``angle_y_rad`` up, columns: ``angle_x_rad``),
    as a matrix Fourier transform."""
    along_x = np.exp(-2j * math.pi * np.outer(angle_x_rad, pupil.x_mm) / wavelength_mm)
    along_y = np.exp(-2j * math.pi * np.outer(angle_y_rad, pupil.y_mm) / wavelength_mm)
    return along_y @ pupil_field @ along_x.T


def _density(pupil: TelescopePupil, amplitude: np.ndarray, wavelength_mm: float) -> np.ndarray:
    """The light per steradian of a far field's amplitude: |A|^2 times the pupil cell's area
    over lambda^2 conserves the light (Parseval: it integrates to the sum of |field|^2, the
    light through)."""
    cell_mm2 = pupil.spacing_mm * float(pupil.y_mm[1] - pupil.y_mm[0])
    return np.abs(amplitude) ** 2 * cell_mm2 / wavelength_mm**2


def _binning(pupil: TelescopePupil, seeing: Seeing | None) -> int:
    """2 if the pupil may be binned 2 x 2 for this seeing (r0 at the bluest wavelength still
    spans ``POINTS_PER_R0`` binned points), else 1. Never without seeing: the design's own
    pattern keeps its full grid."""
    if seeing is None:
        return 1
    r0_mm = seeing.r0_mm * (min(pupil.wavelengths_nm) / 550.0) ** 1.2
    return 2 if 2.0 * pupil.spacing_mm * POINTS_PER_R0 <= r0_mm else 1


def _binned(pupil: TelescopePupil, factor: int) -> TelescopePupil:
    """The pupil with its grid binned ``factor`` x ``factor``: the points' places averaged, the
    error averaged with the light as weight, and the amplitude summed over a bin and divided by
    ``factor``, which keeps the sum of its squares times the cell's area, and so the light."""
    if factor == 1:
        return pupil
    rows, columns = pupil.amplitudes[0].shape
    padded_rows, padded_columns = -(-rows // factor) * factor, -(-columns // factor) * factor
    step_x, step_y = pupil.spacing_mm, float(pupil.y_mm[1] - pupil.y_mm[0])
    x_mm = pupil.x_mm[0] + step_x * np.arange(padded_columns)
    y_mm = pupil.y_mm[0] + step_y * np.arange(padded_rows)

    def binned_sum(values: np.ndarray) -> np.ndarray:
        padded = np.zeros((padded_rows, padded_columns))
        padded[:rows, :columns] = values
        shape = (padded_rows // factor, factor, padded_columns // factor, factor)
        return padded.reshape(shape).sum(axis=(1, 3))

    amplitudes, errors = [], []
    for amplitude, error in zip(pupil.amplitudes, pupil.errors_waves):
        power = binned_sum(amplitude**2)
        weighted_error = binned_sum(error * amplitude**2)
        with np.errstate(invalid="ignore", divide="ignore"):
            errors.append(np.where(power > 0.0, weighted_error / power, 0.0))
        amplitudes.append(binned_sum(amplitude) / factor)
    return replace(
        pupil,
        x_mm=x_mm.reshape(-1, factor).mean(axis=1),
        y_mm=y_mm.reshape(-1, factor).mean(axis=1),
        amplitudes=amplitudes,
        errors_waves=errors,
    )
