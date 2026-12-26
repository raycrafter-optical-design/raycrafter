"""How much light a glass face reflects at a ray's own angle of incidence (#540).

``transmission`` takes every face at normal incidence, along a field's central ray. A wide cone
of light (a light guide of NA 0.59 into a condenser, the light a microscope objective sends on)
meets the faces at 30 to 50 degrees, where they reflect more. This module gives the share a face
reflects at any angle, for unpolarised light: the mean of the s and p polarisations at that face.

What is known differs from face to face, so each has one of four models:

- ``FRESNEL``: bare glass, a cemented face, a face against a medium. Fresnel's equations, exact.
- ``FILM``: one thin layer of a known index and thickness (single-layer magnesium fluoride). The
  characteristic matrix of the layer at the angle (``stack_reflectance_at``), exact for the
  layer assumed.
- ``HELD``: a reflectance someone stated for the face as it is used (the user's fixed value, a
  dichroic's coating for its own tilt). The same at every angle.
- ``BROADBAND``: a maker's multi-layer coating. Only its reflectance at normal incidence is
  published, as a limit on the average over a band; the layers are not. How it does at an angle
  is therefore **not known**, and is given as three values (``ASSUMED``, ``LEAST``, ``MOST``):

  - ``ASSUMED``: the published value plus the rise with angle of a reference design, the
    classic three layers (a quarter wave of magnesium fluoride, a half wave of zirconia, a
    quarter wave of alumina, on crown glass), averaged over the coating's band and scaled by
    ``RISE_SCALE`` to agree with what makers publish at an angle (``reference_rise``);
  - ``LEAST`` and ``MOST``: the published value plus ``LEAST_RISE_FACTOR`` and
    ``MOST_RISE_FACTOR`` times that rise: half and twice as much.

  None is more than the bare face reflects at that angle.

  **What this rests on.** Thorlabs publishes four broadband coatings at 0 to 45 degrees (-C6,
  -C7, -C11, -C13; the polarisation is not stated, and is taken to be none). Averaged over
  their bands they rise by 0.11 to 0.20 points at 30 degrees and 0.72 to 0.97 at 45, where the
  unscaled reference design rises by 0.06 to 0.09 and 0.62 to 0.69: ``RISE_SCALE`` is the mean
  ratio at 45 degrees. **Beyond 45 degrees nothing is published**: there the rise is worked out,
  not measured. As a check, 52 coatings of 3 to 8 layers of common materials were
  optimised for normal incidence on crown glass (350 to 700 and 650 to 1050 nm). Their band averages
  rise by 3.8 to 6.7 points at 60 degrees and 6.5 to 10.0 at 65, where 4.7 to 4.8 and 8.1 to
  8.4 are assumed; all are within ``LEAST`` to ``MOST`` there (at 45 degrees the worst rises by 1.9
  points, where ``MOST`` allows 1.6)
  (``tests/test_unit/test_face_reflection.py`` holds the published numbers and some of these
  designs). All of this is for the average over a coating's band. At one wavelength a coating
  can do better or worse, worse mostly near the long-wave end: at 45 degrees -C7 reflects 3.1 %
  at 700 nm, where ``MOST`` is 2.0 %.

In every model the value at normal incidence is exactly what ``transmission`` has for the
face, so a beam near the axis loses what it did. Light is taken to be unpolarised at every
face: that one face polarises it a little for the next is left out. Keeping s and p apart,
a point's light in a 40-degree cone through four bare faces is 0.35 points more than is given
here (0.15 at 30 degrees, 0.02 at 20), and less through coated ones. Total internal reflection
is 1 here, but the trace stops such a ray itself.

Everything works on arrays of rays at once. It has no Qt code.
"""

from __future__ import annotations

import functools
from dataclasses import dataclass

import numpy as np

FRESNEL, FILM, HELD, BROADBAND = "Fresnel", "single layer", "held", "broadband coating"
# The three values of a face's reflectance, in this order along the first axis
ASSUMED, LEAST, MOST = 0, 1, 2
VARIANTS = 3

# The reference design (see the module's description): indices of the layers from the air to
# the glass, their optical thicknesses in waves at the middle of the band, and the glass.
REFERENCE_LAYER_INDICES = (1.38, 2.05, 1.63)
REFERENCE_LAYER_WAVES = (0.25, 0.5, 0.25)
REFERENCE_GLASS_INDEX = 1.52
# What makers publish at 45 degrees over the reference design's rise there (mean of four)
RISE_SCALE = 1.25
# ``LEAST`` and ``MOST`` take this many times the assumed rise with angle
LEAST_RISE_FACTOR = 0.5
MOST_RISE_FACTOR = 2.0
# The reference rise is worked out once at this many angles (even steps in the squared sine of
# the angle in air) and wavelengths across the band, and read off between them
_RISE_ANGLES = 181
_RISE_WAVELENGTHS = 41
_SMALLEST_COSINE = 1.0e-6  # at grazing incidence the p admittance would divide by nought


@dataclass(frozen=True)
class Face:
    """One glass face of a design, and what is known about its reflection.

    Attributes
    ----------
    surface_number : int
        Its number in the design's optical system (``OpticalState.surface_range``).
    element_index : int
        The element it belongs to.
    index_before, index_after : float
        The refractive indices on the side the light comes from and on the far side, at the
        wavelength the face was made for.
    wavelength_nm : float
        That wavelength.
    normal_reflectance : float
        The share reflected at normal incidence, as ``transmission`` has it.
    model : str
        ``FRESNEL``, ``FILM``, ``HELD`` or ``BROADBAND``.
    film_index, film_thickness_nm : float
        Of the single layer, for ``FILM``.
    band_nm : tuple of (float, float) or None
        The band the published value is an average over, for ``BROADBAND``.
    """

    surface_number: int
    element_index: int
    index_before: float
    index_after: float
    wavelength_nm: float
    normal_reflectance: float
    model: str = FRESNEL
    film_index: float = 1.0
    film_thickness_nm: float = 0.0
    band_nm: tuple[float, float] | None = None


def incidence_cosines(
    index_before: float,
    index_after: float,
    direction_before: np.ndarray,
    direction_after: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """The cosines of the angles a refracted ray makes with the face's normal, before and
    after it, from its two directions alone.

    Snell's law in vectors says that ``index_after * after - index_before * before`` lies along
    the normal where the ray met the face, whatever the face's shape, tilt or place. So the
    angle of incidence needs no knowledge of the surface.

    Parameters
    ----------
    index_before, index_after : float
        The refractive indices on the two sides.
    direction_before, direction_after : numpy.ndarray
        The rays' direction cosines, shape (3, rays), in any one frame.

    Returns
    -------
    tuple of numpy.ndarray
        ``(cos_before, cos_after)``, each from 0 to 1. Both are 1 for a ray that is not bent
        and whose normal therefore cannot be told (equal indices), and NaN for a ray with no
        direction (one the trace has stopped).
    """
    before = np.asarray(direction_before, dtype=float)
    after = np.asarray(direction_after, dtype=float)
    along_normal = index_after * after - index_before * before
    length = np.sqrt(np.sum(along_normal**2, axis=0))
    with np.errstate(invalid="ignore", divide="ignore"):
        cos_before = np.abs(np.sum(before * along_normal, axis=0)) / length
        cos_after = np.abs(np.sum(after * along_normal, axis=0)) / length
    unbent = length == 0.0
    return (
        np.where(unbent, 1.0, np.clip(cos_before, 0.0, 1.0)),
        np.where(unbent, 1.0, np.clip(cos_after, 0.0, 1.0)),
    )


def polarised_fresnel_at(
    index_before: float | np.ndarray, index_after: float | np.ndarray, cos_before: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """The shares of s- and of p-polarised light a bare face reflects (Fresnel's equations).

    Parameters
    ----------
    index_before, index_after : float or numpy.ndarray
        The refractive indices on the side the light comes from and on the far side.
    cos_before : numpy.ndarray
        The cosine of the angle of incidence.

    Returns
    -------
    tuple of numpy.ndarray
        ``(s, p)``; both 1 where there is no refracted ray (total internal reflection).
    """
    cos_before = np.asarray(cos_before, dtype=float)
    sin_after_squared = (index_before / index_after) ** 2 * (1.0 - cos_before**2)
    cos_after = np.sqrt(np.clip(1.0 - sin_after_squared, 0.0, 1.0))
    with np.errstate(invalid="ignore", divide="ignore"):
        s = (
            (index_before * cos_before - index_after * cos_after)
            / (index_before * cos_before + index_after * cos_after)
        ) ** 2
        p = (
            (index_after * cos_before - index_before * cos_after)
            / (index_after * cos_before + index_before * cos_after)
        ) ** 2
    total = sin_after_squared >= 1.0
    # At grazing incidence both are 0 / 0 in the limit of all the light reflected
    s = np.where(total | ~np.isfinite(s), 1.0, s)
    p = np.where(total | ~np.isfinite(p), 1.0, p)
    return np.where(np.isnan(cos_before), np.nan, s), np.where(np.isnan(cos_before), np.nan, p)


def fresnel_reflectance_at(
    index_before: float | np.ndarray, index_after: float | np.ndarray, cos_before: np.ndarray
) -> np.ndarray:
    """The share of unpolarised light a bare face reflects at an angle: the mean of
    ``polarised_fresnel_at``."""
    s, p = polarised_fresnel_at(index_before, index_after, cos_before)
    return 0.5 * (s + p)


def stack_reflectance_at(
    index_before: float,
    layer_indices: tuple[float, ...],
    layer_thicknesses_nm: tuple[float, ...],
    index_after: float,
    wavelength_nm: float | np.ndarray,
    cos_before: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """The shares of s- and of p-polarised light reflected by a face with thin layers on it
    that do not absorb, at an angle.

    Each layer has a characteristic matrix; their product, with the admittances of the media
    on the two sides, gives the amplitude reflected (Macleod, "Thin-Film Optical Filters",
    chapter 2). At an angle a layer's phase thickness shrinks with the cosine of the angle in
    it, and its admittance is its index times that cosine for s, over it for p.

    Parameters
    ----------
    index_before, index_after : float
        The refractive indices on the side the light comes from and on the far side.
    layer_indices, layer_thicknesses_nm : tuple of float
        The layers, in the order the light meets them: index and physical thickness.
    wavelength_nm : float or numpy.ndarray
        Broadcast against ``cos_before``.
    cos_before : numpy.ndarray
        The cosine of the angle of incidence, in the medium the light comes from.

    Returns
    -------
    tuple of numpy.ndarray
        ``(s, p)``, of the broadcast shape; 1 where the light is totally reflected.
    """
    cos_before = np.clip(np.asarray(cos_before, dtype=float), _SMALLEST_COSINE, 1.0)
    wavelength_nm = np.asarray(wavelength_nm, dtype=float)
    # Snell: index times the sine of the angle is the same in every medium
    transverse_squared = index_before**2 * (1.0 - cos_before**2)

    def cosine_in(index: float) -> np.ndarray:
        """The cosine of the angle in a medium; imaginary where the wave is evanescent."""
        return np.sqrt(1.0 - transverse_squared / index**2 + 0.0j)

    reflectances = []
    for is_p in (False, True):

        def admittance(index: float) -> np.ndarray:
            cosine = cosine_in(index)
            return index / cosine if is_p else index * cosine  # noqa: B023 (used at once)

        # The field at the front of the stack, from that behind it: (B, C) = M (1, admittance)
        shape = np.broadcast(cos_before, wavelength_nm).shape
        electric = np.ones(shape, dtype=complex)
        magnetic = admittance(index_after) * np.ones(shape, dtype=complex)
        for index, thickness_nm in zip(reversed(layer_indices), reversed(layer_thicknesses_nm)):
            phase = 2.0 * np.pi * index * thickness_nm * cosine_in(index) / wavelength_nm
            layer_admittance = admittance(index)
            electric, magnetic = (
                np.cos(phase) * electric + 1.0j * np.sin(phase) / layer_admittance * magnetic,
                1.0j * layer_admittance * np.sin(phase) * electric + np.cos(phase) * magnetic,
            )
        front = admittance(index_before)
        amplitude = (front * electric - magnetic) / (front * electric + magnetic)
        reflectances.append(np.abs(amplitude) ** 2)
    return reflectances[0], reflectances[1]


def film_reflectance_at(
    index_before: float,
    film_index: float,
    film_thickness_nm: float,
    index_after: float,
    wavelength_nm: float,
    cos_before: np.ndarray,
) -> np.ndarray:
    """The share of unpolarised light reflected at an angle by a face with one thin layer on
    its glass, met from either side."""
    s, p = stack_reflectance_at(
        index_before, (film_index,), (film_thickness_nm,), index_after, wavelength_nm, cos_before
    )
    return np.where(np.isnan(cos_before), np.nan, 0.5 * (s + p))


@functools.cache
def _reference_curve(band_nm: tuple[float, float]) -> tuple[np.ndarray, np.ndarray]:
    """The reference design's reflectance of unpolarised light, averaged over a band, against
    the squared sine of the angle in air: ``(sine_squared, reflectance)``."""
    centre_nm = float(np.sqrt(band_nm[0] * band_nm[1]))
    thicknesses_nm = tuple(
        waves * centre_nm / index
        for waves, index in zip(REFERENCE_LAYER_WAVES, REFERENCE_LAYER_INDICES)
    )
    sine_squared = np.linspace(0.0, 1.0, _RISE_ANGLES)
    wavelengths_nm = np.linspace(band_nm[0], band_nm[1], _RISE_WAVELENGTHS)[:, None]
    s, p = stack_reflectance_at(
        1.0,
        REFERENCE_LAYER_INDICES,
        thicknesses_nm,
        REFERENCE_GLASS_INDEX,
        wavelengths_nm,
        np.sqrt(1.0 - sine_squared)[None, :],
    )
    return sine_squared, np.mean(0.5 * (s + p), axis=0)


def reference_rise(band_nm: tuple[float, float], cos_in_air: np.ndarray) -> np.ndarray:
    """By how much a broadband coating is assumed to reflect more at an angle in air than at
    normal incidence (as a share, never less than 0): the reference design's rise, averaged
    over the band, times ``RISE_SCALE``."""
    sine_squared, reflectance = _reference_curve((float(band_nm[0]), float(band_nm[1])))
    cos_in_air = np.asarray(cos_in_air, dtype=float)
    rise = np.interp(1.0 - cos_in_air**2, sine_squared, reflectance) - reflectance[0]
    # Over a wide band the design reflects a little less at 10 to 20 degrees than head-on, as
    # its band moves to shorter wavelengths. The published curves do not, so no gain is taken.
    return RISE_SCALE * np.maximum(rise, 0.0)


def face_reflectance(face: Face, cos_before: np.ndarray, cos_after: np.ndarray) -> np.ndarray:
    """The share of unpolarised light a face reflects, for rays at these angles.

    Parameters
    ----------
    face : Face
    cos_before, cos_after : numpy.ndarray
        The cosines of each ray's angle to the normal on the two sides
        (``incidence_cosines``).

    Returns
    -------
    numpy.ndarray
        Shape (``VARIANTS``, rays): the ``ASSUMED``, ``LEAST`` and ``MOST`` values, which differ
        only for a ``BROADBAND`` face. NaN for a ray with no direction.
    """
    cos_before = np.asarray(cos_before, dtype=float)
    if face.model == HELD:
        one = np.where(np.isnan(cos_before), np.nan, face.normal_reflectance)
        return np.broadcast_to(one, (VARIANTS, *one.shape))
    bare = fresnel_reflectance_at(face.index_before, face.index_after, cos_before)
    if face.model == FRESNEL:
        return np.broadcast_to(bare, (VARIANTS, *bare.shape))
    if face.model == FILM:
        film = film_reflectance_at(
            face.index_before,
            face.film_index,
            face.film_thickness_nm,
            face.index_after,
            face.wavelength_nm,
            cos_before,
        )
        at_normal = film_reflectance_at(
            face.index_before,
            face.film_index,
            face.film_thickness_nm,
            face.index_after,
            face.wavelength_nm,
            np.ones(1),
        )[0]
        # The layer's own rise on what ``transmission`` has at normal incidence: the same thing
        # for a layer worked out there, and a maker's limit for a single layer otherwise
        one = np.clip(face.normal_reflectance + film - at_normal, 0.0, 1.0)
        return np.broadcast_to(one, (VARIANTS, *one.shape))
    assert face.model == BROADBAND and face.band_nm is not None
    # The coating is on the glass's face against air, whichever way the light crosses it
    cos_in_air = cos_before if face.index_before <= face.index_after else cos_after
    rise = reference_rise(face.band_nm, cos_in_air)
    published = face.normal_reflectance
    ceiling = np.maximum(bare, published)  # a coated face is not taken to be worse than a bare one
    values = np.array(
        [
            np.minimum(published + rise, ceiling),
            np.minimum(published + LEAST_RISE_FACTOR * rise, ceiling),
            np.minimum(published + MOST_RISE_FACTOR * rise, ceiling),
        ]
    )
    return np.where(np.isnan(cos_before), np.nan, np.clip(values, 0.0, 1.0))
