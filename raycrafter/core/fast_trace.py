"""A fast judgement of many lens combinations at once, in numpy (#593).

A search over catalogue lenses looks at millions of combinations, far too many for RayCrafter's
analyses, which take a tenth of a second or more each. This module judges thousands of
combinations per second, all with the same number of lenses, as arrays:

- ``third_order``: the third-order (Seidel) aberrations summed over the REAL surfaces at the REAL
  gaps, with the paraxial colour, as an RMS wavefront error. It ranks combinations almost as real
  rays do (rank correlation 0.99 for tube lenses), a few million a minute. A share worked out
  once per lens and then added fails, and so does leaving out the colour (measured, #593).
- ``trace``: real rays, the RMS wavefront error of each field and wavelength at the best common
  flat image plane. Some ten thousand combinations a second.

Both give ``merit``: the RMS, over the fields and the wavelengths, of the RMS wavefront error in
waves, piston and tilt taken out, with ONE flat image plane for all of them. With
``Light.colours_together`` one tilt is taken out per field for all wavelengths, so that lateral
colour counts; without it, one per field and wavelength (colours used one at a time). With
``Light.own_focus`` the image plane is set anew for each wavelength (#636).

The light is a collimated beam through a pupil (a stop in air) in front of the first lens, as
the back aperture of an objective or a scan mirror. Lenses are centred spheres
(``oriented_lenses.OrientedLenses``). This is a ranking tool: every design a search returns is
checked with RayCrafter's own analyses. It has no Qt code.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from raycrafter.core.oriented_lenses import MAX_SURFACES, OrientedLenses
from raycrafter.core.search_pupil import SearchPupil, search_pupil

CHIEF = -1  # the chief ray's place

RELATIVE_FIELDS = (0.0, 0.5, 0.75, 1.0)
NO_RESULT = 99.0  # the merit of a combination whose rays miss a surface


@dataclass(frozen=True)
class Light:
    """The light a combination is judged with.

    Attributes
    ----------
    semi_diameter_mm : float
        Half the lit diameter at the pupil (``search_pupil.lit_width_mm``).
    field_deg : float
        The largest angle of the beam to the axis.
    wavelengths_nm : tuple of float
        Shortest first. The middle one is the reference (focal length, third-order sums).
    colours_together : bool
        True if the wavelengths form one image, so that lateral colour counts.
    relative_fields : tuple of float
        The field angles that are judged, as shares of ``field_deg``.
    fill_factor : float or None
        Of a Gaussian beam: its 1/e^2 width over the lit width. None: evenly lit.
    own_focus : bool
        True if the focus is set again for each wavelength, as where one is used at a time; False
        for one focus for all of them.
    flat_field : bool
        True if all the angles are judged on one flat plane; False if each is at its own best focus,
        so that field curvature does not count as blur (``core.own_focus``, #646).
    """

    semi_diameter_mm: float
    field_deg: float
    wavelengths_nm: tuple[float, ...]
    colours_together: bool = True
    relative_fields: tuple[float, ...] = RELATIVE_FIELDS
    fill_factor: float | None = None
    own_focus: bool = False
    flat_field: bool = True

    @property
    def pupil(self) -> SearchPupil:
        """The rays it is judged by, and their weights."""
        return search_pupil(self.fill_factor)

    @property
    def beam_mm(self) -> float:
        """The beam's diameter: at 1/e^2 for a Gaussian one, its whole width in even light."""
        share = 1.0 if self.fill_factor is None else self.fill_factor
        return 2.0 * self.semi_diameter_mm * share

    @property
    def reference(self) -> int:
        """The index of the reference wavelength: the middle one."""
        return len(self.wavelengths_nm) // 2

    @property
    def wavelengths_mm(self) -> np.ndarray:
        return np.asarray(self.wavelengths_nm, dtype=float) * 1e-6

    def start(self, pupil_distance_mm: np.ndarray) -> tuple[np.ndarray, ...]:
        """Where the rays start: x, y, z (from the first vertex), the three direction cosines and
        the optical path, each [n, fields, wavelengths, rays]."""
        angles = np.deg2rad(self.field_deg * np.asarray(self.relative_fields))
        count = len(pupil_distance_mm)
        shape = (count, len(angles), len(self.wavelengths_nm), len(self.pupil.x))
        direction_x = np.zeros(shape)
        direction_y = np.broadcast_to(np.sin(angles)[None, :, None, None], shape).copy()
        direction_z = np.broadcast_to(np.cos(angles)[None, :, None, None], shape).copy()
        x = np.broadcast_to(self.semi_diameter_mm * self.pupil.x, shape).copy()
        y = np.broadcast_to(self.semi_diameter_mm * self.pupil.y, shape).copy()
        # z from the vertex of the surface that comes next; the rays start in the pupil plane
        z = np.broadcast_to(-pupil_distance_mm[:, None, None, None], shape).copy()
        path = y * direction_y  # a plane wave leaning by the field angle, at the pupil plane
        return x, y, z, direction_x, direction_y, direction_z, path

    def paraxial_start(self, pupil_distance_mm: np.ndarray) -> tuple[np.ndarray, ...]:
        """At the first vertex, each [n]: the height and slope of the marginal ray, and those of the
        chief ray of the full field."""
        tan_field = np.tan(np.deg2rad(self.field_deg))
        count = len(pupil_distance_mm)
        return (
            np.full(count, float(self.semi_diameter_mm)),
            np.zeros(count),
            pupil_distance_mm * tan_field,
            np.full(count, tan_field),
        )


@dataclass(frozen=True)
class PointLight(Light):
    """The light of points of an object at a finite distance (#618), as the bench launches it
    (``field_launch.launch_from_point``): from each point to a disc in the plane of the first vertex,
    centred on the axis and filled evenly in height, as wide as the cone from the object's centre.

    What ``Light`` and the functions here call the pupil's distance is the object's, which may
    differ between combinations. ``semi_diameter_mm`` and ``field_deg`` are not used in the tracing.

    Attributes
    ----------
    numerical_aperture : float
        Of the light from the object's centre, in air.
    object_half_mm : float
        From the axis to the object's edge.
    """

    numerical_aperture: float = 0.1
    object_half_mm: float = 0.0

    @property
    def slope(self) -> float:
        """The tangent of half the angle of the cone from the object's centre."""
        return float(np.tan(np.arcsin(self.numerical_aperture)))

    def start(self, pupil_distance_mm: np.ndarray) -> tuple[np.ndarray, ...]:
        """As ``Light.start``: the rays where they cross the plane of the first vertex. The points are
        below the axis, so that their light goes up, as that of ``Light``'s fields."""
        heights = -self.object_half_mm * np.asarray(self.relative_fields)
        count = len(pupil_distance_mm)
        shape = (count, len(heights), len(self.wavelengths_nm), len(self.pupil.x))
        distance = pupil_distance_mm[:, None, None, None]
        x = np.broadcast_to(self.slope * distance * self.pupil.x, shape).copy()
        y = np.broadcast_to(self.slope * distance * self.pupil.y, shape).copy()
        rise = y - heights[None, :, None, None]
        path = np.sqrt(x * x + rise * rise + distance * distance)
        return x, y, np.zeros(shape), x / path, rise / path, distance / path, path

    def paraxial_start(self, pupil_distance_mm: np.ndarray) -> tuple[np.ndarray, ...]:
        """As ``Light.paraxial_start``."""
        count = len(pupil_distance_mm)
        return (
            self.slope * pupil_distance_mm,
            np.full(count, self.slope),
            np.zeros(count),
            self.object_half_mm / pupil_distance_mm,
        )


@dataclass
class Traced:
    """What real rays say of each combination.

    Attributes
    ----------
    rms_waves : ndarray [n, fields, wavelengths]
        The RMS wavefront error at the common image plane; ``NO_RESULT`` where rays are lost.
    focus_mm : ndarray [n]
        That image plane, behind the last vertex.
    rim_use : ndarray [n]
        The widest the light gets at any surface, as a share of the clear radius there:
        above 1, light is at a rim.
    height_mm : ndarray [n, fields, wavelengths]
        How far from the axis each beam's chief ray lands on the common image plane.
    slope : ndarray [n, fields, wavelengths]
        The sine of the angle to the axis at which each beam's chief ray arrives there
        (0: square to the image, telecentric).
    focus_linear, focus_square : ndarray [n, fields, wavelengths]
        What another image plane does: ``shift`` mm further back the squared RMS wavefront
        error is ``rms_waves**2 + 2 * focus_linear * shift + focus_square * shift**2``.
    """

    rms_waves: np.ndarray
    focus_mm: np.ndarray
    rim_use: np.ndarray
    height_mm: np.ndarray
    slope: np.ndarray
    focus_linear: np.ndarray
    focus_square: np.ndarray

    @property
    def merit(self) -> np.ndarray:
        """The RMS of ``rms_waves`` over fields and wavelengths."""
        return merit_of(self.rms_waves)


@dataclass
class Sums:
    """What the third-order sums say of each combination.

    Attributes
    ----------
    merit : ndarray [n]
        As ``Traced.merit``, to third order.
    rim_use : ndarray [n]
        As ``Traced.rim_use``, from the paraxial marginal and chief rays.
    spherical_sizes_waves : ndarray [n]
        The SIZES of the surfaces' spherical aberration added up (as wavefront error at the rim
        of the pupil, in waves). A design whose surfaces cancel large amounts has a small
        ``merit`` and a large value here, and tends to be hard to build.
    """

    merit: np.ndarray
    rim_use: np.ndarray
    spherical_sizes_waves: np.ndarray


def merit_of(rms_waves: np.ndarray) -> np.ndarray:
    """The RMS over fields and wavelengths of RMS wavefront errors [n, fields, wavelengths]."""
    return np.sqrt((rms_waves**2).mean(axis=(1, 2)))


def sag(curvature: np.ndarray, radius: np.ndarray) -> np.ndarray:
    """How far a spherical surface is from its vertex plane at a radius, along the axis."""
    inside = np.maximum(1e-9, 1.0 - (curvature * radius) ** 2)
    return curvature * radius * radius / (1.0 + np.sqrt(inside))


def smallest_gaps(
    lenses: OrientedLenses, front: np.ndarray, back: np.ndarray, clearance_mm: float
) -> np.ndarray:
    """The vertex gap between two lenses that leaves ``clearance_mm`` of air on the axis and at
    the rim of the narrower one."""
    radius = np.minimum(lenses.outer_radius[front], lenses.outer_radius[back])
    closer_at_rim = sag(lenses.back_curvature[front], radius) - sag(
        lenses.front_curvature[back], radius
    )
    return clearance_mm + np.maximum(0.0, closer_at_rim)


def multiply(second: np.ndarray, first: np.ndarray) -> np.ndarray:
    """The paraxial matrix (..., 4: A, B, C, D) of ``first`` followed by ``second``."""
    a1, b1, c1, d1 = np.moveaxis(first, -1, 0)
    a2, b2, c2, d2 = np.moveaxis(second, -1, 0)
    return np.stack(
        [a2 * a1 + b2 * c1, a2 * b1 + b2 * d1, c2 * a1 + d2 * c1, c2 * b1 + d2 * d1], axis=-1
    )


def with_gap(matrix: np.ndarray, gap_mm: np.ndarray) -> np.ndarray:
    """A paraxial matrix (..., 4) followed by a gap of air."""
    moved = matrix.copy()
    moved[..., 0] += gap_mm * matrix[..., 2]
    moved[..., 1] += gap_mm * matrix[..., 3]
    return moved


def front_matrix(
    lenses: OrientedLenses, combination: np.ndarray, gaps_mm: np.ndarray, wavelength: int
) -> np.ndarray:
    """The paraxial matrix [n, 4] of all lenses but the last, with the gaps between them."""
    return whole_matrix(lenses, combination[:, :-1], gaps_mm[:, :-1], wavelength)


def whole_matrix(
    lenses: OrientedLenses, combination: np.ndarray, gaps_mm: np.ndarray, wavelength: int
) -> np.ndarray:
    """The paraxial matrix [n, 4] of each combination, first vertex to last."""
    matrix = lenses.matrices[combination[:, 0], wavelength]
    for place in range(1, combination.shape[1]):
        matrix = multiply(
            lenses.matrices[combination[:, place], wavelength],
            with_gap(matrix, gaps_mm[:, place - 1]),
        )
    return matrix


def last_gap_for_focal_length(
    front: np.ndarray, last: np.ndarray, focal_length_mm: np.ndarray | float
) -> np.ndarray:
    """The gap between a front group and a last lens (matrices [n, 4]) that gives the whole a
    focal length; not finite where no gap does."""
    with np.errstate(all="ignore"):
        return ((-1.0 / focal_length_mm - last[..., 3] * front[..., 2]) / last[..., 2]) / front[
            ..., 2
        ] - front[..., 0] / front[..., 2]


def focal_and_back_focal_length(
    lenses: OrientedLenses, combination: np.ndarray, gaps_mm: np.ndarray, wavelength: int
) -> tuple[np.ndarray, np.ndarray]:
    """The focal length and the back focal length (last vertex to focus) of each combination."""
    matrix = whole_matrix(lenses, combination, gaps_mm, wavelength)
    with np.errstate(all="ignore"):
        return -1.0 / matrix[:, 2], -matrix[:, 0] / matrix[:, 2]


def _stack(lenses: OrientedLenses, combination: np.ndarray, gaps_mm: np.ndarray) -> tuple:
    """The surfaces of each combination in a row of slots: curvatures [n, s], thicknesses
    [n, s], indices [n, s, wavelengths] and clear radii [n, s]."""
    count = len(combination)
    curvatures = lenses.curvatures[combination].reshape(count, -1)
    thicknesses = lenses.thicknesses[combination].copy()
    thicknesses[:, :-1, -1] += gaps_mm  # a gap follows the last slot of the lens in front
    indices = lenses.indices[combination].reshape(count, -1, lenses.indices.shape[-1])
    clear = np.repeat(lenses.clear_radius[combination], MAX_SURFACES, axis=1)
    return curvatures, thicknesses.reshape(count, -1), indices, clear


def rms_at_common_focus(
    eikonal: np.ndarray, sine: np.ndarray, cosine: np.ndarray, light: Light
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """The RMS wavefront error [n, fields, wavelengths] in waves at the best common image plane,
    that plane's distance behind the last vertex, and ``Traced``'s ``focus_linear`` and
    ``focus_square``. Parameters as ``_at_common_focus``."""
    residual, focus_mm, cosine = _at_common_focus(eikonal, sine, cosine, light)
    weights = light.pupil.weights
    return (
        np.sqrt((residual * residual * weights).sum(axis=-1)),
        focus_mm,
        (residual * cosine * weights).sum(axis=-1),
        (cosine * cosine * weights).sum(axis=-1),
    )


def left_at_common_focus(
    eikonal: np.ndarray, sine: np.ndarray, cosine: np.ndarray, light: Light
) -> np.ndarray:
    """The wavefront error itself, in waves, by field, wavelength and ray, at that plane."""
    return _at_common_focus(eikonal, sine, cosine, light)[0]


def _at_common_focus(
    eikonal: np.ndarray, sine: np.ndarray, cosine: np.ndarray, light: Light
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """What is left of wavefronts at the best common image plane, in waves; that plane's distance
    behind the last vertex (with ``Light.own_focus`` that of the reference wavelength); and what
    1 mm of it does to each wavefront, tilt taken out.

    ``eikonal`` [n, fields, wavelengths, rays] is each ray's optical path to the last vertex
    plane less what a plane wave in its direction would add there; for light converging on a
    point it is a constant less the point's y times ``sine`` and its z times ``cosine`` (the
    ray's direction cosines). So taking out the part that goes as ``sine`` is taking out the
    tilt, and the part that goes as ``cosine`` gives the focus.
    """
    weights = light.pupil.weights
    wavelengths = light.wavelengths_mm[None, None, :, None]

    def centred(values: np.ndarray) -> np.ndarray:
        return values - (values * weights).sum(axis=-1, keepdims=True)

    eikonal = centred(eikonal) / wavelengths
    sine = centred(sine) / wavelengths
    cosine = centred(cosine) / wavelengths
    if light.colours_together:  # one image point for all wavelengths of a field

        def product(a: np.ndarray, b: np.ndarray) -> np.ndarray:
            return (a * b * weights).sum(axis=(-1, -2))[..., None, None]
    else:

        def product(a: np.ndarray, b: np.ndarray) -> np.ndarray:
            return (a * b * weights).sum(axis=-1)[..., None]

    tilt_size = product(sine, sine)
    eikonal = eikonal - product(eikonal, sine) / tilt_size * sine
    cosine = cosine - product(cosine, sine) / tilt_size * sine

    # The fields, wavelengths and rays that share an image plane
    shared = ((1, light.flat_field), (2, not light.own_focus), (3, True))
    judged_together = tuple(axis for axis, is_shared in shared if is_shared)

    def over_all(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        return (a * b * weights).sum(axis=judged_together, keepdims=True)

    focus_mm = -over_all(eikonal, cosine) / over_all(cosine, cosine)
    of_reference = focus_mm[:, 0, light.reference if light.own_focus else 0, 0]
    return eikonal + focus_mm * cosine, of_reference, cosine


def trace(
    lenses: OrientedLenses,
    combination: np.ndarray,
    gaps_mm: np.ndarray,
    pupil_distance_mm: np.ndarray | float,
    light: Light,
    chunk: int = 1500,
) -> Traced:
    """Real rays through each combination.

    Parameters
    ----------
    lenses : OrientedLenses
        The lenses, at ``light``'s wavelengths.
    combination : ndarray [n, k] of int
        The lenses of each combination, front to back.
    gaps_mm : ndarray [n, k - 1]
        The vertex gaps between them.
    pupil_distance_mm : ndarray [n] or float
        From the pupil to the first vertex.
    light : Light
        The beam, its field and wavelengths.
    chunk : int
        How many combinations are traced at a time (which bounds the memory).
    """
    total = len(combination)
    pupil_distance = np.broadcast_to(np.asarray(pupil_distance_mm, dtype=float), (total,))
    field_count, wavelength_count = len(light.relative_fields), len(light.wavelengths_nm)
    rms_parts, focus_parts, use_parts, height_parts, slope_parts = [], [], [], [], []
    linear_parts, square_parts = [], []
    for start in range(0, total, chunk):
        part = slice(start, start + chunk)
        rays = rays_through(lenses, combination[part], gaps_mm[part], pupil_distance[part], light)
        with np.errstate(all="ignore"):
            rms, focus_mm, linear, square = rms_at_common_focus(
                rays.eikonal, rays.direction_y, rays.direction_z, light
            )
            chief_slope = rays.direction_y[..., CHIEF].copy()  # else the whole array is kept
            to_image = focus_mm[:, None, None] - rays.z[..., CHIEF]
            height_parts.append(
                rays.y[..., CHIEF] + to_image * chief_slope / rays.direction_z[..., CHIEF]
            )
            slope_parts.append(chief_slope)
        rms_parts.append(rms)
        focus_parts.append(focus_mm)
        linear_parts.append(linear)
        square_parts.append(square)
        use_parts.append(rays.rim_use)
    nothing = np.zeros((0, field_count, wavelength_count))
    rms = np.concatenate(rms_parts) if rms_parts else nothing
    return Traced(
        np.where(np.isfinite(rms), rms, NO_RESULT),
        np.concatenate(focus_parts) if focus_parts else np.zeros(0),
        np.concatenate(use_parts) if use_parts else np.zeros(0),
        np.concatenate(height_parts) if height_parts else nothing,
        np.concatenate(slope_parts) if slope_parts else nothing,
        np.concatenate(linear_parts) if linear_parts else nothing,
        np.concatenate(square_parts) if square_parts else nothing,
    )


@dataclass
class Rays:
    """Rays behind the last surface of each combination, as arrays [n, fields, wavelengths, rays]
    (``Light.pupil``); not finite where a ray is lost.

    Attributes
    ----------
    x, y, z : ndarray
        Where each ray is, z from the last vertex plane.
    direction_x, direction_y, direction_z : ndarray
        Its direction cosines.
    path : ndarray
        Its optical path from the pupil, less that of the plane wave that enters it.
    rim_use : ndarray [n]
        As ``Traced.rim_use``; 9 where a ray is lost.
    """

    x: np.ndarray
    y: np.ndarray
    z: np.ndarray
    direction_x: np.ndarray
    direction_y: np.ndarray
    direction_z: np.ndarray
    path: np.ndarray
    rim_use: np.ndarray

    @property
    def eikonal(self) -> np.ndarray:
        """The path to the last vertex less what a plane wave in the ray's own direction adds."""
        return self.path - (
            self.direction_x * self.x + self.direction_y * self.y + self.direction_z * self.z
        )


def rays_through(
    lenses: OrientedLenses,
    combination: np.ndarray,
    gaps_mm: np.ndarray,
    pupil_distance_mm: np.ndarray,
    light: Light,
) -> Rays:
    """Real rays through each combination, all at once (the caller bounds how many). Parameters
    as ``trace``, with ``pupil_distance_mm`` an array [n]."""
    field_count, wavelength_count = len(light.relative_fields), len(light.wavelengths_nm)
    curvatures, thicknesses, indices, clear = _stack(lenses, combination, gaps_mm)
    count = len(curvatures)
    x, y, z, direction_x, direction_y, direction_z, path = light.start(pupil_distance_mm)
    index_before = np.ones((count, 1, wavelength_count, 1))
    widest = np.zeros((count, field_count))
    with np.errstate(all="ignore"):
        for slot in range(curvatures.shape[1]):
            curvature = curvatures[:, slot][:, None, None, None]
            index_after = indices[:, slot][:, None, :, None]
            thickness = thicknesses[:, slot][:, None, None, None]
            if not (
                np.any(curvatures[:, slot])
                or np.any(index_after != 1.0)
                or np.any(index_before != 1.0)
            ):  # an empty slot in every combination: only the distance counts
                z = z - thickness
                continue
            # To the vertex plane, then on to the sphere
            step = -z / direction_z
            x += step * direction_x
            y += step * direction_y
            path += index_before * step
            along = direction_z - curvature * (x * direction_x + y * direction_y)
            off_axis = curvature * (x * x + y * y)
            step = off_axis / (along + np.sqrt(along * along - curvature * off_axis))
            x += step * direction_x
            y += step * direction_y
            z = step * direction_z
            path += index_before * step
            radius = np.sqrt(x * x + y * y).max(axis=(2, 3))
            widest = np.maximum(widest, radius / clear[:, slot][:, None])
            # Refraction, with the surface normal (towards +z)
            normal_x, normal_y, normal_z = -curvature * x, -curvature * y, 1.0 - curvature * z
            cos_in = normal_x * direction_x + normal_y * direction_y + normal_z * direction_z
            ratio = index_before / index_after
            cos_out = np.sqrt(1.0 - ratio * ratio * (1.0 - cos_in * cos_in))
            bend = cos_out - ratio * cos_in
            direction_x = ratio * direction_x + bend * normal_x
            direction_y = ratio * direction_y + bend * normal_y
            direction_z = ratio * direction_z + bend * normal_z
            z = z - thickness
            index_before = index_after
    rim_use = np.where(np.isfinite(widest), widest, 9.0).max(axis=1)
    return Rays(x, y, z, direction_x, direction_y, direction_z, path, rim_use)


def third_order(
    lenses: OrientedLenses,
    combination: np.ndarray,
    gaps_mm: np.ndarray,
    pupil_distance_mm: np.ndarray | float,
    light: Light,
    chunk: int = 50_000,
) -> Sums:
    """The third-order aberrations and the paraxial colour of each combination, summed over its
    surfaces. Parameters as ``trace``."""
    total = len(combination)
    pupil_distance = np.broadcast_to(np.asarray(pupil_distance_mm, dtype=float), (total,))
    fields = np.asarray(light.relative_fields)
    wavelength_count, reference = len(light.wavelengths_nm), light.reference
    wavelengths = light.wavelengths_mm[None, None, :]
    covariance = light.pupil.shape_covariance
    merits, uses, sizes = [], [], []
    for start in range(0, total, chunk):
        part = slice(start, start + chunk)
        curvatures, thicknesses, indices, clear = _stack(lenses, combination[part], gaps_mm[part])
        count = len(curvatures)
        # The marginal ray (height, angle) and the chief ray, at each wavelength
        height, angle, chief_height, chief_angle = (
            np.repeat(each[:, None], wavelength_count, 1)
            for each in light.paraxial_start(pupil_distance[part])
        )
        invariant = (height * chief_angle - chief_height * angle)[:, reference]  # Lagrange's
        index_before = np.ones((count, wavelength_count))
        spherical, coma, astigmatism, petzval = (np.zeros(count) for _ in range(4))
        spherical_sizes = np.zeros(count)
        rim_use = np.zeros(count)
        with np.errstate(all="ignore"):
            for slot in range(curvatures.shape[1]):
                curvature = curvatures[:, slot, None]
                index_after = indices[:, slot]
                refracts = index_after - index_before
                incidence = (index_before * (angle + height * curvature))[:, reference]
                chief_incidence = (index_before * (chief_angle + chief_height * curvature))[
                    :, reference
                ]
                angle_after = (index_before * angle - refracts * curvature * height) / index_after
                chief_angle = (
                    index_before * chief_angle - refracts * curvature * chief_height
                ) / index_after
                change = -(height * (angle_after / index_after - angle / index_before))[
                    :, reference
                ]
                spherical += incidence * incidence * change
                spherical_sizes += np.abs(incidence * incidence * change)
                coma += incidence * chief_incidence * change
                astigmatism += chief_incidence * chief_incidence * change
                petzval -= (
                    invariant**2
                    * curvature[:, 0]
                    * (1.0 / index_after - 1.0 / index_before)[:, reference]
                )
                angle = angle_after
                reach = np.abs(height[:, reference]) + np.abs(chief_height[:, reference])
                rim_use = np.maximum(rim_use, reach / clear[:, slot])
                height = height + thicknesses[:, slot, None] * angle
                chief_height = chief_height + thicknesses[:, slot, None] * chief_angle
                index_before = index_after
            back_focus = -(height / angle)  # of each wavelength
            image_at = back_focus[:, reference : reference + 1]
            chief_at_image = chief_height + image_at * chief_angle
            # The wavefront of each field and wavelength as amounts of the five shapes
            wave = np.zeros((count, len(fields), wavelength_count, 5))
            relative = fields[None, :]
            wave[..., 0] = (-spherical / 8.0)[:, None, None]
            wave[..., 1] = -(coma[:, None] / 2.0 * relative)[:, :, None]
            wave[..., 2] = -(astigmatism[:, None] / 2.0 * relative**2)[:, :, None]
            wave[..., 3] = (
                -((astigmatism + petzval)[:, None] / 4.0 * relative**2)[:, :, None]
                + (-0.5 * angle**2 * (image_at - back_focus))[:, None, :]  # axial colour
            )
            lateral_colour = chief_at_image - chief_at_image[:, reference : reference + 1]
            wave[..., 4] = -(angle * lateral_colour)[:, None, :] * relative[:, :, None]
            wave /= wavelengths[..., None]
            tilt = np.zeros_like(wave)
            tilt[..., 4] = angle[:, None, :] / wavelengths
            defocus = np.zeros_like(wave)
            defocus[..., 3] = -0.5 * angle[:, None, :] ** 2 / wavelengths
            if light.colours_together:

                def product(a: np.ndarray, b: np.ndarray) -> np.ndarray:
                    summed = np.einsum("nfwi,ij,nfwj->nf", a, covariance, b, optimize=True)
                    return summed[..., None, None]
            else:

                def product(a: np.ndarray, b: np.ndarray) -> np.ndarray:
                    summed = np.einsum("nfwi,ij,nfwj->nfw", a, covariance, b, optimize=True)
                    return summed[..., None]

            wave = wave - product(wave, tilt) / product(tilt, tilt) * tilt

            def by_light(a: np.ndarray, b: np.ndarray) -> np.ndarray:
                return np.einsum("nfwi,ij,nfwj->nfw", a, covariance, b, optimize=True)

            slope, curve = by_light(wave, defocus), by_light(defocus, defocus)
            if light.flat_field:
                slope, curve = (each.sum(axis=1, keepdims=True) for each in (slope, curve))
            if not light.own_focus:
                slope, curve = (each.sum(axis=2, keepdims=True) for each in (slope, curve))
            wave = wave - (slope / curve)[..., None] * defocus
            total = by_light(wave, wave).sum(axis=(1, 2))
            merit = np.sqrt(total / (wavelength_count * len(fields)))
        merits.append(np.where(np.isfinite(merit), merit, NO_RESULT))
        uses.append(np.where(np.isfinite(rim_use), rim_use, 9.0))
        sizes.append(spherical_sizes / 8.0 / light.wavelengths_mm[reference])
    if not merits:
        return Sums(np.zeros(0), np.zeros(0), np.zeros(0))
    return Sums(np.concatenate(merits), np.concatenate(uses), np.concatenate(sizes))
