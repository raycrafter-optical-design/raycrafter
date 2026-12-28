"""The light at the focus that two-photon excitation happens in, as plane waves (#595).

``lights_at_focus`` traces fields to their own foci, and gives each as a ``FocusedLight``: the plane
waves, one for each point of the pupil, that add up to the light anywhere near the focus. The
docstring of ``two_photon``, which measures the spot, has the method.

It has no Qt code.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, replace

import numpy as np

from raycrafter.core import scanners
from raycrafter.core.beam_profile import ray_weights
from raycrafter.core.best_focus import best_focus_offset
from raycrafter.core.cut_pupil_quadrature import with_cut_quadrature
from raycrafter.core.cylinder_wavefront import MIN_FRESNEL_NUMBER
from raycrafter.core.cylinders import has_cylinders
from raycrafter.core.evaluation_plane import cut_off
from raycrafter.core.image_surface import image_sag_mm, image_shape
from raycrafter.core.polarisation import jones_at_the_end
from raycrafter.core.pupil_density import (
    SMALLEST_JACOBIAN_FRACTION,
    cosine_along_axis,
    cosine_jacobian,
    pupil_cell_area,
)
from raycrafter.core.pupil_quadrature import fitted_jacobian, polar_jacobian, polar_nodes
from raycrafter.core.pupil_wave import PupilWave
from raycrafter.core.state import AnyField, OpticalState, PlacedLens, bends_nothing
from raycrafter.core.stated_aperture import stated_lens_aperture
from raycrafter.core.wavefront import (
    FINE_PUPIL_SAMPLES,
    SWEEP_PUPIL_SAMPLES,
    trace_wavefronts,
    with_quadrature,
)
from raycrafter.core.windows import is_window

# The points of the pupil the waves come from: more than the Strehl ratio needs, as the sum over the
# volume goes to where the light is far out of focus.
PUPIL_RINGS = 20
PUPIL_SPOKES = 72
# The field is traced again to a plane at its focus where the image plane is further from it than
# this many depths of focus (n wavelength / NA^2).
REFOCUS_DEPTHS = 0.25
FOCUS_ATTEMPTS = 4  # traces to a plane ever nearer the focus
# The sum over points of the pupil is right only so far from the focus: out to R (in wavelengths over
# the NA) with 2 rings > pi R + this, and spokes > 2 pi R + this (the Bessel series of the phase
# across the pupil must have ended). Beyond, there is false light. Taken to these many at most.
PUPIL_POINTS_MARGIN = 20.0
MOST_PUPIL_RINGS = 80
MOST_PUPIL_SPOKES = 320
# The largest RMS radius of the rays' spot (in wavelengths over the NA) that is said to have a spot:
# at this the squared intensity peaks at about 1 % of the perfect lens's.
LARGEST_SPOT_RMS = 3.0
# Widths of the squared spot of an evenly lit round pupil at low NA, by the spread (standard
# deviation) of the waves' direction cosines across and along the light: they set the scale of
# the search, whatever the shape of the light.
WIDTH_ACROSS = 0.19  # times wavelength over the spread across
WIDTH_ALONG = 0.18  # times wavelength over the spread along
# How far out the rays' spot is taken to reach, in its RMS radii
SEARCH_SPOT_RADII = 2.5
# The sum over the volume: points across the light this far apart (wavelength / NA; the squared
# intensity has no detail finer than a quarter of that, so its sum over them is exact), out to
# the edge of the cone and this much further (wavelength / NA), on planes over so many expected
# widths of the spot each way, and as much further as the rays' spot makes the light longer. The
# cone of a beam that fades towards its edge ends at this many standard deviations of its
# directions (an even beam's edge is at 2).
VOLUME_POINT_STEP = 0.23
VOLUME_MARGIN = 1.5
VOLUME_CONE_DEVIATIONS = 3.0
VOLUME_WIDTHS = 2.5
PARALLEL_REASON = "The light leaves the last lens parallel, so there is no focus to excite in"
NO_FOCUS_REASON = "The light comes to no focus behind the last lens"
LINE_FOCUS_REASON = (
    "The light comes to a line, not a spot: a cylindrical lens focuses it one way only"
)
TOO_ABERRATED_REASON = (
    "The light is too far from a sharp focus to have a spot: see the spot diagram instead"
)
LARGEST_OBJECTIVE_SINE = 0.95  # of the angle in the medium: no objective takes a wider cone


def go_on() -> bool:
    """Never asks to stop."""
    return False


class TwoPhotonStopped(Exception):
    """Raised by ``finish_two_photon_spot`` and ``finish_two_photon_scan`` when asked to stop."""


@dataclass
class FocusedLight:
    """The plane waves that meet at a focus, in axes turned to the light: z along its middle.

    ``intensity`` is that of light of power 1 (in units that are the same for every
    light of one wavelength), times ``power``.
    """

    wavelength_mm: float
    cosines: np.ndarray  # n x 3: n' times each wave's direction, along x, y and z
    phase_mm: np.ndarray  # its optical path at the origin
    fields: np.ndarray  # n x 3 x c: its field along x, y, z, for each of c lights out of step
    spread: np.ndarray  # standard deviation of the cosines (x, y, z), by the light they carry
    # The light far from the focus: the squared intensity summed over a plane there, times the square
    # of its distance (for power 1)
    far_sum_mm: float
    direction: np.ndarray  # of the middle of the light, in the bench's axes
    power: float = 1.0
    spot_rms_mm: float = 0.0
    fresnel_number: float = math.inf
    numerical_aperture: float = math.nan
    index: float = 1.0
    focus_offset_mm: float = 0.0  # of the origin behind the image surface
    as_objective: bool = False  # with an objective in the ideal lens's place
    should_stop: Callable[[], bool] = go_on  # asked before each plane

    @property
    def expected_widths_mm(self) -> np.ndarray:
        """About how wide the squared spot is in x, y and z with no aberrations (mm)."""
        across, along = WIDTH_ACROSS * self.wavelength_mm, WIDTH_ALONG * self.wavelength_mm
        return np.array([across, across, along]) / np.maximum(self.spread, 1e-12)

    @property
    def cone_to_edge(self) -> float:
        """The half width of the cone the light is in, as a direction cosine times the index."""
        return 0.5 * float(np.ptp(self.cosines[:, :2], axis=0).max())

    @property
    def cone(self) -> float:
        """The same, to where a beam that fades towards its edge has all but ended."""
        return min(self.cone_to_edge, VOLUME_CONE_DEVIATIONS * float(self.spread[:2].max()))

    @property
    def rays_spot_mm(self) -> np.ndarray:
        """About how far from the focus the rays cross in x, y and z (mm): their spot across the
        light, and along it where the cone is as wide as that."""
        across = SEARCH_SPOT_RADII * self.spot_rms_mm
        slope = 2.0 * float(self.spread[:2].max()) / self.index
        return np.array([across, across, across / slope])

    @property
    def volume_half_length_mm(self) -> float:
        """How far each way along the light ``_whole_signal`` adds up planes."""
        return float(VOLUME_WIDTHS * self.expected_widths_mm[2] + self.rays_spot_mm[2])

    def volume_reach_mm(self, z_mm: np.ndarray | float) -> np.ndarray:
        """How far across the light it goes on the planes at ``z_mm``."""
        slope = self.cone / math.sqrt(max(self.index**2 - self.cone**2, 0.05))
        margin = VOLUME_MARGIN * self.wavelength_mm / self.cone + self.rays_spot_mm[0]
        return margin + slope * np.abs(z_mm)

    def without_aberrations(self) -> FocusedLight:
        """The same light, every wave in step at the origin."""
        return replace(self, phase_mm=np.zeros_like(self.phase_mm), spot_rms_mm=0.0)

    def intensity(
        self,
        first: int,
        second: int,
        u_mm: np.ndarray,
        v_mm: np.ndarray,
        at_mm: np.ndarray,
        single_precision: bool = False,
    ) -> np.ndarray:
        """The intensity over a plane through ``at_mm``: shape (v, u), with u along axis ``first``
        and v along axis ``second`` (0, 1, 2: x, y, z), both from ``at_mm``.
        ``single_precision`` halves the time, for sums that need 1e-5 at best.
        Raises ``TwoPhotonStopped`` if ``should_stop`` says so."""
        along_u = self.waves_along(first, u_mm, single_precision)
        along_v = self.waves_along(second, v_mm, single_precision)
        return self.intensity_of(along_u, along_v.T, at_mm)

    def waves_along(
        self, axis: int, offsets_mm: np.ndarray, single_precision: bool = False
    ) -> np.ndarray:
        """Each wave (a row) at points along an axis (0, 1, 2: x, y, z), of strength 1."""
        wave_number = 2.0 * np.pi / self.wavelength_mm
        waves = np.exp(1j * wave_number * np.outer(self.cosines[:, axis], offsets_mm))
        return waves.astype(np.complex64) if single_precision else waves

    def intensity_of(
        self, along_u: np.ndarray, along_v: np.ndarray, at_mm: np.ndarray
    ) -> np.ndarray:
        """``intensity`` from the waves along its two axes (``waves_along``; ``along_v`` turned,
        a row for each point), which many planes can share."""
        if self.should_stop():
            raise TwoPhotonStopped
        wave_number = 2.0 * np.pi / self.wavelength_mm
        phase = np.exp(1j * wave_number * (self.phase_mm + self.cosines @ at_mm))
        total = np.zeros((along_v.shape[0], along_u.shape[1]))
        for column in self.fields.reshape(phase.size, -1).T:
            if np.abs(column).max() > 0.0:
                here = (phase * column).astype(along_u.dtype)
                total += np.abs((along_v * here) @ along_u) ** 2
        return self.power * total

    def intensity_along(self, axis: int, offsets_mm: np.ndarray, at_mm: np.ndarray) -> np.ndarray:
        """The intensity on a line through ``at_mm`` along an axis (0, 1, 2: x, y, z)."""
        other = (axis + 1) % 3
        return self.intensity(axis, other, offsets_mm, np.zeros(1), at_mm)[0]


def _pupil_samples(
    state: OpticalState, light: AnyField, wave: PupilWave
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    """A wave's samples of the pupil: phase (mm), direction cosines L and M,
    J = |d(L, M)/d(px, py)|, the light and the area of the unit pupil each stands for, and the
    share of the light that gets through.

    Over the points of ``pupil_quadrature`` or ``cut_pupil_quadrature`` where the wave has them and
    they are close enough together, else over its grid of rays."""
    whole_x, whole_y, whole_share = polar_nodes()
    if wave.can_sum_strehl_over_quadrature:
        points, area = wave.quadrature, np.pi * wave.quadrature_share
        assert points is not None
        cosine_l, cosine_m = points.psf_cosines
        x, y = points.pupil_x, points.pupil_y
        if wave.quadrature_spokes:
            jacobian = polar_jacobian(x, y, cosine_l, cosine_m, wave.quadrature_spokes)
        else:  # it is up to a factor: the points' half widths in x and y (its docstring)
            jacobian = fitted_jacobian(x, y, cosine_l, cosine_m)
            jacobian = jacobian / (0.25 * float(np.ptp(x)) * float(np.ptp(y)))
        brightness = points.amplitude**2
        launched = np.pi * float(np.sum(ray_weights(state, light, whole_x, whole_y) * whole_share))
        through = min(1.0, float(np.sum(brightness * area)) / launched)
        return points.summed_phase_mm, cosine_l, cosine_m, jacobian, brightness, area, through
    cosine_l, cosine_m = wave.psf_cosines
    jacobian = cosine_jacobian(
        wave.row, wave.column, wave.pupil_x, wave.pupil_y, cosine_l, cosine_m
    )
    cell = pupil_cell_area(wave.row, wave.column, wave.pupil_x, wave.pupil_y)
    area = cell * wave.ray_light / np.maximum(wave.amplitude**2, 1e-300)
    through = wave.fraction_through
    return wave.summed_phase_mm, cosine_l, cosine_m, jacobian, wave.amplitude**2, area, through


def _beam_radius_at_last_lens_mm(state: OpticalState, wave: PupilWave) -> float:
    """Half the width (mm) of the light where it leaves the last lens or curved mirror."""
    cosine_n = cosine_along_axis(wave.image_index, wave.cosine_l, wave.cosine_m)
    slopes = np.column_stack([wave.cosine_l, wave.cosine_m]) / cosine_n[:, None]
    there = wave.image_mm + slopes * (state.last_back_z_ignoring_mirrors() - state.image_z)
    return 0.5 * float(np.ptp(there, axis=0).max())


def _turned_from_axis(vectors: np.ndarray, directions: np.ndarray) -> np.ndarray:
    """``vectors`` (3 x c, across z) turned by the smallest turn that takes z to each of the unit
    ``directions`` (n x 3): shape n x 3 x c. What an ideal lens does to the field of a ray."""
    along = directions @ vectors  # n x c
    halfway = directions + np.array([0.0, 0.0, 1.0])
    return vectors[None] - (along / (1.0 + directions[:, 2:]))[:, None, :] * halfway[:, :, None]


def _fewest_columns(jones: np.ndarray) -> np.ndarray:
    """The light's Jones vectors without the columns that are nothing; unpolarised light as
    circular light, one column, to halve the work. For a round pupil their mean intensities are the
    same everywhere; for a pupil cut in half at NA 1.05 the widths differ by 0.5 %."""
    if np.allclose(jones @ jones.conj().T, 0.5 * np.eye(2)):
        return np.array([[1.0], [1.0j]]) * math.sqrt(0.5)
    return jones[:, np.abs(jones).max(axis=0) > 1e-9]


def last_lens(state: OpticalState) -> PlacedLens | None:
    """The last lens the light goes through, windows passed over; None if it is a mirror."""
    lenses = [element for element in state.focusing_elements if not is_window(element)]
    last = lenses[-1] if lenses else None
    return last if isinstance(last, PlacedLens) else None


def ends_in_ideal_lens(state: OpticalState) -> bool:
    """True if nothing but an ideal lens makes the final cone: there is no glass behind it. False
    for one that obeys the sine condition itself (``sine_lens``)."""
    last = last_lens(state)
    bending = [element for element in state.elements if not bends_nothing(element)]
    if last is None or last.sine_condition:
        return False
    return last.is_ideal_thin_lens and bending[-1] is last


def _sine_condition_na(numerical_aperture: float, index: float) -> float:
    """The NA an objective makes of the beam an ideal lens of its focal length gives this NA."""
    return numerical_aperture / math.sqrt(max(1.0 - (numerical_aperture / index) ** 2, 1e-6))


def objective_takes_cone(numerical_aperture: float, index: float) -> bool:
    """True if an objective could make the cone that an ideal lens makes at this NA."""
    return _sine_condition_na(numerical_aperture, index) <= LARGEST_OBJECTIVE_SINE * index


def by_sine_condition(
    cosine_l: np.ndarray, cosine_m: np.ndarray, jacobian: np.ndarray, index: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The directions an ideal lens gives its rays, as an objective of its focal length f would.

    A ray at height h in the back focal plane leaves an ideal lens at n tan(theta) = h / f, and an
    objective, which obeys the sine condition, at n sin(theta) = h / f. The cone is wider, and its
    edge brighter. The path of a perfect lens is nothing in both."""
    cosine = np.sqrt(1.0 - (cosine_l**2 + cosine_m**2) / index**2)
    return cosine_l / cosine, cosine_m / cosine, jacobian / cosine**4


def focused_light(
    state: OpticalState, light: AnyField, wave: PupilWave, as_objective: bool = False
) -> FocusedLight:
    """The plane waves of a field's traced wave, which is at its focus. ``as_objective``: with an
    objective in place of the ideal lens it comes from (``by_sine_condition``), if one could pass
    every ray."""
    phase, cosine_l, cosine_m, jacobian, brightness, area, through = _pupil_samples(
        state, light, wave
    )
    index = wave.image_index
    numerical_aperture = wave.numerical_aperture
    if as_objective:
        # A beam that leans has rays steeper than its own cone: past the index, no objective passes
        # them. The lens is then left ideal.
        sine = np.max(np.hypot(cosine_l, cosine_m)[brightness * area > 0.0], initial=0.0)
        as_objective = objective_takes_cone(float(sine), index)
    if as_objective:
        cosine_l, cosine_m, jacobian = by_sine_condition(cosine_l, cosine_m, jacobian, index)
        numerical_aperture = _sine_condition_na(numerical_aperture, index)
    lit = brightness * area > 0.0
    phase, cosine_l, cosine_m, jacobian, brightness, area = (
        values[lit] for values in (phase, cosine_l, cosine_m, jacobian, brightness, area)
    )
    jacobian = np.maximum(jacobian, SMALLEST_JACOBIAN_FRACTION * float(np.median(jacobian)))
    cosine_n = np.sqrt(np.maximum(index**2 - cosine_l**2 - cosine_m**2, 1e-12))
    # The power of each wave, and its field: the power through a plane across the axis is the square
    # of the field per unit (L, M), times N / n'.
    power = brightness * area
    strength = np.sqrt(brightness * jacobian * index / cosine_n) * area / np.sqrt(power.sum())
    cosines = np.column_stack([cosine_l, cosine_m, cosine_n])

    middle = power @ cosines
    middle /= np.linalg.norm(middle)
    # The bench's axes turned to the light: rows are its x, y and z in the bench's axes.
    axes = _turned_from_axis(np.eye(3)[:, :2], middle[None])[0].T
    axes = np.vstack([axes, middle])
    cosines = cosines @ axes.T
    jones = _fewest_columns(jones_at_the_end(state, light.wavelength_nm))
    entering = np.vstack([jones, np.zeros((1, jones.shape[1]))])
    fields = strength[:, None, None] * _turned_from_axis(entering, cosines / index)

    mean = np.average(cosines, axis=0, weights=power)
    spread = np.sqrt(np.average((cosines - mean) ** 2, axis=0, weights=power))
    # Far away a wave's light has spread over the area dS = dW / cos^3 of a plane a unit distance off,
    # dW being its solid angle, and the intensity is the power per area over the cosine
    cosine, bench_cosine = cosines[:, 2] / index, cosine_n / index
    plane_area = area * jacobian / (index**2 * bench_cosine * cosine**3)
    far_sum = wave.wavelength_mm**4 * float(
        np.sum((power / power.sum() / cosine) ** 2 / plane_area)
    )
    return FocusedLight(
        wave.wavelength_mm,
        cosines,
        phase,
        fields,
        spread,
        far_sum,
        middle,
        power=through * (scanners.launched_power_share(state, light) or 1.0),
        spot_rms_mm=wave.spot_rms_mm,
        numerical_aperture=numerical_aperture,
        as_objective=as_objective,
        index=index,
        fresnel_number=_beam_radius_at_last_lens_mm(state, wave)
        * wave.numerical_aperture
        / wave.wavelength_mm,
    )


# ------------------------------------------------------- an objective evenly filled


def stated_numerical_aperture(state: OpticalState) -> float:
    """The NA stated for the objective that focuses the light: by the maker of a black box, or a
    catalogue design's patent. NaN where none is, or the light leaves it by the other side, as it
    always does a datasheet objective, which cannot be turned round."""
    last = last_lens(state)
    if last is None:
        return math.nan
    stated, sample_in_front = stated_lens_aperture(last)
    return math.nan if stated is None or sample_in_front else stated


def evenly_filled_light(
    state: OpticalState, light: AnyField, numerical_aperture: float, index: float
) -> FocusedLight:
    """The light of an objective of this NA, its pupil evenly filled with the field's light, in a
    medium of this index: along the axis, by the sine condition, with no aberrations."""
    x, y, share = polar_nodes(PUPIL_RINGS, PUPIL_SPOKES)
    points = PupilWave(
        light.wavelength_nm,
        phase_mm=np.zeros(x.size),
        cosine_l=numerical_aperture * x,
        cosine_m=numerical_aperture * y,
        image_index=index,
        row=np.arange(x.size),
        column=np.arange(x.size),
        pupil_x=x,
        pupil_y=y,
        image_mm=np.zeros((x.size, 2)),
        amplitude=np.ones(x.size),
        spot_rms_mm=0.0,
    )
    wave = replace(
        points, quadrature=points, quadrature_share=share, quadrature_spokes=PUPIL_SPOKES
    )
    return focused_light(state, light, wave)


# --------------------------------------------------------------------- to the focus


def _to_focus_mm(wave: PupilWave) -> float:
    """How far behind its plane (mm) a wave comes to its best focus: by its wavefront where the
    rays are close enough together to tell, else by its rays."""
    if wave.is_resolved:
        return wave.best_focus_offset_mm()
    cosine_n = cosine_along_axis(wave.image_index, wave.cosine_l, wave.cosine_m)
    return best_focus_offset(
        tuple(wave.image_mm.T),
        (wave.cosine_l / cosine_n, wave.cosine_m / cosine_n),
        wave.ray_light,
    )


def lights_at_focus(state: OpticalState, lights: list[AnyField]) -> list[FocusedLight | str]:
    """Each field's light at its own focus, or why it has none. The fields are traced together to
    the image plane; one whose focus is off it is traced again, to a plane there."""
    # Flat: the focus is looked for along the axis, and the image's own shape is put back at the end.
    flat = cut_off(state, state.image_z)
    waves = _traced(flat, lights)
    found: list[FocusedLight | str] = []
    for light, wave in zip(lights, waves):
        plane, offset_mm = flat, 0.0
        reason = _no_focus_reason(wave)
        for _attempt in range(FOCUS_ATTEMPTS):
            if reason:
                break
            step_mm = _to_focus_mm(wave)
            depth_mm = wave.image_index * wave.wavelength_mm / wave.numerical_aperture**2
            if abs(step_mm) <= REFOCUS_DEPTHS * depth_mm:
                break
            offset_mm += step_mm
            z_mm = state.image_z + offset_mm
            # Right behind the last glass is far enough: the image plane may not be put within a
            # millimetre of it, but under a cover glass the focus is
            if not z_mm > state.last_back_z():
                reason = NO_FOCUS_REASON
                break
            plane = cut_off(state, z_mm)
            (wave,) = _traced(plane, [light])
            reason = _no_focus_reason(wave)
        if not reason and wave.fresnel_number < MIN_FRESNEL_NUMBER:  # a cylinder's (#400)
            reason = LINE_FOCUS_REASON
        focused = reason or _light_with_enough_points(plane, light, wave)
        if isinstance(focused, str):
            found.append(focused)
            continue
        sag_mm = float(
            image_sag_mm(image_shape(state), *map(np.atleast_1d, wave.chief_point_mm))[0]
        )
        focused.focus_offset_mm = offset_mm - (sag_mm if math.isfinite(sag_mm) else 0.0)
        found.append(focused)
    return found


def _traced(
    state: OpticalState,
    lights: list[AnyField],
    rings: int = PUPIL_RINGS,
    spokes: int = PUPIL_SPOKES,
) -> list[PupilWave]:
    """The fields' waves on the image plane, with the points the sums over the pupil take."""
    waves = trace_wavefronts(state, lights, SWEEP_PUPIL_SAMPLES)
    waves = with_quadrature(state, lights, waves, rings, spokes)
    return with_cut_quadrature(state, lights, waves, rings=rings)


def _light_with_enough_points(
    plane: OpticalState, light: AnyField, wave: PupilWave
) -> FocusedLight | str:
    """A wave's light at its focus, with as many points of the pupil as the sums over a spot of its
    size need; or why it has no spot."""
    no_spot = LINE_FOCUS_REASON if has_cylinders(plane) else TOO_ABERRATED_REASON
    as_objective = ends_in_ideal_lens(plane) and objective_takes_cone(
        wave.numerical_aperture, wave.image_index
    )
    focused = focused_light(plane, light, wave, as_objective)
    if focused.spot_rms_mm > LARGEST_SPOT_RMS * focused.wavelength_mm / focused.cone:
        return no_spot
    reach_mm = float(focused.volume_reach_mm(focused.volume_half_length_mm))
    reach = reach_mm * focused.cone_to_edge / focused.wavelength_mm
    rings = min(math.ceil(0.5 * (np.pi * reach + PUPIL_POINTS_MARGIN)), MOST_PUPIL_RINGS)
    spokes = min(
        4 * math.ceil(0.25 * (2.0 * np.pi * reach + PUPIL_POINTS_MARGIN)), MOST_PUPIL_SPOKES
    )
    if rings > PUPIL_RINGS or spokes > PUPIL_SPOKES:
        (wave,) = _traced(plane, [light], max(rings, PUPIL_RINGS), max(spokes, PUPIL_SPOKES))
    elif wave.has_image and wave.is_resolved and wave.can_sum_strehl_over_quadrature:
        return focused
    if not (wave.has_image and wave.is_resolved and wave.can_sum_strehl_over_quadrature):
        (wave,) = trace_wavefronts(plane, [light], FINE_PUPIL_SAMPLES)
        if wave.unavailable_reason or not (wave.has_image and wave.is_resolved):
            return no_spot
    return focused_light(plane, light, wave, as_objective)


def _no_focus_reason(wave: PupilWave) -> str:
    """Why a traced wave has no focus to go to; "" if it may have one."""
    if wave.unavailable_reason:
        return wave.unavailable_reason
    return PARALLEL_REASON if wave.is_collimated and not wave.has_image else ""
