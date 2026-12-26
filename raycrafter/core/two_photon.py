"""The spot in which two-photon excitation happens: its size in x, y, z and across the scan (#595).

Two-photon excitation goes as the square of the light's intensity, so it happens only close to the
focus. This module gives the full width at half maximum of the squared intensity across the light
(x, y) and along it (z), in the medium the light is focused in, beside the widths the same light
would have with no aberrations at all.

**The light at the focus.** The rays of ``wavefront`` stand for plane waves, one for each point of
the pupil, with the direction, phase and strength it has worked out. Their sum is the field
anywhere near the focus, not only on the image plane as for the PSF. The waves are taken where the
focus is: if it is off the image plane by more than ``REFOCUS_DEPTHS`` of the depth of focus the
field is traced again to a plane at the focus (``evaluation_plane.cut_off``).

**The field is a vector.** In a wide cone the field of each wave points across that wave's own
direction, so the waves from the sides of the pupil do not all pull the same way, and the spot is
longer along the light's polarisation. The scalar sum of the PSF knows nothing of it. Against the
scalar sum the squared spot is, for an evenly filled pupil in water, along x, y and z:

====== ============================ ==========================
NA     linear polarisation, along x circular or unpolarised
====== ============================ ==========================
0.5    +3 %, 0, 0                   +1 %, +1 %, 0
0.8    +9 %, -1 %, 0                +4 %, +4 %, 0
1.05   +20 %, -2 %, 0               +8 %, +8 %, 0
====== ============================ ==========================

So the sum is over vectors (Richards and Wolf's integral): each wave's field is the light's own
(``polarisation.jones_at_the_end``) turned by the smallest turn that takes the middle of the light
to the wave's direction, as a lens turns it. Unpolarised light is two halves that do not
interfere; its mean intensity is that of circular light.

**Where the axes are.** z is along the middle of the light, from its mean direction. x and y are
the bench's, turned with it. Under a microscope objective that is the axis of the objective.

**Checks** (``test_two_photon``). Against the published fits to the evenly filled objective
(Zipfel, Williams and Webb 2003, Nature Biotechnology 21, 1369), unpolarised light agrees to 3 %
from NA 0.3 to 1.05, the fits being no closer than that; against a Gaussian beam's closed form at
low NA to 1 %.

**The signal.** ``signal`` is the squared intensity summed over all of the volume the light goes
through, for the same laser power: what a fluorescent object much bigger than the spot gives.
``peak_signal`` is the square of the intensity at the brightest point: what an object much smaller
than the spot gives. Aberrations spread the light and lower the second much more than the first.
Light cut off on the way lowers both, as the square of what is left.

**Pulses** are taken at their central wavelength. The 12 nm of a 100 fs pulse at 920 nm change the
spot of a perfect lens by less than 0.1 %; a lens whose focus moves with wavelength spreads it
more.

It has no Qt code.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field, replace

import numpy as np

from raycrafter.core import scanners
from raycrafter.core.beam_profile import ray_weights
from raycrafter.core.best_focus import best_focus_offset
from raycrafter.core.cut_pupil_quadrature import with_cut_quadrature
from raycrafter.core.cylinder_wavefront import MIN_FRESNEL_NUMBER
from raycrafter.core.cylinders import has_cylinders
from raycrafter.core.evaluation_plane import cut_off
from raycrafter.core.field_sweep import checked_max_angle, why_no_sweep
from raycrafter.core.fields import swung_to_angle
from raycrafter.core.focusing import behind_last_element_z
from raycrafter.core.image_surface import image_sag_mm, image_shape
from raycrafter.core.light_guide import light_guide_reason
from raycrafter.core.materials import material_in_text
from raycrafter.core.polarisation import compute_polarisation, jones_at_the_end
from raycrafter.core.pupil_density import (
    SMALLEST_JACOBIAN_FRACTION,
    cosine_along_axis,
    cosine_jacobian,
    pupil_cell_area,
)
from raycrafter.core.pupil_quadrature import fitted_jacobian, polar_jacobian, polar_nodes
from raycrafter.core.pupil_wave import PupilWave
from raycrafter.core.state import AnyField, OpticalState, PlacedLens
from raycrafter.core.wavefront import (
    FINE_PUPIL_SAMPLES,
    SWEEP_PUPIL_SAMPLES,
    trace_wavefronts,
    with_quadrature,
)
from raycrafter.core.windows import is_window

SHORTEST_WAVELENGTH_NM = 700.0  # two-photon excitation is offered for light longer than this
# The points of the pupil the waves come from: more than the Strehl ratio needs, as the sum over the
# volume goes to where the light is far out of focus.
PUPIL_RINGS = 20
PUPIL_SPOKES = 72
SCAN_POINTS = 7  # angles from 0 to the largest
# The field is traced again to a plane at its focus where the image plane is further from it than
# this many depths of focus (n wavelength / NA^2).
REFOCUS_DEPTHS = 0.25
FOCUS_ATTEMPTS = 4  # traces to a plane ever nearer the focus
# Widths of the squared spot of an evenly lit round pupil at low NA, by the spread (standard
# deviation) of the waves' direction cosines across and along the light: they set the scale of
# the search, whatever the shape of the light.
WIDTH_ACROSS = 0.19  # times wavelength over the spread across
WIDTH_ALONG = 0.18  # times wavelength over the spread along
# The search for the brightest point: planes and points this far out and this far apart, in those
# widths, or so many RMS radii of the rays' spot if that is more.
SEARCH_WIDTHS = 3.0
SEARCH_STEP_WIDTHS = 0.35
SEARCH_SPOT_RADII = 2.5
SEARCH_MOST_POINTS = 49
SEARCH_CLOSER = 6  # further looks, each a third as wide
LINE_POINTS = 241  # along each line the widths are measured on
LINE_WIDTHS = 2.0  # its first half length, in those widths; doubled until both sides are in it
LINE_DOUBLINGS = 6
# The pictures: half their size along the light, and the least half size across it, in the
# spot's own widths; across it they are never less than this share of the half size along.
PICTURE_WIDTHS_ALONG = 1.3
PICTURE_WIDTHS_ACROSS = 2.2
PICTURE_SHAPE = 0.5
PICTURE_POINTS = 241
# The sum over the volume: points across the light this far apart (wavelength / NA; the squared
# intensity has no detail finer than a quarter of that, so its sum over them is exact), out to
# the edge of the cone and this much further (wavelength / NA), on planes over so many expected
# widths of the spot each way.
VOLUME_POINT_STEP = 0.23
VOLUME_MARGIN = 2.5
VOLUME_MOST_POINTS = 60
VOLUME_WIDTHS = 2.5
VOLUME_LONGEST = 2.5  # times those, for an aberrated spot
VOLUME_PLANES = 20
# Below this Fresnel number the sum of plane waves is off by more than about 1 %.
SMALLEST_FRESNEL_NUMBER = 10.0

NO_LENS_REASON = "No lens on the bench"
WAVELENGTH_REASON = (
    "Two-photon excitation needs light of more than {limit:g} nm, and this beam is at "
    "{wavelength:g} nm"
)
PARALLEL_REASON = "The light leaves the last lens parallel, so there is no focus to excite in"
NO_FOCUS_REASON = "The light comes to no focus behind the last lens"
LINE_FOCUS_REASON = (
    "The light comes to a line, not a spot: a cylindrical lens focuses it one way only"
)
TOO_ABERRATED_REASON = (
    "The light is too far from a sharp focus to have a spot: see the spot diagram instead"
)
TISSUE_NOTE = "Aberrations the tissue adds are not counted"
IDEAL_LENS_NOTE = (
    "The ideal lens adds no aberrations of its own, nor does the tissue: a real spot is larger"
)
BLACK_BOX_NOTE = (
    "{name} counts as its maker designed it: put its cover glass, if any, on the bench as a "
    "window. Aberrations the tissue adds are not counted"
)
IDEAL_NA_NOTE = "It gives this beam NA {own:.2f}, where an objective would give about {real:.2f}"
NA_WORTH_A_NOTE = 0.05  # the share by which those differ, above which it is said
SLOW_LIGHT_NOTE = (
    "The beam is so narrow for its distance to the focus that the sizes are approximate"
)


def _go_on() -> bool:
    return False


class TwoPhotonStopped(Exception):
    """Raised by ``finish_two_photon`` when it was asked to stop."""


@dataclass
class TwoPhotonSpot:
    """The spot of two-photon excitation of one field: the squared intensity at its focus.

    Attributes
    ----------
    field_index : int
    wavelength_nm : float
    width_um : tuple of float
        Its full width at half maximum in x, y and z (um), on lines through the brightest point:
        z along the middle of the light, x and y across it.
    best_width_um : tuple of float
        The same for this light with no aberrations: the same cone, brightness and polarisation.
    peak_share : float
        The squared intensity at the brightest point over that of ``best_width_um``'s spot.
    focus_offset_um : float
        How far behind the image plane the brightest point is (um), along the axis.
    numerical_aperture : float
        Of the light at the focus, out to its edge.
    index : float
        Refractive index of the medium the focus is in.
    medium : str
        Its name.
    polarisation : str
        The light's polarisation there, in words.
    included : str
        What the spot does and does not count of the aberrations, in words.
    across_um, along_um : numpy.ndarray
        Where the pictures' points are, from the brightest point (um).
    face_on : numpy.ndarray
        The squared intensity across the light there: a row for each y, a column for each x, both
        of ``across_um``. 1 at the brightest point.
    side_on : numpy.ndarray
        The same in the plane of x and z: a row for each x (``across_um``), a column for each z
        (``along_um``).
    notes : list of str
    unavailable_reason : str
        Why there is no spot; "" if there is one.
    """

    field_index: int
    wavelength_nm: float
    width_um: tuple[float, float, float] = (math.nan,) * 3
    best_width_um: tuple[float, float, float] = (math.nan,) * 3
    peak_share: float = math.nan
    focus_offset_um: float = math.nan
    numerical_aperture: float = math.nan
    index: float = 1.0
    medium: str = "air"
    polarisation: str = ""
    included: str = ""
    across_um: np.ndarray = field(default_factory=lambda: np.empty(0))
    along_um: np.ndarray = field(default_factory=lambda: np.empty(0))
    face_on: np.ndarray = field(default_factory=lambda: np.empty((0, 0)))
    side_on: np.ndarray = field(default_factory=lambda: np.empty((0, 0)))
    notes: list[str] = field(default_factory=list)
    unavailable_reason: str = ""


@dataclass
class TwoPhotonScan:
    """The two-photon spot against scan or field angle.

    Attributes
    ----------
    field_index : int
        The field that is swung through the angles.
    wavelength_nm : float
    angles_deg : numpy.ndarray
    width_um, best_width_um : numpy.ndarray
        Three rows (x, y, z) of full widths at half maximum (um), a column for each angle; NaN
        where there is no spot.
    signal, peak_signal : numpy.ndarray
        The two-photon signal for the same laser power, of an object much bigger than the spot and
        of one much smaller, over its value at the first angle.
    light_through : numpy.ndarray
        The share of the light that is not cut off on the way.
    angle_label : str
        What the angles are, with the unit.
    unavailable_reason : str
        Why there is nothing to show; "" if there is.
    """

    field_index: int
    wavelength_nm: float
    angles_deg: np.ndarray = field(default_factory=lambda: np.empty(0))
    width_um: np.ndarray = field(default_factory=lambda: np.empty((3, 0)))
    best_width_um: np.ndarray = field(default_factory=lambda: np.empty((3, 0)))
    signal: np.ndarray = field(default_factory=lambda: np.empty(0))
    peak_signal: np.ndarray = field(default_factory=lambda: np.empty(0))
    light_through: np.ndarray = field(default_factory=lambda: np.empty(0))
    angle_label: str = scanners.FIELD_ANGLE_LABEL
    unavailable_reason: str = ""


# ------------------------------------------------------------------------- the light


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
    should_stop: Callable[[], bool] = _go_on  # asked before each plane

    @property
    def expected_widths_mm(self) -> np.ndarray:
        """About how wide the squared spot is in x, y and z with no aberrations (mm)."""
        across, along = WIDTH_ACROSS * self.wavelength_mm, WIDTH_ALONG * self.wavelength_mm
        return np.array([across, across, along]) / np.maximum(self.spread, 1e-12)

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
        if self.should_stop():
            raise TwoPhotonStopped
        wave_number = 2.0 * np.pi / self.wavelength_mm
        phase = np.exp(1j * wave_number * (self.phase_mm + self.cosines @ at_mm))
        along_u = np.exp(1j * wave_number * np.outer(self.cosines[:, first], u_mm))
        along_v = np.exp(1j * wave_number * np.outer(v_mm, self.cosines[:, second]))
        if single_precision:
            along_u, along_v = along_u.astype(np.complex64), along_v.astype(np.complex64)
            phase = phase.astype(np.complex64)
        total = np.zeros((v_mm.size, u_mm.size))
        for column in self.fields.reshape(phase.size, -1).T:
            if np.abs(column).max() > 0.0:
                total += np.abs((along_v * (phase * column).astype(phase.dtype)) @ along_u) ** 2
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
    circular light, one column with the same mean intensity everywhere, to halve the work."""
    if np.allclose(jones @ jones.conj().T, 0.5 * np.eye(2)):
        return np.array([[1.0], [1.0j]]) * math.sqrt(0.5)
    return jones[:, np.abs(jones).max(axis=0) > 1e-9]


def _focused_light(state: OpticalState, light: AnyField, wave: PupilWave) -> FocusedLight:
    """The plane waves of a field's traced wave, which is at its focus."""
    phase, cosine_l, cosine_m, jacobian, brightness, area, through = _pupil_samples(
        state, light, wave
    )
    index = wave.image_index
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
        numerical_aperture=wave.numerical_aperture,
        index=index,
        fresnel_number=_beam_radius_at_last_lens_mm(state, wave)
        * wave.numerical_aperture
        / wave.wavelength_mm,
    )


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


def _at_focus(state: OpticalState, lights: list[AnyField]) -> list[FocusedLight | str]:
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
            if not z_mm > behind_last_element_z(state):
                reason = NO_FOCUS_REASON
                break
            plane = cut_off(state, z_mm)
            (wave,) = _traced(plane, [light])
            reason = _no_focus_reason(wave)
        if not reason and wave.fresnel_number < MIN_FRESNEL_NUMBER:  # a cylinder's (#400)
            reason = LINE_FOCUS_REASON
        if not reason and not (wave.has_image and wave.is_resolved):
            (wave,) = trace_wavefronts(plane, [light], FINE_PUPIL_SAMPLES)
            if wave.unavailable_reason or not (wave.has_image and wave.is_resolved):
                reason = LINE_FOCUS_REASON if has_cylinders(state) else TOO_ABERRATED_REASON
        if reason:
            found.append(reason)
            continue
        focused = _focused_light(plane, light, wave)
        sag_mm = float(
            image_sag_mm(image_shape(state), *map(np.atleast_1d, wave.chief_point_mm))[0]
        )
        focused.focus_offset_mm = offset_mm - (sag_mm if math.isfinite(sag_mm) else 0.0)
        found.append(focused)
    return found


def _traced(state: OpticalState, lights: list[AnyField]) -> list[PupilWave]:
    """The fields' waves on the image plane, with the points the sums over the pupil take."""
    waves = trace_wavefronts(state, lights, SWEEP_PUPIL_SAMPLES)
    waves = with_quadrature(state, lights, waves, PUPIL_RINGS, PUPIL_SPOKES)
    return with_cut_quadrature(state, lights, waves, rings=PUPIL_RINGS)


def _no_focus_reason(wave: PupilWave) -> str:
    """Why a traced wave has no focus to go to; "" if it may have one."""
    if wave.unavailable_reason:
        return wave.unavailable_reason
    return PARALLEL_REASON if wave.is_collimated and not wave.has_image else ""


# ------------------------------------------------------------------------ measuring


def _brightest_point(light: FocusedLight) -> tuple[np.ndarray, float]:
    """Where the light is brightest (x, y, z in mm from its origin), and its intensity there."""
    if light.spot_rms_mm == 0.0 and not light.phase_mm.any():
        origin = np.zeros(3)  # every wave in step
        return origin, float(light.intensity_along(2, np.zeros(1), origin)[0])
    widths = light.expected_widths_mm
    # The rays' spot grows along the light as the cone opens
    slope = 2.0 * float(light.spread[:2].max()) / light.index
    spot_mm = SEARCH_SPOT_RADII * light.spot_rms_mm
    half = np.maximum(SEARCH_WIDTHS * widths, [spot_mm, spot_mm, spot_mm / slope])
    counts = 2 * np.ceil(half / (SEARCH_STEP_WIDTHS * widths)).astype(int) + 1
    counts = np.minimum(counts, SEARCH_MOST_POINTS)
    centre = np.zeros(3)
    for look in range(SEARCH_CLOSER + 1):
        u, v, along = (np.linspace(-h, h, count) for h, count in zip(half, counts))
        found, best = centre, 0.0  # anew: the first look is in single precision
        for z_mm in along:
            at = centre + np.array([0.0, 0.0, z_mm])
            values = light.intensity(0, 1, u, v, at, single_precision=look == 0)
            row, column = np.unravel_index(np.argmax(values), values.shape)
            if values[row, column] > best:
                best = float(values[row, column])
                found = at + np.array([u[column], v[row], 0.0])
        steps = 2.0 * half / (counts - 1)
        centre, half, counts = found, steps, np.array([5, 5, 5])
    return centre, best


def _widths_mm(light: FocusedLight, at_mm: np.ndarray, peak: float) -> np.ndarray:
    """The full widths at half maximum of the squared intensity on the lines in x, y and z through
    the brightest point (mm); NaN where the light never falls to half."""
    return np.array(
        [
            _width_on_line(light, axis, half, at_mm, peak)
            for axis, half in enumerate(LINE_WIDTHS * light.expected_widths_mm)
        ]
    )


def _width_on_line(
    light: FocusedLight, axis: int, half_mm: float, at_mm: np.ndarray, peak: float
) -> float:
    middle = LINE_POINTS // 2
    for _doubling in range(LINE_DOUBLINGS):
        offsets = np.linspace(-half_mm, half_mm, LINE_POINTS)
        squared = (light.intensity_along(axis, offsets, at_mm) / peak) ** 2
        right = _first_below_half(offsets[middle:], squared[middle:])
        left = _first_below_half(-offsets[middle::-1], squared[middle::-1])
        if math.isfinite(left + right):
            # Again, at this width's own scale: its two ends are then found to 1e-4 of it
            if half_mm > 4.0 * (left + right):
                half_mm = left + right
                continue
            return left + right
        half_mm *= 2.0
    return math.nan


def _first_below_half(offsets: np.ndarray, squared: np.ndarray) -> float:
    """How far out the values first fall to a half, between points by a straight line."""
    below = np.flatnonzero(squared < 0.5)
    if not below.size:
        return math.nan
    after = int(below[0])
    before = after - 1
    fraction = (squared[before] - 0.5) / (squared[before] - squared[after])
    return float(offsets[before] + fraction * (offsets[after] - offsets[before]))


def _whole_signal(light: FocusedLight, longer: float = 1.0) -> float:
    """The squared intensity summed over the whole volume of the light.

    Plane by plane over ``VOLUME_WIDTHS`` expected widths each way from the best focus, times how
    much ``longer`` than expected the spot is. Further out the light is the
    rays', whose planes' sums fall as one over the square of the distance (``far_sum_mm``).
    Good to 1 % for a spot near its best and to about 10 % for one spread out many times."""
    half_cone = 0.5 * float(np.ptp(light.cosines[:, :2], axis=0).max())
    step_mm = VOLUME_POINT_STEP * light.wavelength_mm / half_cone
    half_along = VOLUME_WIDTHS * float(light.expected_widths_mm[2])
    half_along *= min(max(longer, 1.0), VOLUME_LONGEST)
    nodes, weights = np.polynomial.legendre.leggauss(VOLUME_PLANES)
    slope = half_cone / math.sqrt(max(light.index**2 - half_cone**2, 0.05))
    total = 0.0
    for z_mm, weight in zip(half_along * nodes, half_along * weights):
        reach_mm = (
            VOLUME_MARGIN * light.wavelength_mm / half_cone
            + slope * abs(z_mm)
            + SEARCH_SPOT_RADII * light.spot_rms_mm
        )
        points = min(math.ceil(reach_mm / step_mm), VOLUME_MOST_POINTS)
        across = step_mm * np.arange(-points, points + 1)
        at_mm = np.array([0.0, 0.0, z_mm])
        values = light.intensity(0, 1, across, across, at_mm, single_precision=True)
        total += weight * float(np.sum(values.astype(float) ** 2)) * step_mm**2
    return total + light.power**2 * light.far_sum_mm * 2.0 / half_along


# ------------------------------------------------------------------------- results


def two_photon_reason(state: OpticalState) -> str:
    """Why the selected field has no two-photon spot, as far as can be told without tracing it;
    "" if nothing speaks against one."""
    if reason := light_guide_reason(state, "two_photon"):
        return reason
    light = state.selected_field
    if not state.focusing_elements:
        return NO_LENS_REASON
    if light.wavelength_nm <= SHORTEST_WAVELENGTH_NM:
        return WAVELENGTH_REASON.format(
            limit=SHORTEST_WAVELENGTH_NM, wavelength=light.wavelength_nm
        )
    return ""


@dataclass
class TwoPhotonSpotPlan:
    """The selected field's light at its focus, traced and ready to be measured
    (``finish_two_photon_spot``)."""

    result: TwoPhotonSpot
    light: FocusedLight | None = None


def compute_two_photon_spot(state: OpticalState) -> TwoPhotonSpot:
    """The two-photon spot of the selected field: its sizes and its pictures."""
    return finish_two_photon_spot(prepare_two_photon_spot(state))


def prepare_two_photon_spot(state: OpticalState) -> TwoPhotonSpotPlan:
    """Trace what ``compute_two_photon_spot`` needs. The rest needs no Optiland, so may be done on
    another thread."""
    reason = two_photon_reason(state)
    result = TwoPhotonSpot(state.selected_field_index, state.selected_field.wavelength_nm)
    if reason:
        return TwoPhotonSpotPlan(replace(result, unavailable_reason=reason))
    (light,) = _at_focus(state, [state.selected_field])
    if isinstance(light, str):
        return TwoPhotonSpotPlan(replace(result, unavailable_reason=light))
    result.numerical_aperture, result.index = light.numerical_aperture, light.index
    result.medium = state.image_medium()
    result.polarisation = compute_polarisation(state).final.text
    result.included = _what_is_included(state, light)
    if light.fresnel_number < SMALLEST_FRESNEL_NUMBER:
        result.notes.append(SLOW_LIGHT_NOTE)
    return TwoPhotonSpotPlan(result, light)


def finish_two_photon_spot(
    plan: TwoPhotonSpotPlan, should_stop: Callable[[], bool] = _go_on
) -> TwoPhotonSpot:
    """Measure and draw the spot of a plan.

    Raises
    ------
    TwoPhotonStopped
        If ``should_stop`` says so.
    """
    result, light = plan.result, plan.light
    if light is None:
        return result
    light = replace(light, should_stop=should_stop)
    at_mm, peak = _brightest_point(light)
    widths = _widths_mm(light, at_mm, peak)
    perfect = light.without_aberrations()
    at_middle, best_peak = _brightest_point(perfect)
    best_widths = _widths_mm(perfect, at_middle, best_peak)
    if not np.isfinite([widths, best_widths]).all():
        return replace(result, unavailable_reason=TOO_ABERRATED_REASON)
    half_along = PICTURE_WIDTHS_ALONG * widths[2]
    half_across = max(PICTURE_WIDTHS_ACROSS * widths[:2].max(), PICTURE_SHAPE * half_along)
    across = np.linspace(-half_across, half_across, PICTURE_POINTS)
    along = np.linspace(-half_along, half_along, PICTURE_POINTS)
    return replace(
        result,
        width_um=_in_um(widths),
        best_width_um=_in_um(best_widths),
        peak_share=(peak / best_peak) ** 2,
        focus_offset_um=1000.0 * (light.focus_offset_mm + float(at_mm[2] * light.direction[2])),
        across_um=1000.0 * across,
        along_um=1000.0 * along,
        face_on=(light.intensity(0, 1, across, across, at_mm) / peak) ** 2,
        side_on=(light.intensity(2, 0, along, across, at_mm) / peak) ** 2,
    )


def _in_um(widths_mm: np.ndarray) -> tuple[float, float, float]:
    x, y, z = (1000.0 * float(width) for width in widths_mm)
    return x, y, z


def _what_is_included(state: OpticalState, light: FocusedLight) -> str:
    """What the spot does and does not count, in a sentence or two: it depends on what the last
    lens is, which under a microscope is the objective."""
    lenses = [element for element in state.focusing_elements if not is_window(element)]
    last = lenses[-1] if lenses else None
    if not isinstance(last, PlacedLens) or not (last.is_paraxial or last.is_black_box):
        return TISSUE_NOTE
    if last.is_black_box:
        return BLACK_BOX_NOTE.format(name=last.name)
    # The same beam through a lens that obeys the sine condition, as an objective does: a beam of
    # radius h makes NA = h / f, where an ideal lens makes n h / sqrt((n f)^2 + h^2)
    own = light.numerical_aperture
    real = own / math.sqrt(max(1.0 - (own / light.index) ** 2, 1e-6))
    if last.aberrations is None and real > (1.0 + NA_WORTH_A_NOTE) * own:
        return f"{IDEAL_LENS_NOTE}. {IDEAL_NA_NOTE.format(own=own, real=real)}"
    return IDEAL_LENS_NOTE


@dataclass
class TwoPhotonScanPlan:
    """The light at each angle of a sweep, traced and ready for ``finish_two_photon_scan``."""

    result: TwoPhotonScan
    lights: list[FocusedLight | str] = field(default_factory=list)


def compute_two_photon_scan(
    state: OpticalState, max_angle_deg: float | None = None, points: int = SCAN_POINTS
) -> TwoPhotonScan:
    """The two-photon spot's size and signal for the selected field swung from 0 to the largest
    angle, as ``wavefront_results.compute_wavefront_vs_field`` swings it. The spot is measured at
    its own focus at each angle, wherever the image plane is.

    Raises
    ------
    ValueError
        If the angle or the number of points is out of range.
    """
    return finish_two_photon_scan(prepare_two_photon_scan(state, max_angle_deg, points))


def prepare_two_photon_scan(
    state: OpticalState, max_angle_deg: float | None = None, points: int = SCAN_POINTS
) -> TwoPhotonScanPlan:
    """Trace what ``compute_two_photon_scan`` needs. The rest needs no Optiland, so may be done on
    another thread."""
    max_angle = checked_max_angle(state, max_angle_deg, points)
    selected = state.selected_field
    result = TwoPhotonScan(state.selected_field_index, selected.wavelength_nm)
    reason = two_photon_reason(state) or why_no_sweep(state)
    if reason:
        return TwoPhotonScanPlan(replace(result, unavailable_reason=reason))
    angles = np.linspace(0.0, max_angle, points)
    lights = _at_focus(state, [swung_to_angle(state, selected, angle) for angle in angles])
    result.angles_deg = angles
    result.angle_label = scanners.sweep_angle_label(state)
    reasons = [each for each in lights if isinstance(each, str)]
    if len(reasons) == len(lights):
        result.unavailable_reason = reasons[0]
    return TwoPhotonScanPlan(result, lights)


def finish_two_photon_scan(
    plan: TwoPhotonScanPlan, should_stop: Callable[[], bool] = _go_on
) -> TwoPhotonScan:
    """Measure the spot at each angle of a plan. ``should_stop`` is asked before each plane.

    Raises
    ------
    TwoPhotonStopped
        If ``should_stop`` says so.
    """
    result = plan.result
    if result.unavailable_reason:
        return result
    count = len(plan.lights)
    widths, best = np.full((3, count), np.nan), np.full((3, count), np.nan)
    signal, peak_signal, through = (np.full(count, np.nan) for _each in range(3))
    for number, light in enumerate(plan.lights):
        if isinstance(light, str):
            continue
        light = replace(light, should_stop=should_stop)
        at_mm, peak = _brightest_point(light)
        measured = _widths_mm(light, at_mm, peak)
        if not np.isfinite(measured).all():
            continue
        perfect = light.without_aberrations()
        best[:, number] = 1000.0 * _widths_mm(perfect, *_brightest_point(perfect))
        widths[:, number] = 1000.0 * measured
        signal[number] = _whole_signal(light, measured[2] / best[2, number] * 1e3)
        peak_signal[number], through[number] = peak**2, light.power
    seen = np.flatnonzero(np.isfinite(signal))
    if not seen.size:
        return replace(result, unavailable_reason=TOO_ABERRATED_REASON)
    return replace(
        result,
        width_um=widths,
        best_width_um=best,
        signal=signal / signal[seen[0]],
        peak_signal=peak_signal / peak_signal[seen[0]],
        light_through=through,
    )


# ------------------------------------------------------------------------- in words


def size_text(size_um: float) -> str:
    """A size to three figures, in um below a millimetre, e.g. "0.847 µm" or "1.24 mm"."""
    if not math.isfinite(size_um):
        return "-"
    size, unit = (size_um, "µm") if size_um < 1000.0 else (size_um / 1000.0, "mm")
    decimals = max(0, 2 - math.floor(math.log10(size))) if size > 0.0 else 2
    return f"{size:.{min(decimals, 3)}f} {unit}"


def spot_text(result: TwoPhotonSpot) -> str:
    """The spot's sizes in a line, or why there are none."""
    if result.unavailable_reason:
        return result.unavailable_reason
    sizes, best = (
        " x ".join(size_text(width) for width in widths)
        for widths in (result.width_um, result.best_width_um)
    )
    return f"{sizes} in x, y and z (at best {best})"


def light_text(result: TwoPhotonSpot) -> str:
    """The light that makes the spot, e.g. "920 nm, NA 0.49 in air, unpolarised"; and how far the
    spot is from the image plane, where that is more than half its length."""
    text = (
        f"{result.wavelength_nm:g} nm, NA {result.numerical_aperture:.2f} in "
        f"{material_in_text(result.medium)}, {result.polarisation}"
    )
    if abs(result.focus_offset_um) > 0.5 * result.width_um[2]:
        side = "behind" if result.focus_offset_um > 0.0 else "in front of"
        text += f". Brightest {size_text(abs(result.focus_offset_um))} {side} the image plane"
    return text
