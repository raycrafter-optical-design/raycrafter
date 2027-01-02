"""What a scan does to a two-photon image: how bright three kinds of sample are, and how they look,
over both angles of a scan (#649).

What a low Strehl ratio costs depends on what is imaged. ``compute_two_photon_images`` takes the light
at the focus (``two_photon_light``) at 5 x 5 points of the scan and images three invented samples
(``two_photon_samples``) with it: cell bodies, dendrites with spines, axons.

**Brightness** is the mean two-photon signal over the structures in the focal plane, for the same laser
power; what the structures above and below add is in it. With S(u) the squared intensity of the light at
u from its brightest point, and f the sample (its label at each point), the image at r is the sum of
S(u) f(r + u) over u, and its mean over the structures (each point by its label) is the sum of S(u)
C(u), where C is the mean of f at u from a point of the structures (``Sample.own_correlation``). C is
worked out once for each sample, so a scan point costs one product and needs no image. Every depth of
the sample is the focal plane in turn.

**The pictures** are of nine points of the scan: the sample folded with the spot, plane by plane. Each
is of another piece of the block, at another depth, as nine fields of view of one tissue would be. The
pieces are chosen to be alike in brightness and in how full they are (``SampleKind.pictures_at_um``).

**Each point is at its own best focus**, the brightest point of its light, whatever is set for field
curvature: a thick sample has something in focus at every depth.

**How far it goes.** S is taken on planes as far from the focus as ``FocusedLight.volume_half_length_mm``
and across the whole cone on each. Further out the light is that of the rays, spread over tens of um, and
meets the sample's mean: 8 % of the signal of a sample that fills all of space at NA 0.5. The same
mean stands for the sample beyond half the depth of its block, where the repeat of the block
would begin to count: beyond the deepest block the light is only summed, on coarser points. A focus
longer than ``LONGEST_SPOT_UM`` has no images.

**Checks** (``test_two_photon_images``): one tiny bead gives the ratio of ``two_photon``'s
``peak_signal``, a sample that fills all of space that of its ``signal``.

Not counted: scattering, absorption, noise, bleaching, saturation, and light lost on the way to the detector.

It has no Qt code.
"""

from __future__ import annotations

import copy
import math
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field, replace

import numpy as np
from scipy import fft
from scipy.interpolate import PchipInterpolator, RectBivariateSpline, RegularGridInterpolator

from raycrafter.core import field_names, scanners
from raycrafter.core.design_fingerprint import whole_fingerprint
from raycrafter.core.evaluation_plane import evaluated_state
from raycrafter.core.scan_map import (
    _largest_angle_deg,
    map_scanners,
    same_map_field_index,
    scan_grid,
    scan_map_reason,
)
from raycrafter.core.state import OpticalState
from raycrafter.core.thin_lens_note import thin_lens_note
from raycrafter.core.two_photon import (
    LEANING_REASON,
    _brightest_point,
    _signal_between,
    two_photon_reason,
)
from raycrafter.core.two_photon_light import (
    VOLUME_POINT_STEP,
    FocusedLight,
    TwoPhotonStopped,
    go_on,
    lights_at_focus,
)
from raycrafter.core.two_photon_samples import (
    BLOCK_UNIT_UM,
    SAMPLES,
    SEED,
    Sample,
    SampleKind,
    make_sample,
    over_all_turns,
)
from raycrafter.core.wavefront import SWEEP_PUPIL_SAMPLES, trace_wavefronts

GRID_POINTS = 5  # each way; the pictures are of every other one
# The finest voxels: this wide, or as the light needs (``VOLUME_POINT_STEP``) if that is less, and
# this long, or this share of the spot's length.
LARGEST_STEP_UM = 0.25
LARGEST_DEPTH_STEP_UM = 1.0
DEPTH_STEP_SHARE = 0.2
# A spot longer than this (um, the shortest over the scan, with no aberrations) shows a cell body
# with much of what is above and below it: no image to judge a scan by. At 920 nm in water, NA 0.23.
LONGEST_SPOT_UM = 30.0
LONG_SPOT_REASON = (
    "The focus here is some {length:.0f} µm long, too long to tell one cell from those above and "
    "below it. Images are simulated for a focus under {limit:.0f} µm: put in an objective"
)
# Scan points whose Strehl ratios differ by less than this count as one in ``falling_line``.
SAME_STREHL = 0.02
LINE_POINTS = 60
# The brightest point of the picture that is drawn white is brighter than this share of the points.
WHITE_SHARE = 0.999


@dataclass
class TwoPhotonImages:
    """How bright three samples are over a scan, and how they look.

    Arrays over the scan have a row for each of ``up_deg`` and a column for each of ``across_deg``,
    lowest angle first, as a ``ScanMapResult``'s. NaN where there is no spot.

    Attributes
    ----------
    wavelength_nm : float
    sample_names : list of str
    across_name, up_name : str
        The two scanners (``field_names.axis_names``).
    across_deg, up_deg : numpy.ndarray
        Their scan angles (optical, degrees).
    strehl : numpy.ndarray
        The peak intensity over that of the same light with no aberrations.
    light_through : numpy.ndarray
        The share of the light that is not cut off on the way.
    brightness : numpy.ndarray
        For each sample (first index), the brightness over that at the brightest scan point.
    brightness_uncut : numpy.ndarray
        The same as if no light were cut off: over the square of ``light_through``.
    pictures : list of numpy.ndarray
        For each sample the images at 3 x 3 scan points (rows up, columns across, y, x), 0 to 1 on
        one scale; y goes up. NaN where there is no spot.
    picture_um : list of float
        The side of each sample's images.
    picture_columns, picture_rows : list of int
        Which of ``across_deg`` and of ``up_deg`` the images are at.
    thin_lens_note : str
        That a strong paraxial lens hides part of the aberrations (``core.thin_lens_note``), or "".
    missing_reason : str
        Why there is no spot at some of the points; "" if there is one at each.
    unavailable_reason : str
        Why there is nothing to show; "" if there is.
    """

    wavelength_nm: float
    sample_names: list[str] = field(default_factory=list)
    across_name: str = ""
    up_name: str = ""
    across_deg: np.ndarray = field(default_factory=lambda: np.empty(0))
    up_deg: np.ndarray = field(default_factory=lambda: np.empty(0))
    strehl: np.ndarray = field(default_factory=lambda: np.empty((0, 0)))
    light_through: np.ndarray = field(default_factory=lambda: np.empty((0, 0)))
    brightness: np.ndarray = field(default_factory=lambda: np.empty((0, 0, 0)))
    brightness_uncut: np.ndarray = field(default_factory=lambda: np.empty((0, 0, 0)))
    pictures: list[np.ndarray] = field(default_factory=list)
    picture_um: list[float] = field(default_factory=list)
    picture_columns: list[int] = field(default_factory=list)
    picture_rows: list[int] = field(default_factory=list)
    thin_lens_note: str = ""
    missing_reason: str = ""
    unavailable_reason: str = ""


# ------------------------------------------------------------------------- the spot


@dataclass
class SpotPlane:
    """The squared intensity over a plane across the light, summed over each voxel's volume."""

    depth_index: int  # of the plane, in depth steps from the brightest point
    values: np.ndarray  # (y, x), odd counts, the middle on the brightest point


class SpotVolume:
    """The squared intensity of a light round its brightest point, in voxels (um).

    ``planes`` gives it plane by plane, no further than ``keep_um`` each way; ``beyond`` is the
    sum of it further along the light than those."""

    def __init__(
        self,
        light: FocusedLight,
        step_um: float,
        depth_step_um: float,
        keep_um: float = math.inf,
    ) -> None:
        self.light = light
        self.step_um, self.depth_step_um = step_um, depth_step_um
        self.at_mm, self.peak = _brightest_point(light)
        half_um = self.reach_um(light)
        keep = int(min(keep_um, 1e6) / depth_step_um + 1e-6)
        at_um = 1000.0 * float(self.at_mm[2])
        self.first = max(math.ceil((-half_um - at_um) / depth_step_um), -keep)
        self.last = min(math.floor((half_um - at_um) / depth_step_um), keep)
        start_mm = 0.001 * (at_um + (self.first - 0.5) * depth_step_um)
        end_mm = 0.001 * (at_um + (self.last + 0.5) * depth_step_um)
        # As ``two_photon._whole_signal``: a plane's sum falls as one over the square of its distance
        half_mm = 0.001 * half_um
        far_start, far_end = max(half_mm, -start_mm), max(half_mm, end_mm)
        self.beyond = light.power**2 * light.far_sum_mm * (1.0 / far_start + 1.0 / far_end)
        if far_start > -start_mm:
            self.beyond += _signal_between(light, -far_start, start_mm)
        if far_end > end_mm:
            self.beyond += _signal_between(light, end_mm, far_end)

    @staticmethod
    def reach_um(light: FocusedLight) -> float:
        """How far each way from the light's origin the planes go."""
        return 1000.0 * light.volume_half_length_mm

    def planes(self) -> Iterator[SpotPlane]:
        """Each ``SpotPlane``, over as much of it as light reaches."""
        light, step_mm = self.light, 0.001 * self.step_um
        numbers = np.arange(self.first, self.last + 1)
        depths_mm = 0.001 * self.depth_step_um * numbers
        off_mm = float(np.hypot(*self.at_mm[:2]))
        reach_mm = light.volume_reach_mm(depths_mm + self.at_mm[2]) + off_mm
        counts = 2 * np.ceil(0.5 * reach_mm / step_mm).astype(int)  # even: ``_halved``
        most = int(counts.max())
        across = step_mm * np.arange(-most, most + 1)
        along_u = light.waves_along(0, across, single_precision=True)
        along_v = light.waves_along(1, across, single_precision=True).T
        voxel_mm3 = step_mm**2 * 0.001 * self.depth_step_um
        for number, depth_mm, count in zip(numbers, depths_mm, counts):
            inside = slice(most - count, most + count + 1)
            at_mm = self.at_mm + np.array([0.0, 0.0, depth_mm])
            values = light.intensity_of(along_u[:, inside], along_v[inside], at_mm)
            yield SpotPlane(int(number), values.astype(float) ** 2 * voxel_mm3)


def _halved(values: np.ndarray) -> np.ndarray:
    """A plane on every other point each way, each with half of its neighbours': the same sum."""
    for _axis in range(2):
        kept = values[::2].copy()
        kept[:-1] += 0.5 * values[1::2]
        kept[1:] += 0.5 * values[1::2]
        values = kept.T
    return values


def _folded(values: np.ndarray, size: int) -> np.ndarray:
    """A plane round a middle point laid over a block that repeats after ``size`` points, its
    middle on point 0."""
    half = values.shape[0] // 2
    places = np.arange(-half, half + 1) % size
    block = np.zeros((size, size))
    if places.size <= size:
        block[np.ix_(places, places)] = values
    else:  # some points of the block get several
        np.add.at(block, np.ix_(places, places), values)
    return block


# ------------------------------------------------------------------------ the samples


class PreparedSample:
    """A sample ready to be looked at with any spot that reaches no further than ``reach_planes``
    along the light: its correlation with its own structures, and its planes."""

    def __init__(self, sample: Sample, coarseness: int, reach_planes: int) -> None:
        self.coarseness = coarseness
        deep, _rows, self.size = sample.filled.shape
        self.mean = sample.share_filled
        self.reach = min(reach_planes, deep // 2)
        # Only the distances that are used are kept: index 0 is ``-self.reach``
        near = np.arange(-self.reach, self.reach + 1)
        self.correlation = over_all_turns(sample.own_correlation(near % deep))
        seen = sample.filled if sample.background is None else sample.filled + sample.background
        self.mean_seen = float(seen.mean(dtype=float))
        self.plane_waves = fft.rfft2(seen)

    def look(
        self, spot: SpotVolume, planes: Sequence[SpotPlane], shown_plane: int | None = None
    ) -> tuple[float, np.ndarray | None]:
        """The brightness of the structures under a spot and, if asked for, the image of a
        plane of the whole block (``shown_plane``). Light further off than half the block's depth meets the mean."""
        near = [plane for plane in planes if abs(plane.depth_index) <= self.reach]
        far = [plane for plane in planes if abs(plane.depth_index) > self.reach]
        beyond = spot.beyond + sum(float(plane.values.sum()) for plane in far)
        brightness = self.mean * beyond
        waves = np.zeros(self.plane_waves.shape[1:], np.complex128)
        for plane in near:
            values = plane.values if self.coarseness == 1 else _halved(plane.values)
            folded = _folded(values, self.size)
            brightness += float(np.sum(folded * self.correlation[self.reach + plane.depth_index]))
            if shown_plane is not None:
                meets = (shown_plane + plane.depth_index) % len(self.plane_waves)
                waves += self.plane_waves[meets] * fft.rfft2(folded).conj()
        if shown_plane is None:
            return brightness, None
        return brightness, fft.irfft2(waves, s=(self.size, self.size)) + self.mean_seen * beyond


def steps_um(lights: Sequence[FocusedLight], finer: float = 1.0) -> tuple[float, float]:
    """The size of the spot's voxels across and along the light (um): what the sharpest of some lights
    needs, or less, so that a whole number of them fills the samples' blocks."""
    across = min(1000.0 * VOLUME_POINT_STEP * light.wavelength_mm / light.cone for light in lights)
    along = min(1000.0 * DEPTH_STEP_SHARE * light.expected_widths_mm[2] for light in lights)
    steps = (min(across, LARGEST_STEP_UM), min(float(along), LARGEST_DEPTH_STEP_UM))
    step, depth_step = (
        BLOCK_UNIT_UM / fft.next_fast_len(math.ceil(finer * BLOCK_UNIT_UM / each - 1e-9), real=True)
        for each in steps
    )
    return step, depth_step


# ------------------------------------------------------------------------- results


def two_photon_images_reason(state: OpticalState) -> str:
    """Why there are no images over the scan, as far as can be told without tracing; else ""."""
    return two_photon_reason(state) or scan_map_reason(state)


def images_fingerprint(state: OpticalState) -> str:
    """A text that is the same for designs that have the same images: names, the detector,
    tolerances, how field curvature is judged, which position of the scan is selected and so on do
    not count."""
    state = copy.copy(state)
    state.selected_field_index = same_map_field_index(state)
    plain = OpticalState()
    for name in (
        "assembly_names",
        "imported_from",
        "rays_per_field",
        "detector",
        "tolerances",
        "tissue_phantom",
        "emitter",
        "source_power_mw",
        "ignore_field_curvature",
        "colour_rule",
        "colour_rule_automatic",
    ):
        setattr(state, name, getattr(plain, name))
    state.elements = [replace(element, label="") for element in state.elements]
    state.fields = [replace(light, colour=None) for light in state.fields]
    return whole_fingerprint(state)


def images_to_come(state: OpticalState, kinds: Sequence[SampleKind] = SAMPLES) -> TwoPhotonImages:
    """What is known before anything is worked out: the samples, the scan positions, and that there
    is no spot at any of them yet; or why there will be nothing. At once."""
    state = evaluated_state(state)
    result = TwoPhotonImages(
        state.selected_field.wavelength_nm, sample_names=[kind.name for kind in kinds]
    )
    result.unavailable_reason = two_photon_images_reason(state)
    pair = map_scanners(state)
    if result.unavailable_reason or pair is None:
        return result
    mirrors = scanners.scanning_mirrors(state)
    result.across_deg, result.up_deg = (
        np.linspace(-1.0, 1.0, GRID_POINTS) * _largest_angle_deg(mirrors[number]) for number in pair
    )
    names = field_names.axis_names(state)
    result.across_name, result.up_name = (names[number] for number in pair)
    shown = list(range(0, GRID_POINTS, 2))
    result.picture_rows = result.picture_columns = shown
    result.picture_um = [kind.picture_um for kind in kinds]
    result.pictures = [_on_one_scale({}, len(shown)) for _kind in kinds]
    return result


def compute_two_photon_images(
    state: OpticalState,
    kinds: Sequence[SampleKind] = SAMPLES,
    should_stop: Callable[[], bool] = go_on,
    seed: int = SEED,
    finer: float = 1.0,
) -> TwoPhotonImages:
    """The brightness of the samples over the selected field's scan, and their pictures at nine of
    its points (see the module docstring). 10 to 20 seconds.

    ``seed`` makes other samples, and ``finer`` voxels that many times smaller, to see what they change.

    Raises
    ------
    TwoPhotonStopped
        If ``should_stop``, which is asked before each plane, says so.
    """
    state = evaluated_state(state)
    result = images_to_come(state, kinds)
    pair = map_scanners(state)
    if result.unavailable_reason or pair is None:
        return result
    across, up = pair
    angles = result.across_deg, result.up_deg
    selected = state.selected_field
    signs = field_names.axis_signs(state)
    fields = scan_grid(selected, across, up, signs[across] * angles[0], signs[up] * angles[1])
    lights = _all_as_objective(lights_at_focus(state, fields))
    corners = [fields[0], fields[-1]]
    result.thin_lens_note = thin_lens_note(
        state, trace_wavefronts(state, corners, SWEEP_PUPIL_SAMPLES)
    )
    found = [light for light in lights if not isinstance(light, str)]
    result.missing_reason = next((light for light in lights if isinstance(light, str)), "")
    if not found:
        result.unavailable_reason, result.pictures = result.missing_reason, []
        return result
    spots = [
        None if isinstance(light, str) else replace(light, should_stop=should_stop)
        for light in lights
    ]
    middle = min(found, key=lambda light: float(light.expected_widths_mm[2]))
    length_um = 1000.0 * float(middle.expected_widths_mm[2])
    if length_um > LONGEST_SPOT_UM:
        result.unavailable_reason = LONG_SPOT_REASON.format(
            length=float(f"{length_um:.2g}"), limit=LONGEST_SPOT_UM
        )
        result.pictures = []
        return result
    steps = steps_um(found, finer)
    reach_um = max(SpotVolume.reach_um(light) for light in found)
    samples = []
    for kind in kinds:
        if should_stop():
            raise TwoPhotonStopped
        sample = make_sample(kind, *steps, seed)
        samples.append(PreparedSample(sample, kind.coarseness, round(reach_um / steps[1])))
    _look_everywhere(result, spots, kinds, samples, steps)
    return result


def _look_everywhere(
    result: TwoPhotonImages,
    lights: list[FocusedLight | None],
    kinds: Sequence[SampleKind],
    samples: list[PreparedSample],
    steps: tuple[float, float],
) -> None:
    """Work out the brightness of every sample at every scan point, and the images at nine of them."""
    points = (result.up_deg.size, result.across_deg.size)
    shown = result.picture_rows
    strehl, through = np.full(points, np.nan), np.full(points, np.nan)
    signal = np.full((len(kinds), *points), np.nan)
    images: list[dict[tuple[int, int], np.ndarray]] = [{} for _kind in kinds]
    for number, light in enumerate(lights):
        if light is None:
            continue
        place = row, column = divmod(number, points[1])
        spot = SpotVolume(light, *steps, keep_um=0.5 * max(kind.depth_um for kind in kinds))
        planes = list(spot.planes())
        perfect_peak = _brightest_point(light.without_aberrations())[1]
        strehl[place], through[place] = spot.peak / perfect_peak, light.power
        picture = None
        if row in shown and column in shown:
            picture = shown.index(row), shown.index(column)
        for which, (kind, sample) in enumerate(zip(kinds, samples)):
            if picture is None:
                signal[(which, *place)], _none = sample.look(spot, planes)
                continue
            middle = kind.pictures_at_um[picture[0] * len(shown) + picture[1]]
            plane = round(middle[2] / steps[1])
            signal[(which, *place)], image = sample.look(spot, planes, plane)
            if image is not None:
                images[which][picture] = _piece(image, kind, middle)
    result.strehl, result.light_through = strehl, through
    result.brightness = _over_brightest(signal)
    result.brightness_uncut = _over_brightest(signal / through**2)
    result.pictures = [_on_one_scale(each, len(shown)) for each in images]


def _over_brightest(signal: np.ndarray) -> np.ndarray:
    """Each sample's values over the largest of them."""
    return signal / np.nanmax(signal, axis=(1, 2), keepdims=True)


def _piece(
    image: np.ndarray, kind: SampleKind, middle_um: tuple[float, float, float]
) -> np.ndarray:
    """The piece of a block's image round a place that is shown."""
    size = image.shape[0]
    step_um = kind.width_um / size
    count = round(kind.picture_um / step_um)
    rows, columns = (
        (round(middle / step_um) - count // 2 + np.arange(count)) % size
        for middle in (middle_um[1], middle_um[0])
    )
    return image[np.ix_(rows, columns)]


def _on_one_scale(images: dict[tuple[int, int], np.ndarray], count: int) -> np.ndarray:
    """A sample's images as one array (``TwoPhotonImages.pictures``)."""
    shape = next(iter(images.values())).shape if images else (1, 1)
    together = np.full((count, count, *shape), np.nan, np.float32)
    for place, image in images.items():
        together[place] = image
    if images:
        brightest = max(float(np.quantile(image, WHITE_SHARE)) for image in images.values())
        together = np.clip(together / brightest, 0.0, 1.0)
    return together


def _all_as_objective(lights: list[FocusedLight | str]) -> list[FocusedLight | str]:
    """Where the ideal lens is taken as an objective in the middle of the scan, no light it does not
    take: see ``two_photon.prepare_two_photon_scan``."""
    middle = lights[len(lights) // 2]
    if isinstance(middle, str) or not middle.as_objective:
        return lights
    return [
        light if isinstance(light, str) or light.as_objective else LEANING_REASON
        for light in lights
    ]


# ------------------------------------------------------------------ for the maps and the graph


def values_between(result: TwoPhotonImages, values: np.ndarray, count: int) -> np.ndarray:
    """Values at the scan points (rows up, columns across) at ``count`` by ``count`` points evenly
    over the scan: on a smooth surface through them, never above the largest or below 0. Where
    some have no value, straight between the others, and NaN round those."""
    across, up = (
        np.linspace(each[0], each[-1], count) for each in (result.across_deg, result.up_deg)
    )
    if np.isfinite(values).all():
        between = RectBivariateSpline(result.up_deg, result.across_deg, values)(up, across)
    else:
        rows, columns = np.meshgrid(up, across, indexing="ij")
        between = RegularGridInterpolator((result.up_deg, result.across_deg), values)(
            (rows, columns)
        )
    return np.clip(between, 0.0, float(np.nanmax(values)))


def falling_line(strehl: np.ndarray, brightness: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """A smooth line through a sample's brightness against the Strehl ratio, which never rises as the
    Strehl ratio falls, from the lowest Strehl ratio to the highest (both arrays empty if those are
    too close for a line).

    Points that are ``SAME_STREHL`` are taken together, neighbours out of order are averaged until none is
    (isotonic regression), and a monotone cubic (PCHIP) goes through what is left."""
    known = np.isfinite(strehl) & np.isfinite(brightness)
    x, y = strehl[known], brightness[known]
    if x.size < 2 or np.ptp(x) < SAME_STREHL:
        return np.empty(0), np.empty(0)
    order = np.argsort(x)
    x, y = x[order], y[order]
    groups: list[list[float]] = []  # mean x, mean y, how many
    first = -math.inf
    for each_x, each_y in zip(x, y):
        if each_x - first < SAME_STREHL:
            groups[-1] = _merged(groups[-1], [each_x, each_y, 1.0])
        else:
            first = each_x
            groups.append([each_x, each_y, 1.0])
        while len(groups) > 1 and groups[-2][1] > groups[-1][1]:
            last = groups.pop()
            groups[-1] = _merged(groups[-1], last)
    if len(groups) < 2:
        return np.empty(0), np.empty(0)
    middles = np.array(groups)
    line_x = np.linspace(middles[0, 0], middles[-1, 0], LINE_POINTS)
    return line_x, PchipInterpolator(middles[:, 0], middles[:, 1])(line_x)


def _merged(one: list[float], other: list[float]) -> list[float]:
    """Two groups of points as one: the mean of each value, and how many."""
    count = one[2] + other[2]
    return [(one[i] * one[2] + other[i] * other[2]) / count for i in (0, 1)] + [count]
