"""What a combination of lenses must do as a SCAN LENS, for the search over catalogue lenses
(#593, recipe C): ``ScanTask``, a ``lens_search.SearchTask`` with a scan mirror in front.

A scan lens differs from a tube lens in four ways, and all are here:

- **The mirror goes where the lens wants it.** The beam turns about the mirror, so the mirror is
  the pupil. Each combination has its mirror at its front focal point, where the middle of every
  beam leaves square to the image (telecentric), or as near to it as the scanner's room and the
  greatest distance allow (``pupil_distances``).
- **The field must be even.** The image plane is put where the WORST point of the field is best
  (``even_focus``), and the merit follows the worst point rather than the mean.
- **More than the wavefront counts.** A combination whose beams reach the image at an angle or
  whose spot does not move in step with the mirror is useless in front of a tube lens, however
  sharp its points. Both have limits, and what is over a limit is added to the merit.
- **The focal length is held.** The last gap is always set so that the focal length is the one
  asked for. ``focal_tolerance`` only lets through what no last gap can give; a cost for every
  per cent then has the other gaps moved until one can, if any does.

It has no Qt code.
"""

from __future__ import annotations

from dataclasses import dataclass, fields, replace

import numpy as np

from raycrafter.core import fast_trace
from raycrafter.core.fast_trace import Light, Traced
from raycrafter.core.lens_search import NOT_ALLOWED, SearchTask, Stop
from raycrafter.core.mount_presets import DEFAULT_MOUNT, MountPreset
from raycrafter.core.mounting_loss import mounting_loss_waves

# Waves of merit added for each degree, or each per cent, over a limit ...
WAVES_PER_DEGREE_OVER = 0.1
WAVES_PER_PERCENT_OVER = 0.05
WAVES_PER_TIMES_BOW = 1.0  # for a focal plane twice as curved as allowed
WAVES_PER_PERCENT_OF_FOCAL_LENGTH = 0.1  # for a focal length that is not the one asked for
# ... and for each degree within it: of two designs as sharp, the more telecentric is first
WAVES_PER_DEGREE_WITHIN = 0.002
F_THETA = "f-theta"
F_TAN_THETA = "f-tan-theta"
POLISH_ROUNDS = 24
# The merit is this power mean of the RMS errors over the fields and wavelengths: close to the
# worst of them, yet smooth
EVENNESS_POWER = 8
_FOCUS_TRIALS = 33  # image planes tried by ``even_focus``


@dataclass
class ScanTask(SearchTask):
    """A scan lens: ``SearchTask`` with the mirror in front. ``pupil_distance_mm`` is not used:
    each combination has its own (``pupil_distances``).

    Attributes
    ----------
    least_mirror_room_mm : float
        The least distance along the axis from the mirror to the nearest glass of the first
        lens (its vertex, or its rim if the front is concave): the room the scanner needs.
    most_mirror_distance_mm : float
        The greatest distance from the mirror to the first vertex.
    telecentric_limit_deg : float
        The greatest angle to the axis at which the middle of a beam may reach the image.
    scan_law : str
        ``F_THETA`` (the spot's height is the focal length times the angle) or ``F_TAN_THETA``
        (times its tangent, as a camera lens).
    scan_error_limit_percent : float
        How far the spot's height at any angle may be from the law.
    focal_length_waves : float
        Waves of merit added for each per cent that the focal length is off.
    mounting_loss_weight : float
        How much of ``mounting_loss_waves`` goes into the merit, added as squares: the search is
        then for what is good as built. 0 for quality on paper alone.
    mount : MountPreset
        How far off the lenses may be, for that.
    mirror_nearer : float
        How much nearer than the front focal point the mirror starts, as a share of
        ``mirror_slack_mm``: the light is narrower then at every lens behind it.
    largest_bow_mm : float
        How far the best foci of the field may lie from each other along the axis.
    """

    least_mirror_room_mm: float = 18.0
    most_mirror_distance_mm: float = 100.0
    telecentric_limit_deg: float = 1.0
    scan_law: str = F_THETA
    scan_error_limit_percent: float = 3.0
    focal_length_waves: float = WAVES_PER_PERCENT_OF_FOCAL_LENGTH
    mounting_loss_weight: float = 0.0
    mount: MountPreset = DEFAULT_MOUNT
    mirror_nearer: float = 0.0
    largest_bow_mm: float = np.inf

    @property
    def mirror_slack_mm(self) -> float:
        """How far the mirror may be from the front focal point before the beams reach the
        image at more than ``telecentric_limit_deg`` (to first order)."""
        limit, field = np.tan(np.deg2rad([self.telecentric_limit_deg, self.light.field_deg]))
        return float(self.focal_length_mm * limit / field) if field else np.inf

    def telecentric_distances(self, combination: np.ndarray, gaps_mm: np.ndarray) -> np.ndarray:
        """The front focal distance of each combination: from the mirror to the first vertex
        for beams that leave square to the image, to first order."""
        reference = self.light.reference
        matrix = fast_trace.whole_matrix(self.lenses, combination, gaps_mm, reference)
        with np.errstate(all="ignore"):
            return -matrix[:, 3] / matrix[:, 2]

    def nearest_mirror(self, first: np.ndarray) -> np.ndarray:
        """The smallest distance from the mirror to the first vertex that leaves the scanner
        its room, by first lens: a concave front has its rim in front of its vertex."""
        rim = fast_trace.sag(self.lenses.front_curvature[first], self.lenses.outer_radius[first])
        return self.least_mirror_room_mm + np.maximum(0.0, -rim)

    def pupil_distances(self, combination: np.ndarray, gaps_mm: np.ndarray) -> np.ndarray:
        """The mirror at the front focal point, or as near to it as allowed."""
        wanted = self.telecentric_distances(combination, gaps_mm)
        nearest = self.nearest_mirror(combination[:, 0])
        wanted = np.where(np.isfinite(wanted), wanted, nearest)
        if self.mirror_nearer:
            wanted = wanted - self.mirror_nearer * self.mirror_slack_mm
        return np.clip(wanted, nearest, np.maximum(nearest, self.most_mirror_distance_mm))

    def _focal_length_cost(self, combination: np.ndarray, gaps_mm: np.ndarray) -> np.ndarray:
        """Waves of merit for a focal length that is not the one asked for."""
        focal, _ = fast_trace.focal_and_back_focal_length(
            self.lenses, combination, gaps_mm, self.light.reference
        )
        off_percent = 100.0 * np.abs(focal / self.focal_length_mm - 1.0)
        off_percent = np.where(np.isfinite(off_percent), off_percent, 100.0)
        return self.focal_length_waves * np.maximum(0.0, off_percent - 1e-4)

    def _over(self, slope_deg: np.ndarray, scan_error: np.ndarray) -> np.ndarray:
        """Waves of merit for the angle at the image and the error of the scan."""
        return (
            WAVES_PER_DEGREE_WITHIN * np.minimum(slope_deg, self.telecentric_limit_deg)
            + WAVES_PER_DEGREE_OVER * np.maximum(0.0, slope_deg - self.telecentric_limit_deg)
            + WAVES_PER_PERCENT_OVER * np.maximum(0.0, scan_error - self.scan_error_limit_percent)
        )

    def penalty(
        self, combination: np.ndarray, gaps_mm: np.ndarray, pupil_distance_mm: np.ndarray
    ) -> np.ndarray:
        """To first order: the focal length, and the angle at the image, from how far the mirror
        is from the front focal point. (The error of the scan is a matter of real rays.)"""
        off = np.abs(pupil_distance_mm - self.telecentric_distances(combination, gaps_mm))
        with np.errstate(all="ignore"):
            tan_field = np.tan(np.deg2rad(self.light.field_deg))
            slope_deg = np.rad2deg(np.arctan(off * tan_field / self.focal_length_mm))
        slope_deg = np.where(np.isfinite(slope_deg), slope_deg, 90.0)
        return self._over(slope_deg, np.zeros(len(combination))) + self._focal_length_cost(
            combination, gaps_mm
        )

    def with_mounting_loss(
        self,
        merit_waves: np.ndarray,
        combination: np.ndarray,
        gaps_mm: np.ndarray,
        pupil_distance_mm: np.ndarray,
    ) -> np.ndarray:
        """An error on paper [n], with what errors of mounting should add to it."""
        if not self.mounting_loss_weight:
            return merit_waves
        loss = mounting_loss_waves(
            self.lenses, combination, gaps_mm, pupil_distance_mm, self.light, self.mount
        )
        return np.hypot(merit_waves, self.mounting_loss_weight * loss)

    def scan_error_percent(self, traced: Traced) -> np.ndarray:
        """How far the spot is from where the law puts it, at the worst angle and wavelength,
        in per cent of the law's height there [n] (0 on the axis)."""
        angles = np.deg2rad(self.light.field_deg * np.asarray(self.light.relative_fields))
        height_mm = by_law(self.scan_law, self.focal_length_mm, angles)[:, None]
        off_axis = height_mm[:, 0] > 0.0
        if not off_axis.any():
            return np.zeros(len(traced.focus_mm))
        error = 100.0 * np.abs(np.abs(traced.height_mm[:, off_axis]) / height_mm[off_axis] - 1.0)
        return error.max(axis=(1, 2))

    def slope_deg(self, traced: Traced) -> np.ndarray:
        """The greatest angle to the axis at which the middle of a beam reaches the image [n]."""
        with np.errstate(invalid="ignore"):
            slope = np.rad2deg(np.arcsin(np.clip(np.abs(traced.slope), 0.0, 1.0))).max(axis=(1, 2))
        return np.where(np.isfinite(slope), slope, 90.0)

    def trace_at(
        self, combination: np.ndarray, gaps_mm: np.ndarray, pupil_distance_mm: np.ndarray
    ) -> tuple[Traced, np.ndarray]:
        """Real rays with the mirror at a given distance, at the plane that is best for the
        worst point of the field, and the merit: ``EVENNESS_POWER``'s mean of the wavefront
        errors and what errors of mounting add, plus what the focal length, the angle at the
        image and the error of the scan add."""
        light = light_for_bow(self.light, self.largest_bow_mm)
        traced = fast_trace.trace(self.lenses, combination, gaps_mm, pupil_distance_mm, light)
        bow_cost = over_bow_waves(traced, light, self.largest_bow_mm)
        even_focus(traced, self.light.own_focus, self.light.flat_field)
        merit = self.with_mounting_loss(
            even_merit(traced.rms_waves), combination, gaps_mm, pupil_distance_mm
        )
        merit = merit + bow_cost + self._focal_length_cost(combination, gaps_mm)
        error = self.scan_error_percent(traced)
        merit = merit + self._over(
            self.slope_deg(traced), np.where(np.isfinite(error), error, 100.0)
        )
        merit = np.where(traced.rim_use > 1.0, NOT_ALLOWED + np.minimum(merit, NOT_ALLOWED), merit)
        return traced, merit

    def trace(self, combination: np.ndarray, gaps_mm: np.ndarray) -> tuple[Traced, np.ndarray]:
        return self.trace_at(combination, gaps_mm, self.pupil_distances(combination, gaps_mm))


def by_law(scan_law: str, focal_length_mm: float, angles_rad: np.ndarray) -> np.ndarray:
    """The spot's height at each angle of the beam by a scan law."""
    return focal_length_mm * (angles_rad if scan_law == F_THETA else np.tan(angles_rad))


def even_merit(rms_waves: np.ndarray) -> np.ndarray:
    """The power mean of RMS errors [n, fields, wavelengths] over fields and wavelengths."""
    return (rms_waves**EVENNESS_POWER).mean(axis=(1, 2)) ** (1.0 / EVENNESS_POWER)


def light_for_bow(light: Light, largest_bow: float) -> Light:
    """The light to trace where the bow of the focal plane has a limit: with one plane for the whole
    field, from which ``over_bow_waves`` sees how far each point's own focus is. ``even_focus`` then
    gives each its own all the same."""
    return light if np.isinf(largest_bow) else replace(light, flat_field=True)


def over_bow_waves(traced: Traced, light: Light, largest_bow: float) -> np.ndarray | float:
    """Waves of merit for a focal plane more curved than allowed, in the unit of ``focus_mm``; before
    ``even_focus``, of light from ``light_for_bow``."""
    if np.isinf(largest_bow):
        return 0.0
    square = np.maximum(traced.focus_square[:, :, light.reference], 1e-30)
    bow = np.ptp(-traced.focus_linear[:, :, light.reference] / square, axis=1)
    times_over = np.where(np.isfinite(bow), bow / largest_bow - 1.0, 100.0)
    return WAVES_PER_TIMES_BOW * np.maximum(0.0, times_over)


def even_focus(traced: Traced, own_focus: bool = False, flat_field: bool = True) -> None:
    """Move the common image plane of each combination, in place, to where the worst field and
    wavelength is best: ``fast_trace`` puts it where the mean square error is least. ``own_focus``:
    each wavelength has a plane of its own (``Light.own_focus``); without ``flat_field`` each field
    has (``Light.flat_field``)."""
    if not len(traced.focus_mm):
        return
    usable = np.where(traced.rms_waves.max(axis=(1, 2)) < fast_trace.NO_RESULT)[0]
    count = len(usable)
    if not count:
        return
    fields, wavelengths = traced.rms_waves.shape[1:]
    fields_apart = 1 if flat_field else fields
    wavelengths_apart = wavelengths if own_focus else 1
    planes = fields_apart * wavelengths_apart
    # A row for each image plane, of the points that are judged on it: by combination, and then by
    # the fields and the wavelengths that have planes of their own
    by_shares = (
        count,
        fields_apart,
        fields // fields_apart,
        wavelengths_apart,
        wavelengths // wavelengths_apart,
    )

    def by_plane(values: np.ndarray) -> np.ndarray:
        return np.swapaxes(values.reshape(by_shares), 2, 3).reshape(count * planes, -1)

    def by_point(values: np.ndarray) -> np.ndarray:
        """Back from ``by_plane``."""
        swapped = (by_shares[0], by_shares[1], by_shares[3], by_shares[2], by_shares[4])
        return np.swapaxes(values.reshape(swapped), 2, 3).reshape(count, fields, wavelengths)

    square = by_plane(traced.focus_square[usable])
    linear = by_plane(traced.focus_linear[usable])
    at_mean = by_plane(traced.rms_waves[usable] ** 2)
    # Each point's own best plane: the best for the worst lies between the first and the last
    own = -linear / np.maximum(square, 1e-30)
    low, high = own.min(axis=1), own.max(axis=1)
    for _ in range(2):  # a grid, then a finer one about its best
        shares = np.linspace(0.0, 1.0, _FOCUS_TRIALS)
        shift = low[:, None] + (high - low)[:, None] * shares
        squared = (
            at_mean[:, None]
            + 2.0 * linear[:, None] * shift[..., None]
            + square[:, None] * shift[..., None] ** 2
        )
        best = squared.max(axis=2).argmin(axis=1)
        step = (high - low) / (_FOCUS_TRIALS - 1)
        chosen = shift[np.arange(len(shift)), best]
        low, high = chosen - step, chosen + step
    squared = at_mean + 2.0 * linear * chosen[:, None] + square * chosen[:, None] ** 2
    moved = by_point(np.repeat(chosen[:, None], square.shape[1], axis=1))
    traced.rms_waves[usable] = by_point(np.sqrt(np.maximum(squared, 0.0)))
    traced.focus_mm[usable] += moved[:, 0, wavelengths // 2]
    traced.focus_linear[usable] += traced.focus_square[usable] * moved
    # The middle of a beam lands elsewhere on another plane, by its slope there
    slope = traced.slope[usable]
    traced.height_mm[usable] += moved * slope / np.sqrt(1.0 - slope**2)


def polish(
    task: ScanTask,
    combination: np.ndarray,
    gaps_mm: np.ndarray,
    pupil_distance_mm: np.ndarray | None = None,
    rounds: int = POLISH_ROUNDS,
    stop: Stop | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, Traced]:
    """Move every gap but the last, and the mirror, for the best merit by real rays, the last
    gap set each time so that the focal length is the one asked for.

    A pattern search over all combinations at once, as ``lens_search.refine``. That leaves the
    mirror at the front focal point; here it may go wherever the scanner's room, the greatest
    distance and the limit on the angle at the image allow, as a mirror a little off the front
    focal point often gives sharper points.

    Returns
    -------
    merit : ndarray [n]
        ``NOT_ALLOWED`` or more where no allowed setting was found.
    gaps_mm : ndarray [n, k - 1]
    pupil_distance_mm : ndarray [n]
    traced : Traced
        At those gaps and that mirror.
    """
    count, lens_count = combination.shape
    nearest = task.nearest_mirror(combination[:, 0])
    furthest = np.maximum(nearest, task.most_mirror_distance_mm)
    if pupil_distance_mm is None:
        pupil_distance_mm = task.pupil_distances(combination, gaps_mm)

    def cost(parameters: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, Traced]:
        gaps = np.concatenate([parameters[:, :-1], np.zeros((count, 1))], axis=1)
        allowed, gaps = task.complete(combination, gaps[:, : lens_count - 1])
        pupil = np.clip(parameters[:, -1], nearest, furthest)
        traced, merit = task.trace_at(combination, gaps, pupil)
        merit = np.where(allowed, merit, NOT_ALLOWED + np.minimum(merit, NOT_ALLOWED))
        return merit, gaps, pupil, traced

    parameters = np.concatenate(
        [gaps_mm[:, : max(lens_count - 2, 0)], np.asarray(pupil_distance_mm)[:, None]], axis=1
    )
    merit, gaps, pupil, traced = cost(parameters)
    steps = np.full(parameters.shape, 0.03 * task.focal_length_mm)
    for _ in range(rounds):
        if stop is not None and stop():
            break
        for column in range(parameters.shape[1]):
            helped = np.zeros(count, dtype=bool)
            for sign in (1.0, -1.0):
                trial = parameters.copy()
                trial[:, column] += sign * steps[:, column]
                trial_merit, trial_gaps, trial_pupil, trial_traced = cost(trial)
                better = trial_merit < merit - 1e-7
                parameters[better] = trial[better]
                merit[better] = trial_merit[better]
                gaps[better] = trial_gaps[better]
                pupil[better] = trial_pupil[better]
                for part in fields(Traced):
                    getattr(traced, part.name)[better] = getattr(trial_traced, part.name)[better]
                helped |= better
            steps[:, column] = np.where(helped, steps[:, column] * 1.3, steps[:, column] * 0.45)
    return merit, gaps, pupil, traced
