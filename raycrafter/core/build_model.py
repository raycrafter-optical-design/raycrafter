"""Many builds of one design in a moment: its wavefronts as sums of what each error does (#593).

The tolerance analysis (``tolerancing.evaluate_build``) traces every build, a third of a second
each. To compare a dozen ways of adjusting a design on the same few hundred builds that is far too
slow. The errors of a build are small, though, so its wavefronts are very nearly the design's plus
the change that each error makes by itself. ``imaging_model`` and ``expander_model`` trace the design
with each error at plus and at minus its tolerance, with RayCrafter's own errors
(``perturbation``), and keep for each the part that goes with the error and the part that goes with
its square. A ``BuildModel`` then gives, for any errors:

- ``best_settings``: where the things that can be adjusted (a gap, a lens across the axis) leave the
  least mean square wavefront error over the fields and wavelengths, within their travel, the
  focus always set again;
- ``worst_strehl``: the lowest Strehl ratio over them once the focus is set, as
  ``tolerancing.evaluate_build`` finds it: the plane whose worst field is best, and the
  peak of each image; ``strehl_of_lights``: that of each.

What it leaves out is how two errors change each other's effect. ``adjustments``, which uses it,
therefore traces some of the builds and says how far off the model was. It has no Qt code.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np

from raycrafter.core.perturbation import SOURCE_INDEX, ElementErrors, moved_light, perturbed
from raycrafter.core.pupil_quadrature import polar_nodes
from raycrafter.core.state import AnyField, OpticalState
from raycrafter.core.tolerance_terms import ErrorTerm
from raycrafter.core.tolerancing import FieldGrid
from raycrafter.core.wavefront import trace_pupil_points

FEW_RAYS = (6, 12)  # rings and spokes of each light: enough for aberrations up to the tenth order
# For the image of a wavefront whose phase turns too far from one of those rays to the next, and for
# light that a rim cuts: its edge falls between the rays (a point was up to 0.037 off with few)
MANY_RAYS = (12, 36)
# Planes tried between the fields' own best foci, and then again between the best's neighbours
FOCUS_TRIALS = 41
# Of each build, the lights with the largest error: one of them is the worst. In a poor image the
# Strehl ratio goes less closely with the error, so more are looked at.
LIGHTS_LOOKED_AT, LIGHTS_IF_POOR = 4, 20
POOR_WAVES = 0.12  # RMS, of the median build's worst light
PEAK_STEPS = 3  # Newton steps to the peak of an image
# The image of a wavefront with a larger error (waves, RMS) may be darkest where its tilt puts it, or
# have several peaks. So the brightest place is first looked for on a grid of tilts (waves RMS,
# either way; the first dark ring of a perfect image is at 0.305).
SCATTERED_WAVES = 0.17
SCAN_WAVES, SCAN_TILTS = 1.0, 17
MOST_SCANNED = 512  # wavefronts at a time, for the memory
SETTING_STEPS = 6  # to the best settings of all the adjustments together
# What can be adjusted goes further than its tolerance, so what it does is measured over a longer
# step (mm): what goes with the square of a move is then told from the rounding of the rays
STEPS_MM = {"gap_mm": 0.7, "decentre_x_mm": 0.3, "decentre_y_mm": 0.3}

Coordinate = tuple[int, str]  # an element's index (or the source's) and a name of ``ERROR_KINDS``


@dataclass
class BuildModel:
    """A design's wavefronts for any small errors (module docstring).

    Attributes
    ----------
    coordinates : list of (int, str)
        What can be off, or moved: element index and error, as in ``ElementErrors``.
    tolerance : ndarray
        Of each, in its own unit; 0 for what can be moved but has no error.
    parts : ndarray
        The design's wavefront, then what one unit of each coordinate adds, then what the square
        of one unit adds: waves, by light and by ray, less their plane (piston and tilt).
    focus : ndarray
        What 1 mm of focus travel adds, in the same way.
    share : ndarray
        Of the light, that each ray stands for (by light and ray; 1 in all for each light).
    tilts : ndarray
        Two tilts across the pupil for each light, of 1 wave RMS, at right angles.
    focus_groups : ndarray of int
        The number of the group each light is in: the lights of a group share a setting of the focus.
        All zero where one setting serves them all, all different where each has its own.
    evenly : bool
        True if a group's setting is where its worst light is best (an image plane); False for the
        least mean square error (an expander's spacing).
    """

    coordinates: list[Coordinate]
    tolerance: np.ndarray
    parts: np.ndarray
    focus: np.ndarray
    share: np.ndarray
    tilts: np.ndarray
    focus_groups: np.ndarray
    evenly: bool = True
    _products: np.ndarray = field(init=False, repr=False)

    def __post_init__(self) -> None:
        # The mean over the lights of the products of every two parts, once the focus is set
        shared = self.parts * self.share
        products = np.einsum("alr,blr->lab", shared, self.parts)
        with_focus = np.einsum("alr,lr->la", shared, self.focus)
        of_focus = np.einsum("lr,lr,lr->l", self.focus, self.focus, self.share)
        left = products.sum(axis=0)
        for group in self._groups():
            total = with_focus[group].sum(axis=0)
            left = left - np.outer(total, total) / of_focus[group].sum()
        self._products = left / len(self.focus)

    def _groups(self) -> list[np.ndarray]:
        """The lights of each of ``focus_groups``, by number."""
        return [np.flatnonzero(self.focus_groups == each) for each in np.unique(self.focus_groups)]

    def draw(self, builds: int, generator: np.random.Generator) -> np.ndarray:
        """Random errors, each evenly within its tolerance: a row for each build."""
        return generator.uniform(-1.0, 1.0, (builds, len(self.tolerance))) * self.tolerance

    def _weights(self, errors: np.ndarray) -> np.ndarray:
        """How much of each of ``parts`` every build has."""
        return np.concatenate([np.ones((len(errors), 1)), errors, errors**2], axis=1)

    def best_settings(
        self,
        errors: np.ndarray,
        moved: Sequence[int],
        lowest: np.ndarray,
        highest: np.ndarray,
    ) -> np.ndarray:
        """How far to move each of the coordinates ``moved`` (by number) in each build, between
        ``lowest`` and ``highest``, for the least mean square error."""
        count = len(self.coordinates)
        columns = np.asarray(moved, dtype=int)
        settings = np.zeros((len(errors), len(columns)))
        if not len(columns):
            return settings
        held = np.zeros_like(settings, dtype=bool)
        for _step in range(SETTING_STEPS):
            present = errors.copy()
            present[:, columns] += settings
            weights = self._weights(present)
            # What a small move of each adds: its first part, and twice the second as it is now
            first = self._products[1 + columns]
            second = self._products[1 + count + columns]
            ahead = 2.0 * present[:, columns]
            slope = weights @ first.T + ahead * (weights @ second.T)
            in_first = self._products[np.ix_(1 + columns, 1 + columns)]
            crossed = self._products[np.ix_(1 + columns, 1 + count + columns)]
            in_second = self._products[np.ix_(1 + count + columns, 1 + count + columns)]
            curve = (
                in_first
                + crossed * ahead[:, None, :]
                + crossed.T * ahead[:, :, None]
                + in_second * ahead[:, :, None] * ahead[:, None, :]
            )
            # One held at the end of its travel stays there unless it is drawn back
            free = ~(held & (slope * np.sign(settings) < 0.0))
            both = free[:, :, None] & free[:, None, :]
            curve = np.where(both, curve, 0.0)
            diagonal = np.arange(len(columns))
            curve[:, diagonal, diagonal] += np.where(free, 1e-12, 1.0)
            step = np.linalg.solve(curve, (-slope * free)[:, :, None])[:, :, 0]
            asked = settings + step
            settings = np.clip(asked, lowest, highest)
            held = settings != asked
            held |= (settings == lowest) | (settings == highest)
        return settings

    def worst_strehl(
        self, errors: np.ndarray, focus_error_mm: np.ndarray | None = None
    ) -> tuple[np.ndarray, np.ndarray]:
        """The lowest Strehl ratio over the lights in each build once the focus is set, and how
        far that was moved (mm; of the middle light if each has its own). ``focus_error_mm``: how
        far from its best the focus is left in each build. The peak of a poor image is not looked
        for beside its middle, which would take too long for so many: it may come out too low."""
        waves, error, shift, travel = self._focused(errors, focus_error_mm)
        poor = float(np.median(error.max(axis=1))) > POOR_WAVES**2
        looked_at = np.argsort(error, axis=1)[:, -(LIGHTS_IF_POOR if poor else LIGHTS_LOOKED_AT) :]
        rows = np.arange(len(errors))[:, None]
        chosen = waves[rows, looked_at]
        chosen = chosen + shift[rows, looked_at][:, :, None] * self.focus[looked_at]
        strehl = _peak(chosen, self.tilts[looked_at], self.share[looked_at])
        return strehl.min(axis=1), travel

    def strehl_of_lights(self, errors: np.ndarray) -> np.ndarray:
        """The Strehl ratio of every light in each build (by build and light), the focus set."""
        waves, _error, shift, _travel = self._focused(errors)
        waves = waves + shift[:, :, None] * self.focus
        tilts = np.broadcast_to(self.tilts, (len(errors), *self.tilts.shape))
        return _peak(waves, tilts, self.share, _brightest_tilt(waves, tilts, self.share))

    def best_focus(self, errors: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """How far the focus is moved in each build (mm), and what RMS wavefront error (waves)
        that leaves every light (by build and light)."""
        _waves, error, _shift, travel = self._focused(errors)
        return travel, np.sqrt(np.maximum(error, 0.0))

    def strehl_in_groups(self, groups: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """The Strehl ratios of the design itself where only some of its lights share a focus.

        Parameters
        ----------
        groups : ndarray [n, k] of int
            Which lights each group has.

        Returns
        -------
        strehl, waves : ndarray [n, k]
            Of each light, the focus set where the worst of its group is best; and its RMS wavefront
            error there.
        travel_mm : ndarray [n]
            How far the focus is moved for each group.
        """
        design, share, focus = self.parts[0][groups], self.share[groups], self.focus[groups]
        square = np.einsum("glr,glr,glr->gl", design, design, share)
        crossed = np.einsum("glr,glr,glr->gl", design, focus, share)
        of_focus = np.einsum("glr,glr,glr->gl", focus, focus, share)
        travel = _best_for_the_worst(square, crossed, of_focus)
        shift = travel[:, None]
        error = square + 2.0 * crossed * shift + of_focus * shift**2
        waves = design + shift[:, :, None] * focus
        tilts = self.tilts[groups]
        strehl = _peak(waves, tilts, share, _brightest_tilt(waves, tilts, share))
        return strehl, np.sqrt(np.maximum(error, 0.0)), travel

    @property
    def is_cut(self) -> bool:
        """True if some of a light's rays do not get through."""
        return bool((self.share == 0.0).any())

    @property
    def strehl_as_it_is(self) -> np.ndarray:
        """The Strehl ratio of every light of the design itself, its focus left alone."""
        waves = self.parts[0]
        return _peak(waves, self.tilts, self.share, _brightest_tilt(waves, self.tilts, self.share))

    @property
    def mean_square_as_it_is(self) -> float:
        """The mean over the lights of the square of the design's own wavefront error (waves), its focus
        left alone."""
        return float(np.mean(np.sum(self.share * self.parts[0] ** 2, axis=1)))

    def _focused(
        self, errors: np.ndarray, focus_error_mm: np.ndarray | None = None
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """The builds' wavefronts before the focus is set, their mean square errors once it is, how
        far it moves for each light, and ``worst_strehl``'s travel."""
        lights, rays = self.share.shape
        flat = self.parts.reshape(len(self.parts), -1)
        waves = (self._weights(errors) @ flat).reshape(len(errors), lights, rays)
        square = np.einsum("blr,blr,lr->bl", waves, waves, self.share)
        crossed = np.einsum("blr,lr,lr->bl", waves, self.focus, self.share)
        of_focus = np.einsum("lr,lr,lr->l", self.focus, self.focus, self.share)
        shift = np.empty_like(square)
        for group in self._groups():
            if len(group) > 1 and self.evenly:
                of_group = _best_for_the_worst(square[:, group], crossed[:, group], of_focus[group])
            else:
                of_group = -crossed[:, group].sum(axis=1) / of_focus[group].sum()
            shift[:, group] = of_group[:, None]
        travel = shift[:, lights // 2]
        if focus_error_mm is not None:
            shift = shift + focus_error_mm[:, None]
        error = square + 2.0 * crossed * shift + of_focus * shift**2
        return waves, error, shift, travel


def _best_for_the_worst(
    square: np.ndarray, crossed: np.ndarray, of_focus: np.ndarray
) -> np.ndarray:
    """How far to move one focus so that the light with the largest error has the least, in each row
    [n, lights] of mean square errors, of their products with 1 mm of focus, and of that squared."""
    own = -crossed / of_focus
    low, high = own.min(axis=1), own.max(axis=1)
    of_focus = np.broadcast_to(of_focus, square.shape)
    for _look in range(2):
        across = np.linspace(0.0, 1.0, FOCUS_TRIALS)
        tried = low[:, None] + (high - low)[:, None] * across
        error = (
            square[:, :, None]
            + 2.0 * crossed[:, :, None] * tried[:, None, :]
            + of_focus[:, :, None] * tried[:, None, :] ** 2
        )
        best = np.argmin(error.max(axis=1), axis=1)
        travel = tried[np.arange(len(square)), best]
        step = (high - low) / (FOCUS_TRIALS - 1)
        low, high = travel - step, travel + step
    return travel


def _peak(
    waves: np.ndarray, tilts: np.ndarray, share: np.ndarray, start: np.ndarray | None = None
) -> np.ndarray:
    """The peak of the image of each wavefront (the last axis is the rays), over that of a perfect
    one: found by Newton steps from where the wavefront's mean tilt puts it, or from ``start``
    (``_brightest_tilt``)."""
    lean = np.zeros((*waves.shape[:-1], 2)) if start is None else start
    best = np.zeros(waves.shape[:-1])
    phase = 2.0 * np.pi * waves
    turns = 2.0 * np.pi * tilts
    for step in range(PEAK_STEPS + 1):
        field_here = share * np.exp(1j * (phase + np.einsum("...tr,...t->...r", turns, lean)))
        total = field_here.sum(axis=-1)
        best = np.maximum(best, np.abs(total) ** 2)
        if step == PEAK_STEPS:
            break
        first = 1j * np.einsum("...tr,...r->...t", turns, field_here)
        second = -np.einsum("...tr,...ur,...r->...tu", turns, turns, field_here)
        slope = 2.0 * np.real(np.conj(total)[..., None] * first)
        curve = 2.0 * np.real(
            np.conj(first)[..., :, None] * first[..., None, :]
            + np.conj(total)[..., None, None] * second
        )
        # Only where the image is rounded like a peak; elsewhere the best so far stands
        across = curve[..., 0, 0] * curve[..., 1, 1] - curve[..., 0, 1] * curve[..., 1, 0]
        rounded = (curve[..., 0, 0] < 0.0) & (across > 0.0)
        safe = np.where(rounded[..., None, None], curve, -np.eye(2))
        move = -np.linalg.solve(safe, slope[..., None])[..., 0]
        lean = lean + np.where(rounded[..., None], move, 0.0)
    return best


def _brightest_tilt(waves: np.ndarray, tilts: np.ndarray, share: np.ndarray) -> np.ndarray:
    """How much of the two ``tilts`` leads to about the peak of each image: none, unless the
    wavefront's error is more than ``SCATTERED_WAVES``."""
    lean = np.zeros((*waves.shape[:-1], 2))
    shares = np.broadcast_to(share, waves.shape)
    large = np.argwhere(np.sum(shares * waves**2, axis=-1) > SCATTERED_WAVES**2)
    tried = np.linspace(-SCAN_WAVES, SCAN_WAVES, SCAN_TILTS)
    for start in range(0, len(large), MOST_SCANNED):
        chosen = tuple(large[start : start + MOST_SCANNED].T)
        across = np.exp(2j * np.pi * tilts[chosen][:, :, None, :] * tried[:, None])
        field_here = shares[chosen] * np.exp(2j * np.pi * waves[chosen])
        image = np.abs((across[:, 0] * field_here[:, None, :]) @ np.swapaxes(across[:, 1], 1, 2))
        first, second = np.divmod(image.reshape(len(image), -1).argmax(axis=1), SCAN_TILTS)
        lean[chosen] = np.column_stack([tried[first], tried[second]])
    return lean


# ------------------------------------------------------------------ from a design


@dataclass
class _Waves:
    """The lights of one build at the model's rays: waves less their plane; NaN where a ray is
    lost."""

    waves: np.ndarray
    amplitude: np.ndarray
    cosines: np.ndarray  # the coordinates the plane was fitted in, by light, two and ray
    along: np.ndarray  # the direction cosine along the axis


def _traced(
    state: OpticalState, lights: list[AnyField], collimated: bool, rays_of: tuple[int, int]
) -> _Waves:
    """The lights traced at the model's rays (rings and spokes), less piston and tilt."""
    x, y, share = polar_nodes(*rays_of)
    waves = np.full((len(lights), x.size), np.nan)
    amplitude = np.zeros_like(waves)
    cosines = np.zeros((len(lights), 2, x.size))
    along = np.zeros_like(waves)
    for number, wave in enumerate(trace_pupil_points(state, lights, x, y)):
        if wave.unavailable_reason or wave.phase_mm.size < 4:
            continue
        rays = wave.row
        if collimated:
            wave = wave.against_plane_wave()
        first, second = (
            (wave.pupil_x, wave.pupil_y) if wave.tilt_in_pupil else (wave.cosine_l, wave.cosine_m)
        )
        amplitude[number, rays] = wave.amplitude
        cosines[number][:, rays] = first, second
        along[number, rays] = np.sqrt(wave.image_index**2 - wave.cosine_l**2 - wave.cosine_m**2)
        left = _without_plane(wave.phase_mm, first, second, wave.amplitude * share[rays])
        waves[number, rays] = left / wave.wavelength_mm
    return _Waves(waves, amplitude, cosines, along)


def _without_plane(
    values: np.ndarray, first: np.ndarray, second: np.ndarray, share: np.ndarray
) -> np.ndarray:
    """``values`` less the plane in two coordinates that fits them best."""
    basis = np.column_stack([np.ones_like(first), first, second])
    root = np.sqrt(share)
    fitted = np.linalg.lstsq(basis * root[:, None], values * root, rcond=None)[0]
    return values - basis @ fitted


def _model(
    state: OpticalState,
    lights: list[AnyField],
    terms: Sequence[ErrorTerm],
    moves: Sequence[Coordinate],
    collimated: bool,
    rays_of: tuple[int, int] = FEW_RAYS,
) -> tuple[BuildModel, _Waves]:
    """The model without its focus (filled in by the two functions below)."""
    tolerance = {(term.element_index, term.error): term.tolerance for term in terms}
    coordinates = [*tolerance, *(move for move in moves if move not in tolerance)]
    design = _traced(state, lights, collimated, rays_of)
    lit = np.isfinite(design.waves)
    changes, bends = [], []
    for element, error in coordinates:
        step = tolerance.get((element, error), 0.0)
        if (element, error) in moves:
            step = max(step, STEPS_MM[error])
        ends = []
        for sign in (1.0, -1.0):
            errors = ElementErrors(**{error: sign * step})
            moved = lights
            if element == SOURCE_INDEX:
                moved = [moved_light(light, errors) for light in lights]
            build = perturbed(state, {element: errors})
            ends.append(_traced(build, moved, collimated, rays_of).waves)
        changes.append((ends[0] - ends[1]) / (2.0 * step))
        bends.append(((ends[0] + ends[1]) / 2.0 - design.waves) / step**2)
        lit &= np.isfinite(ends[0]) & np.isfinite(ends[1])
    if not lit.any(axis=1).all():
        raise ValueError("a small error keeps all the light of a field from getting through")
    share = design.amplitude * polar_nodes(*rays_of)[2] * lit
    share /= share.sum(axis=1, keepdims=True)
    parts = np.where(lit, np.array([design.waves, *changes, *bends]), 0.0)
    model = BuildModel(
        coordinates=coordinates,
        tolerance=np.array([tolerance.get(each, 0.0) for each in coordinates]),
        parts=parts,
        focus=np.ones_like(share),
        share=share,
        tilts=_tilts(design.cosines, share),
        focus_groups=np.zeros(len(share), dtype=int),
    )
    return model, design


def _tilts(cosines: np.ndarray, share: np.ndarray) -> np.ndarray:
    """Two tilts of 1 wave RMS at right angles, for each light."""
    centred = cosines - np.einsum("ltr,lr->lt", cosines, share)[:, :, None]
    first = centred[:, 0]
    first = first / np.sqrt(np.einsum("lr,lr,lr->l", first, first, share))[:, None]
    second = centred[:, 1]
    second = second - np.einsum("lr,lr,lr->l", first, second, share)[:, None] * first
    second = second / np.sqrt(np.einsum("lr,lr,lr->l", second, second, share))[:, None]
    return np.stack([first, second], axis=1)


def _finished(
    model: BuildModel, focus: np.ndarray, focus_groups: np.ndarray, evenly: bool = True
) -> BuildModel:
    return BuildModel(
        model.coordinates,
        model.tolerance,
        model.parts,
        focus,
        model.share,
        model.tilts,
        focus_groups,
        evenly,
    )


def imaging_model(
    state: OpticalState,
    grid: FieldGrid,
    terms: Sequence[ErrorTerm],
    moves: Sequence[Coordinate],
    rays_of: tuple[int, int] = FEW_RAYS,
) -> BuildModel:
    """The model of a design with an image: ``grid``'s fields, the image plane refocused, for all of
    them together or for each point by itself (``FieldGrid.own_focus``). A point's own focus is where
    its error is smallest: the brightest, where the analysis looks too, is as good or better
    (``own_focus``), so a poor image comes out a little too low.

    Parameters
    ----------
    state : OpticalState
        The design.
    grid : FieldGrid
        ``tolerancing.field_grid``'s.
    terms : sequence of ErrorTerm
        ``tolerance_terms.error_terms``'s.
    moves : sequence of (int, str)
        What may be adjusted too: ``(1, "gap_mm")``, ``(0, "decentre_x_mm")``.
    rays_of : (int, int)
        Rings and spokes of the rays of each light.
    """
    model, design = _model(state, grid.lights, terms, moves, False, rays_of)
    focus = np.zeros_like(model.share)
    for number, light in enumerate(grid.lights):
        first, second = design.cosines[number]
        left = _without_plane(design.along[number], first, second, model.share[number])
        focus[number] = np.where(model.share[number] > 0.0, left, 0.0) / (
            light.wavelength_nm * 1e-6
        )
    groups = np.zeros(len(grid.lights), dtype=int)
    if grid.own_focus:
        groups = np.arange(len(grid.lights)) % len(grid.points)
    return _finished(model, focus, groups)


def expander_model(
    state: OpticalState,
    lights: list[AnyField],
    terms: Sequence[ErrorTerm],
    moves: Sequence[Coordinate],
    spacing_gap: int,
    one_spacing: bool,
) -> BuildModel:
    """The model of a design whose light leaves parallel: its focus is the gap behind element
    ``spacing_gap``, set once for all of ``lights`` or for each."""
    focus: Coordinate = (spacing_gap, "gap_mm")
    model, _ = _model(state, lights, terms, [*moves, focus], collimated=True)
    travel = model.parts[1 + model.coordinates.index(focus)]
    groups = np.zeros(len(lights), dtype=int) if one_spacing else np.arange(len(lights))
    return _finished(model, travel, groups, evenly=False)
