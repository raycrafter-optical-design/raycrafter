"""Fast optics of beam expanders made of two or three catalogue lenses (#593): which combinations
make a parallel beam wider or narrower by a given ratio and leave it parallel, and how good each
is. ``expander_search`` ranks with it; every number that is shown comes from RayCrafter's own
analyses (``expander_measures``).

**The gaps follow from the task.** To first order light that comes in parallel leaves parallel if
the last lens is where the light in front of it asks for. So with two lenses the one gap is set by
that, and the ratio is what the two lenses give (their focal lengths' ratio): it can only be near
the one asked for. With three lenses the two gaps are set by the two conditions, parallel light
and the exact ratio, in closed form (``ExpanderTask.solved``).

**A focus between the lenses** is where the height of the light changes sign: behind a positive
first lens (a Keplerian expander). Without one (a Galilean expander, one lens negative) the
expander is shorter. A focus inside glass, a second focus, or light narrower on some glass than
``LEAST_WIDTH_ON_GLASS`` of the narrower beam is never accepted: there a laser damages glass.

**How good.** The light is on the axis and round, so one meridional fan says all. ``sums`` gives
the third-order spherical aberration and the colour, fast; ``trace`` follows real rays. Both give
the RMS wavefront error in waves against a plane wave, with the last gap set for the best over the
wavelengths (or each wavelength on its own). It has no Qt code.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from raycrafter.core import fast_trace
from raycrafter.core.oriented_lenses import MAX_SURFACES, OrientedLenses
from raycrafter.core.search_limits import TaskLimits
from raycrafter.core.search_pupil import radial_moments, radial_rule

LEAST_WIDTH_ON_GLASS = 0.2
SAME_RATIO = 1e-3  # a ratio is taken as the one asked for within this share
CLEARANCE_MM = 1.0  # the least air between two lenses, on the axis and at the rim
# The gap is set for real rays after the first-order sums; a free space and the greatest length
# keep this much in hand for it
GAP_MARGIN_MM = 0.02
NO_RESULT = 99.0

FAN_POINTS = 4  # rays of the fan that have a weight


@dataclass
class ExpanderTask:
    """What a combination of lenses must do as a beam expander.

    Attributes
    ----------
    lenses : OrientedLenses
        The lenses to choose from, at the wavelengths of the light, shortest first.
    beam_in_mm : float
        The beam's diameter in front.
    ratio : float
        The width behind over the width in front.
    ratio_tolerance : float
        How far two lenses may be from it, as a share.
    longest_mm : float
        From the first vertex to the last.
    without_focus, with_focus : bool
        Which kinds are wanted: no focus between the lenses, or one, in air.
    one_spacing : bool
        True if all wavelengths are judged at one setting of the gap; False if it is set for each.
    width_factor : float
        A lens's clear diameter must be this many times the light's width on it.
    lit_share : float
        How wide the light is that counts, over ``beam_in_mm``: more than 1 for a Gaussian beam.
    fill_factor : float or None
        As ``fast_trace.Light``'s.
    limits : TaskLimits or None
        A free space and a greatest pulse stretching (``search_limits``).
    """

    lenses: OrientedLenses
    beam_in_mm: float
    ratio: float
    ratio_tolerance: float
    longest_mm: float
    without_focus: bool = True
    with_focus: bool = False
    one_spacing: bool = True
    width_factor: float = 1.5
    lit_share: float = 1.0
    fill_factor: float | None = None
    limits: TaskLimits | None = None

    @property
    def reference(self) -> int:
        """The index of the wavelength that the gaps are set for to first order."""
        return len(self.lenses.wavelengths_nm) // 2

    @property
    def fan(self) -> tuple[np.ndarray, np.ndarray]:
        """The heights of the rays, over half of ``beam_in_mm``, and their weights: the points of a
        quadrature over the light (``search_pupil.radial_rule``), then the ray at the beam's own
        width, which has no weight and gives the ratio."""
        square, weights = radial_rule(FAN_POINTS, self.fill_factor)
        return np.r_[self.lit_share * np.sqrt(square), 1.0], np.r_[weights, 0.0]

    @property
    def variances(self) -> tuple[float, float, float]:
        """Over the light, the variances of h^4 and of h^2 and their covariance, h being the height
        over half of ``beam_in_mm``."""
        _, second, fourth, sixth, eighth = radial_moments(self.fill_factor, 4)
        share = self.lit_share**2
        return (
            float(eighth - fourth**2) * share**4,
            float(fourth - second**2) * share**2,
            float(sixth - fourth * second) * share**3,
        )

    @property
    def signs(self) -> tuple[float, ...]:
        """The signs of the ratio that are wanted: a focus turns the beam over."""
        return (1.0,) * self.without_focus + (-1.0,) * self.with_focus

    @property
    def wavelengths_mm(self) -> np.ndarray:
        return self.lenses.wavelengths_nm * 1e-6

    def solved(
        self,
        combination: np.ndarray,
        sign: float | np.ndarray = 1.0,
        ratio: float | np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """The gaps that leave the light parallel at the reference wavelength, to first order.

        Parameters
        ----------
        combination : ndarray [n, k] of int
            Two or three lenses each.
        sign : float
            For three lenses, whether the ratio is reached upright (1) or turned over (-1), which
            are two settings of the same lenses. Two lenses have one.
        ratio : float or ndarray [n], optional
            For three lenses, the ratio of the light near the axis; the task's if left out. (The
            edge of the beam can be a per cent off that, by spherical aberration.)

        Returns
        -------
        gaps_mm : ndarray [n, k - 1]
            Vertex to vertex; not finite where there is no solution.
        ratio : ndarray [n]
            With its sign.
        """
        matrices = self.lenses.matrices[:, self.reference]
        first, last = matrices[combination[:, 0]], matrices[combination[:, -1]]
        height, slope = first[:, 0], first[:, 2]  # of a ray that comes in parallel at height 1
        with np.errstate(all="ignore"):
            if combination.shape[1] == 2:
                gap = -last[:, 3] / last[:, 2] - height / slope
                ratio = -slope / last[:, 2]
                return gap[:, None], ratio
            middle = matrices[combination[:, 1]]
            # The last lens makes light of this slope parallel at the height that is asked for
            aim = self.ratio if ratio is None else ratio
            ratio = np.zeros(len(combination)) + sign * aim
            slope_last = -ratio * last[:, 2]
            at_middle = (slope_last - middle[:, 3] * slope) / middle[:, 2]
            behind_middle = middle[:, 0] * at_middle + middle[:, 1] * slope
            at_last = -last[:, 3] * slope_last / last[:, 2]
            gaps = np.stack(
                [(at_middle - height) / slope, (at_last - behind_middle) / slope_last], axis=1
            )
        return gaps, ratio

    def smallest_gap(self, front: np.ndarray, back: np.ndarray, place: int) -> np.ndarray:
        """The smallest gap ``place`` between lenses, vertex to vertex, the free space kept."""
        smallest = fast_trace.smallest_gaps(self.lenses, front, back, CLEARANCE_MM)
        if self.limits is None:
            return smallest
        free = np.asarray(self.limits.least_gaps(self.lenses, front, back, place))
        return np.maximum(smallest, np.where(free > 0.0, free + GAP_MARGIN_MM, 0.0))

    def allowed(
        self, combination: np.ndarray, gaps_mm: np.ndarray, ratio: np.ndarray
    ) -> np.ndarray:
        """True where the gaps are possible and all that needs no ray is kept: the ratio, the
        length, the free space and the pulse stretching."""
        lengths = self.lenses.length[combination].sum(axis=1) + gaps_mm.sum(axis=1)
        with np.errstate(invalid="ignore"):
            good = np.isfinite(gaps_mm).all(axis=1) & (lengths <= self.longest_mm - GAP_MARGIN_MM)
            for place in range(gaps_mm.shape[1]):
                front, back = combination[:, place], combination[:, place + 1]
                good &= gaps_mm[:, place] >= self.smallest_gap(front, back, place)
            good &= np.abs(np.abs(ratio) / self.ratio - 1.0) <= self.ratio_tolerance + SAME_RATIO
            wanted = np.zeros(len(ratio), dtype=bool)
            for sign in self.signs:
                wanted |= ratio * sign > 0.0
        good &= wanted
        if self.limits is not None:
            behind_mm = np.full(len(combination), np.inf)
            good &= self.limits.allows(self.lenses, combination, gaps_mm, behind_mm)
        return good

    def sums(self, combination: np.ndarray, gaps_mm: np.ndarray) -> ExpanderSums:
        """The third-order sums of each combination, with where the light is on each surface.
        Light that is turned over twice, focused in glass, too narrow on glass or too wide for a
        lens gets ``NO_RESULT``."""
        lenses, reference = self.lenses, self.reference
        count, wavelength_count = len(combination), len(lenses.wavelengths_nm)
        lens_count = combination.shape[1]
        semi_mm = 0.5 * self.beam_in_mm
        narrowest_mm = LEAST_WIDTH_ON_GLASS * semi_mm * min(1.0, self.ratio)
        height = np.full((count, wavelength_count), semi_mm)
        slope = np.zeros_like(height)
        index_before = np.ones_like(height)
        spherical, sizes = np.zeros(count), np.zeros(count)
        good = np.ones(count, dtype=bool)
        foci = np.zeros(count, dtype=int)
        for place in range(lens_count):
            which = combination[:, place]
            clear_mm = lenses.clear_radius[which]
            side = np.sign(height[:, reference])
            for slot in range(MAX_SURFACES):
                curvature = lenses.curvatures[which, slot][:, None]
                index_after = lenses.indices[which, slot]
                incidence = (index_before * (slope + height * curvature))[:, reference]
                after = (
                    index_before * slope - (index_after - index_before) * curvature * height
                ) / index_after
                change = -(height * (after / index_after - slope / index_before))[:, reference]
                spherical += incidence**2 * change
                sizes += np.abs(incidence**2 * change)
                reach = height[:, reference] * side
                good &= (reach >= narrowest_mm) & (reach * self.width_factor <= clear_mm)
                height = height + lenses.thicknesses[which, slot][:, None] * after
                slope, index_before = after, index_after
            if place < lens_count - 1:
                height = height + gaps_mm[:, place][:, None] * slope
                foci += height[:, reference] * side < 0.0
        good &= foci <= int(self.with_focus)
        # The wavefront behind the last lens, in waves: rho^4 and rho^2 (of each wavelength)
        fourth = (-spherical / 8.0)[:, None] / self.wavelengths_mm
        square = 0.5 * height * slope / self.wavelengths_mm
        square = square - self._best_square(fourth, square)
        of_fourth, of_square, of_both = self.variances
        variance = fourth**2 * of_fourth + 2.0 * fourth * square * of_both + square**2 * of_square
        merit = np.sqrt(np.maximum(variance, 0.0).mean(axis=1))
        merit = np.where(good & np.isfinite(merit), merit, NO_RESULT)
        return ExpanderSums(merit, foci, sizes / 8.0 / self.wavelengths_mm[reference])

    def _best_square(self, fourth: np.ndarray, square: np.ndarray) -> np.ndarray:
        """The rho^2 [n, wavelengths] that setting the gap takes out: moving a lens changes the
        light's divergence by the same amount at every wavelength."""
        per_wave = 1.0 / self.wavelengths_mm
        _, of_square, of_both = self.variances
        wanted = square + fourth * (of_both / of_square)
        if not self.one_spacing:
            return wanted
        common = (wanted * per_wave).sum(axis=1) / (per_wave**2).sum()
        return common[:, None] * per_wave

    def trace(self, combination: np.ndarray, gaps_mm: np.ndarray, chunk: int = 20_000):
        """Real rays through each combination (``ExpanderRays``)."""
        parts = [
            self._trace(combination[start : start + chunk], gaps_mm[start : start + chunk])
            for start in range(0, max(len(combination), 1), chunk)
        ]
        return ExpanderRays(
            *(np.concatenate([getattr(part, name) for part in parts]) for name in _RAY_FIELDS)
        )

    def _trace(self, combination: np.ndarray, gaps_mm: np.ndarray) -> ExpanderRays:
        lenses = self.lenses
        count, wavelength_count = len(combination), len(lenses.wavelengths_nm)
        heights, weights = self.fan
        shape = (count, wavelength_count, len(heights))
        semi_mm = 0.5 * self.beam_in_mm
        y = np.broadcast_to(semi_mm * heights, shape).copy()
        z = np.zeros(shape)  # from the vertex of the surface that comes next
        sine, cosine = np.zeros(shape), np.ones(shape)
        path = np.zeros(shape)
        index_before = np.ones((count, wavelength_count, 1))
        rim_use = np.zeros(count)
        slope_last = np.zeros(count)
        with np.errstate(all="ignore"):
            for place in range(combination.shape[1]):
                which = combination[:, place]
                if place:
                    z = z - gaps_mm[:, place - 1][:, None, None]
                    slope_last = (sine / cosine)[:, self.reference, 0] / heights[0]
                for slot in range(MAX_SURFACES):
                    curvature = lenses.curvatures[which, slot][:, None, None]
                    index_after = lenses.indices[which, slot][:, :, None]
                    step = -z / cosine
                    y = y + step * sine
                    path = path + index_before * step
                    along = cosine - curvature * y * sine
                    off_axis = curvature * y * y
                    step = off_axis / (along + np.sqrt(along * along - curvature * off_axis))
                    y = y + step * sine
                    z = step * cosine
                    path = path + index_before * step
                    reach = np.abs(y[:, self.reference])
                    widest = np.maximum(reach[:, -1] * self.width_factor, reach.max(axis=1))
                    rim_use = np.maximum(rim_use, widest / lenses.clear_radius[which])
                    normal_y, normal_z = -curvature * y, 1.0 - curvature * z
                    cos_in = normal_y * sine + normal_z * cosine
                    index_ratio = index_before / index_after
                    cos_out = np.sqrt(1.0 - index_ratio**2 * (1.0 - cos_in**2))
                    bend = cos_out - index_ratio * cos_in
                    sine = index_ratio * sine + bend * normal_y
                    cosine = index_ratio * cosine + bend * normal_z
                    index_before = index_after
                    z = z - lenses.thicknesses[which, slot][:, None, None]
            # To the plane through the last vertex, then compared with a plane wave
            step = -z / cosine
            y = y + step * sine
            wave = (path + step) / self.wavelengths_mm[None, :, None]
            square = 0.5 * y * y / self.wavelengths_mm[None, :, None]

            def centred(values: np.ndarray) -> np.ndarray:
                return values - (values * weights).sum(axis=-1, keepdims=True)

            wave, square = centred(wave), centred(square)
            axes = (1, 2) if self.one_spacing else (2,)
            vergence = (wave * square * weights).sum(axis=axes, keepdims=True) / (
                square * square * weights
            ).sum(axis=axes, keepdims=True)  # 1/mm: 1 over the distance the light seems to be from
            left = wave - vergence * square
            rms = np.sqrt((left * left * weights).sum(axis=-1))
            # A longer last gap changes the slope behind by (power of the last lens) x (slope
            # in front of it) per mm, at the height of the light there
            power = lenses.power[combination[:, -1], self.reference]
            edge = y[:, self.reference, 0] / heights[0]
            per_mm = -power * slope_last / edge
            change = -vergence.reshape(count, -1).mean(axis=1) / per_mm
            ratio = np.abs(y[:, self.reference, -1]) / semi_mm
        merit = np.sqrt((rms**2).mean(axis=1))
        lost = ~np.isfinite(merit) | (rim_use > 1.0)
        return ExpanderRays(
            np.where(lost, NO_RESULT, merit),
            rms,
            np.where(np.isfinite(change), change, 0.0),
            np.where(np.isfinite(rim_use), rim_use, 9.0),
            ratio,
        )


_RAY_FIELDS = ("merit", "rms_waves", "gap_change_mm", "rim_use", "ratio")


@dataclass
class ExpanderSums:
    """What ``ExpanderTask.sums`` says of each combination.

    Attributes
    ----------
    merit : ndarray [n]
        The RMS over the wavelengths of the RMS wavefront error, in waves, to third order.
    foci : ndarray [n] of int
        How many times the light comes to a focus between the lenses.
    spherical_sizes_waves : ndarray [n]
        As ``fast_trace.Sums``: the sizes of the surfaces' spherical aberration added up.
    """

    merit: np.ndarray
    foci: np.ndarray
    spherical_sizes_waves: np.ndarray


@dataclass
class ExpanderRays:
    """What real rays say of each combination, once the last gap is changed by
    ``gap_change_mm``.

    Attributes
    ----------
    merit : ndarray [n]
        As ``ExpanderSums.merit``, by real rays; ``NO_RESULT`` where light is lost.
    rms_waves : ndarray [n, wavelengths]
    gap_change_mm : ndarray [n]
    rim_use : ndarray [n]
        The widest the light gets on a lens, times ``width_factor``, as a share of its clear
        radius.
    ratio : ndarray [n]
        The width of the light behind over that in front, at the edge of the beam.
    """

    merit: np.ndarray
    rms_waves: np.ndarray
    gap_change_mm: np.ndarray
    rim_use: np.ndarray
    ratio: np.ndarray
