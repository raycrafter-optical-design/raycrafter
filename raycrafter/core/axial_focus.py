"""Where the light on the axis comes to its focus, and how sharp it is there, from one fan of rays.

For an instrument whose focus moves as the user plays with it (``remote_focusing``), many designs
have to be measured quickly: the focus of each, its Strehl ratio, NA and two-photon length. The
other analyses trace a grid of rays to the image plane, look for the best plane by tracing again,
and draw a picture. On the axis of a bench that is the same all round none of that is needed: the
rays from the axis to the rim of the beam say everything, and behind the last lens the light travels
freely, so one trace gives it on every plane.

**The sum.** Each ray of the fan stands for a ring of the beam, and arrives as a plane wave with an
optical path ``W`` at the point P of the axis, and a cosine ``N`` to it (times the index n). The field
at ``z`` behind P is the sum over the rings of ``w exp(i k (W + N z))``: its square, over that with
every wave in step, is the Strehl ratio there, and the largest of them says where the focus is. The
weights are those of the PSF (``pupil_density``: the light of each ring spreads over the direction
cosines, #236). The length of the two-photon spot is that of the squared intensity along the axis at
half its height, with the vector light of ``two_photon_light`` (``w (1 + N / n) / 2 sqrt(n / N)``).

The rings are the points of a Gauss-Legendre rule in the square of the height, so the sums converge
at once where the light is not cut. The Strehl ratio is within 0.01 of
``wavefront_results.compute_psf`` and the length within 2 % of ``two_photon.compute_two_photon_spot``
(``tests/test_unit/test_axial_focus.py``).

It has no Qt code.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from raycrafter.core import scanners
from raycrafter.core.beam_profile import ray_weights
from raycrafter.core.pupil_density import SMALLEST_JACOBIAN_FRACTION
from raycrafter.core.state import OpticalState
from raycrafter.core.wavefront import trace_pupil_points

RING_COUNT = (
    120  # enough for the light 0.5 mm from its focus at NA 0.75, and to 1 % where it is cut
)
FEWEST_RINGS = 10  # that arrive, for there to be a focus to speak of
# The planes searched: from the nearest place a ray of the fan crosses the axis to the farthest, and
# this many depths of focus (n wavelength / NA^2) further, this many to a depth.
SEARCH_MARGIN_DEPTHS = 3.0
PLANES_PER_DEPTH = 8
MOST_PLANES = 6000
WIDTH_POINTS = 801  # along the axis, for the two-photon length
WIDTH_DEPTHS = 4.0  # how far each way it is looked for
# Light less sharp than this has several spots of like brightness along the axis, so the brightest
# jumps about: its focus is then taken to be where half the light has crossed the axis.
LEAST_STREHL = 0.2
NO_FOCUS = "The light comes to no focus behind the last lens"
NO_LIGHT = "Too little light gets through to have a focus"


@dataclass(frozen=True)
class AxialFocus:
    """The focus of the light on the axis.

    Attributes
    ----------
    z_mm : float
        Where the light is brightest, on the bench's axis; where half of it has crossed the axis if
        it has no sharp focus (``is_sharp``).
    strehl : float
        Its Strehl ratio where it is brightest.
    numerical_aperture : float
        Of the ray at the edge of the beam (the 1/e^2 radius of a Gaussian one), or the widest inside
        it that arrives.
    two_photon_length_um : float
        The length along the axis of the squared intensity, at half its height; NaN if it has no
        sharp focus.
    fraction_through : float
        The share of the light launched that arrives.
    """

    z_mm: float
    strehl: float
    numerical_aperture: float
    two_photon_length_um: float
    fraction_through: float

    @property
    def is_sharp(self) -> bool:
        """True if there is one brightest place to speak of."""
        return self.strehl >= LEAST_STREHL


@dataclass(frozen=True)
class AxialLight:
    """The light on the axis, as plane waves: one for each ring of the beam that arrives."""

    image_z_mm: float  # of the point P
    wavelength_mm: float
    index: float
    path_mm: np.ndarray  # W: optical, at P
    cosine_m: np.ndarray  # n sin(angle), signed: negative towards the axis for a ray above it
    height: np.ndarray  # of each ray where it is launched, in radii of the beam
    crossing_mm: np.ndarray  # where each ray crosses the axis, from P
    weight: np.ndarray  # of the PSF's sum
    share: np.ndarray  # of the light launched, in each ring
    fraction_through: float

    @property
    def cosine_n(self) -> np.ndarray:
        """n cos(angle)."""
        return np.sqrt(self.index**2 - self.cosine_m**2)

    @property
    def numerical_aperture(self) -> float:
        """n sin(angle) at the edge of the beam (``AxialFocus``)."""
        return float(np.interp(1.0, self.height, np.abs(self.cosine_m)))

    @property
    def depth_of_focus_mm(self) -> float:
        """n wavelength / NA^2."""
        return self.index * self.wavelength_mm / self.numerical_aperture**2

    def intensity(self, offsets_mm: np.ndarray, weight: np.ndarray | None = None) -> np.ndarray:
        """The light on the axis at these distances behind P, 1 where every wave is in step."""
        weight = self.weight if weight is None else weight
        wave_number = 2.0 * np.pi / self.wavelength_mm
        start = weight * np.exp(1j * wave_number * self.path_mm)
        # The common turn n z of all the waves is left out: the phases stay small near the focus.
        turn = wave_number * (self.cosine_n - self.index)
        values = np.empty(offsets_mm.size)
        for first in range(0, offsets_mm.size, 500):  # in pieces, to keep the memory small
            some = slice(first, first + 500)
            values[some] = np.abs(np.exp(1j * np.outer(offsets_mm[some], turn)) @ start) ** 2
        return values / float(weight.sum()) ** 2

    def brightest(self) -> tuple[float, float]:
        """The distance behind P where the light on the axis is brightest, and its Strehl ratio."""
        depth = self.depth_of_focus_mm
        nearest, farthest = np.percentile(self.crossing_mm, [0.0, 100.0])
        margin = SEARCH_MARGIN_DEPTHS * depth
        start, end = float(nearest) - margin, float(farthest) + margin
        count = min(math.ceil((end - start) / depth * PLANES_PER_DEPTH) + 1, MOST_PLANES)
        offsets = np.linspace(start, end, count)
        for _closer in range(4):
            values = self.intensity(offsets)
            best = int(np.argmax(values))
            step = offsets[1] - offsets[0]
            offsets = offsets[best] + np.linspace(-step, step, 21)
        values = self.intensity(offsets)
        best = int(np.argmax(values))
        return float(offsets[best]), float(values[best])

    def middle_crossing_mm(self) -> float:
        """How far behind P half of the light has crossed the axis."""
        order = np.argsort(self.crossing_mm)
        so_far = np.cumsum(self.share[order])
        return float(np.interp(0.5 * so_far[-1], so_far, self.crossing_mm[order]))

    def two_photon_length_mm(self, offset_mm: float) -> float:
        """The length of the squared intensity at half its height, about ``offset_mm`` behind P; NaN
        if it does not fall to a half within ``WIDTH_DEPTHS`` depths of focus."""
        cosine = self.cosine_n / self.index
        weight = self.weight * 0.5 * (1.0 + cosine) / np.sqrt(cosine)
        half = WIDTH_DEPTHS * self.depth_of_focus_mm
        offsets = offset_mm + np.linspace(-half, half, WIDTH_POINTS)
        squared = self.intensity(offsets, weight) ** 2
        middle = int(np.argmax(squared))
        squared = squared / squared[middle]
        ends = []
        for side in (squared[middle:], squared[middle::-1]):
            below = np.flatnonzero(side < 0.5)
            if not below.size:
                return math.nan
            after = int(below[0])
            share = (side[after - 1] - 0.5) / (side[after - 1] - side[after])
            ends.append(after - 1 + share)
        return float(sum(ends) * (offsets[1] - offsets[0]))


def trace_axial_light(state: OpticalState) -> AxialLight:
    """Trace the fan of the design's first beam, which must be on the axis. Its rays reach as far out
    as in every analysis: a Gaussian beam's beyond its 1/e^2 radius where there are scanners
    (``scanners.launch_window``), else to it.

    The bench must be the same all round its axis: no tilted or cylindrical part, no mirror
    that scans the light away (the fan goes through scanners at rest).

    Raises
    ------
    ValueError
        If too little light arrives, or it does not converge.
    """
    light = state.fields[0]
    reach = scanners.launch_window(state, light) or (1.0, 1.0)
    # Gauss-Legendre in the square of the height: each point stands for a ring of the beam.
    nodes, shares = np.polynomial.legendre.leggauss(RING_COUNT)
    squared_height, share = 0.5 * (nodes + 1.0), 0.5 * shares
    height = np.sqrt(squared_height)
    # The fan is along y. One along x beside it says only how much light arrives: a scanning mirror
    # stands at an angle to the light, and so cuts the two unequally.
    none = np.zeros(RING_COUNT)
    (wave,) = trace_pupil_points(
        state,
        [light],
        np.concatenate([none, height]),
        np.concatenate([height, none]),
        from_plane=True,
    )
    fan = wave.row < RING_COUNT
    if wave.unavailable_reason or np.count_nonzero(fan) < FEWEST_RINGS:
        raise ValueError(NO_LIGHT)
    launched = float(np.sum(ray_weights(state, light, none, height) * share))
    arrived = float(np.sum(wave.amplitude**2 * np.tile(share, 2)[wave.row])) / (2.0 * launched)
    row, amplitude = wave.row[fan], wave.amplitude[fan]
    arrived_y = wave.image_mm[fan, 1]
    cosine_m, index = wave.cosine_m[fan], wave.image_index
    along = np.sqrt(np.maximum(index**2 - cosine_m**2, 1e-12))
    if np.abs(cosine_m).max() < 1e-6 or np.median(cosine_m * height[row]) == 0.0:
        raise ValueError(NO_FOCUS)
    crossing = -arrived_y * along / np.where(cosine_m == 0.0, 1e-12, cosine_m)
    if np.median(crossing) + state.image_z < state.last_back_z_ignoring_mirrors():
        raise ValueError(NO_FOCUS)
    # J: how the square of the height spreads over the square of the cosine.
    jacobian = np.abs(np.gradient(cosine_m**2, squared_height[row]))
    jacobian = np.maximum(jacobian, SMALLEST_JACOBIAN_FRACTION * float(np.median(jacobian)))
    ring = share[row]
    return AxialLight(
        image_z_mm=state.image_z,
        wavelength_mm=wave.wavelength_mm,
        index=index,
        path_mm=wave.phase_mm[fan],
        cosine_m=cosine_m,
        height=height[row] * reach[1],
        crossing_mm=crossing,
        weight=amplitude * np.sqrt(jacobian) * ring,
        share=amplitude**2 * ring / launched,
        fraction_through=min(1.0, arrived),
    )


def axial_focus(state: OpticalState) -> AxialFocus:
    """The focus of the design's first beam, on the axis (``trace_axial_light`` says of which benches).

    Raises
    ------
    ValueError
        If too little light arrives, or it comes to no focus behind the last lens.
    """
    light = trace_axial_light(state)
    offset_mm, strehl = light.brightest()
    if strehl < LEAST_STREHL:
        offset_mm = light.middle_crossing_mm()
    return AxialFocus(
        z_mm=light.image_z_mm + offset_mm,
        strehl=strehl,
        numerical_aperture=light.numerical_aperture,
        two_photon_length_um=(
            math.nan if strehl < LEAST_STREHL else 1000.0 * light.two_photon_length_mm(offset_mm)
        ),
        fraction_through=light.fraction_through,
    )
