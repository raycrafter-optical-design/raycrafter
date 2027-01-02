"""Invented samples for a two-photon microscope: cell bodies, dendrites with spines, axons (#649).

``core.two_photon_images`` images them with the light of a design. Each sample is a block of labelled
structures, made from a fixed seed so that it is always the same one:

- ``CELLS``: cell bodies 30 um long and a little less wide, that do not touch. As with a calcium indicator
  the label is in the cytoplasm: a bright rim round a dim nucleus, though a few are bright throughout.
  Between them is a background (``Sample.background``) that is seen but not counted: the glow of neurites
  too fine to see one by one, brighter specks, first dendrites, and the shadows of cells with no label
  and of a few capillaries;
- ``DENDRITES``: 1 to 3 um thick, thinner towards their ends, half of them branched, with spines 1 to 2 um
  long whose heads are 0.5 to 1 um wide, moderately dense;
- ``AXONS``: sparse, 0.5 to 1 um thick, with swellings (boutons) every few um.

They are laid down as shapes in um (``Shape``: a rod with round ends, or a ball), and only then
written into voxels, whose size goes by the light. Each voxel holds how much label is in it, 0 to 1.
**A block repeats**: what leaves it on one side comes in on the other, so no structure is cut, and
sums over it with Fourier transforms have no edges to go wrong at.

It has no Qt code.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, replace

import numpy as np
from scipy import fft, ndimage

SEED = 649
BLOCK_UNIT_UM = (
    32.0  # the blocks' sides are whole multiples of it, so that one size of voxel fits all
)
CELL_DIAMETER_UM = 30.0
CELL_GAP_UM = 2.0  # at least, between two cells
CELL_COUNT = 26  # in its block: a seventh of the volume
CELL_WIDTHS_UM = (23.0, 28.0)  # at the thicker end
CELL_TAPERS = (0.65, 0.95)  # the thinner end over the thicker
CELL_LABELS = (0.45, 1.0)  # how brightly cells are labelled, over the brightest
NUCLEUS_SHARES = (0.7, 0.78)  # of the cell, each way
NUCLEUS_LABEL = 0.15  # over that of its cell
BRIGHT_THROUGHOUT = 0.15  # the share of cells, the brightest, whose nucleus is labelled too
NUCLEUS_OFF_CENTRE_UM = 1.0  # at most
# Round the cells: seen, not counted. The glow varies by this share of itself, grain by grain.
GLOW_LABEL, GLOW_VARIES, GLOW_GRAIN_UM = 0.13, 0.9, 0.8
SPECK_COUNT, SPECK_DIAMETERS_UM, SPECK_LABELS = 4000, (1.0, 2.2), (0.4, 1.0)
UNLABELLED_COUNT, UNLABELLED_DIAMETERS_UM = 14, (18.0, 24.0)
CAPILLARY_COUNT, CAPILLARY_DIAMETERS_UM = 3, (5.0, 9.0)
FIRST_DENDRITE_UM, FIRST_DENDRITE_RADII_UM = (20.0, 35.0), (1.6, 0.7)
DENDRITE_COUNT, AXON_COUNT = 46, 24
DENDRITE_DIAMETERS_UM, AXON_DIAMETERS_UM = (1.0, 3.0), (0.5, 1.0)
DENDRITE_LENGTHS_UM, AXON_LENGTHS_UM = (80.0, 140.0), (110.0, 170.0)
BRANCHED_SHARE = 0.5  # of the dendrites that have a side branch
SPINES_PER_UM = 1.0
SPINE_LENGTHS_UM, SPINE_HEADS_UM, SPINE_NECK_UM = (1.0, 2.0), (0.5, 1.0), 0.25
BOUTON_SPACING_UM = (3.0, 9.0)
PATH_STEP_UM = 1.0  # of a dendrite's or axon's course
LARGEST_SLOPE = 0.35  # of a course out of the focal plane (the sine of its angle)
DEPTH_SUBSAMPLES = 4  # planes looked at in each voxel, which is longer than it is wide
# So many planes of a shape, and rows of a transform, are worked on at a time, to save memory
PLANES_AT_ONCE, ROWS_AT_ONCE = 8, 32


@dataclass(frozen=True)
class Shape:
    """A rod with round ends, whose radius goes evenly from one end to the other (um; x, y, z).
    With both ends at one place it is a ball. ``label`` is how brightly it is labelled; one that
    ``replaces`` takes the place of what is there, as a nucleus does in its cell."""

    start: tuple[float, float, float]
    end: tuple[float, float, float]
    start_radius: float
    end_radius: float
    label: float = 1.0
    replaces: bool = False


@dataclass(frozen=True)
class SampleKind:
    """One of the three samples.

    Attributes
    ----------
    name : str
        What it is called, e.g. "Cell bodies".
    width_um, depth_um : float
        The size of its block, across (both ways) and along the light.
    coarseness : int
        The side of its voxels over the finest: 2 for large structures, whose block is wider.
    picture_um : float
        The side of each piece of it that is shown.
    pictures_at_um : tuple
        The middles (x, y, z) of the nine pieces that are shown, row by row: different ones, each as bright
        and as full as the block is on average, so that they can be compared.
    shapes : callable
        Makes its shapes, from a random generator.
    background : callable, optional
        Makes what is seen round them but is not counted (``Sample.background``).
    """

    name: str
    width_um: float
    depth_um: float
    coarseness: int
    picture_um: float
    pictures_at_um: tuple[tuple[float, float, float], ...]
    shapes: Callable[[np.random.Generator, float, float], list[Shape]]
    background: Callable[[np.random.Generator, Sample, list[Shape]], np.ndarray] | None = None


@dataclass
class Sample:
    """A block of sample in voxels: ``filled`` (z, y, x), the label in each, 0 to 1. It repeats in all
    three. ``background``: label that the images show too, but that is not of the structures whose
    brightness is asked for."""

    filled: np.ndarray
    step_um: float  # across the light
    depth_step_um: float  # along it
    background: np.ndarray | None = None

    @property
    def share_filled(self) -> float:
        """How much label there is, over a block that is full of it."""
        return float(self.filled.mean(dtype=float))

    def own_correlation(self, planes: np.ndarray | None = None) -> np.ndarray:
        """How full the sample is, on average, at each distance (z, y, x) from a point of its
        structures (each by its label): 1 at none, if its voxels are empty or full, and ``share_filled`` far off.
        Index 0 is no distance, and negative ones count from the end.

        Any point of the structures counts, so the focal plane lies at every depth of the block in
        turn: an average over far more structures than one plane cuts.

        ``planes``: only these distances along z. In place and a few rows at a time, as the transform is
        as large as the sample, and that is over 100 MB."""
        waves = fft.rfft2(self.filled)
        for start in range(0, waves.shape[1], ROWS_AT_ONCE):
            rows = slice(start, start + ROWS_AT_ONCE)
            along = fft.fft(waves[:, rows], axis=0)
            waves[:, rows] = fft.ifft(along.real**2 + along.imag**2, axis=0)
        if planes is not None:
            waves = waves[planes]
        correlation = fft.irfft2(waves, s=self.filled.shape[1:], overwrite_x=True)
        correlation /= self.filled.sum(dtype=float)
        return correlation


def over_all_turns(correlation: np.ndarray) -> np.ndarray:
    """A correlation (z, y, x) averaged over the sample turned by each quarter of a turn about the
    light, and its mirror images. The structures of a sample run every way alike, which so few of
    them only do roughly: an astigmatic spot, longer one way, would meet a few that happen to run
    along it."""
    for axis in (1, 2):
        correlation = 0.5 * (correlation + np.roll(np.flip(correlation, axis), 1, axis))
    return 0.5 * (correlation + correlation.transpose(0, 2, 1))


def make_sample(kind: SampleKind, step_um: float, depth_step_um: float, seed: int = SEED) -> Sample:
    """A sample in voxels ``step_um`` (times its ``coarseness``) across the light and
    ``depth_step_um`` along it, of which a whole number must fill ``BLOCK_UNIT_UM``."""
    across = round(kind.width_um / (step_um * kind.coarseness))
    deep = round(kind.depth_um / depth_step_um)
    sample = Sample(
        np.zeros((deep, across, across), np.float32), kind.width_um / across, kind.depth_um / deep
    )
    shapes = kind.shapes(np.random.default_rng(seed), kind.width_um, kind.depth_um)
    for shape in shapes:
        _fill(sample, shape)
    if kind.background is not None:
        sample.background = kind.background(np.random.default_rng(seed + 1), sample, shapes)
    return sample


def _fill(sample: Sample, shape: Shape) -> None:
    """Write a shape into a sample's voxels."""
    start, end = np.array(shape.start), np.array(shape.end)
    radius = max(shape.start_radius, shape.end_radius)
    steps = (sample.step_um, sample.step_um, sample.depth_step_um)
    ranges = []
    for axis, step in enumerate(steps):
        low = min(start[axis], end[axis]) - radius - step
        high = max(start[axis], end[axis]) + radius + step
        ranges.append(np.arange(math.floor(low / step), math.ceil(high / step) + 1))
    columns, rows, all_planes = ranges
    for first in range(0, all_planes.size, PLANES_AT_ONCE):
        _fill_planes(sample, shape, columns, rows, all_planes[first : first + PLANES_AT_ONCE])


def _fill_planes(
    sample: Sample, shape: Shape, columns: np.ndarray, rows: np.ndarray, planes: np.ndarray
) -> None:
    """Write some planes of a shape (voxel numbers, which may be past the sides of the block)."""
    start, end = np.array(shape.start), np.array(shape.end)
    steps = (sample.step_um, sample.step_um, sample.depth_step_um)
    parts = (np.arange(DEPTH_SUBSAMPLES) + 0.5) / DEPTH_SUBSAMPLES - 0.5
    x = columns * steps[0] - start[0]
    y = (rows * steps[1] - start[1])[:, None]
    z = ((planes[:, None] + parts) * steps[2] - start[2])[:, :, None, None]

    axis_vector = end - start
    length_squared = float(axis_vector @ axis_vector)
    along: np.ndarray | float = 0.0
    if length_squared > 0.0:
        along = x * axis_vector[0] + y * axis_vector[1] + z * axis_vector[2]
        along = np.clip(along / length_squared, 0.0, 1.0)
    distance = np.sqrt(
        (x - along * axis_vector[0]) ** 2
        + (y - along * axis_vector[1]) ** 2
        + (z - along * axis_vector[2]) ** 2
    )
    surface = shape.start_radius + along * (shape.end_radius - shape.start_radius)
    # Within half a voxel of its surface a voxel is partly filled
    share = np.clip(0.5 + (surface - distance) / sample.step_um, 0.0, 1.0).mean(axis=1)
    where = np.ix_(
        *(each % size for each, size in zip((planes, rows, columns), sample.filled.shape))
    )
    there = sample.filled[where]
    if shape.replaces:
        sample.filled[where] = there + share * (shape.label - there)
    else:
        sample.filled[where] = np.maximum(there, shape.label * share)


# --------------------------------------------------------------------------- the shapes


def _spread(random: np.random.Generator, count: int, low: float, high: float) -> np.ndarray:
    """``count`` random numbers from ``low`` to ``high`` in random order, one in each of as many
    equal parts of the range: so few numbers cover it evenly whatever the seed."""
    return low + (high - low) * (random.permutation(count) + random.random(count)) / count


def _apart(
    random: np.random.Generator, count: int, size: np.ndarray, others: list[np.ndarray]
) -> list[np.ndarray]:
    """Middles for ``count`` cells that keep clear of each other and of ``others``, also across the
    sides of the block (``size``)."""
    found: list[np.ndarray] = []
    while len(found) < count:
        centre = random.random(3) * size
        away = [(centre - other + 0.5 * size) % size - 0.5 * size for other in (*others, *found)]
        if all(np.linalg.norm(each) >= CELL_DIAMETER_UM + CELL_GAP_UM for each in away):
            found.append(centre)
    return found


def _cells(random: np.random.Generator, width_um: float, depth_um: float) -> list[Shape]:
    """Cell bodies, each followed by its nucleus: pear shaped, lying any way round."""
    shapes = []
    for centre, width, label in zip(
        _apart(random, CELL_COUNT, np.array([width_um, width_um, depth_um]), []),
        _spread(random, CELL_COUNT, *CELL_WIDTHS_UM),
        _spread(random, CELL_COUNT, *CELL_LABELS),
    ):
        radii = np.array([0.5 * width, 0.5 * width * random.uniform(*CELL_TAPERS)])
        ends = np.outer(
            np.array([-1.0, 1.0]) * (0.5 * CELL_DIAMETER_UM - radii), _direction(random)
        )
        share = random.uniform(*NUCLEUS_SHARES)
        middle = centre + random.uniform(0.0, NUCLEUS_OFF_CENTRE_UM) * _direction(random)
        faintest, brightest = CELL_LABELS
        throughout = label > brightest - BRIGHT_THROUGHOUT * (brightest - faintest)
        inside = (0.9 if throughout else NUCLEUS_LABEL) * label
        thick, thin = (float(each) for each in radii)
        start, end = (_place(centre + each) for each in ends)
        shapes.append(Shape(start, end, thick, thin, float(label)))
        start, end = (_place(middle + share * each) for each in ends)
        shapes.append(Shape(start, end, share * thick, share * thin, float(inside), replaces=True))
    return shapes


def _round_the_cells(random: np.random.Generator, sample: Sample, cells: list[Shape]) -> np.ndarray:
    """What is between the cells (``Sample.background``)."""
    deep, rows, columns = sample.filled.shape
    size = np.array([columns, rows, deep]) * (sample.step_um, sample.step_um, sample.depth_step_um)
    # The glow on a grid of its own, 1 um apart, so that it is the same whatever the voxels
    grains = ndimage.gaussian_filter(
        random.normal(size=np.round(size[::-1]).astype(int)), GLOW_GRAIN_UM, mode="wrap"
    )
    grains = GLOW_LABEL * np.exp(GLOW_VARIES * grains / grains.std() - 0.5 * GLOW_VARIES**2)
    grains = np.minimum(grains, 1.0)  # no brighter than a cell
    places = [
        (np.arange(count) * grains.shape[axis] / count)
        for axis, count in enumerate((deep, rows, columns))
    ]
    glow = grains.astype(np.float32)
    for axis, place in enumerate(places):
        low = np.floor(place).astype(int)
        share = (place - low).astype(np.float32).reshape([-1 if k == axis else 1 for k in range(3)])
        after = np.take(glow, (low + 1) % glow.shape[axis], axis)
        glow = np.take(glow, low, axis) * (1.0 - share) + after * share
    round_them = Sample(glow, sample.step_um, sample.depth_step_um)

    for place in random.random((SPECK_COUNT, 3)) * size:
        radius = 0.5 * random.uniform(*SPECK_DIAMETERS_UM)
        label = random.uniform(*SPECK_LABELS)
        _fill(round_them, Shape(_place(place), _place(place), radius, radius, label))
    bodies = cells[::2]
    for body in bodies:
        # From the thin end, the way the cell points
        start, end = np.array(body.start), np.array(body.end)
        bearing = math.atan2(end[1] - start[1], end[0] - start[0])
        course = _course(random, end, bearing, random.uniform(*FIRST_DENDRITE_UM), wander=0.05)
        for rod in _rods(course, np.linspace(*FIRST_DENDRITE_RADII_UM, len(course))):
            _fill(round_them, replace(rod, label=0.8 * body.label))
    for start in random.random((CAPILLARY_COUNT, 3)) * size:
        course = _course(random, start, random.uniform(0.0, 2.0 * math.pi), float(size[0]), 0.06)
        radii = np.full(len(course), 0.5 * random.uniform(*CAPILLARY_DIAMETERS_UM))
        for rod in _rods(course, radii):
            _fill(round_them, replace(rod, label=0.0, replaces=True))
    middles = [0.5 * (np.array(each.start) + np.array(each.end)) for each in bodies]
    for centre in _apart(random, UNLABELLED_COUNT, size, middles):
        radius = 0.5 * random.uniform(*UNLABELLED_DIAMETERS_UM)
        _fill(round_them, Shape(_place(centre), _place(centre), radius, radius, 0.0, replaces=True))
    for body in bodies:
        _fill(round_them, replace(body, label=0.0, replaces=True))
    return glow


def _direction(random: np.random.Generator) -> np.ndarray:
    """A direction in space, any as likely as another."""
    vector = random.normal(size=3)
    return vector / np.linalg.norm(vector)


def _course(
    random: np.random.Generator,
    start: np.ndarray,
    bearing: float,
    length_um: float,
    wander: float,
) -> np.ndarray:
    """A winding course, ``PATH_STEP_UM`` between its points, mostly in the focal plane: its bearing
    (radians) and slope drift at random, ``wander`` times the square root of the way (um)."""
    count = max(3, round(length_um / PATH_STEP_UM))
    turns = random.normal(0.0, wander * math.sqrt(PATH_STEP_UM), (count, 2))
    # Smoothed over some steps: a neurite bends, it does not zigzag
    window = np.hanning(9)[1:-1]
    turns = np.stack([np.convolve(each, window / window.sum(), "same") for each in turns.T], axis=1)
    bearings = bearing + np.cumsum(turns[:, 0])
    slopes = random.uniform(-0.6, 0.6) * LARGEST_SLOPE + 0.5 * np.cumsum(turns[:, 1])
    slopes = LARGEST_SLOPE * np.tanh(slopes / LARGEST_SLOPE)
    level = np.sqrt(1.0 - slopes**2)
    steps = np.stack([level * np.cos(bearings), level * np.sin(bearings), slopes], axis=1)
    return start + PATH_STEP_UM * np.vstack([np.zeros(3), np.cumsum(steps, axis=0)])


def _rods(course: np.ndarray, radii: np.ndarray) -> list[Shape]:
    return [
        Shape(_place(here), _place(there), float(radius), float(next_radius))
        for here, there, radius, next_radius in zip(course, course[1:], radii, radii[1:])
    ]


def _dendrites(random: np.random.Generator, width_um: float, depth_um: float) -> list[Shape]:
    shapes: list[Shape] = []
    thinnest, thickest = (0.5 * each for each in DENDRITE_DIAMETERS_UM)
    first_radii = _spread(random, DENDRITE_COUNT, 0.5 * (thinnest + thickest) * 0.8, thickest)
    for start, bearing, length, first in zip(
        _starts(random, DENDRITE_COUNT, width_um, depth_um),
        _spread(random, DENDRITE_COUNT, 0.0, 2.0 * math.pi),
        _spread(random, DENDRITE_COUNT, *DENDRITE_LENGTHS_UM),
        first_radii,
    ):
        course = _course(random, start, bearing, length, wander=0.07)
        # Thickest a quarter of the way along, so that no thick end stands in the picture
        way = np.linspace(0.0, 1.0, len(course))
        radii = np.interp(way, (0.0, 0.25, 1.0), (thinnest, first, thinnest))
        shapes += _rods(course, radii) + _spines(random, course, radii)
        if random.random() < BRANCHED_SHARE:
            fork = int(random.uniform(0.2, 0.5) * len(course))
            ahead = course[fork + 1] - course[fork]
            turned = math.atan2(ahead[1], ahead[0]) + random.choice([-1, 1]) * random.uniform(
                0.5, 0.9
            )
            side = _course(random, course[fork], turned, 0.5 * length, wander=0.07)
            side_radii = np.linspace(0.8 * radii[fork], thinnest, len(side))
            side_radii = np.maximum(side_radii, thinnest)
            shapes += _rods(side, side_radii) + _spines(random, side, side_radii)
    return shapes


def _spines(random: np.random.Generator, course: np.ndarray, radii: np.ndarray) -> list[Shape]:
    """Spines all round a dendrite: a thin neck with a head at its end."""
    shapes = []
    count = round(SPINES_PER_UM * PATH_STEP_UM * (len(course) - 1))
    for place in _spread(random, count, 0.0, len(course) - 1.001):
        index, share = int(place), place % 1.0
        ahead = course[index + 1] - course[index]
        ahead /= np.linalg.norm(ahead)
        out = random.normal(size=3)
        out -= (out @ ahead) * ahead
        out = out / np.linalg.norm(out) + random.uniform(-0.4, 0.4) * ahead
        out /= np.linalg.norm(out)
        foot = course[index] + share * (course[index + 1] - course[index])
        head = 0.5 * random.uniform(*SPINE_HEADS_UM)
        reach = float(radii[index]) + random.uniform(*SPINE_LENGTHS_UM) - head
        middle = foot + reach * out
        neck = 0.5 * SPINE_NECK_UM
        shapes.append(Shape(_place(foot), _place(middle), neck, neck))
        shapes.append(Shape(_place(middle), _place(middle), head, head))
    return shapes


def _axons(random: np.random.Generator, width_um: float, depth_um: float) -> list[Shape]:
    shapes: list[Shape] = []
    thinnest, thickest = (0.5 * each for each in AXON_DIAMETERS_UM)
    for start, bearing, length, radius in zip(
        _starts(random, AXON_COUNT, width_um, depth_um),
        _spread(random, AXON_COUNT, 0.0, 2.0 * math.pi),
        _spread(random, AXON_COUNT, *AXON_LENGTHS_UM),
        _spread(random, AXON_COUNT, thinnest, 0.8 * thickest),
    ):
        course = _course(random, start, bearing, length, wander=0.1)
        shapes += _rods(course, np.full(len(course), radius))
        place = random.uniform(*BOUTON_SPACING_UM)
        while place < len(course) - 2:
            index = int(place / PATH_STEP_UM)
            if index > len(course) - 2:
                break
            swelling = random.uniform(max(radius, 0.8 * thickest), thickest)
            shapes.append(
                Shape(_place(course[index]), _place(course[index + 1]), swelling, swelling)
            )
            place += random.uniform(*BOUTON_SPACING_UM)
    return shapes


def _starts(
    random: np.random.Generator, count: int, width_um: float, depth_um: float
) -> np.ndarray:
    """Where courses start: spread evenly in each direction (count x 3)."""
    return np.stack(
        [_spread(random, count, 0.0, size) for size in (width_um, width_um, depth_um)], axis=1
    )


def _place(point: np.ndarray) -> tuple[float, float, float]:
    x, y, z = (float(each) for each in point)
    return x, y, z


# Chosen from the blocks of ``SEED``: within some % of the block's mean brightness, in sharp and in blurred
# light, about as full as it is, and overlapping little. ``test_two_photon_images`` checks them.
CELL_PIECES = (
    (156.0, 183.0, 13.3), (63.0, 30.0, 42.7), (123.0, 42.0, 58.7),
    (69.0, 72.0, 21.3), (42.0, 39.0, 0.0), (174.0, 3.0, 42.7),
    (144.0, 117.0, 24.0), (57.0, 138.0, 2.7), (180.0, 102.0, 56.0),
)  # fmt: skip
DENDRITE_PIECES = (
    (24.0, 12.0, 91.0), (57.0, 3.0, 45.5), (36.0, 12.0, 14.2),
    (54.0, 60.0, 28.4), (36.0, 0.0, 79.6), (24.0, 39.0, 5.7),
    (30.0, 39.0, 34.1), (27.0, 18.0, 51.2), (36.0, 60.0, 62.6),
)  # fmt: skip
AXON_PIECES = (
    (24.0, 63.0, 34.1), (51.0, 63.0, 51.2), (21.0, 21.0, 17.1),
    (39.0, 24.0, 39.8), (24.0, 54.0, 25.6), (15.0, 30.0, 56.9),
    (6.0, 45.0, 11.4), (57.0, 33.0, 28.4), (54.0, 18.0, 5.7),
)  # fmt: skip
CELLS = SampleKind("Cell bodies", 192.0, 64.0, 2, 110.0, CELL_PIECES, _cells, _round_the_cells)
DENDRITES = SampleKind("Dendrites with spines", 64.0, 96.0, 1, 40.0, DENDRITE_PIECES, _dendrites)
AXONS = SampleKind("Axons", 64.0, 96.0, 1, 40.0, AXON_PIECES, _axons)
SAMPLES = (CELLS, DENDRITES, AXONS)
