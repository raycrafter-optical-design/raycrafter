"""The drawing beside a search's form (#593): what the values mean, before any lens is chosen.

A ``Sketch`` is made of thin lenses, planes and rays worked out from the values with the thin-lens
formulas (no catalogue lens, no trace), so that it follows the typing at once. It is a drawing to
read, not a design: ``raycrafter.gui.search_sketch_view`` may stretch its height. z runs to the
right and y up, in mm.

It has no Qt code.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field, replace

import numpy as np

from raycrafter.core.collection_scene import BEFORE_CUBES, BEFORE_DETECTOR, BEHIND_CUBES
from raycrafter.core.folded_drawing import FoldedDrawing

Point = tuple[float, float]

# What a plane is, for its colour
LIGHT_SOURCE, PUPIL, IMAGE, DETECTOR, MIRROR = "source", "pupil", "image", "detector", "mirror"
REAR_FOCAL_PLANE = "objective rear focal plane"
# Where a space is kept free
BEFORE, BETWEEN, BEHIND = "before", "between", "behind"
EDGES_AND_MIDDLE = (-1.0, 0.0, 1.0)  # the rays drawn of a beam, in half widths
FIVE_RAYS = (-1.0, -0.5, 0.0, 0.5, 1.0)


@dataclass(frozen=True)
class SketchRay:
    """One ray, as the points it goes through; ``colour`` counts the fields from the axis."""

    points: tuple[Point, ...]
    colour: int = 0


@dataclass(frozen=True)
class SketchLens:
    """A lens, or the place of a group of ``count`` of them."""

    z: float
    half_height: float
    name: str = ""
    count: int = 1
    diverging: bool = False


@dataclass(frozen=True)
class SketchPlane:
    """A line across the axis, with its name above it."""

    z: float
    half_height: float
    what: str
    name: str = ""


@dataclass(frozen=True)
class SketchSpan:
    """A length marked under the drawing or, with ``is_space``, a space kept free."""

    start: float
    end: float
    text: str
    is_space: bool = False


@dataclass(frozen=True)
class SketchName:
    """Words over a group of lenses, from the first to the last of them: what the group is, not a
    length."""

    start: float
    end: float
    half_height: float
    text: str


@dataclass(frozen=True)
class SketchCube:
    """A cage cube, seen from the side."""

    z: float
    half_width: float
    name: str = ""


@dataclass
class Sketch:
    """Everything of the drawing, in mm. For a search that starts from the present design,
    ``design`` is its drawing, and nothing else is drawn; ``chosen`` counts the lens to swap."""

    rays: list[SketchRay] = field(default_factory=list)
    lenses: list[SketchLens] = field(default_factory=list)
    planes: list[SketchPlane] = field(default_factory=list)
    spans: list[SketchSpan] = field(default_factory=list)
    names: list[SketchName] = field(default_factory=list)
    cubes: list[SketchCube] = field(default_factory=list)
    housing: list[tuple[Point, ...]] = field(default_factory=list)  # of the detector, as lines
    design: FoldedDrawing | None = None
    chosen: int | None = None

    @property
    def z_range(self) -> tuple[float, float]:
        """From the first thing to the last."""
        at = [z for ray in self.rays for z, _y in ray.points]
        at += [plane.z for plane in self.planes]
        at += [end for span in self.spans for end in (span.start, span.end)]
        return min(at), max(at)

    @property
    def half_height(self) -> float:
        """The farthest that anything reaches from the axis."""
        reaches = [abs(y) for ray in self.rays for _z, y in ray.points]
        reaches += [lens.half_height for lens in self.lenses]
        reaches += [plane.half_height for plane in self.planes]
        reaches += [cube.half_width for cube in self.cubes]
        reaches += [abs(y) for line in self.housing for _z, y in line]
        return max(reaches)


def ray_through(
    start: Point, slope: float, lenses: list[tuple[float, float]], end_z: float
) -> tuple[Point, ...]:
    """A ray through thin lenses, each a (z, focal length), to ``end_z``."""
    z, y = start
    points = [start]
    for lens_z, focal_length in lenses:
        y += slope * (lens_z - z)
        z = lens_z
        points.append((z, y))
        slope -= y / focal_length
    points.append((end_z, y + slope * (end_z - z)))
    return tuple(points)


def add_space(sketch: Sketch, where: str, length: float, image_z: float) -> None:
    """Mark a space of ``length`` kept free: before the first lens, between two lenses (the two
    farthest apart), or behind the last. ``image_z`` is where the light goes to."""
    lens_zs = sorted(lens.z for lens in sketch.lenses)
    first, last = lens_zs[0], lens_zs[-1]
    if where == BEFORE:
        begins = sketch.z_range[0]
        spare = first - begins - length
        start = begins + 0.5 * spare if spare > 0.0 else first - length
    elif where == BETWEEN and last > first:
        gaps = zip(lens_zs, lens_zs[1:], strict=False)
        before, after = max(gaps, key=lambda gap: gap[1] - gap[0])
        start = 0.5 * (before + after - length)
    else:
        start = last + 0.3 * max(image_z - last - length, 0.0)
    sketch.spans.append(SketchSpan(start, start + length, f"{length:g} mm free", is_space=True))


def _scanned_rays(
    width_mm: float, slope: float, lenses: list[tuple[float, float]], end_z: float
) -> list[SketchRay]:
    """Parallel light from z = 0 along the axis and at the largest angle either way."""
    return [
        SketchRay(ray_through((0.0, 0.5 * width_mm * edge), share * slope, lenses, end_z), colour)
        for colour, share in enumerate((0.0, 1.0, -1.0))
        for edge in EDGES_AND_MIDDLE
    ]


# How the lenses of a group are drawn, as shares of its focal length
ROOM_BEHIND = 0.7  # from the last lens to the image, where nothing asks for another
APART = 0.1  # from one lens of a scan lens to the next, at least
STEP = 0.05  # from one lens of a tube lens to the next
DEEPEST = 2.0  # from the first lens of a scan lens to the last, at most
SPARE = 1.15  # a space kept free is given this much more than its length


def _back_distance(lenses: list[tuple[float, float]]) -> float:
    """How far behind the last of some thin lenses parallel light comes to its focus; negative
    or infinite where it does not."""
    points = ray_through((lenses[0][0] - 1.0, 1.0), 0.0, lenses, lenses[-1][0] + 1.0)
    (_z, height), (_end, further) = points[-2:]
    slope = further - height
    return -height / slope if slope else math.inf


def _lens_places(first: float, depth: float, count: int, wide_mm: float) -> list[float]:
    """Where ``count`` lenses stand from ``first`` on: evenly, or with a gap of ``wide_mm`` behind
    the first of them."""
    if count == 1:
        return [first]
    rest = depth - wide_mm
    if not wide_mm or count == 2 or rest <= 0.0:
        return [first + depth * number / (count - 1) for number in range(count)]
    return [first] + [first + wide_mm + rest * n / (count - 2) for n in range(count - 1)]


def telecentric_lenses(
    focal_length: float, to_first: float, count: int, between: float = 0.0, behind: float = 0.0
) -> list[tuple[float, float]]:
    """Two or more thin lenses, each a (z, focal length), that are a telecentric scan lens
    together: a middle ray that leaves the scanner, at z = 0, at any angle is parallel to the axis
    behind them, and their focal length is ``focal_length``. So the scanner is in their front focal
    plane, wherever the first of them stands: before their principal planes or behind them.

    The middle ray of slope 1 is to be at the height ``focal_length`` and level behind the last
    lens; its slope falls evenly from lens to lens, and that gives each its focal length.

    Parameters
    ----------
    focal_length : float
    to_first : float
        From the scanner to the first lens.
    count : int
    between, behind : float
        Room to have between two lenses, and behind the last, as far as that can be.
    """
    wanted = max(ROOM_BEHIND * focal_length, SPARE * behind)

    def group(depth: float) -> list[tuple[float, float]]:
        places = _lens_places(to_first, depth, count, SPARE * between)
        shares = [1.0 - number / count for number in range(1, count)]
        gaps = [after - before for before, after in zip(places, places[1:], strict=False)]
        climb = sum(share * gap for share, gap in zip(shares, gaps, strict=True))
        slopes = [1.0, *((focal_length - to_first) / climb * share for share in shares), 0.0]
        lenses, height = [], to_first
        for number, place in enumerate(places):
            bend = slopes[number] - slopes[number + 1]
            lenses.append((place, height / bend if bend else math.inf))
            if number < count - 1:
                height += slopes[number + 1] * gaps[number]
        return lenses

    def miss(depth: float) -> float:
        room = _back_distance(group(depth))
        return abs(room - wanted) if 0.0 < room < math.inf else math.inf

    least = APART * focal_length * (count - 1)
    if between:
        least = max(least, SPARE * between + APART * focal_length * (count - 2))
    depths = np.linspace(least, max(DEEPEST * focal_length, least), 120)
    best = float(min(depths, key=miss))
    if between and miss(best) == math.inf:  # no such lens: drawn without, so that it shows
        return telecentric_lenses(focal_length, to_first, count, 0.0, behind)
    return group(best)


def close_lenses(
    focal_length: float, first: float, count: int, between: float = 0.0
) -> list[tuple[float, float]]:
    """One or more alike thin lenses, each a (z, focal length), close to each other or with
    ``between`` kept free behind the first, whose focal length together is ``focal_length``."""
    step = STEP * focal_length
    wide = min(SPARE * between, 0.8 * focal_length) if count > 1 else 0.0
    depth = wide + step * (count - 2) if wide else step * (count - 1)
    places = _lens_places(first, depth, count, wide)

    def together(each: float) -> float:
        lenses = [(place, each) for place in places]
        points = ray_through((first - 1.0, 1.0), 0.0, lenses, places[-1] + 1.0)
        return 1.0 / (points[-2][1] - points[-1][1])

    low, high = focal_length, 4.0 * count * focal_length  # one alone; more than all in contact
    for _ in range(60):
        middle = 0.5 * (low + high)
        low, high = (middle, high) if together(middle) < focal_length else (low, middle)
    return [(place, 0.5 * (low + high)) for place in places] if count > 1 else [(first, low)]


def focusing_lens(
    beam_mm: float,
    angle_deg: float,
    lenses: list[tuple[float, float]],
    focal_length_mm: float,
    start_name: str,
    image_name: str,
    start_is: str = PUPIL,
    to_lens_words: str = "",
) -> Sketch:
    """A tube lens or a scan lens: parallel light at three angles from one place, brought to a
    flat image.

    ``lenses`` are those of ``telecentric_lenses`` or ``close_lenses``. Their focal length together
    is written over them and not marked as a length: it runs from none of the glasses.
    ``to_lens_words`` is written at the first distance in place of its number.
    """
    first_z, last_z = lenses[0][0], lenses[-1][0]
    image_z = last_z + _back_distance(lenses)
    slope = math.tan(math.radians(angle_deg))
    rays = _scanned_rays(beam_mm, slope, lenses, image_z)
    # The points of a ray are where it starts, each lens, and the image
    reach = [max(abs(ray.points[n + 1][1]) for ray in rays) for n in range(len(lenses))]
    image_half = max(1.12 * slope * focal_length_mm, 0.4 * reach[-1])
    return Sketch(
        rays=rays,
        lenses=[
            SketchLens(z, 1.15 * half, diverging=each < 0.0)
            for (z, each), half in zip(lenses, reach, strict=True)
        ],
        names=[SketchName(first_z, last_z, 1.15 * max(reach), f"f = {focal_length_mm:g} mm")],
        planes=[
            SketchPlane(0.0, max(0.62 * beam_mm, 0.15 * reach[0]), start_is, start_name),
            SketchPlane(image_z, image_half, IMAGE, image_name),
        ],
        spans=[SketchSpan(0.0, first_z, to_lens_words or f"{first_z:g} mm")],
    )


def scan_and_tube(
    beam_mm: float,
    angle_deg: float,
    scan_f_mm: float,
    tube_f_mm: float,
    lenses: int,
    objective_mm: float | None = None,
    next_mirror: str = "",
) -> Sketch:
    """A scan lens and a tube lens that image the scanner onto the objective's back aperture, and
    behind it the light's way to the sample if the objective's focal length is given; or onto a next
    mirror of that name."""
    slope = math.tan(math.radians(angle_deg))
    tube_z = 2.0 * scan_f_mm + tube_f_mm
    end_z = tube_z + tube_f_mm
    beam_out_mm = beam_mm * tube_f_mm / scan_f_mm
    half_height = 1.15 * (0.5 * beam_out_mm + slope * scan_f_mm)
    bends, last_z = [(scan_f_mm, scan_f_mm), (tube_z, tube_f_mm)], end_z
    names = []
    if objective_mm is not None:
        bends.append((end_z, objective_mm))
        last_z = end_z + objective_mm
        words = f"objective, f = {objective_mm:.4g} mm"
        names.append(SketchName(end_z, last_z, 0.55 * beam_out_mm, words))
    return Sketch(
        rays=_scanned_rays(beam_mm, slope, bends, last_z),
        lenses=[
            SketchLens(scan_f_mm, half_height, "scan lens", lenses),
            SketchLens(tube_z, half_height, "tube lens", lenses),
        ],
        planes=[
            SketchPlane(0.0, 0.8 * beam_mm, MIRROR, "scanner"),
            SketchPlane(end_z, 0.8 * beam_out_mm, MIRROR, next_mirror)
            if next_mirror
            else SketchPlane(end_z, 0.55 * beam_out_mm, PUPIL, REAR_FOCAL_PLANE),
        ],
        names=names,
        spans=[SketchSpan(0.0, end_z, f"about {end_z:.0f} mm")],
    )


def expander(
    in_mm: float, out_mm: float, length_mm: float, with_focus: bool, lenses: int
) -> Sketch:
    """A beam expander: two lenses, with a focus between them or without."""
    ratio = out_mm / in_mm
    if abs(ratio - 1.0) < 0.01:
        ratio = 1.01  # as good as no lens: still something to draw
    if with_focus:
        first_f = length_mm / (1.0 + ratio)
        second_f = ratio * first_f
    else:
        first_f = length_mm / (1.0 - ratio)
        second_f = -ratio * first_f
    margin = 0.22 * length_mm
    pair = [(0.0, first_f), (length_mm, second_f)]
    half_height = 0.62 * max(in_mm, out_mm)
    return Sketch(
        rays=[
            SketchRay(ray_through((-margin, 0.5 * in_mm * share), 0.0, pair, length_mm + margin))
            for share in FIVE_RAYS
        ],
        lenses=[
            SketchLens(0.0, max(0.75 * in_mm, 0.3 * half_height), diverging=first_f < 0.0),
            SketchLens(
                length_mm,
                half_height,
                count=max(1, lenses - 1),
                diverging=second_f < 0.0,
            ),
        ],
        spans=[SketchSpan(0.0, length_mm, f"at most {length_mm:g} mm")],
    )


def pair_into_guide(
    beam_mm: float, first_mm: float, lens_half_mm: float, guide_mm: float, names: tuple[str, str]
) -> Sketch:
    """Light from an objective through a 4f pair into a light guide: the back aperture stands in the
    first lens's focus, and its image, on the guide, in the second's. ``first_mm`` is true; how much
    smaller the image is follows from the guide's width, within what can be drawn."""
    second_mm = first_mm * min(max(guide_mm / beam_mm, 0.25), 1.0)
    second_z = 2.0 * first_mm + second_mm
    end_z = second_z + second_mm
    bending = [(first_mm, first_mm), (second_z, second_mm)]
    return Sketch(
        rays=[
            SketchRay(ray_through((0.0, 0.4 * beam_mm * share), 0.0, bending, end_z))
            for share in FIVE_RAYS
        ],
        lenses=[SketchLens(first_mm, lens_half_mm), SketchLens(second_z, lens_half_mm)],
        spans=[SketchSpan(0.0, first_mm, f"{first_mm:g} mm")],
        planes=[
            SketchPlane(0.0, max(0.5 * beam_mm, 1.5), LIGHT_SOURCE, names[0]),
            SketchPlane(end_z, max(0.5 * guide_mm, 1.5), DETECTOR, names[1]),
        ],
    )


def onto_detector(
    source_mm: float,
    aperture: float,
    way: Sequence[SketchCube | None],
    lens_half_mm: float,
    detector_mm: float,
    housing: tuple[np.ndarray, np.ndarray] | None,
    names: tuple[str, str],
    first_lens: tuple[float, float] | None = None,
    free: tuple[str, float] | None = None,
) -> Sketch:
    """Light from a small source, through lenses and cage cubes, onto a small detector. The sizes
    are true; where the lenses stand between the cubes, and their focal lengths, are only drawn so.

    Parameters
    ----------
    source_mm, aperture : float
        The source's width and NA.
    way : sequence of SketchCube or None
        What the light meets, in order: None for the place of a lens. A cube's ``z`` is not used.
    lens_half_mm : float
        Half the width of the widest lens that fits.
    detector_mm : float
        The width of the active area.
    housing : (ndarray, ndarray) or None
        The upper half of the detector's housing: distances in front of (-) the active area, and
        heights (``detector_parts.housing_profile_mm``).
    names : (str, str)
        Of the source and the detector.
    first_lens : (float, float), optional
        For light that leaves the whole width of the source about parallel, as an objective's: how
        far behind it the first lens stands, which is marked, and half the width of the widest lens
        in front of the first cube.
    free : (str, float), optional
        A space that is kept free, which is marked: where (``collection_scene.FREE_PLACES``) and
        how long.
    """
    is_parallel = first_lens is not None
    focal_length = 1.26 * lens_half_mm
    gap = 0.63 * lens_half_mm
    slope = min(math.tan(math.asin(min(aperture, 0.95))), 0.85 * lens_half_mm / focal_length)
    lens_zs: list[float] = []
    cubes: list[SketchCube] = []
    z = (focal_length if first_lens is None else first_lens[0]) - gap
    where, free_mm = free or ("", 0.0)
    last_cube = max((place for place, part in enumerate(way) if part is not None), default=-1)
    wider = max(0.0, SPARE * free_mm - gap)  # than the usual gap beside the cube
    for place, part in enumerate(way):
        if part is None:
            z += gap
            lens_zs.append(z)
            z += gap
        else:
            z += wider if where == BEFORE_CUBES and not cubes else 0.0
            cubes.append(replace(part, z=z + part.half_width))
            z += 2.0 * part.half_width
            z += wider if where == BEHIND_CUBES and place == last_cube else 0.0
    last_focal_mm, depth_mm = focal_length, 0.0
    if where == BEFORE_DETECTOR:
        depth_mm = 0.0 if housing is None else -float(np.min(housing[0]))
        last_focal_mm = max(focal_length, SPARE * free_mm + depth_mm)
    end_z = lens_zs[-1] + last_focal_mm
    spans = [] if first_lens is None else [SketchSpan(0.0, lens_zs[0], f"{first_lens[0]:g} mm")]
    if free is not None:
        start = {
            BEFORE_CUBES: lambda: cubes[0].z - cubes[0].half_width - free_mm,
            BEHIND_CUBES: lambda: cubes[-1].z + cubes[-1].half_width,
            BEFORE_DETECTOR: lambda: end_z - depth_mm - free_mm,
        }[where]()
        spans.append(SketchSpan(start, start + free_mm, f"{free_mm:g} mm free", is_space=True))
    # The first lens makes the light parallel, the last a focus; one between is weak
    weak = [(each, math.inf) for each in lens_zs[1:-1]]
    bending = [
        (lens_zs[0], math.inf if is_parallel else focal_length),
        *weak,
        (lens_zs[-1], last_focal_mm),
    ]
    lines = []
    if housing is not None:
        lines = [
            tuple((end_z + float(z), side * float(y)) for z, y in zip(*housing, strict=True))
            for side in (1.0, -1.0)
        ]
    return Sketch(
        rays=[
            SketchRay(
                ray_through((0.0, 0.4 * source_mm * share), 0.0, bending, end_z)
                if is_parallel
                else ray_through((0.0, 0.0), share * slope, bending, end_z)
            )
            for share in FIVE_RAYS
        ],
        lenses=[
            SketchLens(
                each,
                first_lens[1]
                if first_lens and all(each < cube.z for cube in cubes)
                else lens_half_mm,
            )
            for each in lens_zs
        ],
        spans=spans,
        cubes=cubes,
        planes=[
            SketchPlane(0.0, max(0.5 * source_mm, 1.5), LIGHT_SOURCE, names[0]),
            SketchPlane(end_z, max(0.5 * detector_mm, 1.5), DETECTOR, names[1]),
        ],
        housing=lines,
    )
