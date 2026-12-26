"""The drawing beside a search's form (#593): what the values mean, before any lens is chosen.

A ``Sketch`` is made of thin lenses, planes and rays worked out from the values with the thin-lens
formulas (no catalogue lens, no trace), so that it follows the typing at once. It is a drawing to
read, not a design: ``raycrafter.gui.search_sketch_view`` may stretch its height. z runs to the
right and y up, in mm.

It has no Qt code.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from raycrafter.core.folded_drawing import FoldedDrawing

Point = tuple[float, float]

# What a plane is, for its colour
LIGHT_SOURCE, PUPIL, IMAGE, DETECTOR, MIRROR = "source", "pupil", "image", "detector", "mirror"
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
    cubes: list[SketchCube] = field(default_factory=list)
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
    """Mark a space of ``length`` kept free: before the first lens, between the lenses, or
    behind the last. ``image_z`` is where the light goes to."""
    lens_zs = [lens.z for lens in sketch.lenses]
    first, last = min(lens_zs), max(lens_zs)
    if where == BEFORE:
        start = first - length - 0.1 * abs(first - sketch.z_range[0])
    elif where == BETWEEN and last > first:
        start = 0.5 * (first + last - length)
    else:  # one group of lenses is drawn as one: what is between them shows beside it
        start = last + 0.3 * max(image_z - last - length, 0.05 * abs(image_z - last))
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


def focusing_lens(
    beam_mm: float,
    angle_deg: float,
    to_lens_mm: float,
    focal_length_mm: float,
    lenses: int,
    start_name: str,
    image_name: str,
    start_is: str = PUPIL,
) -> Sketch:
    """A tube lens or a scan lens: parallel light at three angles from one place, brought to a
    flat image."""
    image_z = to_lens_mm + focal_length_mm
    slope = math.tan(math.radians(angle_deg))
    half_height = 1.15 * (0.5 * beam_mm + slope * to_lens_mm)
    image_half = max(1.12 * slope * focal_length_mm, 0.4 * half_height)
    return Sketch(
        rays=_scanned_rays(beam_mm, slope, [(to_lens_mm, focal_length_mm)], image_z),
        lenses=[SketchLens(to_lens_mm, half_height, count=lenses)],
        planes=[
            SketchPlane(0.0, max(0.62 * beam_mm, 0.15 * half_height), start_is, start_name),
            SketchPlane(image_z, image_half, IMAGE, image_name),
        ],
        spans=[
            SketchSpan(0.0, to_lens_mm, f"{to_lens_mm:g} mm"),
            SketchSpan(to_lens_mm, image_z, f"f = {focal_length_mm:g} mm"),
        ],
    )


def scan_and_tube(
    beam_mm: float, angle_deg: float, scan_f_mm: float, tube_f_mm: float, lenses: int
) -> Sketch:
    """A scan lens and a tube lens that image the scanner onto the objective's back aperture."""
    slope = math.tan(math.radians(angle_deg))
    tube_z = 2.0 * scan_f_mm + tube_f_mm
    end_z = tube_z + tube_f_mm
    beam_out_mm = beam_mm * tube_f_mm / scan_f_mm
    half_height = 1.15 * (0.5 * beam_out_mm + slope * scan_f_mm)
    return Sketch(
        rays=_scanned_rays(beam_mm, slope, [(scan_f_mm, scan_f_mm), (tube_z, tube_f_mm)], end_z),
        lenses=[
            SketchLens(scan_f_mm, half_height, "scan lens", lenses),
            SketchLens(tube_z, half_height, "tube lens", lenses),
        ],
        planes=[
            SketchPlane(0.0, 0.8 * beam_mm, MIRROR, "scanner"),
            SketchPlane(end_z, 0.55 * beam_out_mm, PUPIL, "objective\u2019s back"),
        ],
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


def onto_detector(
    source_mm: float,
    aperture: float,
    cubes: int,
    detector_mm: float,
    lenses: int,
    source_name: str,
    detector_name: str,
) -> Sketch:
    """Light from a small source, made parallel, through cage cubes, onto a small detector. The
    lenses and cubes have the sizes of a 30 mm cage; their focal lengths are only drawn so."""
    focal_length, lens_half, cube_half, gap = 16.0, 12.7, 19.0, 8.0
    slope = min(math.tan(math.asin(min(aperture, 0.95))), 0.85 * lens_half / focal_length)
    cube_zs = [focal_length + gap + cube_half * (2 * number + 1) for number in range(cubes)]
    last_z = (cube_zs[-1] + cube_half if cube_zs else focal_length + gap) + gap
    end_z = last_z + focal_length
    pair = [(focal_length, focal_length), (last_z, focal_length)]
    return Sketch(
        rays=[
            SketchRay(ray_through((0.0, 0.0), share * slope, pair, end_z)) for share in FIVE_RAYS
        ],
        lenses=[
            SketchLens(focal_length, lens_half),
            SketchLens(last_z, lens_half, count=max(1, lenses - 1)),
        ],
        cubes=[
            SketchCube(z, cube_half, "cube" if cubes == 1 else f"cube {number}")
            for number, z in enumerate(cube_zs, start=1)
        ],
        planes=[
            SketchPlane(0.0, max(0.5 * source_mm, 1.5), LIGHT_SOURCE, source_name),
            SketchPlane(end_z, max(0.5 * detector_mm, 1.5), DETECTOR, detector_name),
        ],
    )
