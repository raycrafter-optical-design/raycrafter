"""The x-y galvo pair instrument (#428): two scanning mirrors close together, the second sized
from the first.

In a close-coupled x-y galvo pair the light meets the small, fast x mirror (scanner 1) and then,
a short gap d later, the y mirror (scanner 2), with no lens between them. The user buys the x
mirror; the y mirror must be larger, because as x turns by the optical angle a the beam walks
across y by d tan(a), along y's turning axis. Rob (2026-12-16): the y mirror is sized so that a
round beam that fills the x mirror never spills over the y mirror at any angles of the two scans
the unit is designed for, and it is a rectangle sized each way, long along the walk, as real y
mirrors are. Analyses sweep scanner 1 (x), as for any scanners (``scanners``).

Unfolded, the elements are, from the front of the instrument:

    x mirror (z = 0), y mirror (z = d)

with d the gap from pivot to pivot along the light. Both are 45 degree flat mirrors that scan
(``scanner_relay.make_scanner``, pivot on the face): the x mirror turns the light to +x
(``turn_deg`` 0), the y mirror to +y (90), so the path leaves the side view's plane as any galvo
pair's does. The x mirror is elliptical, its minor diameter D (the input) across its tilt; seen
along the light at rest it is a circle of diameter D. The y mirror is a rectangle: its width
across its tilt, along its turning axis and the walk; its length along the tilt.

**The y mirror's size** (``needed_second_mirror_mm``) is worked out in real, folded space, apart
from the unfolded trace (``scanner_optiland``), which tests compare it with. "A beam that fills
the x mirror" is a collimated round beam along the axis, D across, that the turned x mirror
clips. For each combination of the two scans' angles (from -max to +max, ``SIZING_ANGLE_COUNT``
each) the edge of what the x mirror reflects (the beam's edge where the face holds it, the face's
rim where it cuts the beam) is followed to the turned y face, and read there in the face's own
axes: u across the tilt, v along it. The width needed is the largest 2|u|, the length the largest
2|v|; the map from one face to the other is affine, so the edge of the light holds the extremes.
Each is rounded up to ``scanner_relay.MIRROR_SIZE_STEP_MM`` (0.5 mm). At rest the y mirror would
be D by D sqrt 2; the walk adds about 2 d tan(a_x) to its width, and the turns of both mirrors a
little to each.

**The two mirrors must have room** (``room_problems``, warnings in the results): the faces must
not cross each other, and the y mirror must keep out of the beam coming to the x mirror (a round
beam D across along the axis, in front of the x face), at every combination of the scans'
angles. These are the faces alone: real mirrors have thickness and mounts and need more.

A beam wider than the x mirror is clipped by it, by design. Anything that loses light the bench
sends (a beam off centre or at an angle, a face turned so far that it spills) is named in the
results (``instrument_clipping``, through ``KIND.element_roles``): a warning, not a refusal.

Its kind is ``KIND``. This module has no Qt code.
"""

from __future__ import annotations

import math
from collections.abc import Mapping

import numpy as np

from raycrafter.core import scanner_relay
from raycrafter.core.instrument_kinds import InputSpec, InstrumentKind, InstrumentResult
from raycrafter.core.state import AnyElement, InstrumentInput, MirrorShape

SMALLEST_GAP_MM = 1.0
LARGEST_GAP_MM = 500.0
# The gap of a close-coupled pair with the default 12 mm x mirror: enough for the faces to clear
# each other and the incoming beam (``room_problems``) with a little to spare. A guess at a
# typical unit, not a vendor's figure.
DEFAULT_GAP_MM = 15.0

# Scanner 1 is the x mirror and scanner 2 the y mirror (Rob, 2026-12-16);
# ``scanner_relay.make_scanner`` reads each scanner's axis from these inputs, which the user does
# not set here.
FIXED_AXES = {"scanner_1_axis": "x", "scanner_2_axis": "y"}

INCIDENCE_DEG = 45.0  # of both mirrors at rest, as ``fold_mirrors.make_mirror`` makes them
ELLIPSE_STRETCH = math.sqrt(2.0)  # an elliptical face's length along the tilt / its width
# The sizing's samples: points around the beam's edge and the x face's rim, and angles of each
# scan from -max to +max (odd, so that 0 is one; the extremes decide, as the walk and the turns
# grow with the angle).
EDGE_POINTS = 3600
SIZING_ANGLE_COUNT = 5
# The room check's samples of the y face (a grid each way) and of the x face's rim.
ROOM_GRID_POINTS = 41
ROOM_RIM_POINTS = 360

FACES_CROSS = "the x and y mirrors cross: widen the gap"
Y_MIRROR_IN_BEAM = "the y mirror is in the beam coming to the x mirror: widen the gap"


def _turn_direction(turn_deg: float) -> np.ndarray:
    """The unit vector a mirror turns the light towards, in the axes in front of it."""
    turn = math.radians(turn_deg)
    return np.array([math.cos(turn), math.sin(turn), 0.0])


def _rotation(axis: np.ndarray, angle_rad: float) -> np.ndarray:
    """The matrix that turns vectors by ``angle_rad`` about the unit vector ``axis``."""
    x, y, z = axis
    cross = np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])
    return np.eye(3) + math.sin(angle_rad) * cross + (1.0 - math.cos(angle_rad)) * cross @ cross


class _Face:
    """A scanning fold mirror's face in real space: where its pivot is, the normal at rest, and
    the line across the tilt that it turns about.

    In the axes in front of the mirror (light along +z), a mirror at incidence i that turns the
    light towards t has the normal sin(i) t - cos(i) z (``state.PlacedMirror``), and turns about
    the line in its face across the tilt, z x t. ``axes`` maps those axes to real space.
    """

    def __init__(self, pivot: np.ndarray, axes: np.ndarray, turn_deg: float) -> None:
        incidence = math.radians(INCIDENCE_DEG)
        towards = _turn_direction(turn_deg)
        self.pivot = pivot
        self.normal = axes @ (math.sin(incidence) * towards - math.cos(incidence) * np.eye(3)[2])
        self.across = axes @ np.cross(np.eye(3)[2], towards)

    def turned(self, optical_angle_deg: float) -> tuple[np.ndarray, np.ndarray]:
        """The normal and the unit vector along the tilt of the face turned for this optical
        angle (the mirror turns by half of it). The sign of the turn does not matter here: the
        scans run from -max to +max."""
        normal = _rotation(self.across, 0.5 * math.radians(optical_angle_deg)) @ self.normal
        return normal, np.cross(normal, self.across)

    def mirror_image(self) -> np.ndarray:
        """The reflection through the face at rest: it maps the axes in front of the mirror to
        those behind it (the next mirror's axes in front)."""
        return np.eye(3) - 2.0 * np.outer(self.normal, self.normal)


def _faces(inputs: Mapping[str, InstrumentInput]) -> tuple[_Face, _Face]:
    """The x and y mirrors' faces in real space: the light comes along +z to the x mirror's
    pivot at the origin, and the y mirror's pivot is the gap along the light from it."""
    first = _Face(np.zeros(3), np.eye(3), scanner_relay.TURN_BY_AXIS_DEG["x"])
    behind_first = first.mirror_image()  # the axes in front of the y mirror
    second = _Face(
        float(inputs["gap_mm"]) * behind_first[:, 2],
        behind_first,
        scanner_relay.TURN_BY_AXIS_DEG["y"],
    )
    return first, second


def _scan_angles(inputs: Mapping[str, InstrumentInput], number: int) -> np.ndarray:
    """The optical angles of scanner ``number`` that the pair is checked at (degrees)."""
    largest_deg = float(inputs[f"scanner_{number}_max_angle_deg"])
    return np.linspace(-largest_deg, largest_deg, SIZING_ANGLE_COUNT)


def _edge_of_reflected_beam(
    mirror_mm: float, normal: np.ndarray, across: np.ndarray, along: np.ndarray
) -> np.ndarray:
    """Points (n x 3) on the turned x face around the edge of what it reflects of a round beam
    ``mirror_mm`` across along +z: the beam's edge where the face holds it, and the face's rim
    where the beam covers it."""
    radius_mm = 0.5 * mirror_mm
    around = np.linspace(0.0, 2.0 * np.pi, EDGE_POINTS, endpoint=False)
    # The beam's edge, carried along z to the face (a plane through the pivot at the origin).
    beam_x, beam_y = radius_mm * np.cos(around), radius_mm * np.sin(around)
    beam_z = -(beam_x * normal[0] + beam_y * normal[1]) / normal[2]
    on_beam_edge = np.stack([beam_x, beam_y, beam_z], axis=1)
    held = (on_beam_edge @ across / radius_mm) ** 2 + (
        on_beam_edge @ along / (radius_mm * ELLIPSE_STRETCH)
    ) ** 2 <= 1.0
    # The face's rim, where it lies inside the beam.
    on_rim = np.outer(radius_mm * np.cos(around), across) + np.outer(
        radius_mm * ELLIPSE_STRETCH * np.sin(around), along
    )
    covered = np.hypot(on_rim[:, 0], on_rim[:, 1]) <= radius_mm
    return np.concatenate([on_beam_edge[held], on_rim[covered]])


def needed_second_mirror_mm(inputs: Mapping[str, InstrumentInput]) -> tuple[float, float]:
    """The smallest rectangular y mirror (width across its tilt, length along it, mm) that holds
    every ray the x mirror reflects of a round beam as wide as it, at every angle of both scans
    (module docstring)."""
    mirror_mm = float(inputs["mirror_diameter_mm"])
    first, second = _faces(inputs)
    incoming = np.eye(3)[2]
    half_width_mm = half_length_mm = 0.0
    for first_deg in _scan_angles(inputs, 1):
        first_normal, first_along = first.turned(first_deg)
        points = _edge_of_reflected_beam(mirror_mm, first_normal, first.across, first_along)
        outgoing = incoming - 2.0 * (incoming @ first_normal) * first_normal
        for second_deg in _scan_angles(inputs, 2):
            second_normal, second_along = second.turned(second_deg)
            steps = ((second.pivot - points) @ second_normal) / (outgoing @ second_normal)
            on_face = points + np.outer(steps, outgoing) - second.pivot
            half_width_mm = max(half_width_mm, float(np.max(np.abs(on_face @ second.across))))
            half_length_mm = max(half_length_mm, float(np.max(np.abs(on_face @ second_along))))
    return 2.0 * half_width_mm, 2.0 * half_length_mm


def second_mirror_size_mm(inputs: Mapping[str, InstrumentInput]) -> tuple[float, float]:
    """The y mirror's width and length (mm): ``needed_second_mirror_mm``, each rounded up to
    ``scanner_relay.MIRROR_SIZE_STEP_MM``."""
    width_mm, length_mm = needed_second_mirror_mm(inputs)
    return scanner_relay.rounded_up_mm(width_mm), scanner_relay.rounded_up_mm(length_mm)


def room_problems(inputs: Mapping[str, InstrumentInput]) -> list[str]:
    """What is wrong with the room between the mirrors as built (module docstring), in words;
    empty if they clear each other and the incoming beam at every angle of both scans.

    The faces cross if an edge of one passes through the other (two flat convex faces that are
    not in one plane meet only so): the x face's rim (``ROOM_RIM_POINTS`` sides) against the y
    rectangle, and the y rectangle's edges against the x ellipse. The y face is in the beam if a
    point of a ``ROOM_GRID_POINTS`` grid over it is within the beam's radius of the axis and in
    front of the x face.
    """
    mirror_mm = float(inputs["mirror_diameter_mm"])
    radius_mm = 0.5 * mirror_mm
    width_mm, length_mm = second_mirror_size_mm(inputs)
    first, second = _faces(inputs)
    around = np.linspace(0.0, 2.0 * np.pi, ROOM_RIM_POINTS, endpoint=False)
    grid = np.linspace(-0.5, 0.5, ROOM_GRID_POINTS)
    grid_across, grid_along = (values.ravel() for values in np.meshgrid(grid, grid))
    corners = np.array([[-0.5, -0.5], [0.5, -0.5], [0.5, 0.5], [-0.5, 0.5], [-0.5, -0.5]])
    problems: list[str] = []
    for first_deg in _scan_angles(inputs, 1):
        first_normal, first_along = first.turned(first_deg)
        first_rim = np.outer(radius_mm * np.cos(around), first.across) + np.outer(
            radius_mm * ELLIPSE_STRETCH * np.sin(around), first_along
        )
        for second_deg in _scan_angles(inputs, 2):
            second_normal, second_along = second.turned(second_deg)

            def on_second(across: np.ndarray, along: np.ndarray) -> np.ndarray:
                """Points of the y face, given as fractions of its width and length."""
                return (
                    second.pivot
                    + np.outer(across * width_mm, second.across)
                    + np.outer(along * length_mm, second_along)
                )

            crossing = _crossings(
                np.vstack([first_rim, first_rim[:1]]), second.pivot, second_normal
            )
            inside_second = (
                np.abs((crossing - second.pivot) @ second.across) <= 0.5 * width_mm
            ) & (np.abs((crossing - second.pivot) @ second_along) <= 0.5 * length_mm)
            crossing = _crossings(
                on_second(corners[:, 0], corners[:, 1]), np.zeros(3), first_normal
            )
            inside_first = (crossing @ first.across / radius_mm) ** 2 + (
                crossing @ first_along / (radius_mm * ELLIPSE_STRETCH)
            ) ** 2 <= 1.0
            if (inside_second.any() or inside_first.any()) and FACES_CROSS not in problems:
                problems.append(FACES_CROSS)
            grid_points = on_second(grid_across, grid_along)
            in_beam = (np.hypot(grid_points[:, 0], grid_points[:, 1]) < radius_mm) & (
                grid_points @ first_normal > 0.0  # on the side the light comes from
            )
            if in_beam.any() and Y_MIRROR_IN_BEAM not in problems:
                problems.append(Y_MIRROR_IN_BEAM)
    # A fixed order, so the list doesn't reorder as the user widens the gap.
    return [problem for problem in (FACES_CROSS, Y_MIRROR_IN_BEAM) if problem in problems]


def _crossings(path: np.ndarray, on_plane: np.ndarray, normal: np.ndarray) -> np.ndarray:
    """Where the closed path of points (n x 3, its last point its first) crosses the plane."""
    heights = (path - on_plane) @ normal
    starts, ends = heights[:-1], heights[1:]
    crosses = starts * ends < 0.0
    share = starts[crosses] / (starts[crosses] - ends[crosses])
    return path[:-1][crosses] + share[:, None] * (path[1:][crosses] - path[:-1][crosses])


def walk_mm(inputs: Mapping[str, InstrumentInput]) -> float:
    """How far the x scan moves the beam's centre on the y mirror, each way from its pivot
    (mm): d tan(a), along the y mirror's turning axis. Exact for pivots on the faces: the
    chief ray stays in the plane through the y mirror's turning axis that the x scan sweeps."""
    angle = math.radians(float(inputs["scanner_1_max_angle_deg"]))
    return float(inputs["gap_mm"]) * math.tan(angle)


def build(inputs: Mapping[str, InstrumentInput]) -> list[AnyElement]:
    """The x mirror at z = 0 and the rectangular y mirror the gap behind it (module
    docstring)."""
    with_axes = {**inputs, **FIXED_AXES}
    width_mm, length_mm = second_mirror_size_mm(inputs)
    second = scanner_relay.make_scanner(with_axes, 2, float(inputs["gap_mm"]), width_mm)
    second.shape = MirrorShape.RECTANGLE
    second.width_mm, second.length_mm = width_mm, length_mm
    return [
        scanner_relay.make_scanner(with_axes, 1, 0.0, float(inputs["mirror_diameter_mm"])),
        second,
    ]


def results(inputs: Mapping[str, InstrumentInput]) -> list[InstrumentResult]:
    """Warnings if the mirrors lack room, then the y mirror's size and the beam's walk on it."""
    width_mm, length_mm = second_mirror_size_mm(inputs)
    walk = walk_mm(inputs)
    warnings = [
        InstrumentResult(
            "faces_cross" if problem == FACES_CROSS else "y_mirror_in_beam",
            problem,
            1.0,
            display=problem,
            warning=True,
        )
        for problem in room_problems(inputs)
    ]
    return [
        *warnings,
        InstrumentResult("y_mirror_width_mm", "y mirror width", width_mm, "mm"),
        InstrumentResult("y_mirror_length_mm", "y mirror length", length_mm, "mm"),
        InstrumentResult(
            "walk_on_y_mirror_mm",
            "walk on y mirror",
            walk,
            "mm",
            display=f"walk on y mirror = ±{walk:.4g} mm",
        ),
    ]


def _scanner_inputs(number: int) -> tuple[InputSpec, ...]:
    """Scanner ``number``'s largest angle and number of angles (its axis is fixed)."""
    axis_name = f"scanner_{number}_axis"
    return tuple(
        spec
        for spec in scanner_relay.scanner_inputs(number, FIXED_AXES[axis_name])
        if spec.name != axis_name
    )


KIND = InstrumentKind(
    name="galvo_pair",
    title="X-Y galvo pair",
    description=(
        "Two scanning mirrors close together with nothing between them: the small x mirror "
        "(scanner 1), then the y mirror the gap behind it. The y mirror is a rectangle sized so "
        "that a round beam filling the x mirror stays on it at every scan angle: the x scan "
        "walks the beam across it by gap x tan(angle)."
    ),
    inputs=(
        InputSpec(
            "mirror_diameter_mm",
            "x mirror ⌀",
            scanner_relay.DEFAULT_MIRROR_MM,
            "mm",
            scanner_relay.SMALLEST_MIRROR_MM,
            scanner_relay.LARGEST_MIRROR_MM,
            description="The x mirror's size across the tilt",
        ),
        InputSpec(
            "gap_mm",
            "gap",
            DEFAULT_GAP_MM,
            "mm",
            SMALLEST_GAP_MM,
            LARGEST_GAP_MM,
            description="Distance between the mirrors' pivots along the light",
        ),
        *_scanner_inputs(1),
        *_scanner_inputs(2),
    ),
    build=build,
    results=results,
    element_roles=("x mirror", "y mirror"),
)
