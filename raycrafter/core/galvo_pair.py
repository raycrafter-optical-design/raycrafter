"""The x-y galvo pair instrument (#428): two scanning mirrors close together, the second sized
from the first.

In a close-coupled x-y galvo pair the light meets the small, fast x mirror (scanner 1) and then,
a short gap d later, the y mirror (scanner 2), with no lens between them. The user buys the x
mirror; the y mirror must be larger, because as x turns by the optical angle a the beam walks
across y by d tan(a), along y's turning axis. It is sized here so that a beam that fills the x
mirror cannot spill over the y mirror at any angles of the two scans the unit is designed for
(Rob, 2026-12-16). Analyses sweep scanner 1 (x), as for any scanners (``scanners``).

Unfolded, the elements are, from the front of the instrument:

    x mirror (z = 0), y mirror (z = d)

with d the gap from pivot to pivot along the light. Each is a 45 degree elliptical flat mirror
that scans (``scanner_relay.make_scanner``, pivot on its face): the x mirror turns the light to
+x (``turn_deg`` 0), the y mirror to +y (90), so the path leaves the side view's plane as any
galvo pair's does. An elliptical face's minor diameter is across its tilt, along its turning
axis; along the tilt it is the square root of 2 times as long, so seen along the light at rest
it is round.

**The y mirror's size** (``needed_second_mirror_mm``) is worked out in real, folded space, apart
from the unfolded trace (``scanner_optiland``), which tests compare it with. "A beam that fills
the x mirror" is every ray of a collimated beam along the axis that the x mirror's face
reflects: the rays through its rim. For each combination of the two scans' angles (from -max to
+max, ``SIZING_ANGLE_COUNT`` each), each rim point of the turned x face sends its ray to the
turned y face; there, in the face's own axes (u across the tilt, v along it), the ellipse of
minor diameter D holds the point if (2u/D)^2 + (2v / (sqrt 2 D))^2 <= 1, so D must be at least
2 sqrt(u^2 + v^2/2). The largest over every point is the size needed; the y mirror is that,
rounded up to ``scanner_relay.MIRROR_SIZE_STEP_MM`` (0.5 mm). At rest it is the x mirror's size;
the scan adds about 2 d tan(a_x) across, and both mirrors' turns a little more.

A beam wider than the x mirror is clipped by it, by design. Anything that loses light the bench
sends (a beam off centre or at an angle, a face turned so far that it spills) is named in the
results (``instrument_clipping``, through ``KIND.element_roles``): a warning, not a refusal. The
two faces are not kept clear of each other (as for any fold mirrors).

Its kind is ``KIND``. This module has no Qt code.
"""

from __future__ import annotations

import math
from collections.abc import Mapping

import numpy as np

from raycrafter.core import scanner_relay
from raycrafter.core.instrument_kinds import InputSpec, InstrumentKind, InstrumentResult
from raycrafter.core.state import AnyElement, InstrumentInput

SMALLEST_GAP_MM = 1.0
LARGEST_GAP_MM = 500.0
# The gap of a close-coupled pair with the default 12 mm x mirror: a little more than the
# mirror, so that the two faces have room (a guess at a typical unit, not a vendor's figure).
DEFAULT_GAP_MM = 15.0

# Scanner 1 is the x mirror and scanner 2 the y mirror; ``scanner_relay.make_scanner`` reads
# each scanner's axis from these inputs, which the user does not set here.
FIXED_AXES = {"scanner_1_axis": "x", "scanner_2_axis": "y"}

INCIDENCE_DEG = 45.0  # of both mirrors at rest, as ``fold_mirrors.make_mirror`` makes them
ELLIPSE_STRETCH = math.sqrt(2.0)  # an elliptical face's length along the tilt / its width
# The sizing's samples: rim points of the x face, and angles of each scan from -max to +max
# (odd, so that 0 is one; the extremes decide, as the walk and the turns grow with the angle).
SIZING_RIM_POINTS = 3600
SIZING_ANGLE_COUNT = 5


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


def needed_second_mirror_mm(inputs: Mapping[str, InstrumentInput]) -> float:
    """The smallest y mirror (minor diameter, mm) that holds every ray the x mirror reflects of
    a collimated beam along the axis, at every angle of both scans (module docstring)."""
    first_mm = float(inputs["mirror_diameter_mm"])
    gap_mm = float(inputs["gap_mm"])
    lab = np.eye(3)
    first = _Face(np.zeros(3), lab, scanner_relay.TURN_BY_AXIS_DEG[FIXED_AXES["scanner_1_axis"]])
    behind_first = first.mirror_image()  # the axes in front of the y mirror
    second = _Face(
        gap_mm * behind_first[:, 2],
        behind_first,
        scanner_relay.TURN_BY_AXIS_DEG[FIXED_AXES["scanner_2_axis"]],
    )
    rim = np.linspace(0.0, 2.0 * np.pi, SIZING_RIM_POINTS, endpoint=False)
    rim_across = 0.5 * first_mm * np.cos(rim)
    rim_along = 0.5 * first_mm * ELLIPSE_STRETCH * np.sin(rim)
    incoming = lab[:, 2]
    needed_mm = 0.0
    for first_deg in _sizing_angles(inputs, 1):
        first_normal, first_along = first.turned(first_deg)
        points = np.outer(rim_across, first.across) + np.outer(rim_along, first_along)
        outgoing = incoming - 2.0 * (incoming @ first_normal) * first_normal
        for second_deg in _sizing_angles(inputs, 2):
            second_normal, second_along = second.turned(second_deg)
            steps = ((second.pivot - points) @ second_normal) / (outgoing @ second_normal)
            on_face = points + np.outer(steps, outgoing) - second.pivot
            across, along = on_face @ second.across, on_face @ second_along
            needed_mm = max(
                needed_mm, float(np.max(2.0 * np.sqrt(across**2 + (along / ELLIPSE_STRETCH) ** 2)))
            )
    return needed_mm


def _sizing_angles(inputs: Mapping[str, InstrumentInput], number: int) -> np.ndarray:
    """The optical angles of scanner ``number`` that the y mirror is sized over (degrees)."""
    largest_deg = float(inputs[f"scanner_{number}_max_angle_deg"])
    return np.linspace(-largest_deg, largest_deg, SIZING_ANGLE_COUNT)


def second_mirror_diameter_mm(inputs: Mapping[str, InstrumentInput]) -> float:
    """The y mirror's size (minor diameter, mm): ``needed_second_mirror_mm`` rounded up to
    ``scanner_relay.MIRROR_SIZE_STEP_MM``."""
    return scanner_relay.rounded_up_mm(needed_second_mirror_mm(inputs))


def walk_mm(inputs: Mapping[str, InstrumentInput]) -> float:
    """How far the x scan moves the beam's centre on the y mirror, each way from its pivot
    (mm): d tan(a), along the y mirror's turning axis. Exact for pivots on the faces: the
    chief ray stays in the plane through the y mirror's turning axis that the x scan sweeps."""
    angle = math.radians(float(inputs["scanner_1_max_angle_deg"]))
    return float(inputs["gap_mm"]) * math.tan(angle)


def build(inputs: Mapping[str, InstrumentInput]) -> list[AnyElement]:
    """The x mirror at z = 0 and the y mirror the gap behind it (module docstring)."""
    with_axes = {**inputs, **FIXED_AXES}
    gap_mm = float(inputs["gap_mm"])
    return [
        scanner_relay.make_scanner(with_axes, 1, 0.0, float(inputs["mirror_diameter_mm"])),
        scanner_relay.make_scanner(with_axes, 2, gap_mm, second_mirror_diameter_mm(inputs)),
    ]


def results(inputs: Mapping[str, InstrumentInput]) -> list[InstrumentResult]:
    """The y mirror's size and the beam's walk on it."""
    walk = walk_mm(inputs)
    return [
        InstrumentResult(
            "mirror_2_diameter_mm", "mirror 2 ⌀", second_mirror_diameter_mm(inputs), "mm"
        ),
        InstrumentResult(
            "walk_on_mirror_2_mm",
            "walk on mirror 2",
            walk,
            "mm",
            display=f"walk on mirror 2 = ±{walk:.4g} mm",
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
        "(scanner 1), then the y mirror the gap behind it. The y mirror is sized so that a beam "
        "filling the x mirror stays on it at every scan angle: the x scan walks the beam across "
        "it by gap x tan(angle)."
    ),
    inputs=(
        scanner_relay.mirror_input(),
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
    element_roles=("mirror 1", "mirror 2"),
)
