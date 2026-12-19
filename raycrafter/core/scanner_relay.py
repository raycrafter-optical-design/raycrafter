"""The scanner relay instrument (#366): two scanning mirrors with a 4f relay between them.

A galvo pair whose mirrors are close together walks the beam: the first mirror turns the beam
about a point a distance d in front of the second, so on the second (and on whatever the second
is imaged onto, such as an objective's back aperture) the beam moves by d tan(angle) (#136,
``test_scan_analyses``). A relay telescope between the two mirrors that images the first onto
the second removes that walk: every beam the first mirror turns comes back to the same point,
on the second mirror's pivot.

The relay here is two ideal thin lenses f1 and f2 (``placement.make_paraxial_lens``) set as a
4f relay, so unfolded the elements are, from the front of the instrument:

    first scanner (z = 0), lens f1 (z = f1), lens f2 (z = 2 f1 + f2), second scanner
    (z = 2 f1 + 2 f2).

The first scanner is at the front focal plane of lens 1 and the second at the back focal plane
of lens 2, so the relay images one onto the other with magnification M = -f2/f1. A collimated
beam leaves the relay f2/f1 as wide, and its angle is scaled by f1/f2: an optical scan angle a
of the first mirror reaches the second as atan((f1/f2) tan a) (the slope, as an ideal lens
maps slopes), about the second mirror's pivot.

Each scanner is a flat 45 degree fold mirror with a scan (``MirrorScan``, pivot on its face, so
that the relay's imaging gives no walk; ``scanners``). It scans in its own plane of incidence,
so its scan axis (x or y) is the direction it turns the light: +x (``turn_deg`` 0) or +y (90).
Both mirrors turn the light the same way for the same axis, so two scanners of one axis fold the
path in a Z and the light leaves parallel to the way it came in; an x and a y scanner fold it
out of the side view's plane, as any galvo pair does. The mirrors are elliptical (the default
fold mirror), their size given across the tilt: the first mirror's is an input, and the second
follows the beam it receives, f2/f1 times the first (``second_mirror_diameter_mm``, #405).

The lenses are sized to pass the whole scan of the first mirror: ``lens_diameter_mm``. Both
are sized for a beam as wide as the first mirror: a wider beam, or a scan that tilts a mirror
so far that the beam spills over its edge, is clipped, and the results say where
(``instrument_clipping``, through ``KIND.element_roles``).

Its kind is ``KIND``. This module has no Qt code.
"""

from __future__ import annotations

import math
from collections.abc import Mapping

from raycrafter.core import fold_mirrors, scanners
from raycrafter.core.instrument_kinds import InputSpec, InstrumentKind, InstrumentResult
from raycrafter.core.placement import make_paraxial_lens
from raycrafter.core.state import AnyElement, InstrumentInput, MirrorScan, PlacedMirror

SHORTEST_FOCAL_LENGTH_MM = 1.0
LONGEST_FOCAL_LENGTH_MM = 10000.0
SMALLEST_MIRROR_MM = 0.5
LARGEST_MIRROR_MM = 200.0
# The first mirror's default size: a whole millimetre size that holds the empty bench's 10 mm
# beam over the default 5 degree scan in both relays, which tilts the face against the beam
# (11 mm clips on the OAP relay's second mirror, 11.5 just holds the beam;
# ``test_the_default_relays_clip_nothing``).
DEFAULT_MIRROR_MM = 12.0

# The direction each scan axis turns the light, as a mirror's ``turn_deg``.
TURN_BY_AXIS_DEG = {"x": 0.0, "y": 90.0}

# The lenses are this much wider than the scanned beam needs, so that no ray at the edge of
# the scan grazes their rim.
LENS_ROOM = 1.1

# The second mirror's size is rounded up to a multiple of this (mm).
MIRROR_SIZE_STEP_MM = 0.5
ROUNDING_MM = 1e-9  # a size that is a multiple of the step, give or take rounding, stays


def rounded_up_mm(needed_mm: float) -> float:
    """A mirror size (mm) rounded up to a multiple of ``MIRROR_SIZE_STEP_MM`` (one that is a
    multiple already, give or take rounding, stays)."""
    return math.ceil((needed_mm - ROUNDING_MM) / MIRROR_SIZE_STEP_MM) * MIRROR_SIZE_STEP_MM


def second_mirror_diameter_mm(first_mm: float, beam_magnification: float) -> float:
    """The second scanner's mirror size (mm), for a beam as wide as the first mirror: the relay
    makes it ``beam_magnification`` times as wide, so the first mirror's size times that,
    rounded up to ``MIRROR_SIZE_STEP_MM``, and never smaller than the first mirror."""
    needed_mm = first_mm * beam_magnification
    if needed_mm <= first_mm + ROUNDING_MM:
        return first_mm
    return max(first_mm, rounded_up_mm(needed_mm))


def scan_angle_at_second_mirror_deg(inputs: Mapping[str, InstrumentInput]) -> float:
    """The largest optical scan angle of the first mirror as it reaches the second (degrees):
    atan((f1/f2) tan a). An ideal lens maps slopes, so the 4f relay scales the slope by f1/f2."""
    first_mm, second_mm = float(inputs["f1_mm"]), float(inputs["f2_mm"])
    angle = math.radians(float(inputs["scanner_1_max_angle_deg"]))
    return math.degrees(math.atan(first_mm / second_mm * math.tan(angle)))


def lens_diameter_mm(inputs: Mapping[str, InstrumentInput]) -> float:
    """The clear diameter of both lenses (mm): enough for the first mirror's whole scan.

    Between the lenses every beam from the pivot of the first mirror travels parallel to the
    axis, f1 tan(a) off it. A beam the size of the mirror is that wide at lens 1 and f2/f1 as
    wide at lens 2 (if it comes in collimated), so the lenses are

        2 f1 tan(a) + mirror x max(1, f2/f1)

    across, ``LENS_ROOM`` times that to spare.
    """
    first_mm, second_mm = float(inputs["f1_mm"]), float(inputs["f2_mm"])
    angle = math.radians(float(inputs["scanner_1_max_angle_deg"]))
    mirror_mm = float(inputs["mirror_diameter_mm"])
    needed_mm = 2.0 * first_mm * math.tan(angle) + mirror_mm * max(1.0, second_mm / first_mm)
    return LENS_ROOM * needed_mm


def make_scanner(
    inputs: Mapping[str, InstrumentInput], number: int, z: float, diameter_mm: float
) -> PlacedMirror:
    """Scanner ``number`` (1 or 2): a 45 degree elliptical fold mirror at ``z``, ``diameter_mm``
    across the tilt, that scans."""
    prefix = f"scanner_{number}"
    angle_count = float(inputs[f"{prefix}_angle_count"])
    if angle_count != round(angle_count):
        raise ValueError(f"Scanner {number}'s number of angles must be a whole number")
    mirror = fold_mirrors.make_mirror(
        z,
        turn_deg=TURN_BY_AXIS_DEG[str(inputs[f"{prefix}_axis"])],
        diameter_mm=diameter_mm,
    )
    # The pivot on the face: the relay then images it exactly onto the second mirror's.
    mirror.scan = MirrorScan(
        max_angle_deg=float(inputs[f"{prefix}_max_angle_deg"]),
        angle_count=int(round(angle_count)),
        pivot_depth_mm=0.0,
    )
    return mirror


def build(inputs: Mapping[str, InstrumentInput]) -> list[AnyElement]:
    """The first scanner at z = 0, the 4f relay's two lenses, and the second scanner at its
    back focal plane (module docstring)."""
    first_mm, second_mm = float(inputs["f1_mm"]), float(inputs["f2_mm"])
    diameter_mm = lens_diameter_mm(inputs)
    mirror_mm = float(inputs["mirror_diameter_mm"])
    return [
        make_scanner(inputs, 1, 0.0, mirror_mm),
        make_paraxial_lens(first_mm, z=first_mm, diameter_mm=diameter_mm),
        make_paraxial_lens(second_mm, z=2.0 * first_mm + second_mm, diameter_mm=diameter_mm),
        make_scanner(
            inputs,
            2,
            2.0 * (first_mm + second_mm),
            second_mirror_diameter_mm(mirror_mm, second_mm / first_mm),
        ),
    ]


def results(inputs: Mapping[str, InstrumentInput]) -> list[InstrumentResult]:
    """The beam's magnification f2/f1, the first scanner's largest angle at the second mirror,
    the relay's length from mirror to mirror, the second mirror's size and the lenses'
    diameter."""
    first_mm, second_mm = float(inputs["f1_mm"]), float(inputs["f2_mm"])
    mirror_mm = float(inputs["mirror_diameter_mm"])
    return [
        InstrumentResult("beam_magnification", "beam ×", second_mm / first_mm),
        InstrumentResult(
            "scan_angle_at_second_mirror_deg",
            "scan 1 at mirror 2",
            scan_angle_at_second_mirror_deg(inputs),
            "°",
        ),
        InstrumentResult("length_mm", "length", 2.0 * (first_mm + second_mm), "mm"),
        InstrumentResult(
            "mirror_2_diameter_mm",
            "mirror 2 ⌀",
            second_mirror_diameter_mm(mirror_mm, second_mm / first_mm),
            "mm",
        ),
        InstrumentResult("lens_diameter_mm", "lens ⌀", lens_diameter_mm(inputs), "mm"),
    ]


def mirror_input() -> InputSpec:
    """The input for the first scanner's mirror size (the second's follows from it)."""
    return InputSpec(
        "mirror_diameter_mm",
        "mirror 1 ⌀",
        DEFAULT_MIRROR_MM,
        "mm",
        SMALLEST_MIRROR_MM,
        LARGEST_MIRROR_MM,
        description="Scanner 1's mirror size across the tilt",
    )


def scanner_inputs(number: int, axis: str) -> tuple[InputSpec, ...]:
    """The inputs of scanner ``number``: its scan axis, largest angle and number of angles."""
    lowest_deg, highest_deg = scanners.SCAN_ANGLE_RANGE_DEG
    return (
        InputSpec(
            f"scanner_{number}_axis",
            f"scanner {number} axis",
            axis,
            choices=tuple(TURN_BY_AXIS_DEG),
            description=f"Direction scanner {number} scans",
        ),
        InputSpec(
            f"scanner_{number}_max_angle_deg",
            f"scanner {number} angle",
            5.0,
            "°",
            lowest_deg,
            highest_deg,
            description=f"Scanner {number}'s largest optical angle, each way",
        ),
        InputSpec(
            f"scanner_{number}_angle_count",
            f"scanner {number} angles",
            3.0,
            "",
            1.0,
            float(scanners.MAX_ANGLE_COUNT),
            decimals=0,
            description=f"Number of scan angles of scanner {number}",
        ),
    )


def _focal_length(name: str, label: str, which: str) -> InputSpec:
    """The input for one lens's focal length."""
    return InputSpec(
        name,
        label,
        50.0,
        "mm",
        SHORTEST_FOCAL_LENGTH_MM,
        LONGEST_FOCAL_LENGTH_MM,
        description=f"Focal length of the {which} relay lens",
    )


KIND = InstrumentKind(
    name="scanner_relay",
    title="Scanner relay",
    description=(
        "Two scanning mirrors with a 4f relay of ideal lenses f1 and f2 between them, which "
        "images the first mirror onto the second: the beam does not walk on the second mirror. "
        "The beam leaves f2/f1 as wide, and the first mirror's angles are scaled by f1/f2."
    ),
    inputs=(
        *scanner_inputs(1, "x"),
        *scanner_inputs(2, "y"),
        mirror_input(),
        _focal_length("f1_mm", "f1", "first"),
        _focal_length("f2_mm", "f2", "second"),
    ),
    build=build,
    results=results,
    element_roles=("mirror 1", "lens 1", "lens 2", "mirror 2"),
)
