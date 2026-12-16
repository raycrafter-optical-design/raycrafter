"""The OAP scanner relay instrument (#367): two scanning mirrors with a relay of two off-axis
parabolas (OAPs) between them.

It is the scanner relay of ``scanner_relay`` (#366) with the two lenses replaced by OAPs
(``off_axis_parabola``, #376): mirrors have no chromatic aberration, which matters for
broadband or infrared light (two-photon microscopes). Unfolded, from the front of the
instrument:

    first scanner (z = 0), OAP 1 (z = RFL1), OAP 2 (z = 2 RFL1 + RFL2), second scanner
    (z = 2 RFL1 + 2 RFL2).

Each OAP sits where the lens of the 4f relay was, with its reflected focal length (RFL, the
paraxial focal length about the light's path) as the focal length. OAP 1 focuses the
collimated beam from the first scanner, the focus is RFL1 behind it, and OAP 2 (``collimates``)
takes the light from that shared focus and sends it on collimated. As in the lens relay, the
beam leaves RFL2/RFL1 as wide and the first scanner's slopes reach the second scaled by
RFL1/RFL2 (paraxially; ``scan_angle_at_second_mirror_deg``).

On the axis the relay is perfect: a paraboloid brings a beam along its parent axis to a point,
and the second sends a point at its focus out as a perfect collimated beam. Off the axis (a
scanned beam) an OAP is not an ideal lens: the beam is slightly aberrated and the chief ray
does not come back exactly to the second scanner's pivot. How much depends on the
arrangement, the ``arrangement`` input:

- "Z": both OAPs turn the light the same way in their own axes (the same ``turn_deg``), so
  the path folds in a Z and leaves parallel to the way it came in. With the same off-axis
  angle the aberrations that grow linearly with the scan angle (coma and linear
  astigmatism) of the first OAP are undone by the second, whether or not RFL1 = RFL2: the
  wavefront error grows as the square of the angle. With identical OAPs the walk on the
  second scanner grows as its cube (as its square if RFL1 and RFL2 differ). The Z bends the
  scan line: a scan across the OAPs' plane leaves with a slope in that plane that grows as
  the square of the angle (0.14, 0.56 and 2.3 degrees at 2, 4 and 8 for two 90 degree OAPs
  of RFL 50.8 mm).
- "U": OAP 2 turns the light the opposite way (``turn_deg`` + 180), so the path folds in a U
  and leaves antiparallel. The linear aberrations add (the wavefront error grows as the
  angle), and the walk grows as its square; with identical OAPs the scan line stays straight.

Both OAPs fold the path in the plane of the side view (OAP 1 turns the light to +y,
``OAP_TURN_DEG``). They are round (the vendors' cut-out), of one diameter.

The scanners are those of ``scanner_relay`` (45 degree elliptical flat mirrors that scan about a
pivot on the face, ``scanner_relay.make_scanner``); the second follows the beam it receives,
RFL2/RFL1 times the first (``scanner_relay.second_mirror_diameter_mm``, #408). The OAPs'
diameter is an input: if the scan needs more (``oap_diameter_needed_mm``), that result says
so, and the elements that clip the bench's beams are named (``instrument_clipping``). Its kind
is ``KIND``. This module has no Qt code.
"""

from __future__ import annotations

import math
from collections.abc import Mapping

from raycrafter.core import fold_mirrors, off_axis_parabola, scanner_relay
from raycrafter.core.instrument_kinds import InputSpec, InstrumentKind, InstrumentResult
from raycrafter.core.state import AnyElement, InstrumentInput

SHORTEST_FOCAL_LENGTH_MM = 1.0
LONGEST_FOCAL_LENGTH_MM = 10000.0
SMALLEST_OAP_MM = 1.0
LARGEST_OAP_MM = 300.0

DEFAULT_REFLECTED_FOCAL_LENGTH_MM = 50.8  # a common Thorlabs OAP (MPD129-P01: 90 deg, 2 in RFL)
DEFAULT_OAP_DIAMETER_MM = 25.4
DEFAULT_OFF_AXIS_DEG = 90.0

OAP_TURN_DEG = 90.0  # OAP 1 turns the light to +y: the relay folds in the side view's plane

# How much OAP 2 turns the light, relative to OAP 1, in each arrangement (module docstring).
SECOND_TURN_BY_ARRANGEMENT_DEG = {"Z": 0.0, "U": 180.0}


def scan_angle_at_second_mirror_deg(inputs: Mapping[str, InstrumentInput]) -> float:
    """The largest optical scan angle of the first mirror as it reaches the second (degrees),
    paraxially: atan((RFL1/RFL2) tan a), as for the lens relay."""
    first_mm, second_mm = float(inputs["rfl1_mm"]), float(inputs["rfl2_mm"])
    angle = math.radians(float(inputs["scanner_1_max_angle_deg"]))
    return math.degrees(math.atan(first_mm / second_mm * math.tan(angle)))


def oap_diameter_needed_mm(inputs: Mapping[str, InstrumentInput]) -> float:
    """The OAP diameter (mm) that passes the first mirror's whole scan with a beam the size of
    the scanning mirrors: 2 RFL1 tan(a) + mirror x max(1, RFL2/RFL1), as the lens relay's
    lenses (``scanner_relay.lens_diameter_mm``) without the room to spare."""
    first_mm, second_mm = float(inputs["rfl1_mm"]), float(inputs["rfl2_mm"])
    angle = math.radians(float(inputs["scanner_1_max_angle_deg"]))
    mirror_mm = float(inputs["mirror_diameter_mm"])
    return 2.0 * first_mm * math.tan(angle) + mirror_mm * max(1.0, second_mm / first_mm)


def _oap(
    inputs: Mapping[str, InstrumentInput], z: float, reflected_mm: float, second: bool
) -> AnyElement:
    """OAP 1 (focusing) or, with ``second``, OAP 2 (collimating), its face's centre at ``z``."""
    turn_deg = OAP_TURN_DEG
    if second:
        turn_deg += SECOND_TURN_BY_ARRANGEMENT_DEG[str(inputs["arrangement"])]
    settings = fold_mirrors.off_axis_settings(
        reflected_mm, float(inputs["off_axis_deg"]), collimates=second
    )
    return fold_mirrors.make_mirror(
        z,
        **settings,
        turn_deg=turn_deg % 360.0,
        diameter_mm=float(inputs["oap_diameter_mm"]),
    )


def build(inputs: Mapping[str, InstrumentInput]) -> list[AnyElement]:
    """The first scanner at z = 0, the two OAPs where a 4f relay's lenses would be (their RFL
    as focal length), and the second scanner (module docstring)."""
    first_mm, second_mm = float(inputs["rfl1_mm"]), float(inputs["rfl2_mm"])
    mirror_mm = float(inputs["mirror_diameter_mm"])
    return [
        scanner_relay.make_scanner(inputs, 1, 0.0, mirror_mm),
        _oap(inputs, first_mm, first_mm, second=False),
        _oap(inputs, 2.0 * first_mm + second_mm, second_mm, second=True),
        scanner_relay.make_scanner(
            inputs,
            2,
            2.0 * (first_mm + second_mm),
            scanner_relay.second_mirror_diameter_mm(mirror_mm, second_mm / first_mm),
        ),
    ]


def results(inputs: Mapping[str, InstrumentInput]) -> list[InstrumentResult]:
    """The beam's magnification RFL2/RFL1, the first scanner's largest angle at the second
    mirror, the relay's length from mirror to mirror, the second mirror's size, the OAP
    diameter the scan needs (saying so when it is more than the OAPs have), and the OAPs'
    parent focal lengths."""
    first_mm, second_mm = float(inputs["rfl1_mm"]), float(inputs["rfl2_mm"])
    angle_deg = float(inputs["off_axis_deg"])
    needed_mm = oap_diameter_needed_mm(inputs)
    oap_mm = float(inputs["oap_diameter_mm"])
    too_small = needed_mm > oap_mm + scanner_relay.ROUNDING_MM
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
            scanner_relay.second_mirror_diameter_mm(
                float(inputs["mirror_diameter_mm"]), second_mm / first_mm
            ),
            "mm",
        ),
        InstrumentResult(
            "oap_diameter_needed_mm",
            "OAP ⌀ needed",
            needed_mm,
            "mm",
            # The edge of the scan misses the OAPs: say so (a warning, not a refusal, #408).
            display=f"OAP ⌀ needed = {needed_mm:.4g} mm, more than its {oap_mm:g} mm"
            if too_small
            else "",
            warning=too_small,
        ),
        InstrumentResult(
            "parent_focal_length_1_mm",
            "OAP 1 parent f",
            off_axis_parabola.parent_focal_length_mm(first_mm, angle_deg),
            "mm",
        ),
        InstrumentResult(
            "parent_focal_length_2_mm",
            "OAP 2 parent f",
            off_axis_parabola.parent_focal_length_mm(second_mm, angle_deg),
            "mm",
        ),
    ]


def _reflected_focal_length(name: str, label: str, which: str) -> InputSpec:
    """The input for one OAP's reflected focal length."""
    return InputSpec(
        name,
        label,
        DEFAULT_REFLECTED_FOCAL_LENGTH_MM,
        "mm",
        SHORTEST_FOCAL_LENGTH_MM,
        LONGEST_FOCAL_LENGTH_MM,
        description=f"Reflected focal length of the {which} OAP",
    )


KIND = InstrumentKind(
    name="oap_scanner_relay",
    title="OAP scanner relay",
    description=(
        "Two scanning mirrors with a relay of two off-axis parabolas (reflected focal lengths "
        "RFL1 and RFL2) between them, in a Z or a U: the scanner relay with mirrors in place of "
        "lenses, so with no chromatic aberration. The beam leaves RFL2/RFL1 as wide; off the "
        "axis the OAPs are not ideal lenses, so the beam walks slightly on the second mirror."
    ),
    inputs=(
        *scanner_relay.scanner_inputs(1, "x"),
        *scanner_relay.scanner_inputs(2, "y"),
        scanner_relay.mirror_input(),
        _reflected_focal_length("rfl1_mm", "RFL1", "first"),
        _reflected_focal_length("rfl2_mm", "RFL2", "second"),
        InputSpec(
            "off_axis_deg",
            "OAP angle",
            DEFAULT_OFF_AXIS_DEG,
            "°",
            *off_axis_parabola.OFF_AXIS_RANGE_DEG,
            description="Both OAPs' off-axis angle",
        ),
        InputSpec(
            "oap_diameter_mm",
            "OAP ⌀",
            DEFAULT_OAP_DIAMETER_MM,
            "mm",
            SMALLEST_OAP_MM,
            LARGEST_OAP_MM,
            description="Both OAPs' diameter",
        ),
        InputSpec(
            "arrangement",
            "arrangement",
            "Z",
            choices=tuple(SECOND_TURN_BY_ARRANGEMENT_DEG),
            description="How the OAPs fold the path",
        ),
    ),
    build=build,
    results=results,
    element_roles=("mirror 1", "OAP 1", "OAP 2", "mirror 2"),
)
