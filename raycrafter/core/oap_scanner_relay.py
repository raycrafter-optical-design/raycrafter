"""The OAP scanner relay instrument (#367): two scanning mirrors with a relay of two off-axis
parabolas (OAPs) between them.

It is the scanner relay of ``scanner_relay`` (#366) with the two lenses replaced by OAPs
(``off_axis_parabola``, #376): mirrors have no chromatic aberration, which matters for
broadband or infrared light (two-photon microscopes). Unfolded, from the front of the
instrument:

    first scanner (z = 0), OAP 1 (z = RFL1), OAP 2 (z = 2 RFL1 + RFL2), second scanner
    (z = 2 RFL1 + 2 RFL2).

Each OAP sits where the lens of the 4f relay was, with its reflected focal length (RFL, the
paraxial focal length about the light's path) as the focal length. As in the lens relay, the
beam leaves RFL2/RFL1 as wide and the first scanner's slopes reach the second scaled by
RFL1/RFL2 (paraxially; ``scan_angle_at_second_mirror_deg``). An OAP is not an ideal lens,
though, and which way round each is used is the ``layout`` input. The reference is Holdsworth,
Sharafutdinova, Sanderson and van Helden, "Off-axis parabolic optical relays: almost perfect
imaging", Proc. SPIE 8011, 80112D (2011), doi:10.1117/12.903430 (here "the paper"); in its
words a 90 degree OAP's focal length equals its radius of curvature: that is the RFL, twice the
parent focal length.

- "at_foci", the *parabolic scan engine* (PSE, the paper's Figs. 3a, 4b and 8a; the default):
  each scanner is at its OAP's parent focus. OAP 1 ``collimates`` and OAP 2 focuses. Every
  chief ray leaves the first scanner's pivot, at OAP 1's focus, and so leaves OAP 1 parallel to
  its parent axis; OAP 2 takes rays parallel to its parent axis to its focus, the second
  scanner's pivot. So the chief rays all meet the second pivot, exactly, at any angle: no walk.
  The beam itself is collimated, and each OAP meets it off its axis (the paper's "reversed"
  OAP): OAP 1 focuses it, RFL1 behind it, with coma and astigmatism, and OAP 2 collimates it
  again. In the U of identical OAPs the two parents share one axis, and the relay is symmetric
  about the plane half way between the OAPs, so OAP 2 undoes OAP 1's coma: a 5 mm beam
  through two OAPs of RFL 100 mm leaves with 0.007 waves RMS at 790 nm. A scan *across* the
  OAPs' plane (the paper's first mirror, turning about the input axis; here a first scanner of
  axis x) turns the light about that shared axis, which the whole relay is symmetric about: the
  beam leaves the same at every angle. A scan *in* that plane (axis y) loses the symmetry:
  3.8 waves at 5 degrees optical for the same beam (``results`` warns of it). In the Z the
  parents' axes are apart and OAP 1's coma is not undone (0.23 waves on the axis for the same
  beam): the U is the PSE.
- "on_axes", the layout of the paper's Figs. 4a and 9 (the relay as first built): each scanner
  is RFL from its OAP on the OAP's parent axis, as a lens relay's would be. OAP 1 focuses the
  collimated beam (along its parent axis), the focus is RFL1 behind it, and OAP 2
  (``collimates``) sends it on collimated. On the axis the relay is perfect, but a scanned
  chief ray does not pass through the parent focus, and it meets the second scanner off its
  pivot: the beam walks (the paper's Fig. 9). How much depends on the ``arrangement`` input:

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

  Two OAPs of RFL 100 mm and a first scanner at 10 degrees across their plane: the chief ray
  misses the second pivot by 1.2 mm in the Z and 3.2 mm in the U.

A project file saved before the layout was an input holds the "on_axes" relay: it opens as one
(``InputSpec.when_absent``). Both OAPs fold the path in the plane of the side view (OAP 1 turns
the light to +y, ``OAP_TURN_DEG``). They are round (the vendors' cut-out), of one diameter.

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

import numpy as np

from raycrafter.core import fold_mirrors, off_axis_parabola, scanner_relay
from raycrafter.core.instrument_kinds import InputSpec, InstrumentKind, InstrumentResult
from raycrafter.core.state import AnyElement, InstrumentInput

SHORTEST_FOCAL_LENGTH_MM = 1.0
LONGEST_FOCAL_LENGTH_MM = 10000.0
SMALLEST_OAP_MM = 1.0
LARGEST_OAP_MM = 300.0

# A common Thorlabs OAP (MPD269: 90 deg, 6 in RFL, 2 in across). The PSE's beam is focused off
# the OAPs' axes: the empty bench's 10 mm beam leaves two of them with 0.05 waves RMS at 555 nm
# (f/15), where two of RFL 50.8 mm (f/5) leave it with 1.4 waves, and clip it on mirror 2.
DEFAULT_REFLECTED_FOCAL_LENGTH_MM = 152.4
DEFAULT_OAP_DIAMETER_MM = 50.8
DEFAULT_OFF_AXIS_DEG = 90.0

OAP_TURN_DEG = 90.0  # OAP 1 turns the light to +y: the relay folds in the side view's plane

# How much OAP 2 turns the light, relative to OAP 1, in each arrangement (module docstring).
SECOND_TURN_BY_ARRANGEMENT_DEG = {"Z": 0.0, "U": 180.0}
DEFAULT_ARRANGEMENT = "U"  # the PSE's

# Where the scanners are (module docstring): the input's values, and what the window shows.
AT_FOCI = "at_foci"
ON_AXES = "on_axes"
LAYOUT_LABELS = {AT_FOCI: "PSE: scanners at the OAP foci", ON_AXES: "scanners on the OAP axes"}


def scan_angle_at_second_mirror_deg(inputs: Mapping[str, InstrumentInput]) -> float:
    """The largest optical scan angle of the first mirror as it reaches the second (degrees),
    paraxially: atan((RFL1/RFL2) tan a), as for the lens relay."""
    first_mm, second_mm = float(inputs["rfl1_mm"]), float(inputs["rfl2_mm"])
    angle = math.radians(float(inputs["scanner_1_max_angle_deg"]))
    return math.degrees(math.atan(first_mm / second_mm * math.tan(angle)))


def oap_diameter_needed_mm(inputs: Mapping[str, InstrumentInput]) -> float:
    """The OAP diameter (mm) that passes the first mirror's whole scan with a beam the size of
    the scanning mirrors, without room to spare: twice the farthest the scan's chief rays meet
    OAP 1 from its middle (``chief_ray_offset_mm``), plus the beam, mirror x max(1, RFL2/RFL1),
    as the lens relay's lenses (``scanner_relay.lens_diameter_mm``). The chief rays meet OAP 2
    as far out as OAP 1: between the OAPs they are parallel (exactly in the PSE, paraxially on
    the axes, where scanner 1 is in OAP 1's front focal plane)."""
    first_mm, second_mm = float(inputs["rfl1_mm"]), float(inputs["rfl2_mm"])
    mirror_mm = float(inputs["mirror_diameter_mm"])
    return 2.0 * chief_ray_offset_mm(inputs) + mirror_mm * max(1.0, second_mm / first_mm)


def chief_ray_offset_mm(inputs: Mapping[str, InstrumentInput]) -> float:
    """The farthest (mm) the first scanner's chief rays meet OAP 1 from its middle, measured
    across the parent axis (as its round cut-out is, ``off_axis_parabola.rim_local``).

    Each chief ray is traced from the first scanner's pivot to the paraboloid: from its focus
    in the PSE, from RFL1 out along the parent axis on the axes. Across the OAPs' plane (a
    first scanner of axis x) that is 2 RFL1 sin(a / 2) out in the PSE for a 90 degree OAP, and
    a little under RFL1 tan(a) on the axes (the face curves up to meet the ray). In their
    plane the face is tilted to the ray, so the chief ray meets it farther out on one side than
    the other (on the axes, 20.9 mm against RFL1 tan(a) = 17.6 for RFL 100 mm at 10 degrees),
    and the farther one is taken.
    """
    first_mm = float(inputs["rfl1_mm"])
    angle = math.radians(float(inputs["scanner_1_max_angle_deg"]))
    theta = math.radians(float(inputs["off_axis_deg"]))
    focal_mm = off_axis_parabola.parent_focal_length_mm(first_mm, float(inputs["off_axis_deg"]))
    # Axes with the parent's focus at the origin, its axis w along z (from the vertex to the
    # focus) and the OAPs' plane x-z: the paraboloid is x^2 + y^2 = 4 f_p (z + f_p). The axis
    # of the path meets the face at P, RFL1 from the focus along u0, at theta to -w.
    middle = first_mm * np.array([math.sin(theta), 0.0, -math.cos(theta)])
    if inputs["layout"] == AT_FOCI:
        pivot, at_rest = np.zeros(3), middle / first_mm  # from the focus to P
    else:
        at_rest = np.array([0.0, 0.0, -1.0])  # along the parent axis, towards the vertex
        pivot = middle - first_mm * at_rest
    if scanner_relay.TURN_BY_AXIS_DEG[str(inputs["scanner_1_axis"])] == OAP_TURN_DEG:
        # A scan in the OAPs' plane: the chief rays turn about y, either way.
        directions = [_turned_about_y(at_rest, sign * angle) for sign in (-1.0, 1.0)]
    else:  # across it: towards y
        directions = [math.cos(angle) * at_rest + np.array([0.0, math.sin(angle), 0.0])]
    offsets = []
    for direction in directions:
        hit = pivot + _distance_to_face(pivot, direction, middle, focal_mm) * direction
        offsets.append(math.hypot(hit[0] - middle[0], hit[1] - middle[1]))
    return max(offsets)


def _turned_about_y(direction: np.ndarray, angle: float) -> np.ndarray:
    """A direction turned by ``angle`` (radians) about the y axis."""
    cosine, sine = math.cos(angle), math.sin(angle)
    x, y, z = direction
    return np.array([cosine * x + sine * z, y, -sine * x + cosine * z])


def _distance_to_face(
    start: np.ndarray, direction: np.ndarray, middle: np.ndarray, focal_mm: float
) -> float:
    """How far along the ray ``start`` + s ``direction`` it meets the paraboloid
    x^2 + y^2 = 4 f_p (z + f_p): the crossing nearer the face's middle."""
    a = direction[0] ** 2 + direction[1] ** 2
    b = 2.0 * (start[0] * direction[0] + start[1] * direction[1]) - 4.0 * focal_mm * direction[2]
    c = start[0] ** 2 + start[1] ** 2 - 4.0 * focal_mm * (start[2] + focal_mm)
    if abs(a) < 1e-12:
        return -c / b
    root = math.sqrt(b * b - 4.0 * a * c)
    crossings = [(-b - root) / (2.0 * a), (-b + root) / (2.0 * a)]
    return min(crossings, key=lambda s: float(np.linalg.norm(start + s * direction - middle)))


def _oap(
    inputs: Mapping[str, InstrumentInput], z: float, reflected_mm: float, second: bool
) -> AnyElement:
    """OAP 1 or, with ``second``, OAP 2, its face's centre at ``z``: in the PSE OAP 1
    collimates (its focus on the first scanner) and OAP 2 focuses (on the second); on the
    axes the other way round (module docstring)."""
    turn_deg = OAP_TURN_DEG
    if second:
        turn_deg += SECOND_TURN_BY_ARRANGEMENT_DEG[str(inputs["arrangement"])]
    at_foci = inputs["layout"] == AT_FOCI
    settings = fold_mirrors.off_axis_settings(
        reflected_mm, float(inputs["off_axis_deg"]), collimates=second != at_foci
    )
    return fold_mirrors.make_mirror(
        z,
        **settings,
        turn_deg=turn_deg % 360.0,
        diameter_mm=float(inputs["oap_diameter_mm"]),
    )


def build(inputs: Mapping[str, InstrumentInput]) -> list[AnyElement]:
    """The first scanner at z = 0, the two OAPs where a 4f relay's lenses would be (their RFL
    as focal length), and the second scanner (module docstring): the same places in both
    layouts, the OAPs used the other way round."""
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
    mirror (paraxial; exact for identical OAPs in the PSE's U), the relay's length from mirror
    to mirror, the second mirror's size, the OAP diameter the scan needs (saying so when it is
    more than the OAPs have), and the OAPs' parent focal lengths. In the PSE, a first
    scanner that scans in the OAPs' plane is a warning (`scan_in_fold_plane_warning`)."""
    first_mm, second_mm = float(inputs["rfl1_mm"]), float(inputs["rfl2_mm"])
    angle_deg = float(inputs["off_axis_deg"])
    needed_mm = oap_diameter_needed_mm(inputs)
    oap_mm = float(inputs["oap_diameter_mm"])
    too_small = needed_mm > oap_mm + scanner_relay.ROUNDING_MM
    return scan_in_fold_plane_warning(inputs) + [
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


def scan_in_fold_plane_warning(inputs: Mapping[str, InstrumentInput]) -> list[InstrumentResult]:
    """A warning, in the PSE, that the first scanner scans in the OAPs' plane; else nothing.

    The PSE images well only when the first scanner turns the beam across the OAPs' plane: in
    the U that is a turn about the shared parent axis, which the paraboloids are symmetric
    about. In their plane each beamlet meets OAP 2 off its axis and is aberrated (3.8 waves
    at 5 degrees optical for a 5 mm beam on RFL 100 mm OAPs, against 0.007 across).
    The layout on the axes has no such preference, as its OAPs focus each beamlet from along
    their axes.
    """
    in_plane = scanner_relay.TURN_BY_AXIS_DEG[str(inputs["scanner_1_axis"])] == OAP_TURN_DEG
    if inputs["layout"] != AT_FOCI or not in_plane:
        return []
    return [
        InstrumentResult(
            "scan_in_fold_plane",
            "scanner 1 in the OAPs' plane",
            1.0,
            display="scanner 1 scans in the OAPs' plane: the beam is aberrated",
            warning=True,
        )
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
        "lenses, so with no chromatic aberration. The beam leaves RFL2/RFL1 as wide. With the "
        "scanners at the OAPs' foci (the parabolic scan engine, PSE, in a U) every chief ray "
        "meets the second mirror's pivot; with them on the OAPs' axes the beam walks on it."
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
            DEFAULT_ARRANGEMENT,
            choices=tuple(SECOND_TURN_BY_ARRANGEMENT_DEG),
            description="How the OAPs fold the path",
        ),
        InputSpec(
            "layout",
            "layout",
            AT_FOCI,
            choices=tuple(LAYOUT_LABELS),
            choice_labels=tuple(LAYOUT_LABELS.values()),
            description="Where the scanners are",
            # Added after release: older files hold the relay with the scanners on the axes.
            may_be_absent=True,
            when_absent=ON_AXES,
        ),
    ),
    build=build,
    results=results,
    element_roles=("mirror 1", "OAP 1", "OAP 2", "mirror 2"),
)
