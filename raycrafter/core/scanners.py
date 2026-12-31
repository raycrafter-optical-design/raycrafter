"""Scanning mirrors part way along the path, and the fields they make (#375).

A scanning mirror is a flat fold mirror with a ``MirrorScan`` (``PlacedMirror.scan``): a galvo
or resonant scanner that turns about the line in its face across the tilt, so it scans in its
own plane of incidence. It is traced unfolded by ``scanner_optiland``. Rob's decisions
(2026-12-15): the path stays straight, and **scan positions are fields**: each field is an input
beam (or object point) together with the angle of every scanner (``BeamField.scan_angles_deg``,
in the order the light meets them; the optical angle, twice the mirror's turn).
(The scan mirror that #79 once put on the source plane is gone, #482: a scanner at the front of
the bench does its work.)
So an analysis "against field" is one against scan angle.

Lists and legends name a scanner by its element name (``scan_label``): never x and y, which
depend on the view. One scanner is the design's **fast axis** (``fast_number``): the one that
sweeps and plots against scan angle turn; the user may choose it, else rules do
(``automatic_fast_number``). A mirror of a catalogue scanner (``MirrorScan.part``,
``scanner_parts``) is bound by its part: it cannot scan beyond the part's maximum angle
(``check_part_limit``) nor stop scanning.

While there is a scanner the fields are made here (``make_scan_fields``):

- A **position** is the light the user describes: the fields that differ only in wavelength,
  colour and scan angles are one position (as ``fields.set_wavelengths`` groups them).
- The **scan points** are the combinations of the scanners' angles (``scan_points``). One
  scanner of n angles gives its n angles (``scan_angles``: from -max to +max). Two or more
  combine by the design's ``ScanPattern``: each scanner swept with the others at 0 (the scan
  lines through the centre) and the corners, or those lines and the whole outline (the edges of
  the scan, the perimeter of the square for two), or every combination (a grid). The corners are
  always there.
- The fields are every position at every scan point at every wavelength, in that order.

**One wavelength** (Rob, 261220): scanning with several wavelengths at once is confusing, so
with scanners on the bench the fields have exactly one (``keep_first_wavelength``, run by
``sync_fields``: placing a scanner or making a mirror scan keeps the first wavelength;
``check_one_wavelength`` refuses a second). The wavelength itself is changed as ever
(``fields.set_field_value``, which changes it in every field).

They are made again whenever a scanner, the pattern or the scanners on the bench change
(``sync_fields``), so a field's scan angles are never typed. A value of a position (its
diameter, angle, offset, ...) is changed in all its fields at once (``fields_sharing``); fields
are not added or removed one by one (``check_may_add_or_remove``). At most
``MAX_ANGLE_COUNT`` angles per scanner and ``MAX_FIELD_COUNT`` fields in all.

A laser beam off the middle of a scanning mirror (#136) is the field's offset
(``offset_mm``, ``offset_x_mm``): the beam meets the mirror off its pivot, and walks where the
pivot is imaged (``test_scan_analyses``). The user cannot set it with scanners on the bench
(#487, below), but a file or script may have given one.

What a scanner cannot be with: any light but beams
(object points, a light guide, a tissue phantom: the light before a scanner is a laser beam, Rob,
#487; this reverses #375's leaving object points). The scanners set a beam's angle and offset
(``check_may_set``): its width, wavelengths and profile are the user's. The scanning mirror
itself is flat; curved mirrors elsewhere on the bench are allowed. A ZMX file holds it as
configurations (``zmx_scanner``, #387).

**Sweeps against scan angle.** The analyses that swing the selected field through a range of
field angles (``fields.swung_to_angle``) swing the angle of the **fast** scanner instead
(``fast_number``: the user's choice or the automatic rules; ``with_swept_angle``),
the others keeping the field's angles; a scanned field's field angle
(``fields.chief_ray_angle_deg``) is that scanner's angle, and the plane it scans in
(``sweep_direction``: its turn direction, unfolded) is the analyses' tangential plane. A
second axis (a 2D grid) is the **slow** scanner's (``slow_number``).

It has no Qt code.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, replace
from typing import Any

import numpy as np

from raycrafter.core.mirror_outline import signed_area_mm2
from raycrafter.core.scanner_face import (
    EDGE_TOLERANCE_MM,
    SeenEllipse,
    SeenOutline,
    corners_seen_mm,
    ellipse_seen,
    launch_ellipse,
    power_on_face,
    power_on_outline,
)
from raycrafter.core.state import (
    AnyField,
    BeamField,
    BeamProfile,
    MirrorScan,
    MirrorShape,
    OpticalState,
    PlacedAperture,
    PlacedMirror,
    PlacedObstruction,
    ScannerPart,
    ScanPattern,
)
from raycrafter.lenscatalog import scanners as scanner_catalogue

MAX_ANGLE_COUNT = 11
MAX_FIELD_COUNT = 100
SCAN_ANGLE_RANGE_DEG = (0.0, 45.0)  # the optical angle each way
PIVOT_DEPTH_RANGE_MM = (0.0, 50.0)
# A plain scanning mirror (not a catalogue part) is for trying ideas, not for building: it turns
# about a shaft 0.5 mm behind its face, with no control for it in the window (Rob, 261221).
PLAIN_PIVOT_DEPTH_MM = 0.5
DEFAULT_SCAN = MirrorScan(max_angle_deg=5.0, angle_count=3, pivot_depth_mm=PLAIN_PIVOT_DEPTH_MM)
SCAN_SETTING_NAMES = ("max_angle_deg", "angle_count", "pivot_depth_mm")
ANGLE_DECIMALS = 9  # scan angles are rounded to this, so that 0 is exactly 0


def scanning_mirrors(state: OpticalState) -> list[PlacedMirror]:
    """The scanning mirrors on the bench, in the order the light meets them."""
    return [
        element
        for element in state.elements
        if isinstance(element, PlacedMirror) and element.scan is not None
    ]


# A Gaussian laser has no edge: rays are launched out to this many of its 1/e^2 radii (where it
# is exp(-4.5) = 1.1% as bright) unless the scanner's face cuts it first.
GAUSSIAN_CUTOFF_RADII = 1.5
# Rays drawn in to a face's edge (``pupil_drawn_in_to_face``) stop this far inside it, so that
# rounding in the trace does not lose them (mm).
EDGE_INSET_MM = 1e-6


def _beam_reach(state: OpticalState) -> float:
    """How far a scanned beam's rays go where nothing cuts it, in its radii: its edge, or
    ``GAUSSIAN_CUTOFF_RADII`` of a Gaussian beam's 1/e^2 radius."""
    return GAUSSIAN_CUTOFF_RADII if state.beam_profile == BeamProfile.GAUSSIAN else 1.0


def face_window(state: OpticalState, light: AnyField) -> tuple[float, float] | None:
    """How far a beam's rays reach on the first scanner's face, as the beam sees it: the
    (across, along) half axes of the ellipse they are launched over, in the beam's radii; None
    where the scanner does not shape the beam.

    A laser wider than the face (it overfills the scanner, as a Gaussian one is meant to) is
    cut by the face as the beam sees it: ``half_width_mm`` across the tilt, and along the tilt
    the face's half length times the cosine of the angle of incidence, which the scan turns by
    half its optical angle (a positive angle makes the face seen narrower). The beam that leaves is that, so its
    rays are launched across it instead of across the laser's whole width, most of which the face would block.

    Over a round or elliptical face centred on the beam they are launched across the face itself.
    Over one that the turn about its pivot has moved off the centre they are launched across a
    centred ellipse that just holds it. Over one with
    corners they are launched across an ellipse that holds the corners
    (``scanner_face.launch_ellipse``, #507), and over an elliptical one that is wider than the
    beam one way and narrower the other across the whole beam (#532). The face clips the rest in
    the trace; those rays are no part of the beam that leaves, so they carry no light
    (``on_first_face``, ``beam_profile.ray_weights``).

    The beam's width is that of the whole beam when it is uniform, and its 1/e^2 diameter when
    it is Gaussian (``beam_profile``): the rays then reach out to the face or to
    ``GAUSSIAN_CUTOFF_RADII`` radii, whichever is nearer, and a face wider than the beam leaves
    it whole.

    There is no window (None) where the laser's width at the scanner is not its description: for
    a beam with vergence, an angle or an offset, or one met by a lens before the scanner, and for a light
    with no scan angles. Only the first scanner on the path is taken, the one the laser meets.
    Such a beam is still launched as it is typed (``launch_window``), and the faces clip it in
    the trace (#494).
    """
    face = face_seen(state, light)
    if face is None or not isinstance(light, BeamField):  # face_seen has made sure it is a beam
        return None
    radius_mm = 0.5 * light.diameter_mm
    limit = _beam_reach(state)
    if face.outline is not None:
        if face.outline.holds_disc(limit * radius_mm):
            return limit, limit
        across_mm, along_mm = launch_ellipse(face.outline, limit * radius_mm)
        return across_mm / radius_mm, along_mm / radius_mm
    return min(limit, face.half_across_mm / radius_mm), min(limit, face.half_along_mm / radius_mm)


@dataclass(frozen=True)
class FaceSeen:
    """The first scanner's face as a beam sees it (``face_seen``): its half widths across the
    tilt and along it (mm), whether it is a rectangle, and its outline where rays launched over an
    ellipse cannot fill it and no more: a face with corners (a rectangle or a polygon), or an
    ellipse whose edge crosses the beam's or that is off the beam's centre (None: any other
    ellipse)."""

    half_across_mm: float
    half_along_mm: float
    rectangular: bool
    outline: SeenOutline | SeenEllipse | None = None


def face_seen(state: OpticalState, light: AnyField) -> FaceSeen | None:
    """The first scanner's face as this beam sees it at its scan angle: across the tilt its
    half width, along the tilt its half length times the cosine of the angle of incidence, which
    the scan turns by half its optical angle. Its outline is seen where the turn about
    its pivot has moved it (``scanner_face.corners_seen_mm``). None where the scanner does not
    shape the beam (``face_window``), and while the fields fill the stop."""
    mirrors = scanning_mirrors(state)
    if not isinstance(light, BeamField) or not mirrors or not light.scan_angles_deg:
        return None
    if state.fields_fill_stop:  # the stop sets the beam, not its typed width
        return None
    first = mirrors[0]
    lens_before = any(lens.z < first.z for lens in state.focusing_elements)
    # An offset or a tilt (from a file or a script; the window refuses them) takes the beam off
    # the middle of the face.
    off_centre = any((light.offset_mm, light.offset_x_mm, light.angle_deg, light.angle_x_deg))
    if lens_before or off_centre or light.vergence_dioptres != 0.0 or light.diameter_mm <= 0.0:
        return None
    turned_deg = 0.5 * light.scan_angles_deg[0]
    incidence = math.radians(first.incidence_deg + turned_deg)
    half_across_mm = first.half_width_mm
    half_along_mm = first.half_length_mm * max(math.cos(incidence), 0.0)
    outline: SeenOutline | SeenEllipse | None = None
    corners_mm = _face_corners_mm(first)
    pivot_depth_mm = first.scan.pivot_depth_mm if first.scan is not None else 0.0
    if corners_mm is not None and half_along_mm > 0.0:
        outline = SeenOutline.from_corners(
            corners_seen_mm(corners_mm, first.incidence_deg, turned_deg, pivot_depth_mm)
        )
    elif half_along_mm > 0.0:
        beam_mm = _beam_reach(state) * 0.5 * light.diameter_mm
        narrower, wider = sorted((half_across_mm, half_along_mm))
        seen = ellipse_seen(
            half_across_mm, first.half_length_mm, first.incidence_deg, turned_deg, pivot_depth_mm
        )
        # An outline of its own where rays over an ellipse about the beam's centre cannot fill
        # it: the edges cross, or the turn about the pivot has moved the face off the centre.
        edges_cross = narrower + EDGE_TOLERANCE_MM < beam_mm < wider - EDGE_TOLERANCE_MM
        if edges_cross or abs(seen.middle_along_mm) > EDGE_TOLERANCE_MM:
            outline = seen
    if outline is not None and not outline.holds_centre:
        return None  # the beam's middle misses it: launched as it is typed
    return FaceSeen(
        half_across_mm=half_across_mm,
        half_along_mm=half_along_mm,
        rectangular=first.shape == MirrorShape.RECTANGLE,
        outline=outline,
    )


def _face_corners_mm(mirror: PlacedMirror) -> np.ndarray | None:
    """The corners of a mirror's face in its own axes (u, v), or None for an ellipse."""
    if mirror.shape == MirrorShape.POLYGON and mirror.outline_mm is not None:
        return np.asarray(mirror.outline_mm, dtype=float)
    if mirror.shape != MirrorShape.RECTANGLE:
        return None
    signs = np.array([[1.0, 1.0], [-1.0, 1.0], [-1.0, -1.0], [1.0, -1.0]])
    return signs * (mirror.half_width_mm, mirror.half_length_mm)


def face_power_share(state: OpticalState, light: AnyField) -> float | None:
    """The share (0 to 1) of a beam's power that falls on the first scanner's face as the beam
    sees it at its scan angle (``face_seen``, ``scanner_face.power_on_face``): what the face
    passes on, before any loss further along. None where the scanner does not shape the beam."""
    face = face_seen(state, light)
    if face is None or not isinstance(light, BeamField):  # face_seen has made sure it is a beam
        return None
    gaussian = state.beam_profile == BeamProfile.GAUSSIAN
    if face.outline is not None:
        return power_on_outline(face.outline, 0.5 * light.diameter_mm, gaussian)
    return power_on_face(
        0.5 * light.diameter_mm,
        gaussian,
        face.half_across_mm,
        face.half_along_mm,
        face.rectangular,
    )


def launch_window(state: OpticalState, light: AnyField) -> tuple[float, float] | None:
    """How far a scanned beam's rays reach, in its radii (across, along the first scanner's
    tilt), and so how its pupil is read (``windowed_pupil``, ``beam_profile.ray_weights``).

    Across the first face as the beam sees it (``face_window``) where that is known; otherwise
    (vergence, an offset, a lens before the scanner: #494) the beam as it is typed, out to
    ``GAUSSIAN_CUTOFF_RADII`` of a Gaussian's 1/e^2 radius or a uniform beam's edge, and the
    faces clip it in the trace. Either way a Gaussian beam's width is its 1/e^2 diameter. None
    for lights that are not scanned beams, and while the fields fill the stop, which then sets
    the beam (its edge is the stop's, as without scanners).
    """
    if state.fields_fill_stop:
        return None
    window = face_window(state, light)
    if window is not None:
        return window
    if not isinstance(light, BeamField) or not light.scan_angles_deg or light.diameter_mm <= 0.0:
        return None
    if not scanning_mirrors(state):
        return None
    limit = _beam_reach(state)
    return limit, limit


def launched_power_share(state: OpticalState, light: AnyField) -> float | None:
    """The share of a scanned beam's power that its launched rays carry, before any later face:
    what the first face passes where the rays are launched across it (``face_power_share``; the
    rays that miss its corners carry nothing, ``on_first_face``),
    else what lies within ``launch_window`` (1 - exp(-2 x 1.5^2) of a Gaussian, all of a
    uniform beam). None where the scanners do not set the launch."""
    face_share = face_power_share(state, light)
    if face_share is not None:
        return face_share
    window = launch_window(state, light)
    if window is None:
        return None
    if state.beam_profile != BeamProfile.GAUSSIAN:
        return 1.0
    return 1.0 - math.exp(-2.0 * window[0] ** 2)


def windowed_pupil(
    state: OpticalState, light: AnyField, pupil_x: np.ndarray, pupil_y: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Pupil points scaled to the reach of the launch (``launch_window``): across the tilt of
    the first scanner's mirror and along it, which is the mirror's turn direction on the bench.
    Unchanged where there is no window."""
    window = launch_window(state, light)
    if window is None:
        return pupil_x, pupil_y
    across_plane, in_plane = _across_and_along(state, pupil_x, pupil_y)
    return _from_across_and_along(state, window[0] * across_plane, window[1] * in_plane)


def _across_and_along(
    state: OpticalState, x: np.ndarray, y: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Points (x, y) on the bench as (across, along) the first scanner's tilt."""
    turn = math.radians(scanning_mirrors(state)[0].turn_deg)
    along_x, along_y = math.cos(turn), math.sin(turn)
    return -x * along_y + y * along_x, x * along_x + y * along_y


def _from_across_and_along(
    state: OpticalState, across: np.ndarray, along: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """The inverse of ``_across_and_along``."""
    turn = math.radians(scanning_mirrors(state)[0].turn_deg)
    along_x, along_y = math.cos(turn), math.sin(turn)
    return along * along_x - across * along_y, along * along_y + across * along_x


def _cutting_outline(state: OpticalState, light: AnyField) -> SeenOutline | SeenEllipse | None:
    """The outline (``FaceSeen.outline``) of a first face that cuts this beam; None where it cuts
    nothing of it, is an ellipse the rays are launched over, or does not shape the beam."""
    if not isinstance(light, BeamField) or face_window(state, light) is None:
        return None
    face = face_seen(state, light)
    if face is None or face.outline is None:
        return None
    reach_mm = _beam_reach(state) * 0.5 * light.diameter_mm
    return None if face.outline.holds_disc(reach_mm) else face.outline


def is_cut_to_outline(state: OpticalState, light: AnyField) -> bool:
    """Whether a first scanner's face cuts this beam to an outline of its own
    (``on_first_face``)."""
    return _cutting_outline(state, light) is not None


def on_first_face(
    state: OpticalState, light: AnyField, pupil_x: np.ndarray, pupil_y: np.ndarray
) -> np.ndarray | None:
    """Whether the ray launched at each pupil point meets the first scanner's face, where that
    cuts the beam to an outline of its own (#507, ``FaceSeen.outline``): the others are launched
    beside it, only because rays are launched over an ellipse, and are no part of the beam that
    leaves the scanner. None where every ray launched is part of the beam."""
    outline = _cutting_outline(state, light)
    if outline is None or not isinstance(light, BeamField):
        return None
    x, y = windowed_pupil(state, light, pupil_x, pupil_y)
    across, along = _across_and_along(state, x, y)
    radius_mm = 0.5 * light.diameter_mm
    return outline.contains(radius_mm * across, radius_mm * along)


def pupil_drawn_in_to_face(
    state: OpticalState, light: AnyField, pupil_x: np.ndarray, pupil_y: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Pupil points moved towards the middle of the pupil so that its rim lands on the edge of
    the light: the edge of a first face that cuts the beam to its own outline. For rays that
    stand for the beam's width (a fan that is drawn, marginal rays), of which none should be
    launched beside the face. Unchanged where every ray launched is part of the beam."""
    outline = _cutting_outline(state, light)
    if outline is None or not isinstance(light, BeamField):
        return pupil_x, pupil_y
    x, y = windowed_pupil(state, light, pupil_x, pupil_y)
    across, along = _across_and_along(state, x, y)
    radius_mm = 0.5 * light.diameter_mm
    from_middle = np.hypot(pupil_x, pupil_y)
    # How far each point's direction goes to the pupil's rim, and to the face's edge (mm).
    distance_mm = radius_mm * np.hypot(across, along)
    moved = from_middle > 0.0
    scale = np.ones_like(from_middle)
    unit = radius_mm / distance_mm[moved]
    to_edge_mm = outline.reach_mm(across[moved] * unit, along[moved] * unit)
    to_rim_mm = distance_mm[moved] / from_middle[moved]
    scale[moved] = np.minimum(1.0, (to_edge_mm - EDGE_INSET_MM) / to_rim_mm)
    return pupil_x * scale, pupil_y * scale


def fan_across_light(
    state: OpticalState, light: AnyField, places: np.ndarray, axis: str
) -> tuple[np.ndarray, np.ndarray]:
    """A fan of rays along the pupil's x or y ``axis`` that covers the light there is, where a
    first face cuts the beam to its own outline (#532): the pupil coordinate to launch each ray
    at, and the one to show, which is 1 where the light ends (on its longer side, if the beam's
    centre is off the face's), as over a round face. ``places`` are the fan's own, -1 to 1,
    returned as they are where every ray launched is part of the beam."""
    zeros = np.zeros_like(places)
    if axis == "x":
        launched = pupil_drawn_in_to_face(state, light, places, zeros)[0]
    else:
        launched = pupil_drawn_in_to_face(state, light, zeros, places)[1]
    if np.array_equal(launched, places):
        return places, places
    return launched, launched / np.abs(launched).max()


@dataclass(frozen=True)
class BeamFill:
    """How the selected beam lies on the first scanner's face (``beam_fill``).

    Parameters
    ----------
    fraction : float
        The beam's width over the face's width across the tilt: 1 is a beam as wide as the face.
        For a Gaussian beam the width is its 1/e^2 diameter.
    gaussian : bool
        Whether the beam is Gaussian (else it is uniform, with the width as its edge).
    across_mm, along_mm : float
        The face as the beam sees it at rest: across the tilt, and along it.
    corners_mm : tuple of (float, float)
        The corners of a rectangular or polygonal face so seen, (across, along) from the beam's
        centre, in order; empty for an ellipse.
    power_caught : float
        The share of the beam's power that falls on the face (0 to 1; ``face_power_share``).
    """

    fraction: float
    gaussian: bool
    across_mm: float
    along_mm: float
    corners_mm: tuple[tuple[float, float], ...]
    power_caught: float

    @property
    def beam_mm(self) -> float:
        """The beam's width, a Gaussian one's at 1/e^2."""
        return self.fraction * self.across_mm

    @property
    def fill_percent(self) -> int:
        """The beam's width in per cent of the face's, as it is shown."""
        return round(100.0 * self.fraction)

    @property
    def power_percent(self) -> int:
        """The power on the face in per cent, rounded down, so that 100 means all of it."""
        return math.floor(100.0 * self.power_caught + 1e-9)

    @property
    def edges_across_mm(self) -> tuple[float, float]:
        """Where the face ends on the line across the tilt through the beam's centre: across, on
        the negative side and on the positive one."""
        if not self.corners_mm:
            return -0.5 * self.across_mm, 0.5 * self.across_mm
        reach = SeenOutline.from_corners(np.array(self.corners_mm)).reach_mm(
            np.array([-1.0, 1.0]), np.zeros(2)
        )
        return -float(reach[0]), float(reach[1])


def beam_fill(state: OpticalState) -> BeamFill | None:
    """How the selected beam lies on the first scanner's face, at rest; None without a scanner,
    or where the scanner does not shape the beam (``face_window``)."""
    light = state.selected_field
    if not isinstance(light, BeamField) or not light.scan_angles_deg:
        return None
    at_rest = replace(light, scan_angles_deg=(0.0,) * len(light.scan_angles_deg))
    face = face_seen(state, at_rest)
    power = face_power_share(state, at_rest)
    if face is None or power is None:
        return None
    across_mm = 2.0 * face.half_across_mm
    corners = face.outline.corners_mm if isinstance(face.outline, SeenOutline) else ()
    return BeamFill(
        fraction=light.diameter_mm / across_mm,
        gaussian=state.beam_profile == BeamProfile.GAUSSIAN,
        across_mm=across_mm,
        along_mm=2.0 * face.half_along_mm,
        corners_mm=tuple((float(across), float(along)) for across, along in corners),
        power_caught=power,
    )


def beam_width_for_fill(state: OpticalState, fraction: float) -> float:
    """The beam width (mm) that gives the first scanner this fill (``BeamFill.fraction``)."""
    return fraction * 2.0 * scanning_mirrors(state)[0].half_width_mm


def has_scanners(state: OpticalState) -> bool:
    """True if a mirror part way along the path scans."""
    return bool(scanning_mirrors(state))


def scan_angles(scan: MirrorScan) -> np.ndarray:
    """The optical angles (degrees) of one scanner, from -max to +max."""
    if scan.angle_count == 1 or scan.max_angle_deg == 0.0:
        return np.zeros(1)
    angles = np.linspace(-scan.max_angle_deg, scan.max_angle_deg, scan.angle_count)
    return np.round(angles, ANGLE_DECIMALS) + 0.0  # an exact 0 in the middle, never -0.0


def scan_points(state: OpticalState) -> list[tuple[float, ...]]:
    """The combinations of the scanners' angles that are fields, one angle per scanner in
    ``scanning_mirrors`` order, sorted (see the module docstring)."""
    mirrors = scanning_mirrors(state)
    if not mirrors:
        return [()]
    angle_lists = [
        [float(angle) for angle in scan_angles(mirror.scan)]
        for mirror in mirrors
        if mirror.scan is not None
    ]
    if len(mirrors) == 1:
        return [(angle,) for angle in angle_lists[0]]
    if state.scan_pattern == ScanPattern.GRID:
        return sorted(itertools.product(*angle_lists))
    extremes = [{angles[0], angles[-1]} for angles in angle_lists]
    points: set[tuple[float, ...]] = set()
    # The scan lines through the centre: one scanner swept, the others at 0.
    for number, angles in enumerate(angle_lists):
        for angle in angles:
            line_point = [0.0] * len(mirrors)
            line_point[number] = angle
            points.add(tuple(line_point))
    if state.scan_pattern == ScanPattern.LINES_AND_CORNERS:
        points.update(itertools.product(*[sorted(each) for each in extremes]))
    else:
        # The outline: every grid point with all but one angle at an end of its scanner's
        # range (the edges of the scan box; for two scanners the perimeter of the square).
        for point in itertools.product(*angle_lists):
            at_ends = sum(angle in ends for angle, ends in zip(point, extremes, strict=True))
            if at_ends >= len(mirrors) - 1:
                points.add(point)
    return sorted(points)


def _position(light: AnyField) -> AnyField:
    """The light a field describes, without its wavelength, colour and scan angles."""
    return replace(light, wavelength_nm=0.0, colour=None, scan_angles_deg=())


def _wavelengths(fields: list[AnyField]) -> list[float]:
    """The fields' wavelengths, in the order they first appear."""
    seen: list[float] = []
    for light in fields:
        if light.wavelength_nm not in seen:
            seen.append(light.wavelength_nm)
    return seen


def scan_field_count(state: OpticalState) -> int:
    """How many fields ``make_scan_fields`` would make."""
    positions: list[AnyField] = []
    for light in state.fields:
        if _position(light) not in positions:
            positions.append(_position(light))
    return len(positions) * len(scan_points(state))  # one wavelength (``keep_first_wavelength``)


def check_field_count(state: OpticalState) -> None:
    """ValueError if the scanners would make more than ``MAX_FIELD_COUNT`` fields."""
    if not has_scanners(state):
        return
    count = scan_field_count(state)
    if count > MAX_FIELD_COUNT:
        raise ValueError(
            f"The scan would make {count} fields (positions x scan points); "
            f"at most {MAX_FIELD_COUNT}: use fewer angles"
        )


def make_scan_fields(state: OpticalState) -> list[AnyField]:
    """The fields of the scan: every position at every scan point at every wavelength (module
    docstring). A field keeps the values and colour of the field it comes from."""
    wavelengths = _wavelengths(state.fields)
    positions: list[AnyField] = []
    by_wavelength: dict[tuple[int, float], AnyField] = {}
    for light in state.fields:
        position = _position(light)
        if position not in positions:
            positions.append(position)
        by_wavelength.setdefault((positions.index(position), light.wavelength_nm), light)
    made: list[AnyField] = []
    for number in range(len(positions)):
        first = next(
            by_wavelength[(number, wavelength)]
            for wavelength in wavelengths
            if (number, wavelength) in by_wavelength
        )
        for point in scan_points(state):
            for wavelength in wavelengths:
                source = by_wavelength.get((number, wavelength))
                if source is None:
                    source = replace(first, wavelength_nm=wavelength, colour=None)
                made.append(replace(source, scan_angles_deg=point))
    return made


def start_scanning(state: OpticalState, had_scanners: bool) -> None:
    """When the bench goes from no scanners to having some, choose the cheapest scan pattern,
    ``ScanPattern.LINES_AND_CORNERS`` (Rob, 261220), and make the beams Gaussian, as what a
    scanner scans is a laser beam (Rob, 261224). The user may change either afterwards."""
    if has_scanners(state) and not had_scanners:
        state.scan_pattern = ScanPattern.LINES_AND_CORNERS
        state.beam_profile = BeamProfile.GAUSSIAN


def keep_first_wavelength(state: OpticalState) -> None:
    """Drop the fields of every wavelength but the first (in order of appearance) while scanners
    are on the bench (module docstring: "One wavelength"). The selected field stays selected if
    it is kept, else the first is."""
    from raycrafter.core import fields  # here: fields imports this module

    if not has_scanners(state):
        return
    first = _wavelengths(state.fields)[0]
    if all(light.wavelength_nm == first for light in state.fields):
        return
    selected = state.selected_field
    sources = [number for number, light in enumerate(state.fields) if light.wavelength_nm == first]
    fields.rearrange_set_aside(state, sources)
    state.fields = [state.fields[number] for number in sources]
    kept = [light is selected for light in state.fields]
    state.selected_field_index = kept.index(True) if True in kept else 0


def check_one_wavelength(wavelengths_nm: list[float]) -> None:
    """ValueError if more than one wavelength is asked for while there are scanners (the caller
    checks that there are)."""
    if len(wavelengths_nm) > 1:
        raise ValueError(
            "With scanning mirrors on the bench the light has one wavelength: change it, "
            "or take the scanners away to use several"
        )


def sync_fields(state: OpticalState) -> None:
    """Make the fields those of the scanners on the bench now, if they are not (module
    docstring). Fields with angles of scanners no longer there lose them; with no scanner
    left, positions that were scan points of one beam become that one beam again.

    The selected field stays at its position and wavelength, at the nearest scan point.
    """
    from raycrafter.core import scanner_parts  # here: scanner_parts imports this module

    scanner_parts.resync_parts(state)
    keep_first_wavelength(state)
    has_angles = any(light.scan_angles_deg for light in state.fields)
    if not has_scanners(state) and not has_angles:
        return
    selected = state.selected_field
    made = make_scan_fields(state)
    if made == state.fields:
        return
    state.fields = made
    state.selected_field_index = _nearest(made, selected)


def _nearest(fields: list[AnyField], selected: AnyField) -> int:
    """The field most like ``selected``: the same position and wavelength, then the nearest
    scan angles."""

    def distance(light: AnyField) -> tuple[bool, bool, float]:
        spread = sum(
            (angle - other) ** 2
            for angle, other in itertools.zip_longest(
                light.scan_angles_deg, selected.scan_angles_deg, fillvalue=0.0
            )
        )
        return (
            _position(light) != _position(selected),
            light.wavelength_nm != selected.wavelength_nm,
            spread,
        )

    return min(range(len(fields)), key=lambda number: distance(fields[number]))


def part_limit_deg(part: ScannerPart) -> float:
    """The largest optical angle (degrees, each way) the catalogue allows this mirror."""
    entry = scanner_catalogue.find_scanner(part.part_number)
    return entry.mirrors[part.mirror_index].max_optical_angle_deg


def check_part_limit(scan: MirrorScan) -> None:
    """ValueError, naming the part and its limit, if the scan of a catalogue scanner's mirror
    goes beyond what the part can do."""
    if scan.part is None:
        return
    limit_deg = part_limit_deg(scan.part)
    if scan.max_angle_deg > limit_deg + 1e-9:
        raise ValueError(
            f"The {scan.part.maker} {scan.part.part_number} scans at most {limit_deg:g} degrees "
            f"(optical, to each side), not {scan.max_angle_deg:g}"
        )


def make_scan(settings: dict[str, Any], scan: MirrorScan | None = None) -> MirrorScan:
    """A ``MirrorScan`` from ``scan`` (or the default) with some settings changed. The catalogue part
    of ``scan`` is kept.

    Raises
    ------
    ValueError
        For a setting that does not exist or is out of range (for a catalogue scanner's mirror,
        beyond the part's maximum angle).
    """
    values = {
        "max_angle_deg": (scan or DEFAULT_SCAN).max_angle_deg,
        "angle_count": (scan or DEFAULT_SCAN).angle_count,
        "pivot_depth_mm": (scan or DEFAULT_SCAN).pivot_depth_mm,
    }
    for name, value in settings.items():
        if name not in SCAN_SETTING_NAMES:
            raise ValueError(
                f"A scan has no setting {name!r}; it has {', '.join(SCAN_SETTING_NAMES)}"
            )
        try:
            values[name] = int(value) if name == "angle_count" else float(value)
        except (TypeError, ValueError):
            raise ValueError(f"A scan's {name} must be a number, not {value!r}") from None
        if name == "angle_count" and value != values[name]:
            raise ValueError(f"A scan's number of angles must be a whole number, not {value!r}")
    lowest, highest = SCAN_ANGLE_RANGE_DEG
    if scan is not None and scan.part is not None:
        check_part_limit(replace(scan, max_angle_deg=values["max_angle_deg"]))
        highest = max(highest, part_limit_deg(scan.part))  # the part's own limit follows
    if not lowest <= values["max_angle_deg"] <= highest:
        raise ValueError(
            f"A scan's largest angle must be from {lowest:g} to {highest:g} degrees "
            "(the optical angle, each way)"
        )
    if not 1 <= values["angle_count"] <= MAX_ANGLE_COUNT:
        raise ValueError(f"A scan has from 1 to {MAX_ANGLE_COUNT} angles")
    lowest, highest = PIVOT_DEPTH_RANGE_MM
    if not lowest <= values["pivot_depth_mm"] <= highest:
        raise ValueError(f"A scan's pivot depth must be from {lowest:g} to {highest:g} mm")
    made = MirrorScan(
        **values,  # type: ignore[arg-type]
        part=scan.part if scan is not None else None,
    )
    check_part_limit(made)
    return made


def check_may_scan(state: OpticalState, element_index: int) -> None:
    """ValueError if this mirror cannot scan, or the design cannot have a scanner."""
    mirror = state.elements[element_index]
    if not isinstance(mirror, PlacedMirror) or mirror.is_curved:
        raise ValueError("Only a flat mirror can scan")
    if mirror.is_normal_incidence:
        raise ValueError("A flat mirror at normal incidence cannot scan: tilt it first")
    if mirror.offset_mm != 0.0:
        raise ValueError("A mirror off centre on its face cannot scan: set its offset to 0")
    check_design_may_scan(state)


def check_design_may_scan(state: OpticalState) -> None:
    """ValueError if the design cannot have a scanning mirror part way along the path."""
    if state.light_guide is not None:
        raise ValueError("A scanning mirror needs a laser beam, not a light guide")
    if state.tissue_phantom is not None or state.has_finite_object:
        raise ValueError(
            "A scanning mirror needs a laser beam, not object points or a tissue phantom: "
            "switch the light to beams first"
        )


# What the scanners set for a beam: it enters straight and centred, and they turn it.
SCAN_SET_ATTRIBUTES = ("angle_deg", "angle_x_deg", "offset_mm", "offset_x_mm")
BEAMS_ONLY_REASON = (
    "With a scanning mirror on the bench the light is beams only: take the scanners away "
    "to use object points, a light guide or a tissue phantom"
)


def sets_value(state: OpticalState, attribute: str) -> bool:
    """True if the scanners set this value of the fields (``SCAN_SET_ATTRIBUTES``)."""
    return has_scanners(state) and attribute in SCAN_SET_ATTRIBUTES


def check_may_set(state: OpticalState, attribute: str, value: float | bool) -> None:
    """ValueError if the scanners set this value of the fields: a beam's angle or offset (they
    can still be set to 0, to clear one left from before the scanner)."""
    if sets_value(state, attribute) and value != 0.0:
        raise ValueError(
            f"The scanning mirrors set the beam's angle and offset (not {attribute}): "
            "change the scanners' angles instead"
        )


def check_light_may_change(state: OpticalState) -> None:
    """ValueError if the light cannot be object points, a light guide or a tissue phantom
    because there are scanners (``BEAMS_ONLY_REASON``)."""
    if has_scanners(state):
        raise ValueError(BEAMS_ONLY_REASON)


def set_scan(state: OpticalState, element_index: int, scan: MirrorScan | None) -> None:
    """Make a flat mirror on the bench scan, change its scan, or stop it (None), and make the
    fields again (``sync_fields``).

    Raises
    ------
    ValueError
        If the element is not a flat mirror, the design cannot have a scanner
        (``check_may_scan``), or there would be too many fields. Nothing is changed then.
    """
    if not 0 <= element_index < len(state.elements):
        raise IndexError(f"There is no element {element_index}")
    mirror = state.elements[element_index]
    if not isinstance(mirror, PlacedMirror):
        raise ValueError(f"Element {element_index} ({mirror.name}) is not a mirror")
    if scan is not None:
        check_may_scan(state, element_index)
        check_part_limit(scan)
    if mirror.scan is not None and mirror.scan.part is not None:
        if scan is None:
            raise ValueError(
                f"{mirror.name} is a mirror of the {mirror.scan.part.part_number}: it scans "
                "whatever its settings; delete the scanner to take it away"
            )
        if scan.part != mirror.scan.part:
            raise ValueError(f"{mirror.name}'s catalogue part cannot be changed")
    old_scan = mirror.scan
    had_scanners = has_scanners(state)
    old_pattern, old_profile = state.scan_pattern, state.beam_profile
    mirror.scan = scan
    start_scanning(state, had_scanners)
    try:
        check_field_count(state)
    except ValueError:
        mirror.scan = old_scan
        state.scan_pattern, state.beam_profile = old_pattern, old_profile
        raise
    sync_fields(state)


def change_scan(
    state: OpticalState, element_index: int, scanning: bool, settings: dict[str, Any]
) -> None:
    """Make a mirror scan with ``settings`` changed from its present scan (or the default), or
    stop it (``scanning`` False).

    Raises
    ------
    ValueError
        As ``make_scan`` and ``set_scan``. Nothing is changed then.
    """
    old_scan = getattr(state.elements[element_index], "scan", None)
    set_scan(state, element_index, make_scan(settings, old_scan) if scanning else None)


def set_scan_pattern(state: OpticalState, pattern: str) -> None:
    """Choose which combinations of two or more scanners' angles are fields, and make them.

    Raises
    ------
    ValueError
        For an unknown pattern, or one that would make too many fields.
    """
    try:
        new_pattern = ScanPattern(pattern)
    except ValueError:
        names = ", ".join(each.value for each in ScanPattern)
        raise ValueError(f"A scan pattern is one of {names}, not {pattern!r}") from None
    old_pattern = state.scan_pattern
    state.scan_pattern = new_pattern
    try:
        check_field_count(state)
    except ValueError:
        state.scan_pattern = old_pattern
        raise
    sync_fields(state)


def check_may_add_or_remove(state: OpticalState) -> None:
    """ValueError if fields cannot be added or removed, as the scanners make them."""
    if has_scanners(state):
        raise ValueError(
            "The scanning mirrors make the fields: change their angles, or the input beam"
        )


def fields_sharing(state: OpticalState, field_index: int, attribute: str) -> list[AnyField] | None:
    """The fields that take a new value of ``attribute`` together with field ``field_index``
    while there are scanners, or None if there are none.

    A wavelength changes in every field of that wavelength; any other value in every field of
    the position (the same light at the other scan points and wavelengths).
    """
    if not has_scanners(state):
        return None
    chosen = state.fields[field_index]
    if attribute == "wavelength_nm":
        return [light for light in state.fields if light.wavelength_nm == chosen.wavelength_nm]
    return [light for light in state.fields if _position(light) == _position(chosen)]


def scan_label(state: OpticalState, light: AnyField) -> str:
    """The field's scan angles for lists and legends, each named by its mirror's element name,
    e.g. "scan QS7X-AG 2.5°, GVS011 -5°" (one angle per scanner, in the order the light meets
    them); "" without scanners."""
    mirrors = scanning_mirrors(state)
    if not mirrors:
        return ""
    return "scan " + ", ".join(
        f"{mirrors[number].name + ' ' if number < len(mirrors) else ''}{angle:g}\N{DEGREE SIGN}"
        for number, angle in enumerate(light.scan_angles_deg)
    )


def is_scanned(state: OpticalState, light: AnyField) -> bool:
    """True if the field is a scan position: scanning mirrors are on the bench and the field
    carries their angles."""
    return bool(light.scan_angles_deg) and has_scanners(state)


# "Much smaller" (rule c of ``automatic_fast_number``): a mirror is the fast one if its face area
# is at most this share of the next smallest's.
MUCH_SMALLER_AREA_RATIO = 0.8


def face_area_mm2(mirror: PlacedMirror) -> float:
    """The area (mm^2) of a mirror's face outline, as the rules for the fast scanner compare it:
    a round or ellipse mirror's circle, a rectangle's, a free ellipse's, a polygon's."""
    if mirror.shape == MirrorShape.POLYGON and mirror.outline_mm is not None:
        return abs(signed_area_mm2(mirror.outline_mm))
    if mirror.shape == MirrorShape.RECTANGLE:
        return mirror.width_mm * mirror.length_mm
    if mirror.shape == MirrorShape.ELLIPSE_FREE:
        return math.pi / 4.0 * mirror.width_mm * mirror.length_mm
    return math.pi / 4.0 * mirror.diameter_mm**2


def part_entry(mirror: PlacedMirror) -> scanner_catalogue.ScannerEntry | None:
    """The catalogue scanner a scanning mirror is a mirror of, or None."""
    if mirror.scan is None or mirror.scan.part is None:
        return None
    try:
        return scanner_catalogue.find_scanner(mirror.scan.part.part_number)
    except KeyError:
        return None


def pair_partner(state: OpticalState, mirror: PlacedMirror) -> PlacedMirror | None:
    """The other mirror of the close-coupled catalogue pair that ``mirror`` is part of, or None
    if it is a scanner by itself.

    Two mirrors are a pair while they are the two of one part, next to each other on the path
    (an aperture or obstruction may stand between them) and in the same assembly. A mirror of a
    split pair is single, and so is one placed alone, also inside an assembly of other things (a
    scan engine), even if the part's other mirror is used as another scanner further along that
    assembly.
    """
    entry = part_entry(mirror)
    if entry is None or not entry.is_pair or mirror.assembly_id is None:
        return None
    assert mirror.scan is not None and mirror.scan.part is not None  # as part_entry found
    part = mirror.scan.part
    solid = [
        element
        for element in state.elements
        if not isinstance(element, (PlacedAperture, PlacedObstruction))
    ]
    index = next(number for number, other in enumerate(solid) if other is mirror)
    # The first mirror's partner is behind it and the second's in front, unless turned round.
    steps = (1, -1) if part.mirror_index == 0 else (-1, 1)
    for neighbour in (index + step for step in steps):
        if not 0 <= neighbour < len(solid):
            continue
        other = solid[neighbour]
        if (
            isinstance(other, PlacedMirror)
            and other.assembly_id == mirror.assembly_id
            and other.scan is not None
            and other.scan.part is not None
            and other.scan.part.part_number == part.part_number
            and other.scan.part.mirror_index != part.mirror_index
        ):
            return other
    return None


def automatic_fast_number(state: OpticalState) -> int:
    """Which scanning mirror (its place among ``scanning_mirrors``) is the fast axis when the
    user has not chosen: the one most likely to draw the fast line of a raster. The first rule
    that applies decides:

    a. A resonant scanner (catalogue kind "resonant"); the first on the path if several.
    b. The first mirror of a close-coupled catalogue pair still in its assembly (the smaller by
       hardware, the second being larger); the first such pair on the path. Mirrors of a split
       pair, or placed alone, are separate scanners and left to c and d.
    c. Among the others, a galvo whose face is much smaller than every other's (its area at most
       ``MUCH_SMALLER_AREA_RATIO`` of the next smallest's).
    d. The first scanning mirror on the path (also the only one).
    """
    mirrors = scanning_mirrors(state)
    entries = [part_entry(mirror) for mirror in mirrors]
    for number, entry in enumerate(entries):
        if entry is not None and entry.kind == "resonant":
            return number
    for number, mirror in enumerate(mirrors):
        if pair_partner(state, mirror) is not None:
            if mirror.scan is not None and mirror.scan.part is not None:
                if mirror.scan.part.mirror_index == 0:
                    return number
    if len(mirrors) >= 2:
        areas = [face_area_mm2(mirror) for mirror in mirrors]
        smallest = min(range(len(mirrors)), key=lambda number: areas[number])
        next_smallest = min(area for number, area in enumerate(areas) if number != smallest)
        if areas[smallest] <= MUCH_SMALLER_AREA_RATIO * next_smallest:
            return smallest
    return 0


def fast_number(state: OpticalState) -> int:
    """Which scanning mirror (its place among ``scanning_mirrors``) a sweep turns: the design's
    fast axis, the user's choice (``OpticalState.fast_scanner_id``) if that mirror still scans,
    else ``automatic_fast_number``."""
    if state.fast_scanner_id is not None:
        for number, mirror in enumerate(scanning_mirrors(state)):
            if mirror.element_id == state.fast_scanner_id:
                return number
    return automatic_fast_number(state)


def set_fast_scanner(state: OpticalState, element_index: int | None) -> None:
    """Choose which scanning mirror is the design's fast axis (None: leave it to the rules,
    ``automatic_fast_number``).

    Raises
    ------
    ValueError
        If the element is not a scanning mirror.
    """
    if element_index is None:
        state.fast_scanner_id = None
        return
    if not 0 <= element_index < len(state.elements):
        raise ValueError(f"There is no element {element_index}")
    element = state.elements[element_index]
    if not isinstance(element, PlacedMirror) or element.scan is None:
        raise ValueError(f"{element.name} is not a scanning mirror")
    state.fast_scanner_id = element.element_id


def fast_scanner_index(state: OpticalState) -> int | None:
    """The element index of the mirror the user chose as the fast scanner, or None (automatic,
    or the chosen mirror no longer scans): ``fast_scanner_id`` as the project file holds it,
    since element ids are made new when a design is read."""
    for index, element in enumerate(state.elements):
        if isinstance(element, PlacedMirror) and element.scan is not None:
            if element.element_id == state.fast_scanner_id:
                return index
    return None


def slow_number(state: OpticalState) -> int | None:
    """Which scanning mirror gives a second scan axis (the slow one): the first on the path that
    is not the fast one; None with one scanner."""
    fast = fast_number(state)
    for number in range(len(scanning_mirrors(state))):
        if number != fast:
            return number
    return None


def drawn_number(state: OpticalState) -> int:
    """Which scanning mirror (its place among ``scanning_mirrors``) spreads the beams most in the
    side view, which draws y against z: the one whose ``scan_direction`` is nearest y. The fast
    one if it is as near as any. The fields are coloured by its angle (``field_colours``)."""
    nearness_to_y = [
        round(abs(scan_direction(mirror)[1]), ANGLE_DECIMALS) for mirror in scanning_mirrors(state)
    ]
    fast = fast_number(state)
    if nearness_to_y[fast] == max(nearness_to_y):
        return fast
    return nearness_to_y.index(max(nearness_to_y))


def fast_mirror(state: OpticalState) -> PlacedMirror:
    """The scanning mirror a sweep turns (``fast_number``); needs scanners on the bench."""
    return scanning_mirrors(state)[fast_number(state)]


def swept_angle_deg(state: OpticalState, light: AnyField) -> float:
    """The optical angle (degrees) of the scanner a sweep turns, the fast one."""
    return float(light.scan_angles_deg[fast_number(state)])


def with_scan_angle(light: AnyField, number: int, angle_deg: float) -> AnyField:
    """A copy of a scanned field with scanner ``number`` (its place among ``scanning_mirrors``,
    the order the light meets them) at ``angle_deg`` (optical, degrees) and the others where the field has them."""
    angles = list(light.scan_angles_deg)
    angles[number] = round(float(angle_deg), ANGLE_DECIMALS) + 0.0  # + 0.0: no -0
    return replace(light, scan_angles_deg=tuple(angles))


def with_swept_angle(state: OpticalState, light: AnyField, angle_deg: float) -> AnyField:
    """A copy of a scanned field with the fast scanner at ``angle_deg`` (``with_scan_angle``):
    what a sweep against scan angle traces."""
    return with_scan_angle(light, fast_number(state), angle_deg)


def with_slow_angle(state: OpticalState, light: AnyField, angle_deg: float) -> AnyField:
    """A copy of a scanned field with the slow scanner at ``angle_deg`` (``with_scan_angle``);
    needs two scanners."""
    number = slow_number(state)
    if number is None:
        raise ValueError("There is no slow scanner")
    return with_scan_angle(light, number, angle_deg)


# What a plot against the swept angle names its axis (``sweep_angle_label``).
FIELD_ANGLE_LABEL = "field angle (deg)"
SCAN_ANGLE_LABEL = "scan angle (deg)"


def sweep_angle_label(state: OpticalState) -> str:
    """The name, with its unit, of the angle a sweep of the selected field is plotted against:
    the fast scanner's scan angle for a scanned field, else the field angle."""
    return SCAN_ANGLE_LABEL if is_scanned(state, state.selected_field) else FIELD_ANGLE_LABEL


def sweep_direction(state: OpticalState, light: AnyField) -> tuple[float, float]:
    """The unit (x, y) direction, unfolded, in which a sweep moves the field: the fast
    scanner's (``scan_direction``) for a scanned field, else y (0, 1), as for any field."""
    if not is_scanned(state, light):
        return 0.0, 1.0
    return scan_direction(fast_mirror(state))


# Why the image simulation and the star pictures refuse a design with a scanner (#375, #388): they
# image a whole scene at once, and a scanner's beam comes from one direction only.
IMAGE_SIMULATION_REASON = (
    "Not with scanning mirrors: they scan one beam from point to point, so no scene is imaged"
)
# The light from tissue (``collection``, ``scattered_collection``) is launched by its own rays,
# which carry no scan angles, and which scan angle would be wanted (the one that brings the
# excitation to the emitter, descanning its light) is not modelled (#388).
COLLECTION_REASON = (
    "Not yet with scanning mirrors part way along the path: the light from the object would "
    "be traced with every scanner at rest"
)


def scanner_behind_lens(state: OpticalState) -> bool:
    """True if the fast scanning mirror, whose angle the sweeps turn, is behind a lens (or
    curved mirror), where its angle is not the angle of the light in front of the first lens."""
    return (
        has_scanners(state)
        and bool(state.focusing_elements)
        and fast_mirror(state).z > state.focusing_elements[0].z
    )


def ray_angles_by_mirror(
    state: OpticalState, lights: list[AnyField], rows: np.ndarray
) -> dict[str, np.ndarray]:
    """For rays of these fields (``rows``: which of ``lights`` each ray belongs to), each
    scanning mirror's optical angle, by the mirror's ``element_id``: what the traced rays carry
    (``field_launch.give_scan_angles``). Empty if no field has scan angles."""
    if not any(light.scan_angles_deg for light in lights):
        return {}
    by_mirror = {}
    for number, mirror in enumerate(scanning_mirrors(state)):
        per_light = [
            light.scan_angles_deg[number] if number < len(light.scan_angles_deg) else 0.0
            for light in lights
        ]
        by_mirror[mirror.element_id] = np.asarray(per_light, dtype=float)[rows]
    return by_mirror


def scan_direction(mirror: PlacedMirror) -> tuple[float, float]:
    """The unit (x, y) direction a positive scan angle turns the light towards, unfolded: the
    mirror's turn direction."""
    turn = math.radians(mirror.turn_deg)
    return math.cos(turn), math.sin(turn)
