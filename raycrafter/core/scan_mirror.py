"""A scan mirror at the source plane, overfilled or underfilled by the laser (#79, #208).

While it is on (``ScanMirror.enabled``) the fields describe a scan: beams at
``angle_count`` angles from -``max_scan_angle_deg`` to +``max_scan_angle_deg``, each at every
wavelength of the scan. By default the laser overfills the mirror a little, so the outline of
the mirror sets each beam: its rays fill the face as it is seen at that angle. How bright each
is comes from the beam profile (``raycrafter.core.beam_profile``).

With ``ScanMirror.underfilled`` the laser is narrower than the face instead: a round beam
``laser_diameter_mm`` across. Its rays are traced to the turned face, reflected there, and
blocked if they miss the face's ellipse. A reflection keeps a beam round across itself (the
geometry of ``BeamField.round_across_beam``, here exact), so each scan beam is that diameter
across itself at every angle; its centre leaves from where the turned mirror meets the laser's
axis, which moves along the face with thickness. The face clips it only where the laser is wider
than the face seen at that angle. Its Gaussian edge is the laser's own, and the scan fields'
diameter is the laser's.

The geometry, in the side view (y up, z along the axis; the mirror turns about a line along x):

- At rest the mirror is at 45 degrees to the axis, and the laser comes to it from below,
  travelling in +y. The middle of the face is then on the axis at the source plane.
- A beam at angle a leaves a mirror turned a / 2 from rest; the angle of incidence is
  45 + a / 2 degrees.
- The face is an ellipse, ``minor_diameter_mm`` across (along x) and the square root of 2
  times that along the tilt. So a reflected beam is the minor diameter wide in x, and along
  the scan the face's length times the cosine of the angle of incidence: round at rest,
  narrower at positive angles and wider at negative ones.
- The mirror turns about an axis half its thickness behind the face, below its middle: it is
  clamped at its sides. With thickness the middle of the face therefore moves along the face
  as it turns, and the beam's outline with it.
- A converging or diverging laser beam is described as it would leave the mirror at rest: its
  rays aim at, or come from, a point 1000 / V mm beyond the source plane. The turned mirror
  moves that point as its reflection does.

Fields with an ``angle_x_deg`` are tilted in x too (analyses make them; a galvo import's beams
have it, but its design has no scan mirror on, and a file that has both is refused,
``fields_match_mirror``): after the mirror, they are turned
about the vertical line through the axis on the source plane, as by a second mirror there with
no size or thickness.

Nothing keeps the mirror clear of the first lens: the side view draws it at its true size, so
that a collision is seen. The mirror acts only on beams launched as they are described (the
fields cannot fill the stop while it is on). Analyses that aim a copy of the field at a stop
follow it instead: the relative illumination takes the mirror's face as its aperture, and the
teaching overlays' chief and marginal rays are the mirror's beams (#134). The ZMX export, which
uses Optiland's own pupil, leaves the mirror out (#173).

It has no Qt code.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np

from raycrafter.core import scanners
from raycrafter.core.state import (
    AXIS_START_Z,
    BeamField,
    BeamProfile,
    OpticalState,
    ScanMirror,
)

REST_INCIDENCE_DEG = 45.0
LENGTH_PER_MINOR = math.sqrt(2.0)  # of the face: round at rest, seen along the beam
ON_LENS_TOLERANCE_MM = 1e-6  # a source gap this small is none
# Limits of the settings: (lowest, highest).
MINOR_DIAMETER_RANGE_MM = (0.1, 200.0)
THICKNESS_RANGE_MM = (0.0, 50.0)
SCAN_ANGLE_RANGE_DEG = (0.0, 45.0)
ANGLE_COUNT_RANGE = (1, 31)
LASER_DIAMETER_RANGE_MM = (0.1, 200.0)
# The scan a design with all its beams on the axis starts with.
DEFAULT_SCAN_ANGLE_DEG = 5.0
DEFAULT_ANGLE_COUNT = 3
# What the scan sets for each beam, so it cannot be set for one.
SCAN_SET_ATTRIBUTES = ("diameter_mm", "angle_deg", "offset_mm")


@dataclass(frozen=True)
class MirrorRays:
    """Rays leaving the mirror (see ``mirror_rays``), in mm."""

    x: np.ndarray  # where each ray's line crosses the source plane
    y: np.ndarray
    slope_x: np.ndarray  # dx/dz
    slope_y: np.ndarray  # dy/dz
    face_x: np.ndarray  # where each ray leaves the face
    face_y: np.ndarray
    face_z: np.ndarray  # along the axis of the bench
    hits_face: np.ndarray  # False for a ray of an underfilled laser that misses the face


# ------------------------------------------------------------------------------- settings


def set_scan_mirror(
    state: OpticalState,
    enabled: bool | None = None,
    minor_diameter_mm: float | None = None,
    thickness_mm: float | None = None,
    max_scan_angle_deg: float | None = None,
    angle_count: int | None = None,
    underfilled: bool | None = None,
    laser_diameter_mm: float | None = None,
) -> None:
    """Switch the scan mirror on the source plane on or off, or change it.

    Switching it on takes the scan from the fields: the minor diameter from the selected
    beam's width, the largest angle and the number of angles from the beams' angles (3 angles,
    to 5 degrees if every beam is on the axis, if there are not two different ones), and every
    wavelength of the fields. The fields are then replaced by the scan's beams, which take the
    selected beam's vergence and no offset or tilt in x, "Fields fill the stop" is switched off, and the
    beam profile becomes Gaussian (a laser; it may be set back to uniform). A source plane on
    the first lens moves to the start of the axis, unlocked, as the mirror cannot stand in the
    lens (#265). Switching it off
    leaves those beams as ordinary fields, and the profile as it is.

    What is not given is kept.

    Parameters
    ----------
    state : OpticalState
        The bench.
    enabled : bool, optional
        Whether there is a mirror.
    minor_diameter_mm : float, optional
        The width of the elliptical face across its short axis.
    thickness_mm : float, optional
        The mirror turns about an axis half of this behind its face; 0 puts it on the face.
    max_scan_angle_deg : float, optional
        The beams' angles reach this far to each side of the axis: the optical angle, twice
        the mirror's turn.
    angle_count : int, optional
        How many angles, evenly spread; an odd number includes 0. One is the axis alone.
    underfilled : bool, optional
        True: the laser is narrower than the face, ``laser_diameter_mm`` across and round
        across itself at every angle (see the module docstring); the beams' diameter is then
        the laser's. False: the laser overfills the face, whose outline sets the beams.
    laser_diameter_mm : float, optional
        The underfilled laser's diameter; unused while overfilled.

    Raises
    ------
    ValueError
        If a value is out of range, or it is switched on for object points or with a scanning
        mirror part way along the path (#375). Nothing is changed then.
    """
    mirror = state.scan_mirror
    switching_on = bool(enabled) and not mirror.enabled
    if switching_on:
        if scanners.has_scanners(state):
            raise ValueError(
                "A mirror part way along the path scans: stop it to use the scan mirror on the "
                "source plane"
            )
        if state.has_finite_object:
            raise ValueError("A scan mirror turns beams: this design has object points")
        found_diameter_mm, found_angle_deg, found_count = _scan_of_fields(state)
        if minor_diameter_mm is None:
            minor_diameter_mm = found_diameter_mm
        if max_scan_angle_deg is None:
            max_scan_angle_deg = found_angle_deg
        if angle_count is None:
            angle_count = found_count

    given = {
        "minor_diameter_mm": minor_diameter_mm,
        "thickness_mm": thickness_mm,
        "max_scan_angle_deg": max_scan_angle_deg,
        "angle_count": angle_count,
        "laser_diameter_mm": laser_diameter_mm,
    }
    changes: dict = {name: value for name, value in given.items() if value is not None}
    check_settings(**changes)
    if angle_count is not None:
        changes["angle_count"] = int(angle_count)  # a script may give 3.0
    if underfilled is not None:
        changes["underfilled"] = bool(underfilled)
    # The wavelengths are read from the fields before the scan changes shape.
    if switching_on:
        wavelengths = list(dict.fromkeys(light.wavelength_nm for light in state.fields))
    elif mirror.enabled:
        wavelengths = [light.wavelength_nm for light in state.fields[: _wavelength_count(state)]]
    updated = replace(mirror, **changes)
    if enabled is not None:
        updated.enabled = bool(enabled)
    state.scan_mirror = updated
    if switching_on:
        state.beam_profile = BeamProfile.GAUSSIAN
        _move_off_first_lens(state)
    if updated.enabled:
        state.fields_fill_stop = False
        _make_scan_fields(state, wavelengths)


def _move_off_first_lens(state: OpticalState) -> None:
    """With the source plane on the first lens (no source gap, as when the lens carried it
    there), move it to the start of the axis and unlock the gap: the mirror needs room."""
    lenses = state.focusing_elements
    if lenses and lenses[0].z - state.source_z <= ON_LENS_TOLERANCE_MM:
        state.source_z = AXIS_START_Z
        state.source_gap_locked = False


def check_settings(
    minor_diameter_mm: float | None = None,
    thickness_mm: float | None = None,
    max_scan_angle_deg: float | None = None,
    angle_count: int | None = None,
    laser_diameter_mm: float | None = None,
) -> None:
    """ValueError, in words for the user, if a setting that is given is out of range."""
    for value, (low, high), name, unit in (
        (minor_diameter_mm, MINOR_DIAMETER_RANGE_MM, "minor diameter", " mm"),
        (thickness_mm, THICKNESS_RANGE_MM, "thickness", " mm"),
        (max_scan_angle_deg, SCAN_ANGLE_RANGE_DEG, "largest scan angle", " degrees"),
        (angle_count, ANGLE_COUNT_RANGE, "number of angles", ""),
        (laser_diameter_mm, LASER_DIAMETER_RANGE_MM, "laser diameter", " mm"),
    ):
        if value is not None and not low <= value <= high:
            raise ValueError(
                f"The scan mirror's {name} must be from {low:g} to {high:g}{unit}, not {value!r}"
            )
    if angle_count is not None and angle_count != int(angle_count):
        raise ValueError(f"The number of angles must be a whole number, not {angle_count!r}")


def scan_angles_deg(state: OpticalState) -> np.ndarray:
    """The angles of the scan's beams, from the most negative up."""
    mirror = state.scan_mirror
    if mirror.angle_count == 1 or mirror.max_scan_angle_deg == 0.0:
        return np.zeros(1)
    angles = np.linspace(-mirror.max_scan_angle_deg, mirror.max_scan_angle_deg, mirror.angle_count)
    return np.round(angles, 9) + 0.0  # an exact 0 in the middle, and never -0.0


def check_may_set(state: OpticalState, attributes: list[str]) -> None:
    """ValueError if the scan mirror sets one of these values of the fields."""
    set_by_scan = [name for name in attributes if name in SCAN_SET_ATTRIBUTES]
    if state.scan_mirror.enabled and set_by_scan:
        raise ValueError(
            f"The scan mirror sets the beams' {', '.join(set_by_scan)}: change the mirror, "
            "or switch it off"
        )


def check_may_add_or_remove(state: OpticalState) -> None:
    """ValueError if fields cannot be added or removed, as the scan makes them."""
    if state.scan_mirror.enabled:
        raise ValueError(
            "The scan mirror makes the beams: change its number of angles, or switch it off"
        )


def fields_sharing(state: OpticalState, field_index: int, attribute: str) -> list:
    """The fields that take a new value of ``attribute`` together with field ``field_index``.

    Under a scan mirror every beam has one vergence, and the beams of one wavelength change
    wavelength together; otherwise a field is changed on its own.
    """
    if state.scan_mirror.enabled and attribute == "vergence_dioptres":
        return list(state.fields)
    if state.scan_mirror.enabled and attribute == "wavelength_nm":
        count = _wavelength_count(state)
        return state.fields[field_index % count :: count]
    return [state.fields[field_index]]


def fields_match_mirror(state: OpticalState) -> bool:
    """Whether the fields are the beams the (enabled) mirror makes, as a file's must be."""
    angles = scan_angles_deg(state)
    beams = [light for light in state.fields if isinstance(light, BeamField)]
    if len(beams) != len(state.fields) or len(beams) % angles.size:
        return False
    count = _wavelength_count(state)
    return all(
        math.isclose(beam.angle_deg, angles[number // count], abs_tol=1e-6)
        and math.isclose(beam.diameter_mm, scan_beam_diameter_mm(state.scan_mirror))
        and beam.offset_mm == 0.0
        and beam.angle_x_deg == 0.0
        and beam.offset_x_mm == 0.0
        and beam.vergence_dioptres == beams[0].vergence_dioptres
        and beam.wavelength_nm == beams[number % count].wavelength_nm
        for number, beam in enumerate(beams)
    )


def scan_beam_diameter_mm(mirror: ScanMirror) -> float:
    """The diameter the scan gives its beams: the laser's if underfilled, else the face's minor
    axis."""
    return mirror.laser_diameter_mm if mirror.underfilled else mirror.minor_diameter_mm


def _wavelength_count(state: OpticalState) -> int:
    """How many wavelengths each angle of the scan has: the fields are ordered by angle, and
    within an angle by wavelength."""
    return len(state.fields) // scan_angles_deg(state).size


def _scan_of_fields(state: OpticalState) -> tuple[float, float, int]:
    """The minor diameter, largest angle and number of angles a mirror switched on takes from
    the fields."""
    beams = [light for light in state.fields if isinstance(light, BeamField)]
    selected = beams[state.selected_field_index]
    angles = {round(beam.angle_deg, 6) for beam in beams}
    largest = max(abs(angle) for angle in angles)
    if len(angles) < 2:
        return selected.diameter_mm, largest or DEFAULT_SCAN_ANGLE_DEG, DEFAULT_ANGLE_COUNT
    return selected.diameter_mm, largest, min(len(angles), ANGLE_COUNT_RANGE[1])


def set_wavelengths(state: OpticalState, wavelengths: list[float]) -> None:
    """With the mirror on, make the scan's beams at these wavelengths (every angle at each)."""
    _make_scan_fields(state, wavelengths)


def _make_scan_fields(state: OpticalState, wavelengths: list[float]) -> None:
    """Replace the fields by the scan's beams: every angle at every wavelength.

    The selected field stays at the angle and wavelength nearest to what it was. A field's
    own colour is kept if there are as many fields as before, else the wavelength's.
    """
    old = state.fields
    selected = old[state.selected_field_index]
    assert isinstance(selected, BeamField)
    angles = scan_angles_deg(state)
    if len(old) == angles.size * len(wavelengths):
        colours = [light.colour for light in old]
    else:
        by_wavelength = {light.wavelength_nm: light.colour for light in reversed(old)}
        colours = [by_wavelength.get(wavelength) for wavelength in wavelengths] * angles.size
    state.fields = [
        BeamField(
            diameter_mm=scan_beam_diameter_mm(state.scan_mirror),
            round_across_beam=state.scan_mirror.underfilled,  # a laser beam stays round
            angle_deg=float(angle),
            vergence_dioptres=selected.vergence_dioptres,
            wavelength_nm=wavelength,
            colour=colours[angle_number * len(wavelengths) + number],
        )
        for angle_number, angle in enumerate(angles)
        for number, wavelength in enumerate(wavelengths)
    ]
    nearest_angle = int(np.argmin(np.abs(angles - selected.angle_deg)))
    nearest = int(np.argmin(np.abs(np.array(wavelengths) - selected.wavelength_nm)))
    state.selected_field_index = nearest_angle * len(wavelengths) + nearest


# ------------------------------------------------------------------------------- geometry


def mirror_rays(
    state: OpticalState,
    pupil_x: np.ndarray,
    pupil_y: np.ndarray,
    angle_deg: float,
    vergence_per_mm: float = 0.0,
    angle_x_deg: float = 0.0,
) -> MirrorRays:
    """The rays of the beam at one angle, spread over the face of the mirror.

    Parameters
    ----------
    state : OpticalState
        The bench; it gives the mirror and the position of the source plane.
    pupil_x, pupil_y : numpy.ndarray
        Overfilled: where each ray leaves the face, from -1 to +1 across its short and long
        axes (positive y towards the top of the side view). Underfilled: where each ray is in
        the laser beam, from -1 to +1 across its diameter (the laser travels in +y, so its
        section is in x and z).
    angle_deg : float
        The angle of the beam to the axis in the side view: twice the mirror's turn.
    vergence_per_mm : float, optional
        Of the laser beam: positive converging.
    angle_x_deg : float, optional
        A further tilt to the side. The beam then has slopes tan(``angle_x_deg``) in x and
        tan(``angle_deg``) in y.
    """
    mirror = state.scan_mirror
    side = math.radians(angle_x_deg)
    turn = _turn(angle_deg, angle_x_deg)  # the mirror's own part
    # Points are (x, y, z), z measured from the source plane.
    middle, normal, along = _face(mirror.thickness_mm, turn)
    hits_face = np.ones(pupil_x.size, dtype=bool)
    if mirror.underfilled:
        points, directions, hits_face = _underfilled_rays(
            mirror, pupil_x, pupil_y, turn, vergence_per_mm
        )
    else:
        points, directions = _overfilled_rays(
            mirror, pupil_x, pupil_y, turn, vergence_per_mm, (middle, normal, along)
        )

    if side:
        about_y = np.array(
            [
                [math.cos(side), 0.0, math.sin(side)],
                [0.0, 1.0, 0.0],
                [-math.sin(side), 0.0, math.cos(side)],
            ]
        )
        points = points @ about_y.T
        directions = directions @ about_y.T

    slopes = directions[:, :2] / directions[:, 2:]
    crossing = points[:, :2] - slopes * points[:, 2:]
    return MirrorRays(
        x=crossing[:, 0],
        y=crossing[:, 1],
        slope_x=slopes[:, 0],
        slope_y=slopes[:, 1],
        face_x=points[:, 0],
        face_y=points[:, 1],
        face_z=state.source_z + points[:, 2],
        hits_face=hits_face,
    )


def _overfilled_rays(
    mirror: ScanMirror,
    pupil_x: np.ndarray,
    pupil_y: np.ndarray,
    turn: float,
    vergence_per_mm: float,
    face: tuple[np.ndarray, np.ndarray, np.ndarray],
) -> tuple[np.ndarray, np.ndarray]:
    """Where the rays leave the face and their directions, when the face sets the beam: the
    points fill the ellipse and the rays leave it parallel, or aimed as the vergence says."""
    middle, normal, along = face
    across = np.array([1.0, 0.0, 0.0])
    points = (
        middle
        + np.outer(pupil_x * mirror.minor_diameter_mm / 2.0, across)
        + np.outer(pupil_y * face_length_mm(mirror) / 2.0, along)
    )
    if vergence_per_mm == 0.0:
        directions = np.tile([0.0, math.sin(turn), math.cos(turn)], (pupil_x.size, 1))
    else:
        # The point the beam aims at when reflected at rest; back through that mirror to the
        # laser's side, and out again off the turned one.
        rest_middle, rest_normal, _along = _face(mirror.thickness_mm, 0.0)
        at_rest = np.array([0.0, 0.0, 1.0 / vergence_per_mm])
        of_the_laser = _reflected_point(at_rest, rest_middle, rest_normal)
        aim = _reflected_point(of_the_laser, middle, normal)
        directions = (aim - points) * math.copysign(1.0, vergence_per_mm)
        directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    return points, directions


def _underfilled_rays(
    mirror: ScanMirror,
    pupil_x: np.ndarray,
    pupil_y: np.ndarray,
    turn: float,
    vergence_per_mm: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Where the rays of a laser narrower than the face leave it, their directions, and
    whether each meets the face's ellipse (one that misses is blocked).

    The laser, travelling in +y, is ``laser_diameter_mm`` across where it crosses the plane
    through the face's middle at rest (y = 0). A ray is traced from there to the plane of the
    face turned by ``turn`` and reflected in it. A converging or diverging laser is taken as
    for the overfilled mirror: its rays aim at, or come from, the point that a mirror at rest
    would send to 1 / V beyond the source plane.
    """
    middle, normal, along = _face(mirror.thickness_mm, turn)
    radius_mm = mirror.laser_diameter_mm / 2.0
    starts = np.column_stack([pupil_x * radius_mm, np.zeros(pupil_x.size), pupil_y * radius_mm])
    if vergence_per_mm == 0.0:
        laser_directions = np.tile([0.0, 1.0, 0.0], (pupil_x.size, 1))
    else:
        rest_middle, rest_normal, _along = _face(mirror.thickness_mm, 0.0)
        at_rest = np.array([0.0, 0.0, 1.0 / vergence_per_mm])
        of_the_laser = _reflected_point(at_rest, rest_middle, rest_normal)
        laser_directions = (of_the_laser - starts) * math.copysign(1.0, vergence_per_mm)
        laser_directions /= np.linalg.norm(laser_directions, axis=1, keepdims=True)
    # Where each ray meets the face's plane: start + t direction, with (point - middle) . normal = 0.
    distance = ((middle - starts) @ normal) / (laser_directions @ normal)
    points = starts + distance[:, None] * laser_directions
    directions = laser_directions - 2.0 * np.outer(laser_directions @ normal, normal)
    # Inside the ellipse: along the tilt over half the face's length, across over half the minor.
    along_mm = (points - middle) @ along
    across_mm = points[:, 0] - middle[0]
    inside = (2.0 * along_mm / face_length_mm(mirror)) ** 2 + (
        2.0 * across_mm / mirror.minor_diameter_mm
    ) ** 2 <= 1.0
    return points, directions, inside


def laser_coordinates(
    state: OpticalState,
    pupil_x: np.ndarray,
    pupil_y: np.ndarray,
    angle_deg: float,
    angle_x_deg: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Where in the laser beam each ray of ``mirror_rays`` was before the mirror: across the
    laser, which travels in +y, along x and along z, from its centre, in half minor diameters
    of the mirror."""
    mirror = state.scan_mirror
    turn = _turn(angle_deg, angle_x_deg)
    middle, _normal, along = _face(mirror.thickness_mm, turn)
    half_mm = mirror.minor_diameter_mm / 2.0
    z_mm = middle[2] + pupil_y * face_length_mm(mirror) / 2.0 * along[2]
    return np.asarray(pupil_x, dtype=float), z_mm / half_mm


def outline_width_along(state: OpticalState, angle_deg: float) -> float:
    """The width of the mirror's outline in the laser beam along z, over its minor diameter:
    1 at rest."""
    _middle, _normal, along = _face(state.scan_mirror.thickness_mm, _turn(angle_deg, 0.0))
    return float(LENGTH_PER_MINOR * along[2])


def face_length_mm(mirror: ScanMirror) -> float:
    """The length of the elliptical face along its tilt."""
    return LENGTH_PER_MINOR * mirror.minor_diameter_mm


def side_outline(state: OpticalState, angle_deg: float) -> tuple[np.ndarray, np.ndarray]:
    """The mirror's cross-section in the side view, turned for a beam at ``angle_deg``: the
    z and y (mm, on the bench) of its corners, closed. The first side is the face."""
    mirror = state.scan_mirror
    middle, normal, along = _face(mirror.thickness_mm, math.radians(angle_deg))
    half = 0.5 * face_length_mm(mirror) * along
    behind = -mirror.thickness_mm * normal
    corners = np.array(
        [
            middle - half,
            middle + half,
            middle + half + behind,
            middle - half + behind,
            middle - half,
        ]
    )
    return state.source_z + corners[:, 2], corners[:, 1]


def face_outline(
    state: OpticalState, angle_deg: float, points: int
) -> tuple[np.ndarray, np.ndarray]:
    """The rim of the mirror's elliptical face, turned for a beam at ``angle_deg``.

    Returns
    -------
    rim : numpy.ndarray
        Shape (points, 3): x, y, z (mm, on the bench) round the face, not closed,
        anticlockwise seen from behind the mirror.
    back_step : numpy.ndarray
        Shape (3,): from the face to the back of the mirror.
    """
    mirror = state.scan_mirror
    middle, normal, along = _face(mirror.thickness_mm, math.radians(angle_deg))
    across = np.cross(along, normal)  # the short axis, along x
    around = np.linspace(0.0, 2.0 * np.pi, points, endpoint=False)
    rim = (
        middle
        + np.outer(np.cos(around) * face_length_mm(mirror) / 2.0, along)
        + np.outer(np.sin(around) * mirror.minor_diameter_mm / 2.0, across)
    )
    rim[:, 2] += state.source_z
    return rim, -mirror.thickness_mm * normal


def _turn(angle_deg: float, angle_x_deg: float) -> float:
    """The angle (radians) the y-scanning mirror gives a beam: with a tilt to the side as
    well, that which leaves the slope in y right after the second turn."""
    side = math.radians(angle_x_deg)
    return math.atan(math.tan(math.radians(angle_deg)) * math.cos(side))


def _face(thickness_mm: float, turn: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The face of the mirror turned for a beam at ``turn`` (radians): its middle, its normal
    (out of the reflecting side) and the direction in it along the tilt, upwards."""
    rest = math.radians(REST_INCIDENCE_DEG)
    # The face makes this angle with the plane across the axis. It falls as the beam rises,
    # while the angle of incidence of the laser, which travels in +y, grows.
    tilt = rest - turn / 2.0
    normal = np.array([0.0, -math.sin(tilt), math.cos(tilt)])
    along = np.array([0.0, math.cos(tilt), math.sin(tilt)])
    rest_normal = np.array([0.0, -math.sin(rest), math.cos(rest)])
    # The middle stays half the thickness out from the axis of rotation, along the normal.
    middle = thickness_mm / 2.0 * (normal - rest_normal)
    return middle, normal, along


def _reflected_point(point: np.ndarray, on_plane: np.ndarray, normal: np.ndarray) -> np.ndarray:
    """The mirror image of a point in a plane with unit normal ``normal``."""
    return point - 2.0 * ((point - on_plane) @ normal) * normal
