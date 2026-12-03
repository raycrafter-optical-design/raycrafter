"""A scanning mirror (galvo) in collimated light, from a Zemax file, as fields (#168).

``zmx_unfold`` finds the galvo: a fold whose mirror is tilted again by an inner pair of
coordinate breaks (``ZmxGalvo``), and keeps the mirror at rest. This module turns the galvo's
angles into beams, so that RayCrafter never has to trace a moving mirror.

Why that is exact here. The galvo is the first thing the light meets, and the light is
collimated. Turning the mirror changes only the direction of the beam that leaves it, and the
beam still pivots at the middle of the face. So each galvo angle is a beam that starts on the
mirror's centre in a new direction, reflected by the mirror at rest: in RayCrafter's unfolded
path, a beam whose centre crosses the axis at the mirror's z.

The direction. In the file, the mirror's normal is ``R_fold R_galvo z`` (each ``R`` a right-
handed rotation about the break's axis, as ``zmx_unfold`` describes), and the beam leaves along
``d = M z`` with ``M = I - 2 n n^T``. The path axes after the mirror are the mirror images of
those in front by the mirror at rest (``fold_path``), so in path coordinates the beam travels
along ``M_rest M z``, two reflections: a rotation. For a 45 degree fold turned by t about the
other axis, that is ``(cos^2 t, sqrt(2) sin t cos t, sin^2 t)`` in the issue's terms: at
``acos(cos^2 t)`` to the axis (11.295 degrees at t = 8).

What is approximated. RayCrafter beams tilt in y only. The beam's angle to the axis is kept
exactly, but its direction is turned about the axis onto y (by up to 5.7 degrees at 8 degrees
in the TWINKLE scan lens). Where everything after the mirror is rotationally symmetric, as in
a bench of round lenses, the aberrations are the same, turned about the axis; positions in the
image (distortion, the bow of the scan line) are not. The user is told by how much.

Configurations. Zemax files hold a galvo's scan as configurations that each set the tilt
(``PRAM`` rows in the multi-configuration editor). Every angle becomes a field, if the rows set
nothing but that tilt; otherwise only the saved angle is used, with a note.

This module has no Qt code and does not use Optiland.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass

import numpy as np

from raycrafter.core.state import BeamField, ColourRule
from raycrafter.core.zmx_import_object import ImportedFields
from raycrafter.core.zmx_unfold import ZmxGalvo, ZmxImportError

ANGLE_DIGITS = 9  # decimals kept in a field angle worked out from the galvo's tilt
TURN_TOLERANCE_DEG = 1e-6  # a turn about the axis smaller than this is not mentioned

# A row of Zemax's multi-configuration editor: operand, first argument, configuration, value...
_CONFIGURATION_ROW = re.compile(r"^([A-Z][A-Z0-9]{3})\s+(-?\d+)\s+(\d+)\s+(\S+)(.*)$")


@dataclass
class GalvoScan:
    """A galvo's angles in the file, and the beams they make.

    Attributes
    ----------
    tilts_deg : list of float
        The galvo's tilt in each configuration used (the saved one first).
    saved_tilt_deg : float
        The tilt the file's surfaces are saved with.
    axis : str
        "x" or "y", the axis of the galvo's break.
    notes : list of str
        What the user is told about the configurations.
    """

    tilts_deg: list[float]
    saved_tilt_deg: float
    axis: str
    notes: list[str]


def read_galvo_scan(text: str, galvo: ZmxGalvo) -> GalvoScan | None:
    """The galvo's angles from the file's configurations; None if the galvo never turns.

    The rows are accepted only if each is ``PRAM`` of the galvo's break, parameter 3 (about x)
    or 4 (about y), and the break after the mirror follows it (it picks the tilt up times -1,
    or has rows of its own that are minus the galvo's). Rows are ``PRAM <surface>
    <configuration> <value> <?> <parameter> ...``: that order is inferred from the TWINKLE
    files, whose surface and parameter are both 3, so both must match.
    """
    count, rows = _configuration_rows(text)
    galvo_rows = [row for row in rows if _sets(row, galvo.break_surface_number)]
    return_rows = [row for row in rows if _sets(row, galvo.return_surface_number)]
    parameters = {row[4] for row in galvo_rows}
    if count <= 1 and galvo.axis:
        return GalvoScan([galvo.tilt_deg], galvo.tilt_deg, galvo.axis, [])
    if count <= 1:
        return None  # an untilted pair, with nothing to turn it: no galvo

    why_not = None
    if not galvo_rows:
        why_not = "they do not turn the scanning mirror"
    elif len(galvo_rows) + len(return_rows) != len(rows):
        why_not = "they also change other things"
    elif len(parameters) != 1 or (galvo.axis and parameters != {_parameter(galvo.axis)}):
        why_not = "they do not all set the scanning mirror's tilt"
    elif not _return_follows(galvo_rows, return_rows, galvo, parameters):
        why_not = "the coordinate break after its mirror does not follow it"
    if why_not is not None:
        if not galvo.axis:
            return None
        note = (
            f"The file has {count} configurations, but {why_not}; only the saved angle of the "
            f"scanning mirror ({galvo.tilt_deg:g} degrees) was imported."
        )
        return GalvoScan([galvo.tilt_deg], galvo.tilt_deg, galvo.axis, [note])

    by_configuration = {row[2]: row[3] for row in galvo_rows}
    tilts = [by_configuration.get(number, galvo.tilt_deg) for number in range(1, count + 1)]
    axis = "x" if parameters == {3} else "y"
    low, high = min(tilts), max(tilts)
    note = (
        f"The file's {count} configurations turn the scanning mirror (surface "
        f"{galvo.break_surface_number}) from {low:g} to {high:g} degrees; each angle became a "
        "field."
    )
    return GalvoScan(tilts, galvo.tilt_deg, axis, [note])


def _configuration_rows(text: str) -> tuple[int, list[tuple[str, int, int, float, int]]]:
    """The number of configurations (MNUM) and the editor's rows, each as (operand, first
    argument, configuration, value, fifth word as a number or -1).

    The rows are the lines after MNUM, up to the first that is not one. A row whose value is
    not a number (a glass name, say) is kept with the value NaN, so that it still counts as
    something the configurations change.
    """
    count = 1
    rows = []
    in_editor = False
    for line in text.splitlines():
        words = line.split()
        if not words:
            continue
        if words[0] == "MNUM" and len(words) > 1:
            try:
                count = int(words[1])
            except ValueError:
                return 1, []
            in_editor = True
            continue
        if not in_editor:
            continue
        match = _CONFIGURATION_ROW.match(line.strip())
        if match is None:
            break  # the end of the editor's rows
        try:
            value = float(match.group(4))
        except ValueError:
            value = math.nan
        extra = match.group(5).split()
        fifth = int(extra[1]) if len(extra) > 1 and extra[1].lstrip("-").isdigit() else -1
        rows.append((match.group(1), int(match.group(2)), int(match.group(3)), value, fifth))
    return count, rows


def _sets(row: tuple, surface_number: int) -> bool:
    """True if a row sets a tilt (PARM 3 or 4) of this surface."""
    return (
        row[0] == "PRAM" and row[1] == surface_number and row[4] in (3, 4) and math.isfinite(row[3])
    )


def _parameter(axis: str) -> int:
    """The break's PARM number of a tilt about this axis."""
    return 3 if axis == "x" else 4


def _return_follows(
    galvo_rows: list[tuple], return_rows: list[tuple], galvo: ZmxGalvo, parameters: set[int]
) -> bool:
    """True if the break after the mirror undoes the galvo's tilt in every configuration."""
    (parameter,) = parameters
    if not return_rows:
        return parameter in galvo.return_picks_up
    galvo_by_configuration = {row[2]: row[3] for row in galvo_rows}
    return all(
        row[4] == parameter and row[3] == -galvo_by_configuration.get(row[2], math.nan)
        for row in return_rows
    )


def beam_direction(galvo: ZmxGalvo, axis: str, tilt_deg: float) -> np.ndarray:
    """The direction (unit vector, path coordinates after the mirror) of the beam that leaves
    the galvo at this tilt. See the module docstring."""
    fold = _rotation("x", galvo.fold_tilt_x_deg) @ _rotation("y", galvo.fold_tilt_y_deg)
    along_z = np.array([0.0, 0.0, 1.0])
    resting_normal = fold @ along_z
    turned_normal = fold @ _rotation(axis, tilt_deg) @ along_z
    leaving = _reflection(turned_normal) @ along_z
    return _reflection(resting_normal) @ leaving


def _rotation(axis: str, angle_deg: float) -> np.ndarray:
    """The right-handed rotation by an angle about x or y (Zemax's tilt of a break)."""
    angle = math.radians(angle_deg)
    cosine, sine = math.cos(angle), math.sin(angle)
    if axis == "x":
        return np.array([[1.0, 0.0, 0.0], [0.0, cosine, -sine], [0.0, sine, cosine]])
    return np.array([[cosine, 0.0, sine], [0.0, 1.0, 0.0], [-sine, 0.0, cosine]])


def _reflection(normal: np.ndarray) -> np.ndarray:
    """The reflection in a plane with this unit normal."""
    return np.eye(3) - 2.0 * np.outer(normal, normal)


@dataclass
class GalvoBeams:
    """The beam angles of a galvo's scan.

    Attributes
    ----------
    angles_deg : list of float
        Each tilt's beam angle to the axis, signed as it rises or falls (``BeamField``), in
        the order of ``GalvoScan.tilts_deg``.
    turn_deg : float
        The most any beam's direction is off the scan's own axis (``across``), about the
        optical axis.
    across : str
        "y" if the scan leaves the mirror mostly in y (path axes), "x" if mostly in x. Beams
        are put in y either way, so a scan in x is also turned by 90 degrees.
    """

    angles_deg: list[float]
    turn_deg: float
    across: str


def galvo_beams(galvo: ZmxGalvo, scan: GalvoScan) -> GalvoBeams:
    """The beam angle of each tilt: its angle to the axis, signed by the side it leaves to."""
    directions = [beam_direction(galvo, scan.axis, tilt) for tilt in scan.tilts_deg]
    # The scan's own direction across the axis, from its widest angle: y or x.
    widest = max(directions, key=lambda direction: math.hypot(direction[0], direction[1]))
    across_index = 1 if abs(widest[1]) >= abs(widest[0]) else 0
    angles, turn = [], 0.0
    for direction in directions:
        sideways = math.hypot(direction[0], direction[1])
        sign = 1.0 if direction[across_index] >= 0.0 else -1.0
        angles.append(round(sign * math.degrees(math.atan2(sideways, direction[2])), ANGLE_DIGITS))
        if sideways > 0.0:
            # The angle between the beam's sideways direction and the scan's axis (+ or -).
            other = direction[1 - across_index]
            off_axis = math.degrees(math.atan2(abs(other), abs(direction[across_index])))
            turn = max(turn, off_axis)
    return GalvoBeams(angles, turn, "y" if across_index == 1 else "x")


def galvo_fields(
    imported: ImportedFields,
    beams: GalvoBeams,
    scan: GalvoScan,
    mirror_z: float,
    source_z: float,
    notes: list[str],
    not_symmetric: str = "",
) -> tuple[ImportedFields, int]:
    """The fields of a galvo's scan, in place of the file's single on-axis beam.

    Each angle (once, from the lowest) is a beam at the primary wavelength of the file's own
    beam, with the file's diameter, centred on the axis at the mirror: at the source plane,
    ``mirror_z - source_z`` in front, it is offset to meet it there. Other wavelengths stay
    as the file's other fields (on axis, which is the galvo at rest). The source plane does
    not keep its gap to the first lens, so moving the lenses does not move the pivot.
    ``not_symmetric`` names what after the mirror is not round about the axis (e.g. "another
    fold mirror"), for the note; "" if nothing is.

    Returns
    -------
    tuple of (ImportedFields, int)
        The fields, and the index of the field of the saved tilt (to select).

    Raises
    ------
    ZmxImportError
        If the file's own fields are not all on axis: the beam must meet the mirror on axis
        for it to pivot there.
    """
    primary = imported.fields[0]
    assert isinstance(primary, BeamField)  # zmx_unfold refuses a galvo with a finite object
    if any(isinstance(light, BeamField) and light.angle_deg != 0.0 for light in imported.fields):
        raise ZmxImportError(
            "The file has a scanning mirror and fields off the axis. RayCrafter imports a "
            "scanning mirror only with one field on the axis, the beam it turns."
        )
    distance_mm = mirror_z - source_z
    angles = sorted(set(beams.angles_deg))
    scan_fields = [
        BeamField(
            diameter_mm=primary.diameter_mm,
            angle_deg=angle,
            vergence_dioptres=primary.vergence_dioptres,
            offset_mm=-distance_mm * math.tan(math.radians(angle)),
            wavelength_nm=primary.wavelength_nm,
        )
        for angle in angles
    ]
    # The saved tilt is that of the active configuration; the nearest, if a file disagrees.
    saved_index = min(
        range(len(scan.tilts_deg)),
        key=lambda index: abs(scan.tilts_deg[index] - scan.saved_tilt_deg),
    )
    saved_angle = beams.angles_deg[saved_index]
    others = list(imported.fields[1:])
    notes += scan.notes
    if beams.across == "x" or beams.turn_deg > TURN_TOLERANCE_DEG:
        if beams.across == "x":
            turned = (
                "the scan runs in x, but RayCrafter beams tilt in y: each beam keeps its angle "
                "to the axis and was turned into y, by 90 degrees give or take up to "
                f"{beams.turn_deg:.2f}"
            )
        else:
            turned = (
                "each beam also leaves a little sideways (in x), up to "
                f"{beams.turn_deg:.2f} degrees about the axis, as the mirror turns about an axis "
                "across its tilt; RayCrafter beams tilt in y only, so each keeps its angle to the "
                "axis but was turned into y"
            )
        if not_symmetric:
            consequence = (
                f"But {not_symmetric} after the mirror is not round about the axis, so results "
                "for the turned beams are approximate."
            )
        else:
            consequence = (
                "With round lenses after the mirror, spots, MTF and wavefronts are the same, "
                "turned about the axis; image positions (distortion, the bow of the scan line) "
                "are not."
            )
        notes.append(
            f"The scanning mirror's beams pivot at the middle of its face; {turned}. {consequence}"
        )
    widest_deg = max(abs(angle) for angle in angles)
    if widest_deg > 0.0:
        # Rays fill the beam's diameter in the source plane (``ray_launch.launch_beam``), so a
        # tilted beam is narrower across itself in y; the mirror's real beam stays round.
        narrower_percent = 100.0 * (1.0 - math.cos(math.radians(widest_deg)))
        notes.append(
            f"Each beam is {primary.diameter_mm:g} mm wide in the source plane, so a tilted one "
            f"is a little narrower across itself in y than the mirror's round beam (up to "
            f"{narrower_percent:.1f}% here): its spot and wavefront error come out slightly "
            "smaller."
        )
    notes.append(
        "The scanning mirror is drawn and clips the beams at rest, not turned to each angle."
    )
    fields = scan_fields + others
    return (
        ImportedFields(fields, source_z, ColourRule.ANGLE, source_gap_locked=False),
        angles.index(saved_angle),
    )
