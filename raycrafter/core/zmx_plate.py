"""A flat tilted plate, imported tilted (#206, #151, #425).

Zemax tilts a flat glass plate (a dichroic or filter in collimated light) in one of two ways:
by the surface's own tilt (``SCBD``: the tilt/decentre tabs of a surface), the second face
tilting back (``read_tilted_plate``); or by a coordinate break in front of the plate and one
behind it that tilts back (``read_break_plate``). Both put the plate's faces and the axis
behind it in the same places. RayCrafter tilts the plate on the bench (``plate_tilt``, #425), about its
centre, and keeps the elements behind it centred on the axis, as the hardware does: Zemax
instead carries its axis through the plate's back face, sideways (``tilt_imported_plates``
says how far in its note). The plate shifts and aberrates the light as in Zemax.

Either side of the plate may be a medium instead of air (#525): the glass of the surface in front
(a coordinate break has none of its own: it stays in that surface's) and of the back face. Whether
such a glass is a medium or a lens cemented to the plate is settled when the surfaces are grouped
into lenses (``zmx_import_media.medium_if_one``): a plate that comes out as part of a lens is
refused, as only a plate on its own can be tilted.

The ``SCBD`` line (as Zemax writes it, checked against its prescription listing of the
TWINKLE excitation file): ``SCBD w 0 0 dx dy tx ty tz`` with ``w`` 1 for "before surface" and
2 for "after surface", then the decentre (mm) and tilts (degrees) of "Decenter, Tilt" order.
The two zeros are not known to mean anything and must be 0.

This module has no Qt code. The text part needs no Optiland.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Callable

    from raycrafter.core.state import OpticalState
    from raycrafter.core.zmx_unfold import _Surface

ZERO_TOLERANCE = 1e-9  # tilts, decentres and thicknesses this small count as zero
ZERO_TOLERANCE_MM = 1e-6  # a plate's front face is found on the bench this near its place
RECENTRING_TOLERANCE_MM = 1e-6  # a break behind a plate recentres the axis to within this


@dataclass
class ZmxTiltedPlate:
    """A flat plate that the file tilts by SCBD and tilts back.

    Attributes
    ----------
    front_number, back_number : int
        The file's numbers of the plate's two faces.
    axis : str
        "x" or "y": the axis the plate is tilted about.
    tilt_deg : float
        The tilt of the front face (signed, as in the file); the back face undoes it.
    decentre_mm : float
        The decentre of the front face, along y for a tilt about x and along x for a tilt about y.
    thickness_mm : float
        The plate's thickness along its normal (always positive).
    comment : str
        The front face's comment, or "".
    mirrors_passed : int
        How many fold mirrors the light passed before the plate.
    tilted_by : str
        How the file tilts it: "SCBD" or "coordinate breaks".
    recentred : bool
        Whether the break behind decentres the axis back onto the one in front of the plate, as
        RayCrafter writes a tilted plate (``zmx_plate_export``): the elements behind are then
        centred on the axis in the file too.
    along_axis_mm : float or None
        How far along the axis in front of the plate the file's axis goes on behind it, from
        the front vertex (mm); None for ``t cos(tilt)``, through the tilted back vertex.
    """

    front_number: int
    back_number: int
    axis: str
    tilt_deg: float
    decentre_mm: float
    thickness_mm: float
    comment: str = ""
    mirrors_passed: int = 0
    tilted_by: str = "SCBD"
    recentred: bool = False
    along_axis_mm: float | None = None

    @property
    def through_mm(self) -> float:
        """How far along the axis the file's axis goes on behind the plate (mm)."""
        if self.along_axis_mm is not None:
            return self.along_axis_mm
        return self.thickness_mm * math.cos(math.radians(self.tilt_deg))

    @property
    def name(self) -> str:
        """E.g. 'Surfaces 34 and 35 ("dichroic")'."""
        label = f' ("{self.comment}")' if self.comment else ""
        return f"Surfaces {self.front_number} and {self.back_number}{label}"


def _tilt_words(surface: _Surface) -> list[float] | None:
    """The eight numbers of a surface's SCBD line, or None if it has none or not eight."""
    words = surface.words("SCBD")
    if words is None or len(words) != 9:
        return None
    try:
        return [float(word) for word in words[1:]]
    except ValueError:
        return None


def has_tilt(surface: _Surface) -> bool:
    """True if the surface's SCBD line tilts or decentres it."""
    words = surface.words("SCBD")
    if words is None:
        return False
    try:
        return any(abs(float(word)) > ZERO_TOLERANCE for word in words[-5:])
    except ValueError:
        return True  # something odd there: let it be refused


def _is_flat_standard(surface: _Surface) -> bool:
    return (
        surface.kind == "STANDARD"
        and abs(surface.number_after("CURV")) <= ZERO_TOLERANCE
        and abs(surface.number_after("CONI")) <= ZERO_TOLERANCE
    )


def read_tilted_plate(
    surfaces: list[_Surface], index: int, mirrors_passed: int
) -> ZmxTiltedPlate | None:
    """The plate whose front face is ``surfaces[index]``, if the file's SCBD lines make one.

    The exact pattern is required: a flat standard front face in glass, with "before surface"
    SCBD that tilts it about x or about y (decentring it only in that tilt's plane); a flat
    standard back face, whose "after surface" SCBD tilts it back by exactly that tilt, with no
    decentre; no other SCBD on either. Anything else gives None (and the caller refuses the
    tilt as before).
    """
    if index == 0 or index + 1 >= len(surfaces):
        return None
    front, back = surfaces[index], surfaces[index + 1]
    before, after = _tilt_words(front), _tilt_words(back)
    if before is None or after is None:
        return None
    if before[:3] != [1.0, 0.0, 0.0] or after[:3] != [2.0, 0.0, 0.0]:
        return None
    decentre_x, decentre_y, tilt_x, tilt_y, tilt_z = before[3:]
    back_decentre_x, back_decentre_y, back_x, back_y, back_z = after[3:]
    tilts_about_x = abs(tilt_x) > ZERO_TOLERANCE
    if tilts_about_x == (abs(tilt_y) > ZERO_TOLERANCE) or abs(tilt_z) > ZERO_TOLERANCE:
        return None  # not about exactly one of x and y
    across_decentre = decentre_x if tilts_about_x else decentre_y
    if abs(across_decentre) > ZERO_TOLERANCE:
        return None
    leftovers = (back_decentre_x, back_decentre_y, back_x + tilt_x, back_y + tilt_y, back_z)
    if max(abs(value) for value in leftovers) > ZERO_TOLERANCE:
        return None
    flat_glass = (
        _is_flat_standard(front)
        and _is_flat_standard(back)
        and front.glass is not None
        and not back.is_mirror
        and abs(front.thickness_mm) > ZERO_TOLERANCE
    )
    if not flat_glass:
        return None
    return ZmxTiltedPlate(
        front_number=front.number,
        back_number=back.number,
        axis="x" if tilts_about_x else "y",
        tilt_deg=tilt_x if tilts_about_x else tilt_y,
        decentre_mm=decentre_y if tilts_about_x else decentre_x,
        thickness_mm=abs(front.thickness_mm),
        comment=front.comment,
        mirrors_passed=mirrors_passed,
    )


def read_break_plate(
    surfaces: list[_Surface],
    index: int,
    mirrors_passed: int,
    parm: Callable[[_Surface, int], float],
) -> ZmxTiltedPlate | None:
    """The plate tilted by the coordinate break ``surfaces[index]`` and one tilting back.

    The exact pattern is required: a break that tilts about x or about y (decentring only in
    that tilt's plane, decentre before tilt) with no thickness; a flat standard front face in
    glass; a flat standard back face with no thickness; a break that tilts back by exactly
    that tilt, with no decentre. None of them has its own SCBD. Anything else gives None (and
    the caller reads the break as a fold, or refuses it).
    The axis behind is then where an SCBD plate puts it, so the two are the same plate.

    Parameters
    ----------
    surfaces : list of _Surface
        The file's surfaces.
    index : int
        Position of the first break in ``surfaces``.
    mirrors_passed : int
        How many fold mirrors the light passed before the plate.
    parm : callable
        Reads a break's PARM line (``zmx_unfold._parm``).
    """
    if index == 0 or index + 3 >= len(surfaces):
        return None
    first, front, back, second = surfaces[index : index + 4]
    if first.kind != "COORDBRK" or second.kind != "COORDBRK":
        return None
    decentre_x, decentre_y, tilt_x, tilt_y, tilt_z = (parm(first, number) for number in range(1, 6))
    back_values = [parm(second, number) for number in range(1, 6)]
    tilts_about_x = abs(tilt_x) > ZERO_TOLERANCE
    if tilts_about_x == (abs(tilt_y) > ZERO_TOLERANCE) or abs(tilt_z) > ZERO_TOLERANCE:
        return None  # not about exactly one of x and y
    across_decentre = decentre_x if tilts_about_x else decentre_y
    along_decentre = decentre_y if tilts_about_x else decentre_x
    if abs(across_decentre) > ZERO_TOLERANCE:
        return None
    if abs(along_decentre) > ZERO_TOLERANCE and abs(parm(first, 6)) > ZERO_TOLERANCE:
        return None  # PARM 6 not 0: the decentre comes after the tilt
    leftovers = (back_values[2] + tilt_x, back_values[3] + tilt_y, back_values[4])
    if max(abs(value) for value in leftovers) > ZERO_TOLERANCE:
        return None
    # The break behind may decentre (before tilting back) only to bring the axis back onto the
    # one in front, as RayCrafter writes a plate (``zmx_plate_export``).
    recentred = max(abs(back_values[0]), abs(back_values[1])) > ZERO_TOLERANCE
    along_axis_mm = None
    if recentred:
        from raycrafter.core.plate_tilt import rotation_xy
        from raycrafter.core.zmx_plate_export import recentring_decentre_mm

        expected_x, expected_y, along_z_mm = recentring_decentre_mm(
            rotation_xy(tilt_x, tilt_y), front.thickness_mm
        )
        recentres = (
            abs(back_values[0] - expected_x) <= RECENTRING_TOLERANCE_MM
            and abs(back_values[1] - expected_y) <= RECENTRING_TOLERANCE_MM
            and abs(parm(second, 6)) <= ZERO_TOLERANCE
            and abs(along_decentre) <= ZERO_TOLERANCE
        )
        if not recentres:
            return None
        along_axis_mm = abs(along_z_mm)
    flat_glass = (
        _is_flat_standard(front)
        and _is_flat_standard(back)
        and front.glass is not None
        and not back.is_mirror
        and abs(front.thickness_mm) > ZERO_TOLERANCE
        and abs(first.thickness_mm) <= ZERO_TOLERANCE
        and abs(back.thickness_mm) <= ZERO_TOLERANCE
        and not has_tilt(front)
        and not has_tilt(back)
    )
    if not flat_glass:
        return None
    return ZmxTiltedPlate(
        front_number=front.number,
        back_number=back.number,
        axis="x" if tilts_about_x else "y",
        tilt_deg=tilt_x if tilts_about_x else tilt_y,
        decentre_mm=along_decentre,
        thickness_mm=abs(front.thickness_mm),
        comment=front.comment,
        mirrors_passed=mirrors_passed,
        tilted_by="coordinate breaks",
        recentred=recentred,
        along_axis_mm=along_axis_mm,
    )


def take_off_tilt_lines(surfaces: list[_Surface], index: int) -> None:
    """Delete the SCBD lines of the plate's two faces (so that nothing reads them as a tilt)."""
    for surface in surfaces[index : index + 2]:
        surface.lines = [
            line for line in surface.lines if not (line.split() and line.split()[0] == "SCBD")
        ]


# ------------------------------------------------------------------------------- the physics


def plate_shift_mm(thickness_mm: float, tilt_deg: float, index: float) -> float:
    """How far a tilted plate shifts a ray sideways (mm): t sin(i) (1 - cos(i) / sqrt(n^2 - sin^2(i))),
    with ``index`` n that of its glass over that of the medium it is in."""
    sine = math.sin(math.radians(abs(tilt_deg)))
    cosine = math.cos(math.radians(abs(tilt_deg)))
    return thickness_mm * sine * (1.0 - cosine / math.sqrt(index**2 - sine**2))


def shift_left_over_mm(plate: ZmxTiltedPlate, index: float) -> float | None:
    """How far the beam is from the axis after the plate, in Zemax's file (mm), or None.

    Tilting the plate about its front vertex moves the axis behind it by ``t sin(i)`` (Zemax
    carries the axis through the back vertex), while the ray is shifted by ``plate_shift_mm``
    the same way; the decentre of the front face moves the vertex off the incoming axis. All
    three are along the plane of the tilt. Checked against Zemax's own surface positions and
    chief ray for the TWINKLE excitation file (the beam leaves 0.78 mm off its axis). The signs
    are established only for light that has passed an even number of fold mirrors; None after an
    odd number.
    """
    if plate.recentred:
        return 0.0
    if plate.mirrors_passed % 2 == 1:
        return None
    sign = 1.0 if plate.tilt_deg > 0.0 else -1.0
    decentre_along_lean = plate.decentre_mm * sign * (1.0 if plate.axis == "x" else -1.0)
    shift = plate_shift_mm(plate.thickness_mm, plate.tilt_deg, index)
    vertex_offset = plate.thickness_mm * math.sin(math.radians(abs(plate.tilt_deg)))
    return abs(decentre_along_lean + shift - vertex_offset)


def astigmatism_waves(
    plate: ZmxTiltedPlate, index: float, incidence_deg: float, marginal_angle_rad: float, nm: float
) -> float:
    """RMS wavefront astigmatism (waves) a tilted plate adds to a beam, to third order.

    For light from a point, a plate of thickness t and index n at incidence i separates the
    tangential and sagittal foci by ``A = t (n^2 - 1) sin^2(i) / (n^3 cos^3(i'))`` along the
    ray (``sin i' = sin(i) / n``; from Coddington's equations for a flat surface, twice). A beam
    whose marginal rays make the angle ``u`` with its chief ray then has a wavefront
    ``W = (A u^2 / 2) rho^2 cos^2(phi)``, whose astigmatic part has the RMS ``A u^2 / (4 sqrt 6)``
    (the rest is defocus, which refocusing removes).
    """
    sine_incidence = math.sin(math.radians(incidence_deg))
    cos_refracted = math.sqrt(1.0 - (sine_incidence / index) ** 2)
    separation_mm = (
        plate.thickness_mm * (index**2 - 1.0) * sine_incidence**2 / (index**3 * cos_refracted**3)
    )
    rms_mm = separation_mm * marginal_angle_rad**2 / (4.0 * math.sqrt(6.0))
    return rms_mm / (nm * 1e-6)


def tilt_imported_plates(
    state: OpticalState,
    plates: list[ZmxTiltedPlate],
    plate_z_mm: list[float],
    plate_indices: list[tuple[float, float, float]],
    notes: list[str],
) -> str | None:
    """Tilt each plate on the imported bench as the file does (#425), or say why one cannot be.

    The plate turns about its centre and everything behind it stays on the axis, as in the
    hardware (``plate_tilt``). It is placed so that its faces lie in the file's planes, and
    the elements behind it (and the image) keep the file's distances along the axis from its
    back vertex.
    A note says what differs from the file: its axis behind the plate (``shift_left_over_mm``)
    and any decentre of the plate.

    Parameters
    ----------
    state : OpticalState
        The imported bench, the plates on it untilted.
    plates : list of ZmxTiltedPlate
        The plates found.
    plate_z_mm : list of float
        z (mm) on the bench of each plate's front face.
    plate_indices : list of tuple of float
        At the primary wavelength, the index of what is in front of each plate, of its glass and
        of what is behind it.
    notes : list of str
        A note is appended for each plate.
    """
    from raycrafter.core.plate_tilt import tilt_problem
    from raycrafter.core.state import PlacedLens

    # The last first, so that moving the elements behind one leaves those in front in place.
    for position in sorted(range(len(plates)), key=lambda each: plate_z_mm[each], reverse=True):
        plate = plates[position]
        found = [
            number
            for number, element in enumerate(state.elements)
            if isinstance(element, PlacedLens)
            and abs(element.z - plate_z_mm[position]) <= ZERO_TOLERANCE_MM
            and element.surface_count == 2  # not a stack of plates cemented to it
        ]
        if len(found) != 1:
            return (
                f"{plate.name}: a tilted plate with a glass beside it that RayCrafter does not "
                "read as a medium, so it is part of a lens; only a plate on its own can be tilted."
            )
        number = found[0]
        element = state.elements[number]
        assert isinstance(element, PlacedLens)
        # Behind an odd number of fold mirrors the bench runs the other way along z, which
        # turns a tilt about x or y the other way too.
        tilt_deg = -plate.tilt_deg if plate.mirrors_passed % 2 == 1 else plate.tilt_deg
        tilt_x_deg, tilt_y_deg = (tilt_deg, 0.0) if plate.axis == "x" else (0.0, tilt_deg)
        problem = tilt_problem(element, tilt_x_deg, tilt_y_deg)
        if problem:
            return f"{plate.name}: {problem}."
        element.tilt_x_deg, element.tilt_y_deg = tilt_x_deg, tilt_y_deg
        # Turned about its centre, the plate's faces cross the axis t / (2 cos i) either side
        # of it; Zemax turns it about the front vertex, so its front face crosses the axis there
        # and its back face t / cos i behind. Moving the plate back by t (1 / cos i - 1) / 2
        # puts both faces in Zemax's planes, so the light meets the same plate.
        cosine = math.cos(math.radians(plate.tilt_deg))
        element.z += plate.thickness_mm * (1.0 / cosine - 1.0) / 2.0
        # The file's axis goes on behind the plate ``through_mm`` from the front vertex (t cos i
        # through the tilted back vertex), not t: the elements behind come that much nearer.
        nearer_mm = plate.thickness_mm - plate.through_mm
        behind = state.elements[number + 1 :]
        gap_mm = (behind[0].z if behind else state.image_z) - element.back_z
        nearer_mm = min(nearer_mm, max(gap_mm, 0.0))
        for later in behind:
            later.z -= nearer_mm
        state.image_z -= nearer_mm
        if state.evaluation_z is not None and state.evaluation_z > element.back_z:
            state.evaluation_z -= nearer_mm
        notes.append(_plate_note(plate, *plate_indices[position]))
    return None


def _plate_note(
    plate: ZmxTiltedPlate, index_in_front: float, index_of_glass: float, index_behind: float
) -> str:
    """What the user is told about a plate that was imported tilted."""
    index = index_of_glass / index_in_front
    one_medium = abs(index_behind - index_in_front) <= ZERO_TOLERANCE
    if one_medium:
        shift_mm = plate_shift_mm(plate.thickness_mm, plate.tilt_deg, index)
        effect = f"shifting each beam sideways by {shift_mm:.3f} mm"
    else:
        effect = "turning each beam, as the media on its two sides differ"
    text = (
        f"{plate.name}: a flat plate {plate.thickness_mm:g} mm thick, tilted "
        f"{abs(plate.tilt_deg):g} degrees about {plate.axis} by {plate.tilted_by} and back, "
        f"is tilted on the bench too. It turns about its centre, {effect}, and the elements "
        "behind it stay centred on the axis, as in hardware"
    )
    left_over = shift_left_over_mm(plate, index) if one_medium else None
    if left_over is not None and left_over > ZERO_TOLERANCE_MM:
        text += (
            f"; the file carries its axis through the plate's back face, so there its beams "
            f"are {left_over:.2f} mm off the file's axis behind the plate"
        )
    if abs(plate.decentre_mm) > ZERO_TOLERANCE:
        text += f"; the plate's decentre of {plate.decentre_mm:g} mm is left out"
    return text + "."
