"""A flat plate tilted by SCBD in collimated light, imported untilted (#206).

Zemax can tilt one surface on its own (``SCBD``: the tilt/decentre tabs of a surface). A flat
glass plate tilted that way, with its second face tilting back, is common as a dichroic or
filter in collimated light. RayCrafter has one straight axis, so such a plate is imported
untilted. That is equivalent when the light on it is collimated: a plane wave crosses a tilted
plane-parallel plate unchanged except for a sideways shift of the beam (and a path length).
The unequal parts are the shift, which RayCrafter does not make, and the aberration a tilted
plate adds to light that is not collimated (astigmatism, to third order). So the plate is
accepted only where the astigmatism it would add is negligible, which is checked by tracing
(``plate_problem``), and the user is told.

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

import numpy as np

if TYPE_CHECKING:
    from raycrafter.core.state import OpticalState
    from raycrafter.core.zmx_unfold import _Surface

ZERO_TOLERANCE = 1e-9  # tilts, decentres and thicknesses this small count as zero
MAX_ASTIGMATISM_WAVES = 0.01  # a tilted plate in light with more astigmatism than this is refused
MAX_INCIDENCE_DEG = 80.0  # steeper than this, the third-order formula is not to be trusted
RAY_RINGS = 6  # hexapolar rings of the rays traced to find how collimated the light is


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
    """

    front_number: int
    back_number: int
    axis: str
    tilt_deg: float
    decentre_mm: float
    thickness_mm: float
    comment: str = ""
    mirrors_passed: int = 0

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

    The exact pattern is required: a flat standard front face in glass, in air, with
    "before surface" SCBD that tilts it about x or about y (decentring it only in that tilt's
    plane); a flat standard back face with air behind it, whose "after surface" SCBD tilts it
    back by exactly that tilt, with no decentre; no other SCBD on either. Anything else gives
    None (and the caller refuses the tilt as before).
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
    flat_in_air = (
        _is_flat_standard(front)
        and _is_flat_standard(back)
        and front.glass is not None
        and back.glass is None
        and not back.is_mirror
        and surfaces[index - 1].glass is None
        and abs(front.thickness_mm) > ZERO_TOLERANCE
    )
    if not flat_in_air:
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


def take_off_tilt_lines(surfaces: list[_Surface], index: int) -> None:
    """Delete the SCBD lines of the plate's two faces (so that nothing reads them as a tilt)."""
    for surface in surfaces[index : index + 2]:
        surface.lines = [
            line for line in surface.lines if not (line.split() and line.split()[0] == "SCBD")
        ]


# ------------------------------------------------------------------------------- the physics


def plate_shift_mm(thickness_mm: float, tilt_deg: float, index: float) -> float:
    """How far a tilted plate shifts a ray sideways (mm): t sin(i) (1 - cos(i) / sqrt(n^2 - sin^2(i)))."""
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


def plate_problem(
    state: OpticalState,
    plates: list[ZmxTiltedPlate],
    plate_z_mm: list[float],
    plate_indices: list[float],
    notes: list[str],
) -> str | None:
    """Why the plates cannot be imported untilted, or None (and notes for the user).

    Each field of the bench is traced, with a hexapolar pattern across its beam, to the place
    of each plate; there the marginal rays' angle to the chief ray gives the astigmatism the
    tilted plate would add (``astigmatism_waves``), at the largest incidence the chief ray
    can have (the plate's tilt plus the chief ray's angle to the axis, added as if in the
    same plane). The plate is refused if that is over ``MAX_ASTIGMATISM_WAVES`` for any field.

    Parameters
    ----------
    state : OpticalState
        The imported bench (the plates are not in it).
    plates : list of ZmxTiltedPlate
        The plates found.
    plate_z_mm : list of float
        z (mm) on the bench of each plate's front face.
    plate_indices : list of float
        The index of each plate's glass at the primary wavelength.
    notes : list of str
        A note is appended for each plate imported.
    """
    from raycrafter.core.optic_builder import build_optic
    from raycrafter.core.ray_launch import _local_z, launch_fields, pupil_points, trace_rays

    optic = build_optic(state)
    pupil_x, pupil_y = pupil_points("hexapolar", RAY_RINGS)
    bundles = []
    for light, rays in zip(
        state.fields, launch_fields(state, state.fields, optic, pupil_x, pupil_y)
    ):
        trace_rays(optic, rays)
        local_z_mm = [_local_z(state, optic, z_mm) for z_mm in plate_z_mm]
        bundles.append((light, _directions_before(optic, local_z_mm)))
    for position, (plate, index) in enumerate(zip(plates, plate_indices)):
        worst_waves, worst_angle_deg, worst_incidence_deg = 0.0, 0.0, abs(plate.tilt_deg)
        for light, directions in bundles:
            chief, rays = directions[position]
            if chief is None:
                continue
            marginal = float(np.max(np.arccos(np.clip(rays @ chief, -1.0, 1.0))))
            chief_angle_deg = math.degrees(math.acos(min(1.0, abs(float(chief[2])))))
            incidence_deg = abs(plate.tilt_deg) + chief_angle_deg
            if incidence_deg > MAX_INCIDENCE_DEG:
                return (
                    f"{plate.name}: a tilted plate, but a beam meets it at {incidence_deg:.0f} "
                    "degrees to its normal, too steep to check."
                )
            waves = astigmatism_waves(plate, index, incidence_deg, marginal, light.wavelength_nm)
            if waves > worst_waves:
                worst_waves, worst_angle_deg = waves, math.degrees(marginal)
                worst_incidence_deg = incidence_deg
        if worst_waves > MAX_ASTIGMATISM_WAVES:
            return (
                f"{plate.name}: a flat plate tilted by SCBD, but the light on it is not "
                f"collimated enough to leave it untilted: it would add {worst_waves:.3f} waves "
                f"of astigmatism (marginal rays {worst_angle_deg:.2f} degrees from the chief "
                f"ray), over the limit of {MAX_ASTIGMATISM_WAVES:g}."
            )
        notes.append(_plate_note(plate, index, worst_waves, worst_angle_deg, worst_incidence_deg))
    return None


def _directions_before(
    optic, plate_z_mm: list[float]
) -> list[tuple[np.ndarray | None, np.ndarray]]:
    """For each plate: the unit direction of the chief ray (the first ray) and of every ray
    that is alive, as the light leaves the last surface in front of the plate."""
    surfaces = optic.surfaces
    z = np.asarray(surfaces.z)[:, 0]
    found = []
    for plate_z in plate_z_mm:
        before = np.flatnonzero(z < plate_z - 1e-6)
        if len(before) == 0:
            found.append((None, np.zeros((0, 3))))
            continue
        surface = int(before[-1])
        directions = np.stack(
            [np.asarray(getattr(surfaces, name))[surface] for name in ("L", "M", "N")], axis=1
        )
        alive = np.asarray(surfaces.intensity)[surface] > 0.0
        found.append((directions[0], directions[alive]))
    return found


def _plate_note(
    plate: ZmxTiltedPlate, index: float, waves: float, marginal_deg: float, incidence_deg: float
) -> str:
    """What the user is told about a plate that was imported untilted."""
    tilt = f"{abs(plate.tilt_deg):g} degrees about {plate.axis}"
    if abs(plate.decentre_mm) > ZERO_TOLERANCE:
        tilt += f" and decentred {plate.decentre_mm:g} mm"
    shift = plate_shift_mm(plate.thickness_mm, plate.tilt_deg, index)
    text = (
        f"{plate.name}: a flat plate {plate.thickness_mm:g} mm thick, tilted {tilt} by SCBD "
        f"and tilted back. It was imported untilted: the light on it is collimated (marginal "
        f"rays within {marginal_deg:.3f} degrees of the chief ray), so a flat plate adds no "
        f"aberration (a tilted one would add at most {waves:.1e} waves of astigmatism, "
        f"at most {incidence_deg:.0f} degrees incidence) and only shifts each beam sideways by "
        f"{shift:.3f} mm, which RayCrafter does not model"
    )
    left_over = shift_left_over_mm(plate, index)
    if left_over is not None:
        text += (
            f"; the file's own axis leaves its beams {left_over:.2f} mm off the axis behind "
            "the plate, which is not modelled either"
        )
    return text + "."
