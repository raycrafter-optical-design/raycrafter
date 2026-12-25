"""The bench's fields and stop, from the file's aperture, object, stop, fields and wavelengths.

Fields: Zemax gives all fields one entrance pupil and object, and pairs every field angle
with every wavelength. Fields given as image heights are turned into angles (Optiland's chief
ray, then, where the fields fill a stop, solved again through the stop's centre:
``refine_image_height_angles``). Each field
angle becomes a RayCrafter field at the primary wavelength, and each other wavelength an on-
axis field. When there are several angles, the fields are coloured by angle, as Zemax does.
A file whose object is at a finite distance has object points instead (``zmx_import_object``).
When the stop is in air in front of the first lens, the source plane,
where the beams are defined, is put at the stop: each beam's chief ray passes through its
centre, so it reaches the first lens off axis. Otherwise the source plane is at the first
lens and the beams are centred on it, as RayCrafter's own fields are. Either way the gap
from the source plane is locked, so moving the first lens carries the beams with it. The
beams are collimated, or converge to the file's virtual object (a negative object distance).

Stop: see ``zmx_import_stop`` (which surface is the stop, and whether the fields fill it).

Apodization: Zemax's Gaussian pupil apodization makes the beams Gaussian, where the edge of
their profile is the file's pupil (``apply_apodization``). Optiland does not read it.
"""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np

from raycrafter.core.beam_profile import FILL_FACTOR_RANGE, set_beam_profile, set_fill_factor
from raycrafter.core.field_launch import (
    transmitted,
)
from raycrafter.core.fields import check_field_angle
from raycrafter.core.materials import AIR
from raycrafter.core.optic_builder import build_optic
from raycrafter.core.ray_launch import (
    launch_rays,
    trace_rays,
)
from raycrafter.core.state import (
    AnyField,
    BeamField,
    BeamProfile,
    ColourRule,
    OpticalState,
    VignettingFactors,
)
from raycrafter.core.stop import (
    STOP_FILL_RANGE,
    filled_stop,
    set_stop_fill_fraction,
    stop_index,
    stop_radius_mm,
    stop_z_mm,
)
from raycrafter.core.zmx_errors import ZmxImportError
from raycrafter.core.zmx_import_object import (
    ImportedFields,
    has_finite_object,
    object_points_from_optic,
)
from raycrafter.core.zmx_import_stop import (
    FRACTION_TOLERANCE,
    marginal_ray_radius_at_stop_mm,
    pupil_radius_words,
    ray_aiming_kind,
    stop_surface_is_curved,
)
from raycrafter.core.zmx_import_surfaces import (
    FIRST_SURFACE_Z,
    surface_z_values,
)

DEFAULT_BEAM_DIAMETER_MM = 10.0  # used when the file's aperture is not an entrance pupil
# Solving a field angle for an image height (``refine_image_height_angles``)
ANGLE_PROBE_DEG = 0.01  # the second point of the secant solve
ANGLE_SOLVE_ITERATIONS = 12
ANGLE_SOLVE_TOLERANCE_MM = 1e-7  # of the chief ray's height at the image
REPORTED_ANGLE_CHANGE_DEG = 1e-4  # a smaller change is not worth a note
# Zemax's types of system apodization, the second number of GFAC.
NO_APODIZATION = 0
GAUSSIAN_APODIZATION = 1


def apply_apodization(
    text: str,
    optic,
    state: OpticalState,
    notes: list[str],
    aimed_at_pupil: bool = False,
    pupil_over_stop: float = 1.0,
) -> None:
    """Make the beams Gaussian if the file has Zemax's Gaussian pupil apodization.

    The line is ``GFAC G type``. Zemax's amplitude across the pupil is exp(-G rho^2), so a fill
    factor F = 1 / sqrt(G) gives the same light (``beam_profile``). RayCrafter cuts its profile
    at the beam's own width, or at the stop the fields fill, so it is the file's only where that
    edge is the file's pupil: the beams are as wide as an entrance pupil diameter (or as the
    paraxial pupil, aimed at it or given its width for another kind of aperture), or fill the
    stop. What cannot be represented leaves the beams uniform, with a note.

    Parameters
    ----------
    text : str
        The file's text.
    optic : optiland.optic.Optic
        The file as Optiland reads it.
    state : OpticalState
        The imported bench, with its stop settled; its beam profile is set.
    notes : list of str
        Added to: what the user is told.
    aimed_at_pupil : bool
        True if the beams are the paraxial entrance pupil, aimed through it (``fields_from_optic``).
    pupil_over_stop : float
        How many times wider than the stop the fields fill the file's pupil is there
        (``set_fill_fraction_to_the_pupil``): the file's Gaussian is over the pupil, and
        RayCrafter's fill factor over the stop.
    """
    words = next((line.split() for line in text.splitlines() if line.startswith("GFAC ")), None)
    if words is None:
        return
    try:
        factor, kind = float(words[1]), int(words[2])
    except (IndexError, ValueError):
        notes.append(
            "The file's pupil apodization (GFAC) could not be read; the beams are uniform."
        )
        return
    if kind == NO_APODIZATION or (kind == GAUSSIAN_APODIZATION and factor == 0.0):
        return

    low, high = FILL_FACTOR_RANGE
    fill_factor = pupil_over_stop / math.sqrt(factor) if factor > 0.0 else math.nan
    pupil_is_diameter = (
        aimed_at_pupil
        or (optic.aperture is not None and optic.aperture.ap_type == "EPD")
        or _beams_are_the_paraxial_pupil(optic, state)
    )
    if kind != GAUSSIAN_APODIZATION:
        why = "it is not Gaussian, and RayCrafter's light is uniform or Gaussian"
    elif not low <= fill_factor <= high:
        why = (
            f"its Gaussian factor ({factor:g}) is outside what RayCrafter holds "
            f"({1.0 / high**2:g} to {1.0 / low**2:g})"
        )
    elif state.has_finite_object:
        why = "RayCrafter's object points are uniform"
    elif filled_stop(state) is None and not pupil_is_diameter:
        why = (
            "the imported beams neither have the width of the file's entrance pupil nor fill "
            "its stop, so their edge is not the pupil's"
        )
    else:
        set_beam_profile(state, BeamProfile.GAUSSIAN)
        set_fill_factor(state, fill_factor)
        notes.append(
            f"The file has Gaussian pupil apodization (factor {factor:g}): the beams are "
            f"Gaussian, with a fill factor of {fill_factor:.4g}."
        )
        return
    notes.append(
        f"The file's pupil apodization was left out, as {why}. The beams are uniform, so "
        "results differ from Zemax's."
    )


def _field_angles_deg(optic, notes: list[str]) -> list[float]:
    """The beam angle (degrees, towards y) of each of the file's fields, in the file's order.

    Fields given as image heights, paraxial or real, are turned into the angle at which
    Optiland's chief ray for that height leaves the object. Fields given in any other way
    are replaced by one on axis, and the user is told.
    """
    values = [float(field_point.y) for field_point in optic.fields.fields] or [0.0]
    definition = type(optic.fields.field_definition).__name__
    if definition == "AngleField":
        return values
    if "ImageHeight" in definition:
        angles = _chief_ray_angles_deg(optic, values)
        if angles is not None:
            converted = ", ".join(
                f"{height:g} mm is {angle:.3f} deg"
                for height, angle in dict(zip(values, angles)).items()
                if height != 0.0
            )
            if converted:
                notes.append(
                    f"The file gives its fields as image heights, which were turned into beam "
                    f"angles: {converted}."
                )
            return angles
    notes.append("The file's fields are not angles; one on-axis field was used instead.")
    return [0.0]


def _field_angles_x_deg(optic, count: int, notes: list[str]) -> list[float]:
    """The beam angle in x (degrees) of each of the file's ``count`` fields: Zemax's field x
    coordinates if the fields are angles, else 0 (with a note if the file has any)."""
    values = [float(field_point.x) for field_point in optic.fields.fields]
    if type(optic.fields.field_definition).__name__ == "AngleField" and len(values) == count:
        return values
    if any(values):
        notes.append("Field x coordinates were dropped: only fields given as angles keep their x.")
    return [0.0] * count


def _chief_ray_angles_deg(optic, heights_mm: list[float]) -> list[float] | None:
    """The angle at which the chief ray of each image height (y) leaves the object; None if
    Optiland cannot work one out."""
    max_field = float(optic.fields.max_field) or 1.0  # Optiland's fields are relative to it
    wavelength_um = float(optic.wavelengths.primary_wavelength.value)
    angles = []
    try:
        for height_mm in heights_mm:
            optic.trace_generic(0.0, height_mm / max_field, 0.0, 0.0, wavelength_um)
            direction_y = float(np.asarray(optic.surfaces.M)[0][0])  # leaving the object
            direction_z = float(np.asarray(optic.surfaces.N)[0][0])
            angles.append(round(float(np.degrees(np.arctan2(direction_y, direction_z))), 9))
    except Exception:  # Optiland cannot aim every system it can read
        return None
    return angles if np.isfinite(angles).all() else None


def fields_from_optic(
    optic,
    first_lens_z: float,
    first_lens_surface: int | None,
    notes: list[str],
    file_numbers: list[int],
    fields_fill_stop: bool = False,
    source_medium: str = AIR,
    aim_at_pupil: bool = False,
    vignetting: list[VignettingFactors] | None = None,
    real_aiming: bool = False,
    marked_source_surface: int | None = None,
) -> ImportedFields:
    """RayCrafter fields from the file's aperture, object, stop, field angles and wavelengths.

    A finite object gives object points (``object_points_from_optic``). Otherwise each beam
    is described at the source plane (see ``BeamField``), which is put at the stop if the stop
    is in air in front of the first lens, else at the first lens, unless RayCrafter marked a
    surface in front of them as the source plane (``marked_source_surface``):

    - the beam's width there is the entrance pupil diameter, and its vergence that of light
      from the object (none at infinity, converging to a virtual one);
    - at the stop the chief ray of every beam crosses the axis, so the offset is zero; the
      beam then meets the first lens off axis, as in Zemax.

    Parameters
    ----------
    optic : optiland.optic.Optic
        The system read from the file.
    first_lens_z : float
        z (mm) of the first lens's front vertex on the bench.
    first_lens_surface : int or None
        The file surface number of the first lens's front surface (None with no lenses).
    notes : list of str
        Notes for the user are appended here.
    file_numbers : list of int
        The file's number of each surface, for what the user is told.
    fields_fill_stop : bool
        True if the bench's fields fill the stop, which aims them through it wherever it is.
    source_medium : str
        What a finite object is in (``zmx_import_object``).
    aim_at_pupil : bool
        True to aim each beam as Zemax with ray aiming off does: its centre passes through the
        centre of the paraxial entrance pupil, so ``offset_mm`` is
        ``-(z_pupil - source_z) tan(angle)``. The beams are not narrower than the file's
        pupil and are round in the source plane (as the pupil is, at right angles to the axis).
        Each beam then also has its ``pivot_z_mm`` there (#224).
    vignetting : list of VignettingFactors, optional
        The file's vignetting factors (``file_vignetting_factors``), one for each of its fields,
        in its order. Each beam gets those of the file's field at its angles (the wavelengths
        on axis, those of the first field on axis), as Zemax's fields do (#222). Left out when
        there are not as many as fields.
    real_aiming : bool
        True if the file asks for real ray aiming: the NA of a finite object is then that of the
        real ray that reaches the stop's edge (#311).
    marked_source_surface : int or None
        The surface ``zmx_export`` marks as the source plane of beams that fill a stop, where
        the source plane goes (``used_source_plane_mark``: #548, #555), if any.

    Returns
    -------
    ImportedFields
        The fields, the z (mm) of the source plane on the bench, and what goes with them.
    """
    if has_finite_object(optic):
        return object_points_from_optic(
            optic,
            first_lens_surface,
            notes,
            file_numbers,
            fields_fill_stop,
            source_medium,
            real_aiming,
        )
    surfaces = optic.surfaces.surfaces
    object_distance_mm = float(surfaces[0].thickness)
    object_z = FIRST_SURFACE_Z - object_distance_mm  # -inf for an object at infinity
    stop_number = int(optic.surfaces.stop_index)
    stop_z = FIRST_SURFACE_Z + sum(float(surface.thickness) for surface in surfaces[1:stop_number])
    stop_is_in_front = first_lens_surface is not None and stop_number < first_lens_surface
    source_z = stop_z if stop_is_in_front else first_lens_z
    if marked_source_surface is not None:
        source_z = FIRST_SURFACE_Z + sum(
            float(surface.thickness) for surface in surfaces[1:marked_source_surface]
        )
    aperture = optic.aperture
    if aperture is not None and aperture.ap_type == "EPD":
        diameter_mm = float(aperture.value)
    else:
        diameter_mm = _paraxial_entrance_pupil_diameter_mm(optic)
        if diameter_mm > 0.0:
            notes.append(
                f"The file's aperture is not an entrance pupil diameter; the beam is its "
                f"paraxial entrance pupil, {diameter_mm:.4g} mm across."
            )
        else:
            diameter_mm = DEFAULT_BEAM_DIAMETER_MM
            notes.append(
                f"The file's aperture is not an entrance pupil diameter, and its pupil could not "
                f"be worked out; the beam was set to {DEFAULT_BEAM_DIAMETER_MM:g} mm."
            )
    pupil_z = None
    if aim_at_pupil:
        pupil_z = surface_z_values(surfaces)[1] + float(np.ravel(optic.paraxial.EPL())[0])

    object_to_source_mm = source_z - object_z
    if np.isinf(object_to_source_mm) or object_to_source_mm == 0.0:
        vergence = 0.0
    else:
        vergence = -1000.0 / object_to_source_mm

    angles = _field_angles_deg(optic, notes)
    for angle_deg in angles:
        try:
            check_field_angle(angle_deg)
        except ValueError as problem:
            raise ZmxImportError(f"The file has a field RayCrafter cannot use. {problem}") from None
    angles_x = _field_angles_x_deg(optic, len(angles), notes)
    for angle_x_deg in angles_x:
        try:
            check_field_angle(angle_x_deg)
        except ValueError as problem:
            raise ZmxImportError(f"The file has a field RayCrafter cannot use. {problem}") from None
    tilts = list(dict.fromkeys(zip(angles, angles_x)))  # each pair once, in the file's order
    factors_of_tilt: dict[tuple[float, float], VignettingFactors] = {}
    if vignetting is not None and len(vignetting) == len(angles):
        for tilt, factors in zip(zip(angles, angles_x), vignetting):
            factors_of_tilt.setdefault(tilt, factors)

    def beam(angle_deg: float, wavelength_um: float, angle_x_deg: float = 0.0) -> BeamField:
        offset_y = offset_x = 0.0
        if pupil_z is not None:
            offset_y = _offset_through_pupil_mm(pupil_z, source_z, angle_deg)
            offset_x = _offset_through_pupil_mm(pupil_z, source_z, angle_x_deg)
        return BeamField(
            diameter_mm=diameter_mm,
            angle_deg=angle_deg,
            angle_x_deg=angle_x_deg,
            vergence_dioptres=vergence,
            offset_mm=offset_y,
            offset_x_mm=offset_x,
            wavelength_nm=round(wavelength_um * 1000.0, 3),
            vignetting=factors_of_tilt.get((angle_deg, angle_x_deg), VignettingFactors()),
            pivot_z_mm=None if pupil_z is None else pupil_z,
        )

    wavelengths_um = [float(wavelength.value) for wavelength in optic.wavelengths.wavelengths]
    primary_um = float(optic.wavelengths.primary_wavelength.value)
    fields: list[AnyField] = [beam(angle, primary_um, angle_x) for angle, angle_x in tilts]
    fields += [beam(0.0, wavelength) for wavelength in wavelengths_um if wavelength != primary_um]
    if len(tilts) > 1 and len(wavelengths_um) > 1:
        notes.append(
            "Each field angle was loaded at the primary wavelength, and each other wavelength "
            "as an on-axis field."
        )
    # Several angles are told apart by colour; with one, the wavelengths are.
    several_angles = len(tilts) > 1
    return ImportedFields(
        fields,
        source_z,
        ColourRule.ANGLE if several_angles else ColourRule.WAVELENGTH,
    )


def refine_image_height_angles(optic, state: OpticalState, notes: list[str]) -> None:
    """Put the chief rays of fields given as real image heights on those heights (#204).

    ``_field_angles_deg`` takes Optiland's chief ray for each height, which goes through the
    centre of the paraxial entrance pupil. Where the fields fill a stop (real aiming) the chief
    ray goes through the stop's centre instead, which with a wide pupil aberration is a
    different ray: US005899585's field of 21.6 mm landed 5.9 um high, its angle 0.008 deg from
    Zemax's. Each angle is moved, by a secant solve on RayCrafter's own chief ray, until that
    ray lands on the file's height. Fields not given as real image heights, and beams that are
    not aimed through a stop (they go through the paraxial pupil's centre, as Optiland's do),
    are left as they are.
    """
    if not state.fields_fill_stop:
        return
    if type(optic.fields.field_definition).__name__ != "RealImageHeightField":
        return
    heights_mm = [float(field_point.y) for field_point in optic.fields.fields] or [0.0]
    old_angles = _chief_ray_angles_deg(optic, heights_mm)
    if old_angles is None:
        return
    new_optic = build_optic(state)
    moved = []
    for height_mm, old_angle in dict(zip(heights_mm, old_angles)).items():
        if height_mm == 0.0:
            continue
        new_angle = _angle_of_chief_ray_height(state, new_optic, old_angle, height_mm)
        if new_angle is None:
            continue
        for light in _beams_at_angle(state, old_angle):
            light.angle_deg = new_angle
        if abs(new_angle - old_angle) > REPORTED_ANGLE_CHANGE_DEG:
            moved.append(f"{height_mm:g} mm is {new_angle:.4f} deg (Optiland: {old_angle:.4f})")
    if moved:
        notes.append(
            "The chief rays of the fields given as image heights were aimed through the stop, as "
            "the file's real ray aiming does, so their angles differ from those above: "
            + ", ".join(moved)
            + "."
        )


def _beams_at_angle(state: OpticalState, angle_deg: float) -> list[BeamField]:
    """The bench's beams at this angle (to a billionth of a degree)."""
    return [
        light
        for light in state.fields
        if isinstance(light, BeamField) and math.isclose(light.angle_deg, angle_deg, abs_tol=1e-9)
    ]


def _angle_of_chief_ray_height(
    state: OpticalState, optic, start_angle_deg: float, height_mm: float
) -> float | None:
    """The beam angle (degrees) whose chief ray, aimed as the bench aims it, lands at
    ``height_mm`` on the image plane; None if it is blocked or the solve does not converge."""
    beams = _beams_at_angle(state, start_angle_deg)
    if not beams:
        return None

    def image_height(angle_deg: float) -> float:
        beam = replace(beams[0], angle_deg=angle_deg)
        rays = launch_rays(state, beam, optic, np.zeros(1), np.zeros(1))
        rays = trace_rays(optic, rays)
        return float(rays.y[0]) if transmitted(rays)[0] else float("nan")

    previous = start_angle_deg
    previous_height = image_height(previous)
    current = start_angle_deg + ANGLE_PROBE_DEG
    for _ in range(ANGLE_SOLVE_ITERATIONS):
        if not np.isfinite(previous_height):
            return None
        if abs(previous_height - height_mm) < ANGLE_SOLVE_TOLERANCE_MM:
            return round(float(previous), 9)
        current_height = image_height(current)
        if not np.isfinite(current_height) or current_height == previous_height:
            return None
        slope = (current_height - previous_height) / (current - previous)
        previous, previous_height = current, current_height
        current = current - (current_height - height_mm) / slope
    return None


def _beams_are_the_paraxial_pupil(optic, state: OpticalState) -> bool:
    """True if every beam is as wide as the file's paraxial entrance pupil, as
    ``fields_from_optic`` makes them for an aperture that is not an entrance pupil diameter
    (a floating stop in front of the first lens, as RayCrafter exports a filled stop there)."""
    pupil_mm = _paraxial_entrance_pupil_diameter_mm(optic)
    beams = [light for light in state.fields if isinstance(light, BeamField)]
    return (
        pupil_mm > 0.0
        and bool(beams)
        and all(math.isclose(beam.diameter_mm, pupil_mm, rel_tol=1e-9) for beam in beams)
    )


def _paraxial_entrance_pupil_diameter_mm(optic) -> float:
    """Diameter (mm) of the paraxial entrance pupil Optiland finds for the file's aperture;
    0 if it cannot say."""
    try:
        diameter_mm = float(np.ravel(optic.paraxial.EPD())[0])
    except Exception:  # Optiland cannot work out every aperture it can read
        return 0.0
    return diameter_mm if np.isfinite(diameter_mm) and diameter_mm > 0.0 else 0.0


def _offset_through_pupil_mm(pupil_z: float, source_z: float, angle_deg: float) -> float:
    """Offset (mm) at the source plane of a beam at ``angle_deg`` whose centre crosses the axis
    at ``pupil_z``: the beam rises tan(angle) per mm along z, so it starts that far below."""
    return round(-(pupil_z - source_z) * math.tan(math.radians(angle_deg)), 9) + 0.0


VIGNETTING_LINE_NAMES = ("VDXN", "VDYN", "VCXN", "VCYN", "VANN")
FIELD_LINE_NAMES = ("XFLN", "YFLN")


def file_vignetting_factors(text: str, field_count: int) -> list[VignettingFactors]:
    """The vignetting factors of the file's fields (VDXN, VDYN, VCXN, VCYN, VANN lines), one
    ``VignettingFactors`` for each of ``field_count`` fields, in the order Optiland has the
    fields (``_optiland_field_order``); empty if the file gives none that are not 0 (#222)."""
    columns: dict[str, list[float]] = {}
    for line in text.splitlines():
        words = line.split()
        if words and words[0] in (*VIGNETTING_LINE_NAMES, *FIELD_LINE_NAMES, "FTYP"):
            if words[0] in columns:
                continue
            try:
                columns[words[0]] = [float(word) for word in words[1:]]
            except ValueError:
                continue
    if not any(any(columns.get(name, [])) for name in VIGNETTING_LINE_NAMES):
        return []
    order = _optiland_field_order(columns, field_count)

    def column(name: str) -> list[float]:
        values = columns.get(name, [])
        return [values[number] if number < len(values) else 0.0 for number in order]

    return [
        VignettingFactors(
            decenter_x=dx, decenter_y=dy, compress_x=cx, compress_y=cy, angle_deg=angle
        )
        for dx, dy, cx, cy, angle in zip(
            column("VDXN"), column("VDYN"), column("VCXN"), column("VCYN"), column("VANN")
        )
    ]


def _optiland_field_order(columns: dict[str, list[float]], field_count: int) -> list[int]:
    """The place in the file of each field Optiland has read from it: its reader takes each
    (x, y) once and sorts the fields by y (0.7.0, ``finalize_fields``). ``columns`` are the
    numbers of the file's lines by name; the file's own order if they do not give
    ``field_count`` fields."""
    y_values = columns.get("YFLN", [])
    header = columns.get("FTYP", [])
    declared = int(header[2]) if len(header) > 2 else len(y_values)
    y_values = y_values[:declared]
    x_values = (columns.get("XFLN", []) + [0.0] * len(y_values))[: len(y_values)]
    first_place: dict[tuple[float, float], int] = {}
    for place, field_xy in enumerate(zip(x_values, y_values)):
        first_place.setdefault(field_xy, place)
    if len(first_place) != field_count:
        return list(range(field_count))
    return sorted(first_place.values(), key=lambda place: y_values[place])


def vignetting_factor_notes(text: str, state: OpticalState, field_count: int) -> list[str]:
    """What the user is told of Zemax's vignetting factors in the file (VDX, VDY, VCX, VCY,
    VAN: decentre, compression and tilt of each field's pupil window), if it has any (#222).

    Beams carry them (``BeamField.vignetting``) and the launch applies them, so the file's
    pupil windows are reproduced. A design they could not be given to (a finite object, a
    galvo's beams) is told they were left out.
    """
    if not file_vignetting_factors(text, field_count):
        return []
    applied = [
        light.vignetting
        for light in state.fields
        if isinstance(light, BeamField) and not light.vignetting.is_default
    ]
    if not applied:
        return [
            "The file has vignetting factors (VDX, VDY, VCX, VCY, VAN): Zemax takes each field's "
            "rays from a window of its pupil. RayCrafter does not read them for this design; its "
            "lens rims clip the beams instead, so off-axis spots and the fraction of light "
            "through may differ from Zemax's (#204)."
        ]
    note = (
        "The file has vignetting factors (VDX, VDY, VCX, VCY, VAN): each beam's rays are taken "
        "from the same window of the pupil as Zemax takes, and sweeps over the field angle "
        "interpolate them. RayCrafter otherwise finds the light itself, so they only matter "
        "where the file's window is narrower than its apertures."
    )
    if any(factors.angle_deg for factors in applied):
        note += (
            " The direction of the tilt VAN was not checked against Zemax, which has no file "
            "that uses it here."
        )
    return [note]


def set_fill_fraction_to_the_pupil(
    optic, state: OpticalState, notes: list[str], pupil_radius_mm: float | None = None
) -> float:
    """Where the fields fill a stop whose rim is wider than the file's pupil there, fill only
    the pupil: ``stop_fill_fraction`` = h / R (#204).

    h is ``pupil_radius_mm`` if given (the stop disc on an off-axis parabola,
    ``zmx_curved_mirror.stop_disc``, or a floated front stop's size,
    ``filled_front_stop_radius_mm``), else the on-axis real marginal ray's height at the stop
    for the file's aperture, or a floating stop's semi-diameter whatever its clear aperture
    (``marginal_ray_radius_at_stop_mm``, #557), which is the radius Zemax's real aiming
    fills; R is
    the radius of the stop RayCrafter has (a lens face's rim, or an aperture). With h at or
    above R (a pupil bigger than the rim) the fraction stays 1 and ``aiming_notes`` says the
    rim is the smaller. A fraction below the least RayCrafter holds is set to that.

    Returns
    -------
    float
        h / R where the pupil is the wider, for ``apply_apodization``; else 1.
    """
    index = stop_index(state)
    if pupil_radius_mm is None:
        pupil_radius_mm = marginal_ray_radius_at_stop_mm(optic)
    if not state.fields_fill_stop or index is None or pupil_radius_mm is None:
        return 1.0
    rim_radius_mm = stop_radius_mm(state.elements[index])
    if not pupil_radius_mm < rim_radius_mm * (1.0 - FRACTION_TOLERANCE):
        return max(pupil_radius_mm / rim_radius_mm, 1.0)
    least, _ = STOP_FILL_RANGE
    fraction = max(pupil_radius_mm / rim_radius_mm, least)
    set_stop_fill_fraction(state, fraction)
    clamped = " (the least it can be; the pupil is smaller)" if fraction == least else ""
    notes.append(
        f"The stop's rim ({rim_radius_mm:.4g} mm radius) is wider than the pupil the file's "
        f"aperture gives there ({pupil_radius_mm:.4g} mm, {pupil_radius_words(optic)}), so the "
        f"fields fill {fraction:.3f} of the stop{clamped}, as Zemax's aiming fills the pupil (#204)."
    )
    return 1.0


def _nothing_focuses_in_front_of_stop(state: OpticalState, index: int | None) -> bool:
    """True if the stop (element ``index``) is in front of every lens and curved mirror along
    the axis: it is then its own paraxial entrance pupil, and filling it is what any of Zemax's
    aiming does."""
    return index is not None and stop_z_mm(state.elements[index]) < state.first_lens_z()


def aiming_notes(
    text: str,
    optic,
    state: OpticalState,
    galvo: bool = False,
    aimed_at_pupil: bool = False,
) -> list[str]:
    """Notes on how the file's ray aiming (RAIM) and pupil size were carried over (#204).

    Six cases, by the file's aiming (``ray_aiming_kind``) and its stop:

    - real aiming and an interior stop: each field is launched to fill the stop
      (``OpticalState.fields_fill_stop``), which is Zemax's real aiming;
    - aiming off or paraxial (or no RAIM line) and an interior stop, an object at infinity:
      each beam has the file's entrance pupil diameter and is aimed at the centre of the paraxial
      entrance pupil (``aimed_at_pupil``), as Zemax does with aiming off. Zemax's paraxial
      aiming is approximated by that;
    - a finite object's stop in front of the first lens along the axis, which the file floats or
      sizes by an entrance pupil diameter (``_filled_stop_in_front``, #547, #554): filled; it is
      its own paraxial pupil, so any aiming gives the same rays, and only real aiming is
      mentioned;
    - beams' stop in front of the first lens behind RayCrafter's marked source plane, which the
      file floats (``used_source_plane_mark``, #555): filled, as the previous case;
    - a stop on the front of the first lens or curved mirror with real aiming: filled
      (``filled_front_stop_radius_mm``), to the file's stop size where the file floats it
      (#550, #556), or to the real marginal ray's height where it is curved and the aperture an
      entrance pupil diameter, an F/# or an object-space NA (#572), as real aiming;
    - a curved front stop with real aiming that is not filled (a pupil wider than the rim or
      under ``STOP_FILL_RANGE``'s least part of it, or one that cannot be worked out, as for an
      object-space NA with the object at infinity, #572): the beams are launched over the
      vertex plane, and the note says how Zemax's aiming differs (an off-axis parabola has a
      note of its own, #463);
    - any other stop at or in front of the first lens: the light is the file's pupil as it is.

    A stop whose file aims off or paraxially but could not be aimed at the pupil (a finite or
    virtual object, or a folded file) is filled and says so.

    Parameters
    ----------
    text : str
        The file's text.
    optic : optiland.optic.Optic
        The system as Optiland read the file (its aperture and stop).
    state : OpticalState
        The imported bench.
    galvo : bool
        True for a scanning mirror's file, whose beams pivot on the mirror: no aiming is carried
        over, and nothing is said.
    aimed_at_pupil : bool
        True if the beams were aimed at the paraxial entrance pupil.
    """
    kind = ray_aiming_kind(text)
    index = stop_index(state)
    if galvo:
        return []
    if aimed_at_pupil:
        what = "no ray aiming" if kind in ("off", None) else "paraxial ray aiming"
        notes = [
            f"The file has {what} and its stop is behind the front of the first lens, so, as in "
            "Zemax, each beam has the file's entrance pupil diameter and is aimed at the centre "
            "of the paraxial entrance pupil; it is not aimed to fill the stop, so off-axis beams "
            "may be vignetted or miss the stop's centre (#204)."
        ]
        if kind == "paraxial":
            notes.append(
                "Zemax's paraxial ray aiming is approximated by aiming at the paraxial entrance "
                "pupil, as with aiming off."
            )
        return notes
    if not state.fields_fill_stop:
        stop = None if index is None else state.elements[index]
        if kind == "real" and getattr(stop, "off_axis_deg", 0.0) != 0.0:
            # Zemax run of evaluation ``oap_MPD129_real_ray_aiming`` (#463): RAIM real on
            # Thorlabs' MPD129-G01 aims every chief ray at the stop surface's own origin, the
            # parent's vertex, off the mirror; 406 of 469 rays miss it on the axis, and the 1 deg
            # chief ray lands 25.4 mm off. That is not reproduced.
            return [
                "The file has Zemax's real ray aiming with its stop on an off-axis parabola. "
                "Zemax then aims each beam at the parent paraboloid's vertex, off the mirror, so "
                "most of the light misses the mirror there. RayCrafter does not reproduce that: "
                "the beams pivot on the mirror, where the light meets it."
            ]
        if kind == "real" and stop is not None and stop_surface_is_curved(stop):
            # Evaluation #235, US02158507-1: the aiming made 7e-4 of slope at 10 degrees, which
            # the note once said it did not (#572).
            return [
                "The file has Zemax's real ray aiming and its stop is the curved front of the "
                "first element, which is not filled here (its pupil is wider than the rim, a very "
                "small part of it, or could not be worked out). Zemax aims each ray at its place on "
                "that surface; RayCrafter launches the beams over the plane of its vertex, so the "
                "rays near the rim are off the stop surface by its sag and differ from Zemax's (#572)."
            ]
        if kind in ("paraxial", "real"):
            return [
                f"The file has Zemax's ray aiming on ({kind}), which makes no difference here: the "
                "stop is at the front, so the beams have the file's pupil as it is."
            ]
        return []
    notes = []
    if kind == "real":
        notes.append(
            "The file's real ray aiming is reproduced: each field is launched to fill the stop."
        )
    elif not _nothing_focuses_in_front_of_stop(state, index):  # else exactly Zemax's (#547)
        what = "no ray aiming" if kind in ("off", None) else "paraxial ray aiming"
        notes.append(
            f"The file has {what}, but its object is not at infinity or its file is folded, which "
            "RayCrafter cannot aim at the paraxial pupil: each field is launched to fill the "
            "stop, as with real aiming. Off-axis spots and vignetting may differ where the stop "
            "is far from the paraxial pupil (#204)."
        )
    pupil_radius_mm = marginal_ray_radius_at_stop_mm(optic)
    if pupil_radius_mm is not None and index is not None:
        rim_radius_mm = stop_radius_mm(state.elements[index])
        if rim_radius_mm < 0.95 * pupil_radius_mm:
            notes.append(
                f"The stop's rim ({rim_radius_mm:.4g} mm radius) is narrower than the pupil the "
                f"file's aperture gives there ({pupil_radius_mm:.4g} mm, {pupil_radius_words(optic)}), "
                "and in Zemax it blocks the rays outside it. RayCrafter launches only those "
                "inside: the light that gets through is the same, but the share of the beam that "
                "does, and the pupil coordinate of a ray fan, are of the stop (#204)."
            )
    return notes
