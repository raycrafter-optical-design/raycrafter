"""The bench's fields and stop, from the file's aperture, object, stop, fields and wavelengths.

Fields: Zemax gives all fields one entrance pupil and object, and pairs every field angle
with every wavelength. Fields given as image heights are turned into angles. Each field
angle becomes a RayCrafter field at the primary wavelength, and each other wavelength an on-
axis field. When there are several angles, the fields are coloured by angle, as Zemax does.
A file whose object is at a finite distance has object points instead (``zmx_import_object``).
When the stop is in air in front of the first lens (a scan mirror, say), the source plane,
where the beams are defined, is put at the stop: each beam's chief ray passes through its
centre, so it reaches the first lens off axis. Otherwise the source plane is at the first
lens and the beams are centred on it, as RayCrafter's own fields are. Either way the gap
from the source plane is locked, so moving the first lens carries the beams with it. The
beams are collimated, or converge to the file's virtual object (a negative object distance).

Stop: where the file's stop is a surface of a lens, that lens is the aperture stop (and the
surface its own stop, if it is not the front one). A stop in air behind the front of the
first lens becomes an aperture that is the stop (``stop_in_air``). The fields fill the stop
only where the file's aperture is the stop's size (FLOA); with an entrance pupil diameter the
beam is the pupil. A stop in front of the first lens is not made an element.

Apodization: Zemax's Gaussian pupil apodization makes the beams Gaussian, where the edge of
their profile is the file's pupil (``apply_apodization``). Optiland does not read it.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np

from raycrafter.core.analysis import trace_spot
from raycrafter.core.beam_profile import FILL_FACTOR_RANGE, set_beam_profile, set_fill_factor
from raycrafter.core.materials import AIR
from raycrafter.core.state import (
    AnyField,
    BeamField,
    BeamProfile,
    ColourRule,
    OpticalState,
    PlacedAperture,
)
from raycrafter.core.stop import filled_stop
from raycrafter.core.zmx_import_apertures import RayExtent
from raycrafter.core.zmx_import_object import (
    ImportedFields,
    has_finite_object,
    object_points_from_optic,
)
from raycrafter.core.zmx_import_surfaces import (
    FIRST_SURFACE_Z,
    SurfaceExtras,
    SurfaceGrouping,
    surface_z_values,
)

DEFAULT_BEAM_DIAMETER_MM = 10.0  # used when the file's aperture is not an entrance pupil
STOP_MARGIN_MM = 1e-4  # a stop sized to the file's rays is at least this much wider than they
# Zemax's types of system apodization, the second number of GFAC.
NO_APODIZATION = 0
GAUSSIAN_APODIZATION = 1


def mark_stop(optic, grouping: SurfaceGrouping, notes: list[str], file_numbers: list[int]) -> bool:
    """Make the lens that holds the file's stop the aperture stop; True if the fields fill it.

    The stop is a surface of a lens (a design's own stop, if it is not the lens's front
    surface). The fields fill it only where the file's aperture is the stop's size (Zemax's
    "float by stop size"): there the stop sets the beam, as in RayCrafter. With an entrance
    pupil diameter the stop may be wider than the beam, so it is marked but not filled.

    A stop in air is not on any lens (see ``stop_in_air``).
    """
    stop_number = int(optic.surfaces.stop_index)
    for lens, numbers in zip(grouping.lenses, grouping.lens_surface_numbers):
        if stop_number not in numbers:
            continue
        lens.is_stop = True
        position = numbers.index(stop_number)
        if position > 0 and not lens.is_paraxial:
            # The file's surfaces run front to back; a flipped catalogue lens is stored the other way.
            stored = len(lens.surfaces) - 1 - position if lens.flipped else position
            lens.surfaces[stored] = replace(lens.surfaces[stored], is_own_stop=True)
        return _is_floating_stop(optic)
    return False


def _is_floating_stop(optic) -> bool:
    """True if the file's aperture is the stop's size (Zemax's "float by stop size")."""
    return optic.aperture is not None and optic.aperture.ap_type == "float_by_stop_size"


@dataclass
class AirStop:
    """The file's stop on a surface in air, made an aperture.

    ``surface_number`` is its number in what Optiland read, ``file_number`` in the file.
    """

    aperture: PlacedAperture
    surface_number: int
    file_number: int
    size_source: str  # where the diameter came from, for the user
    fields_fill_it: bool


def stop_in_air(
    optic,
    grouping: SurfaceGrouping,
    surface_extras: list[SurfaceExtras],
    ray_extent: RayExtent | None,
    notes: list[str],
    file_numbers: list[int],
) -> AirStop | None:
    """The file's stop as an aperture, if it is in air behind the front of the first lens.

    In front of the first lens a stop is instead where the source plane goes (see
    ``fields_from_optic``). The aperture's diameter is that of a round aperture the file
    puts there; else, for a floating stop, its size, which the fields then fill; else the
    drawn semi-diameter (DIAM) or the reach of the file's rays, whichever is larger, rounded
    up so that nothing is blocked that Zemax lets through. With none of these, no aperture
    is made and the user is told.
    """
    number = int(optic.surfaces.stop_index)
    on_a_lens = any(number in numbers for numbers in grouping.lens_surface_numbers)
    if on_a_lens or not grouping.lenses or number <= grouping.lens_surface_numbers[0][0]:
        return None
    file_number = file_numbers[number]
    own = next(
        (air for air in grouping.air_apertures if air.surface_number == number and air.aperture),
        None,
    )
    face = next((face for face in grouping.medium_faces if face.surface_number == number), None)
    if own is not None and own.aperture is not None:
        grouping.air_apertures.remove(own)  # it is imported after all
        diameter_mm = 2.0 * own.aperture.semi_aperture_mm
        source = "the file's aperture there"
        if own.aperture.square_half_widths_mm is not None:
            source = f"the circle inside {own.aperture.describe()}"
    elif face is not None and face.aperture is not None:
        diameter_mm = 2.0 * face.aperture.semi_aperture_mm
        source = "the file's aperture there"
    elif _is_floating_stop(optic):
        diameter_mm = float(optic.aperture.value)
        source = "the stop's size in the file"
    else:
        radius_mm = surface_extras[number].semi_diameter_mm or 0.0
        if ray_extent is not None:
            radius_mm = max(radius_mm, float(ray_extent.radius[number]))
        diameter_mm = math.ceil((2.0 * radius_mm + STOP_MARGIN_MM) * 100.0) / 100.0
        source = (
            "the file sets no aperture there, so this is its semi-diameter, rounded up to "
            "block none of the file's rays; a wider beam would be clipped here"
        )
        if radius_mm <= 0.0:
            diameter_mm = 0.0
    if not diameter_mm > 0.0:
        notes.append(
            f"The stop (surface {file_number}) is in air and the file gives it no size, so no "
            "element was made the aperture stop."
        )
        return None
    if face is not None:
        grouping.medium_faces.remove(face)  # the stop is the aperture that holds the medium
    z = surface_z_values(optic.surfaces.surfaces)[number]
    medium = AIR if face is None else face.medium
    aperture = PlacedAperture(z=z, diameter_mm=diameter_mm, is_stop=True, medium_after=medium)
    return AirStop(aperture, number, file_number, source, _is_floating_stop(optic))


def settle_stop_in_air(state: OpticalState, air_stop: AirStop, notes: list[str]) -> None:
    """Keep the stop's aperture only if it suits the imported beams, and tell the user.

    With an entrance pupil diameter the beams are centred on the first lens, not aimed
    through a stop behind it, so tilted ones may miss an aperture that in Zemax they would
    pass. It is then left out.
    """
    aperture = air_stop.aperture
    in_what = "air" if aperture.medium_after == AIR else "a medium"
    where = f"The stop (surface {air_stop.file_number}) is in {in_what}"
    if not air_stop.fields_fill_it and _blocks_the_fields(state, aperture):
        state.elements.remove(aperture)
        notes.append(
            f"{where}. It was not made an aperture, as it would block rays of these beams, "
            "which are not aimed through it."
        )
        return
    notes.append(
        f"{where} and was imported as an aperture, the stop, {aperture.diameter_mm:g} mm "
        f"across ({air_stop.size_source})."
    )


def _blocks_the_fields(state: OpticalState, aperture: PlacedAperture) -> bool:
    """True if fewer rays of some field get through with this aperture than without it."""
    without = replace(state, elements=[each for each in state.elements if each is not aperture])
    return any(
        trace_spot(state, light).pattern_rays_through
        < trace_spot(without, light).pattern_rays_through
        for light in state.fields
    )


def apply_apodization(text: str, optic, state: OpticalState, notes: list[str]) -> None:
    """Make the beams Gaussian if the file has Zemax's Gaussian pupil apodization.

    The line is ``GFAC G type``. Zemax's amplitude across the pupil is exp(-G rho^2), so a fill
    factor F = 1 / sqrt(G) gives the same light (``beam_profile``). RayCrafter cuts its profile
    at the beam's own width, or at the stop the fields fill, so it is the file's only where that
    edge is the file's pupil: the beams are as wide as an entrance pupil diameter, or fill the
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
    fill_factor = 1.0 / math.sqrt(factor) if factor > 0.0 else math.nan
    pupil_is_diameter = optic.aperture is not None and optic.aperture.ap_type == "EPD"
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
) -> ImportedFields:
    """RayCrafter fields from the file's aperture, object, stop, field angles and wavelengths.

    A finite object gives object points (``object_points_from_optic``). Otherwise each beam
    is described at the source plane (see ``BeamField``), which is put at the stop
    if the stop is in air in front of the first lens, and otherwise at the first lens:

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

    Returns
    -------
    ImportedFields
        The fields, the z (mm) of the source plane on the bench, and what goes with them.
    """
    if has_finite_object(optic):
        return object_points_from_optic(
            optic, first_lens_surface, notes, file_numbers, fields_fill_stop, source_medium
        )
    surfaces = optic.surfaces.surfaces
    object_distance_mm = float(surfaces[0].thickness)
    object_z = FIRST_SURFACE_Z - object_distance_mm  # -inf for an object at infinity
    stop_number = int(optic.surfaces.stop_index)
    stop_z = FIRST_SURFACE_Z + sum(float(surface.thickness) for surface in surfaces[1:stop_number])
    stop_is_in_front = first_lens_surface is not None and stop_number < first_lens_surface
    source_z = stop_z if stop_is_in_front else first_lens_z
    aperture = optic.aperture
    if aperture is not None and aperture.ap_type == "EPD":
        diameter_mm = float(aperture.value)
    else:
        diameter_mm = DEFAULT_BEAM_DIAMETER_MM
        notes.append(
            f"The file's aperture is not an entrance pupil diameter; the beam was set to "
            f"{DEFAULT_BEAM_DIAMETER_MM:g} mm."
        )

    object_to_source_mm = source_z - object_z
    if np.isinf(object_to_source_mm) or object_to_source_mm == 0.0:
        vergence = 0.0
    else:
        vergence = -1000.0 / object_to_source_mm

    angles = _field_angles_deg(optic, notes)
    if any(float(field_point.x) != 0.0 for field_point in optic.fields.fields):
        notes.append("Field x coordinates were dropped: RayCrafter beams tilt in y only.")
    angles = list(dict.fromkeys(angles))  # each angle once, in the file's order
    if (
        first_lens_surface is not None
        and stop_number > first_lens_surface
        and any(angles)
        and not fields_fill_stop
    ):
        notes.append(
            f"The stop (surface {file_numbers[stop_number]}) is not in front of the first lens, so each "
            "beam was centred on the first lens rather than aimed through the stop."
        )

    def beam(angle_deg: float, wavelength_um: float) -> BeamField:
        return BeamField(
            diameter_mm=diameter_mm,
            angle_deg=angle_deg,
            vergence_dioptres=vergence,
            offset_mm=0.0,
            wavelength_nm=round(wavelength_um * 1000.0, 3),
        )

    wavelengths_um = [float(wavelength.value) for wavelength in optic.wavelengths.wavelengths]
    primary_um = float(optic.wavelengths.primary_wavelength.value)
    fields: list[AnyField] = [beam(angle, primary_um) for angle in angles]
    fields += [beam(0.0, wavelength) for wavelength in wavelengths_um if wavelength != primary_um]
    if len(angles) > 1 and len(wavelengths_um) > 1:
        notes.append(
            "Each field angle was loaded at the primary wavelength, and each other wavelength "
            "as an on-axis field."
        )
    # Several angles are told apart by colour; with one, the wavelengths are.
    several_angles = len({beam.angle_deg for beam in fields if isinstance(beam, BeamField)}) > 1
    return ImportedFields(
        fields,
        source_z,
        ColourRule.ANGLE if several_angles else ColourRule.WAVELENGTH,
    )
