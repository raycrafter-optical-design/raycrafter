"""A finite object in a Zemax file, as RayCrafter object points (#65).

A file whose object surface is at a finite distance is a microscope-like system: each field
is a point of the object, and the aperture is the cone of light it sends out. RayCrafter has
this as ``ObjectPoint`` fields on a source plane that is the object plane. Everything here is
read from Optiland's own rays through the file's system, whatever the file's field type or
aperture type, so that Zemax's meanings of them are not rewritten here:

- The source plane is at the object, ``thickness`` of surface 0 in front of surface 1, and
  its gap to the first lens is not locked (the object stays put when the lenses move).
- Each point's height (x, y) is where Optiland's chief ray for that field starts on the object
  surface. This is the field itself for object heights, and what Zemax means by an angle or an
  image height for the other field types.
- The numerical aperture is sin(theta) of the on-axis marginal ray as it leaves the object (in
  air, n = 1): so it is right for an object-space NA, an entrance pupil
  diameter, an F/# or a floating stop alike.
- The object is in air. Optiland ignores a glass on the object surface, so a file that has one
  (an immersion object) is refused: its rays would be traced in air, and so would be wrong.
- Each point is at the primary wavelength, and each other wavelength is an on-axis point.

RayCrafter aims an object point's chief ray at the centre of the first lens, or through the
stop where the fields fill it (``OpticalState.fields_fill_stop``, set where the file's aperture
is the stop's size). Otherwise, with the file's stop elsewhere than on the front of the first
lens, the chief ray misses the stop's centre, as Zemax's does not; the importer measures by
how much and says so.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np

from raycrafter.core.state import AnyField, ColourRule, ObjectPoint
from raycrafter.core.zmx_import_surfaces import surface_z_values
from raycrafter.core.zmx_unfold import ZmxImportError

DEFAULT_NUMERICAL_APERTURE = 0.1  # used if Optiland cannot trace the file's marginal ray
MISSED_STOP_CENTRE_NOTE_MM = 0.01  # a chief ray this far from the lens centre is reported
SAME_INDEX_TOLERANCE = 1e-6  # a model glass this close to index 1 is air


@dataclass
class ImportedFields:
    """The fields read from a file, and what goes with them on the bench.

    Attributes
    ----------
    fields : list of AnyField
        Beams, or object points for a finite object.
    source_z : float
        z (mm) of the source plane.
    colour_rule : ColourRule
        Tells the fields apart by angle (or position), or by wavelength where there is no
        more than one angle (or position).
    source_gap_locked : bool
        Whether the source plane keeps its distance from the first lens: beams do, an object
        does not.
    """

    fields: list[AnyField]
    source_z: float
    colour_rule: ColourRule
    source_gap_locked: bool = True


def has_finite_object(optic) -> bool:
    """True if the file's object is a real one, in front of the first surface at a finite distance.

    An object at infinity gives collimated beams. A virtual object (a negative distance:
    light converging to a point behind the first surface) is no object that can be put on the
    bench; its light is a converging beam.
    """
    return 0.0 < float(optic.surfaces.surfaces[0].thickness) < np.inf


def object_points_from_optic(
    optic,
    first_lens_surface: int | None,
    notes: list[str],
    file_numbers: list[int],
    fields_fill_stop: bool,
    text: str,
) -> ImportedFields:
    """The object points of a file with a finite object (see the module docstring).

    Parameters
    ----------
    optic : optiland.optic.Optic
        The system read from the file.
    first_lens_surface : int or None
        The number (in what Optiland read) of the first lens's front surface, where the chief
        rays are aimed; None with no lens.
    notes : list of str
        Notes for the user are appended here.
    file_numbers : list of int
        The file's number of each surface, for what the user is told.
    fields_fill_stop : bool
        True if the bench's fields fill the stop, which aims the chief rays through its centre.
    text : str
        The text of the file that Optiland read, for what it does not read (the object's glass).

    Raises
    ------
    ZmxImportError
        If the object is in a glass.
    """
    _refuse_object_in_glass(text)
    primary_um = float(optic.wavelengths.primary_wavelength.value)
    numerical_aperture = _numerical_aperture(optic, notes)

    starts, misses_mm = _chief_ray_starts(optic, first_lens_surface, notes)
    if (
        misses_mm > MISSED_STOP_CENTRE_NOTE_MM
        and not fields_fill_stop
        and first_lens_surface is not None
    ):
        notes.append(
            f"The chief rays of an object point are aimed at the centre of the first lens (surface "
            f"{file_numbers[first_lens_surface]}), but in the file they cross it up to "
            f"{misses_mm:.3g} mm from the centre, as the stop is elsewhere (surface "
            f"{file_numbers[int(optic.surfaces.stop_index)]}) and the aperture is not its size."
        )

    def point(height_x_mm: float, height_y_mm: float, wavelength_um: float) -> ObjectPoint:
        return ObjectPoint(
            height_x_mm=round(height_x_mm, 9),
            height_y_mm=round(height_y_mm, 9),
            numerical_aperture=numerical_aperture,
            wavelength_nm=round(wavelength_um * 1000.0, 3),
        )

    wavelengths_um = [float(wavelength.value) for wavelength in optic.wavelengths.wavelengths]
    fields: list[AnyField] = [point(x, y, primary_um) for x, y in starts]
    fields += [
        point(0.0, 0.0, wavelength) for wavelength in wavelengths_um if wavelength != primary_um
    ]
    if len(starts) > 1 and len(wavelengths_um) > 1:
        notes.append(
            "Each object point was loaded at the primary wavelength, and each other wavelength "
            "as an on-axis point."
        )
    return ImportedFields(
        fields=fields,
        source_z=surface_z_values(optic.surfaces.surfaces)[0],
        colour_rule=ColourRule.ANGLE if len(starts) > 1 else ColourRule.WAVELENGTH,
        source_gap_locked=False,
    )


def _refuse_object_in_glass(text: str) -> None:
    """Refuse a file whose object surface has a glass (Optiland does not read it).

    Raises
    ------
    ZmxImportError
        If the object surface's GLAS line names anything but air or a model glass of index 1.
    """
    block = re.search(r"^SURF\s+0\b(.*?)(?=^SURF\s+\d+)", text, re.MULTILINE | re.DOTALL)
    for line in block.group(1).splitlines() if block else []:
        words = line.split()
        if words[:1] != ["GLAS"] or len(words) < 2 or words[1].upper() == "AIR":
            continue
        try:
            is_air = (
                words[1] == "___BLANK"
                and abs(float(words[4].replace(",", ".")) - 1.0) < SAME_INDEX_TOLERANCE
            )
        except (IndexError, ValueError):
            is_air = False
        if not is_air:
            raise ZmxImportError(
                f"The object is in a glass ({words[1]}). RayCrafter cannot import that: Optiland "
                "reads no glass on the object surface, so the object's numerical aperture and "
                "its rays would be those of an object in air."
            )


def _numerical_aperture(optic, notes: list[str]) -> float:
    """sin(theta) of the on-axis marginal ray as it leaves the object, in air (Optiland's trace)."""
    wavelength_um = float(optic.wavelengths.primary_wavelength.value)
    try:
        optic.trace_generic(0.0, 0.0, 0.0, 1.0, wavelength_um)
        direction_x = float(np.asarray(optic.surfaces.L)[0][0])
        direction_y = float(np.asarray(optic.surfaces.M)[0][0])
        sine = float(np.hypot(direction_x, direction_y))
    except Exception:  # Optiland cannot aim every system it can read
        sine = float("nan")
    if not 0.0 < sine < 1.0:
        notes.append(
            f"The object's numerical aperture could not be worked out from the file's aperture; "
            f"{DEFAULT_NUMERICAL_APERTURE:g} was used."
        )
        return DEFAULT_NUMERICAL_APERTURE
    return sine


def _chief_ray_starts(
    optic, first_lens_surface: int | None, notes: list[str]
) -> tuple[list[tuple[float, float]], float]:
    """Where Optiland's chief ray of each field starts on the object, (x, y) in mm, with each
    point once in the file's order; and the greatest distance (mm) at which those chief rays
    cross the first lens from its centre (0 with no lens).

    Optiland's fields are relative to the largest one. A field it cannot trace is replaced
    by one on axis, and the user is told.
    """
    wavelength_um = float(optic.wavelengths.primary_wavelength.value)
    max_field = float(optic.fields.max_field) or 1.0
    file_fields = optic.fields.fields or []
    coordinates = [(float(each.x), float(each.y)) for each in file_fields] or [(0.0, 0.0)]
    starts: list[tuple[float, float]] = []
    miss_mm = 0.0
    for field_x, field_y in coordinates:
        try:
            optic.trace_generic(field_x / max_field, field_y / max_field, 0.0, 0.0, wavelength_um)
            start = (
                float(np.asarray(optic.surfaces.x)[0][0]),
                float(np.asarray(optic.surfaces.y)[0][0]),
            )
            if first_lens_surface is not None:
                at_lens = (
                    float(np.asarray(optic.surfaces.x)[first_lens_surface][0]),
                    float(np.asarray(optic.surfaces.y)[first_lens_surface][0]),
                )
                miss_mm = max(miss_mm, float(np.hypot(*at_lens)))
        except Exception:  # Optiland cannot aim every system it can read
            start = (np.nan, np.nan)
        if not np.isfinite(start).all():
            notes.append(
                f"The file's field ({field_x:g}, {field_y:g}) could not be traced to the object; "
                "an on-axis object point was used instead."
            )
            start = (0.0, 0.0)
        start = (round(start[0], 9) + 0.0, round(start[1], 9) + 0.0)  # + 0.0: no -0.0
        if start not in starts:
            starts.append(start)
    return starts, miss_mm
