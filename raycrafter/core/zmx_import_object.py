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
- The numerical aperture is n sin(theta) of the on-axis marginal ray as it leaves the object,
  n the index of the medium the object is in: so it is right for an object-space NA, an entrance
  pupil diameter, an F/# or a floating stop alike. Optiland traces the object in the glass of
  surface 0 (checked in #189), so the ray's angle is already the angle in the medium. The ray
  is aimed for real at the stop's edge where the file asks for real ray aiming (#311); a
  floating stop's edge is its semi-diameter, as in Zemax, not its clear aperture (#557).
- The object is in the medium the file's surface 0 holds (``source_medium``, from
  ``zmx_import``; a glass that cannot be a medium refuses the file there).
- Each point is at the primary wavelength, and each other wavelength is an on-axis point.

RayCrafter aims an object point's chief ray at the centre of the first lens, or through the
stop where the fields fill it (``OpticalState.fields_fill_stop``, set for every stop behind the
front of the first lens, #204, for a stop between the object and the first lens that the file
floats, #547, or sizes by an entrance pupil diameter, #554, and with real aiming for a stop on
the front of the first lens or curved mirror that the file floats, #550, or that is curved,
#572). With any other stop in front of the first lens (or one not made an element), the chief
ray misses the stop's centre, as Zemax's does not; the importer measures by how much and says so.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass

import numpy as np

from raycrafter.core.materials import AIR
from raycrafter.core.media import medium_index
from raycrafter.core.state import AnyField, ColourRule, ObjectPoint
from raycrafter.core.zmx_import_surfaces import surface_z_values

DEFAULT_NUMERICAL_APERTURE = 0.1  # used if Optiland cannot trace the file's marginal ray
MISSED_STOP_CENTRE_NOTE_MM = 0.01  # a chief ray this far from the lens centre is reported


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
    source_medium: str = AIR,
    real_aiming: bool = False,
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
    source_medium : str
        What the object is in (``media``); the NA is n sin(theta) in it.
    real_aiming : bool
        True if the file asks for real ray aiming: the marginal ray is then aimed for real at the
        stop's edge (see ``_numerical_aperture``).
    """
    primary_um = float(optic.wavelengths.primary_wavelength.value)
    numerical_aperture = _numerical_aperture(optic, notes, source_medium, real_aiming)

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
            f"{file_numbers[int(optic.surfaces.stop_index)]}), in front of it."
        )
    elif first_lens_surface is not None and not fields_fill_stop:
        bent_mm = _bent_from_lens_centre_mm(optic, first_lens_surface, starts)
        if bent_mm > MISSED_STOP_CENTRE_NOTE_MM:
            notes.append(
                "The chief rays of an object point are launched straight at the centre of the "
                f"first lens (surface {file_numbers[first_lens_surface]}), but the medium changes "
                f"on the way there and bends them: they cross the lens up to {bent_mm:.3g} mm from "
                "its centre, and in the file at it."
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


def _bent_from_lens_centre_mm(
    optic, first_lens_surface: int, starts: list[tuple[float, float]]
) -> float:
    """How far from the first lens's centre (mm, paraxially) a ray launched straight at it from
    the farthest object point crosses it, bent at the flat faces between them."""
    surfaces = optic.surfaces.surfaces
    wavelength_um = float(optic.wavelengths.primary_wavelength.value)
    gaps_mm = np.diff(surface_z_values(surfaces)[: first_lens_surface + 1])
    indices = [
        float(np.ravel(surfaces[number].material_post.n(wavelength_um))[0])
        for number in range(first_lens_surface)
    ]
    reached = sum(gap * indices[0] / index for gap, index in zip(gaps_mm, indices, strict=True))
    farthest_mm = max(float(np.hypot(*start)) for start in starts)
    return farthest_mm * abs(1.0 - reached / float(np.sum(gaps_mm)))


def _numerical_aperture(
    optic, notes: list[str], source_medium: str, real_aiming: bool = False
) -> float:
    """n sin(theta) of the on-axis marginal ray as it leaves the object, in the medium it is in
    (Optiland's trace gives the angle in it); ``DEFAULT_NUMERICAL_APERTURE`` if that cannot be
    worked out.

    Optiland aims a ray by the paraxial pupil. For a high-NA objective the stop is far from it
    and that ray misses the stop's edge (0.73 where 0.94 is right for a 20x water objective,
    #311). Where the file asks for real ray aiming (``real_aiming``, as Zemax does) the ray is
    aimed iteratively at the stop's edge instead. If that gives nothing, the paraxial one is
    used and the user is told.
    """
    wavelength_um = float(optic.wavelengths.primary_wavelength.value)
    sine = float("nan")
    if real_aiming:
        sine = _marginal_ray_sine(optic, wavelength_um, "iterative")
        if not 0.0 < sine < 1.0:
            notes.append(
                "The file asks for real ray aiming, but the object's marginal ray could not be "
                "aimed that way; the numerical aperture is that of the ray aimed by the paraxial "
                "pupil, which is too small for a high NA."
            )
    if not 0.0 < sine < 1.0:
        sine = _marginal_ray_sine(optic, wavelength_um, "paraxial")
    if not 0.0 < sine < 1.0:
        notes.append(
            f"The object's numerical aperture could not be worked out from the file's aperture; "
            f"{DEFAULT_NUMERICAL_APERTURE:g} was used."
        )
        return DEFAULT_NUMERICAL_APERTURE
    return sine * medium_index(source_medium, wavelength_um * 1000.0)


def _marginal_ray_sine(optic, wavelength_um: float, aiming: str) -> float:
    """sin(theta) of the on-axis marginal ray leaving the object, aimed as ``aiming``
    (``"paraxial"`` or ``"iterative"``); NaN if Optiland cannot trace it. Optiland's aiming
    is put back as it was."""
    tracer = optic.ray_tracer
    previous = dict(tracer.ray_aiming_config)
    try:
        tracer.set_aiming(aiming)
        with _aimed_at_floating_stop_semi_diameter(optic):
            optic.trace_generic(0.0, 0.0, 0.0, 1.0, wavelength_um)
        direction_x = float(np.asarray(optic.surfaces.L)[0][0])
        direction_y = float(np.asarray(optic.surfaces.M)[0][0])
        return float(np.hypot(direction_x, direction_y))
    except Exception:  # Optiland cannot aim every system it can read
        return float("nan")
    finally:
        tracer.ray_aiming_config = previous


# ---------------------------------------------------------------- Optiland workaround (#557)
# Optiland 0.7.1 aims real rays at a floating stop's clear aperture; Zemax fills its
# semi-diameter. See optiland_fix.md ("A floating stop's real aiming fills its clear aperture")
# and evaluation#244 (Zemax's result); the upstream draft is evaluation#259
# (https://github.com/raycrafter-optical-design/evaluation/issues/259). Remove once Optiland's
# FloatByStopStrategy uses the semi-diameter. An elliptical or rectangular aperture on the stop
# is taken off too: what Zemax fills there was not checked.


@contextmanager
def _aimed_at_floating_stop_semi_diameter(optic) -> Iterator[None]:
    """Optiland's real (iterative) aiming, while this runs, fills a floating stop's
    semi-diameter, as Zemax does, not its clear aperture (#557).

    With "float by stop size" Zemax fills the stop surface's semi-diameter (DIAM): its rays
    reach it, and a smaller clear aperture (CLAP) there then blocks the outer ones (evaluation
    ``floating_stop_diam12p7_clap5``: 408 of 469 rays). Optiland's ``FloatByStopStrategy``
    takes the radius from the stop's physical aperture where it has one, and only otherwise
    from the semi-diameter (half its aperture value, ``optic.aperture.value``, which its
    paraxial pupil uses too). So the stop's physical aperture is taken off for the trace and
    put back after it: the rays are aimed as Zemax's, and nothing blocks them at the stop,
    which does not change the ray (the marginal ray's start is all that is read). Any other
    aperture type is left alone.
    """
    stop = optic.surfaces.surfaces[int(optic.surfaces.stop_index)]
    floating = optic.aperture is not None and optic.aperture.ap_type == "float_by_stop_size"
    saved = stop.aperture
    if floating:
        stop.aperture = None
    try:
        yield
    finally:
        stop.aperture = saved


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
