"""The file's stop on import: which surface is the stop, and whether the fields fill it.

Stop: where the file's stop is a surface of a lens, that lens is the aperture stop (and the
surface its own stop, if it is not the front one). A stop in air behind the front of the
first lens becomes an aperture that is the stop (``stop_in_air``). The file's ray aiming decides
an interior stop (``aiming_notes``, #204): with real aiming the fields fill it; with aiming off
or paraxial and an object at infinity each beam is the file's paraxial entrance pupil, aimed
through its centre (``launches_at_paraxial_pupil``), and a stop in air the file gives no aperture
blocks nothing. A stop at or in front of the first lens is not filled: the beam is the file's pupil
as it is, except a stop on the first lens's (or curved mirror's) front with real aiming that the
file floats, or that is curved with an entrance pupil or F/# (an object at any distance), which is
filled (``filled_front_stop_radius_mm``: object points #550, beams #556, #572). A stop in front
of the first lens is not made an element, except for a finite object, between the object and the
first lens, where the file floats it (#547) or gives an entrance pupil diameter (#554, as Save ZMX
writes a diverging beam's stop at its source plane), and for beams behind RayCrafter's own source
plane (#555): it is then an aperture the fields fill.

It has no Qt code.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np

from raycrafter.core import gaps
from raycrafter.core.materials import AIR
from raycrafter.core.state import AnyElement, OpticalState, PlacedAperture, PlacedLens
from raycrafter.core.stop import STOP_FILL_RANGE, stop_radius_mm, stop_surface_number
from raycrafter.core.zmx_import_apertures import RayExtent
from raycrafter.core.zmx_import_object import has_finite_object
from raycrafter.core.zmx_import_surfaces import SurfaceExtras, SurfaceGrouping, surface_z_values

FRACTION_TOLERANCE = 1e-3  # a rim this close to the pupil's size is left filled whole
STOP_MARGIN_MM = 1e-4  # a stop sized to the file's rays is at least this much wider than they


def ray_aiming_kind(text: str) -> str | None:
    """The file's ray aiming as ``"off"``, ``"paraxial"`` or ``"real"``; None with no RAIM line.

    The second word of the RAIM line is 0 (off), 1 (paraxial) or 2 (real), as inferred from
    many files.
    """
    words = next((line.split() for line in text.splitlines() if line.startswith("RAIM ")), [])
    return {"0": "off", "1": "paraxial", "2": "real"}.get(words[2] if len(words) > 2 else "")


def launches_at_paraxial_pupil(text: str, optic, fills_stop: bool) -> bool:
    """True if an interior stop's beams are launched as Zemax's aiming off does (#204).

    That is: the file's ray aiming is not real (off, paraxial, or no RAIM line), the object is at
    infinity with collimated light, and the stop would have been filled. The beams then have the
    file's entrance pupil diameter and each is aimed at the centre of the paraxial entrance
    pupil (``fields_from_optic``). With real aiming the stop is filled instead. A finite or
    virtual object keeps filling the stop: an object point's chief ray is aimed at the first
    lens, which cannot express an aim at the pupil.
    """
    infinite_object = float(optic.surfaces.surfaces[0].thickness) == np.inf
    return fills_stop and infinite_object and ray_aiming_kind(text) != "real"


def mark_stop(optic, grouping: SurfaceGrouping, notes: list[str], file_numbers: list[int]) -> bool:
    """Make the lens that holds the file's stop the aperture stop; True if it is an interior stop.

    The stop is a surface of a lens (a design's own stop, if it is not the lens's front
    surface). It is interior if it is behind the front surface of the first lens. Real aiming
    fills an interior stop; with aiming off or paraxial the beams are aimed at the paraxial
    pupil instead (``launches_at_paraxial_pupil``, #204). At the front surface of the first
    lens the beam is the file's entrance pupil as it is (but see
    ``filled_front_stop_radius_mm``, #550).

    A stop on a curved mirror (#380) makes it the stop in the same way. A stop in air is not on
    any lens (see ``stop_in_air``).
    """
    stop_number = int(optic.surfaces.stop_index)
    first = grouping.first_element()
    for mirror, number in zip(grouping.curved_mirrors, grouping.curved_mirror_surface_numbers):
        if number == stop_number:
            mirror.is_stop = True
            return first is not None and stop_number > first[1]
    for lens, numbers in zip(grouping.lenses, grouping.lens_surface_numbers):
        if stop_number not in numbers:
            continue
        lens.is_stop = True
        position = numbers.index(stop_number)
        if position > 0 and not lens.is_paraxial:
            # The file's surfaces run front to back; a flipped catalogue lens is stored the other way.
            stored = len(lens.surfaces) - 1 - position if lens.flipped else position
            lens.surfaces[stored] = replace(lens.surfaces[stored], is_own_stop=True)
        return first is not None and stop_number > first[1]
    return False


def filled_front_stop_radius_mm(text: str, optic, grouping: SurfaceGrouping) -> float | None:
    """The radius (mm) of the pupil the fields fill on a stop on the front of the first lens or
    curved mirror, as Save ZMX writes such a stop the fields fill; None if they do not fill it
    (object points #550, beams #556, entrance pupils #572).

    That is a stop with real ray aiming that is either

    - one the file floats ("float by stop size"), the pupil the stop's size (below); or
    - on a curved front, with an entrance pupil diameter or an F/#, the object at infinity or at
      a finite distance (#572): the pupil is the real on-axis marginal ray's height there
      (``marginal_ray_radius_at_stop_mm``), as Zemax's real aiming fills it. Zemax run of
      evaluation ``US02158507-1`` with its object at 300 mm: the rim rays land at plus and
      minus 1.016334 mm on the stop surface at 0, 7 and 10 degrees, as for the object at
      infinity, whereas launched over the vertex plane they would be 9.4e-4 mm off at 10
      degrees. A virtual object (a negative distance, converging light) is filled in the same
      way; no Zemax run has checked it, and the rays are Optiland's real aiming to 1e-7 mm.
      A flat front is left as it is: the vertex plane is the stop, so the rays are the same. So
      is a pupil under the least part of the rim RayCrafter fills (``STOP_FILL_RANGE``), which
      would be widened to that, where the file's own pupil is exact and its sag tiny. An
      object-space NA on a curved front is left as it is (``_real_aiming_fills_curved_front``).
      An off-axis mirror is never filled by this rule (#463, below).

    Zemax (and Optiland, which reads the aiming) then aims each ray at its place on the stop
    surface itself, curved or not, as RayCrafter does when the fields fill the stop. Left
    unfilled, the rays would go to the plane of the surface's vertex instead, which differs from
    the stop by the sag of a curved front: the off-axis object points lose light at its rim, and
    the rays of a beam move (2 um at the image for a 3 degree beam on an ACT508-200-A, 36 um
    converging; 7e-4 in slope at 10 degrees on the curved front of US02158507-1, evaluation #235).

    The floated pupil is the stop's size in the file (its semi-diameter, DIAM), which Zemax fills
    whatever the stop's clear aperture (CLAP; evaluation ``floating_stop_diam5_clap12p7``, #557).
    It may be smaller than the element's rim: ``set_fill_fraction_to_the_pupil`` then fills only
    that much of it. A pupil wider than the rim, which Save ZMX never writes, is left unfilled:
    the light is then the file's pupil as it is, the object points' cone reaching the stop's
    semi-diameter (``zmx_import_object``), and the rim, a smaller clear aperture, blocks the
    outer rays, as in Zemax (``floating_stop_diam12p7_clap5``).

    An off-axis parabola is not filled by the entrance pupil rule: Zemax's real aiming sends each
    beam to the parent paraboloid's vertex, off the mirror (evaluation
    ``oap_MPD129_real_ray_aiming``, #463), which is not copied. This is a test of its own, as the
    OAP's real marginal height (12.716 mm) only just exceeds its 12.7 mm rim.
    """
    first = grouping.first_element()
    if first is None or int(optic.surfaces.stop_index) != first[1]:
        return None
    if ray_aiming_kind(text) != "real":
        return None
    fronts: list[tuple[AnyElement, int]] = [
        (lens, numbers[0]) for lens, numbers in zip(grouping.lenses, grouping.lens_surface_numbers)
    ]
    fronts += list(zip(grouping.curved_mirrors, grouping.curved_mirror_surface_numbers))
    element = min(fronts, key=lambda pair: pair[1])[0]
    pupil_radius_mm: float | None
    if _is_floating_stop(optic):
        pupil_radius_mm = floating_stop_radius_mm(optic)
    elif _real_aiming_fills_curved_front(optic, element):
        pupil_radius_mm = marginal_ray_radius_at_stop_mm(optic)
        least_radius_mm = STOP_FILL_RANGE[0] * stop_radius_mm(element)
        if pupil_radius_mm is not None and pupil_radius_mm < least_radius_mm:
            return None  # filled, it would be widened to the least fraction
    else:
        return None
    rim_radius_mm = stop_radius_mm(element)
    if pupil_radius_mm is None or not 0.0 < pupil_radius_mm <= rim_radius_mm * (
        1.0 + FRACTION_TOLERANCE
    ):
        return None
    return pupil_radius_mm


def _real_aiming_fills_curved_front(optic, element: AnyElement) -> bool:
    """True if real aiming fills the curved front stop on ``element`` by its pupil, not its size
    (#572): the file's aperture is an entrance pupil diameter or an F/# (the object at any
    distance), and the element is not an off-axis mirror (#463)."""
    if getattr(element, "off_axis_deg", 0.0) != 0.0:
        return False  # Zemax aims at the parent paraboloid's vertex, which is not copied (#463)
    if optic.aperture is None or optic.aperture.ap_type not in ("EPD", "imageFNO"):
        # An object-space NA is left out on purpose. It is the sine of a real ray's angle, so
        # what Zemax fills on a curved stop (the real marginal ray's height, or the paraxial
        # one) is not settled by the entrance pupil run (US02158507-1 at 300 mm, NA 0.0034):
        # there the two differ by 6e-6 mm, but for a high NA they would not. Needs a Zemax run
        # with a high NA on a curved front stop.
        return False
    return stop_surface_is_curved(element)


def stop_surface_is_curved(element: AnyElement) -> bool:
    """True if the surface that is the stop when ``element`` is, at its front, is not a plane: a
    curved mirror or a lens face with a sag (a finite radius, or aspheric terms on a flat base,
    as a Schmidt corrector). An aperture, a paraxial lens and a flat face are not."""
    if isinstance(element, PlacedLens):
        if element.is_paraxial:
            return False
        return not element.surfaces_in_use()[stop_surface_number(element)].is_flat
    radius_mm = getattr(element, "radius_mm", None)
    return radius_mm is not None and math.isfinite(radius_mm)


def used_source_plane_mark(
    optic, marked_surface: int | None, first_element_surface: int | None
) -> int | None:
    """The surface marked as RayCrafter's source plane, if the source plane goes there, else None
    (``marked_surface``, from ``zmx_import_surfaces.marked_source_plane``).

    Save ZMX marks it for beams that fill a stop, in front of the first lens (or curved mirror)
    and the stop (``zmx_export.source_plane_surface_gap_mm``). It is used where the stop is
    behind the front of the first lens (#548), or in front of it, floated, as Save ZMX writes a
    stop the beams fill (#555: the stop is then an aperture the beams fill,
    ``_filled_stop_in_front``). Without it the source plane would be at the first lens, or at
    the stop.
    """
    if marked_surface is None or first_element_surface is None:
        return None
    if marked_surface >= first_element_surface:
        return None
    stop_number = int(optic.surfaces.stop_index)
    if stop_number > first_element_surface:
        return marked_surface
    if marked_surface < stop_number < first_element_surface and _is_floating_stop(optic):
        return marked_surface
    return None


def _is_entrance_pupil(optic) -> bool:
    """True if the file's aperture is an entrance pupil diameter (Zemax's ENPD)."""
    return optic.aperture is not None and optic.aperture.ap_type == "EPD"


def _is_floating_stop(optic) -> bool:
    """True if the file's aperture is the stop's size (Zemax's "float by stop size")."""
    return optic.aperture is not None and optic.aperture.ap_type == "float_by_stop_size"


def floating_stop_radius_mm(optic) -> float:
    """The radius (mm) of the pupil a floating stop sets: the stop surface's semi-diameter
    (DIAM), half Optiland's aperture value, whatever the clear aperture (CLAP) there (#557).

    Zemax fills that semi-diameter: its rays reach it, and a smaller clear aperture on the
    stop then blocks the outer ones (evaluation ``floating_stop_diam5_clap12p7`` and
    ``floating_stop_diam12p7_clap5``, OpticStudio 24.1.3). Optiland's paraxial pupil is the
    same, but its real aiming fills the clear aperture (see ``zmx_import_object``).
    """
    return 0.5 * float(optic.aperture.value)


def pupil_radius_words(optic) -> str:
    """What ``marginal_ray_radius_at_stop_mm`` is for this file, in words for the user."""
    if _is_floating_stop(optic):
        return "the stop's semi-diameter in the file"
    return "the marginal ray's height"


def marginal_ray_radius_at_stop_mm(optic) -> float | None:
    """Height (mm) at the file's stop of the on-axis marginal ray, as Optiland traces it from
    the file's aperture (an entrance pupil diameter, an F-number or the like): the radius of
    the pupil that real ray aiming fills there.

    It is the real ray's height, not the paraxial one: a few percent more where there is
    spherical aberration (+2.6% to +3.1% on three photographic lenses; the stop's DIAM in
    those files is within 0.1% to 2% of it). With RayCrafter's stop of this size, the fields
    fill the same pupil, and the rays are Optiland's (#204).

    For a floating stop it is the stop's own semi-diameter, which Zemax's aiming fills
    whatever the clear aperture there (``floating_stop_radius_mm``, #557). None where
    Optiland cannot say.
    """
    if _is_floating_stop(optic):
        return floating_stop_radius_mm(optic)
    try:
        wavelength_um = float(optic.wavelengths.primary_wavelength.value)
        optic.trace_generic(0.0, 0.0, 0.0, 1.0, wavelength_um)
        radius_mm = abs(float(np.asarray(optic.surfaces.y)[int(optic.surfaces.stop_index)][0]))
    except Exception:  # Optiland cannot aim every system it can read
        return None
    return radius_mm if math.isfinite(radius_mm) and radius_mm > 0.0 else None


@dataclass
class AirStop:
    """The file's stop on a surface in air, made an aperture.

    ``surface_number`` is its number in what Optiland read, ``file_number`` in the file.
    """

    aperture: PlacedAperture
    surface_number: int
    file_number: int
    size_source: str  # where the diameter came from, for the user
    from_file_aperture: bool = False  # the file has a real aperture there, which blocks light
    holds_medium: bool = False  # the aperture also holds the medium the light is in after it


def stop_in_air(
    optic,
    grouping: SurfaceGrouping,
    surface_extras: list[SurfaceExtras],
    ray_extent: RayExtent | None,
    notes: list[str],
    file_numbers: list[int],
    marked_source_surface: int | None = None,
) -> AirStop | None:
    """The file's stop as an aperture, if it is in air behind the front of the first lens.

    In front of the first lens a stop is instead where the source plane goes (see
    ``fields_from_optic``), except a finite object's stop that the fields fill
    (``_filled_stop_in_front``, #547), and beams' stop behind RayCrafter's own source plane
    (``marked_source_surface``, as ``used_source_plane_mark`` gives it, #555).

    The aperture's diameter is that of a round aperture the file puts there; else, for a
    floating stop, its size, which the fields then fill; else the pupil that real ray aiming
    fills there, twice the height of the on-axis marginal ray for the
    file's aperture (``marginal_ray_radius_at_stop_mm``), not the drawn semi-diameter, which is often wider;
    else the drawn semi-diameter (DIAM) or the reach of the file's rays, whichever is larger,
    rounded up so that nothing is blocked that Zemax lets through. With none of these, no
    aperture is made and the user is told.
    """
    number = int(optic.surfaces.stop_index)
    from_file = False
    on_a_lens = any(number in numbers for numbers in grouping.lens_surface_numbers)
    on_a_lens = on_a_lens or number in grouping.curved_mirror_surface_numbers
    first = grouping.first_element()
    if on_a_lens or first is None:
        return None
    if number <= first[1]:
        behind_source_plane = marked_source_surface is not None
        return _filled_stop_in_front(
            optic, grouping, number, file_numbers[number], behind_source_plane
        )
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
        from_file = True
        if own.aperture.square_half_widths_mm is not None:
            source = f"the circle inside {own.aperture.describe()}"
    elif face is not None and face.aperture is not None:
        diameter_mm = 2.0 * face.aperture.semi_aperture_mm
        source = "the file's aperture there"
        from_file = True
    elif _is_floating_stop(optic):
        diameter_mm = float(optic.aperture.value)
        source = "the stop's size in the file"
    elif (pupil_radius_mm := marginal_ray_radius_at_stop_mm(optic)) is not None:
        # The pupil is set by the file's aperture (as the marginal ray carries it), not the stop's drawn size.
        diameter_mm = 2.0 * pupil_radius_mm
        source = (
            "the file sets no aperture there, so this is the pupil of the file's aperture "
            "(twice the on-axis marginal ray's height there)"
        )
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
    return AirStop(aperture, number, file_number, source, from_file, face is not None)


def _filled_stop_in_front(
    optic,
    grouping: SurfaceGrouping,
    number: int,
    file_number: int,
    behind_source_plane: bool = False,
) -> AirStop | None:
    """A stop in front of the first lens, as an aperture the fields fill, where the file's
    aperture is the stop's size; else None. That is a finite object's stop between the object
    and the first lens (#547, #554), or beams' stop behind RayCrafter's own source plane
    (``behind_source_plane``, ``used_source_plane_mark``, #555).

    The stop's size is Zemax's "float by stop size", as Save ZMX writes a stop the fields fill
    (the fields fill its semi-diameter; a clear aperture there is the aperture's size, #557),
    or, for a finite object, an entrance pupil diameter, as it writes a diverging beam's stop at
    its source plane (#554): with nothing in front of the stop that has power, its paraxial
    entrance pupil is as wide as it is, and Zemax's chief rays pass through its centre and its
    rays fill it, whatever the aiming. With another kind of aperture (an object-space NA, say)
    the cone is the file's, and the stop only clips it: it is then an aperture that is not the
    stop (``apertures_from_air``), as for a stop that is not clear of the first lens's front,
    along the axis (touching it, or behind it after a negative thickness; behind RayCrafter's
    source plane it may touch it, as on the bench). A stop on a flat face with a medium behind
    it (the object in water, say) holds that medium; one the file gives an obscuration is left
    as it was.
    """
    if behind_source_plane:
        if not _is_floating_stop(optic):
            return None
    elif not has_finite_object(optic) or not (
        _is_floating_stop(optic) or _is_entrance_pupil(optic)
    ):
        return None
    face = next((face for face in grouping.medium_faces if face.surface_number == number), None)
    if face is not None and face.obscuration is not None:
        return None
    diameter_mm = float(optic.aperture.value)
    own = next(
        (air for air in grouping.air_apertures if air.surface_number == number and air.aperture),
        None,
    )
    file_diameters_mm = [
        2.0 * each.aperture.semi_aperture_mm
        for each in (own, face)
        if each is not None and each.aperture is not None
    ]
    if file_diameters_mm and _is_floating_stop(optic):
        # The file's aperture there is the stop; the fields fill its semi-diameter, Zemax's
        # floating stop, which may be less (``set_fill_fraction_to_the_pupil``, #557).
        diameter_mm = min(file_diameters_mm)
    elif file_diameters_mm:
        diameter_mm = min(diameter_mm, *file_diameters_mm)
    if not diameter_mm > 0.0:
        return None
    z = surface_z_values(optic.surfaces.surfaces)[number]
    medium = AIR if face is None else face.medium
    aperture = PlacedAperture(z=z, diameter_mm=diameter_mm, is_stop=True, medium_after=medium)
    # The first lens or curved mirror, as ``SurfaceGrouping.first_element`` finds it.
    fronts: list[tuple[AnyElement, int]] = [
        (lens, numbers[0]) for lens, numbers in zip(grouping.lenses, grouping.lens_surface_numbers)
    ]
    fronts += list(zip(grouping.curved_mirrors, grouping.curved_mirror_surface_numbers))
    first_element = min(fronts, key=lambda pair: pair[1])[0]
    clear_mm = first_element.z - z - gaps.touching_gap_mm(aperture, first_element)
    # RayCrafter's own stop may touch the lens, as on its bench.
    least_clear_mm = -gaps.GAP_TOLERANCE_MM if behind_source_plane else gaps.GAP_TOLERANCE_MM
    if not clear_mm > least_clear_mm:
        return None
    if own is not None:
        grouping.air_apertures.remove(own)  # it is imported as the stop
    if face is not None:
        grouping.medium_faces.remove(face)  # the stop is the aperture that holds the medium
    from_file = own is not None or (face is not None and face.aperture is not None)
    source = "the stop's size in the file"
    if _is_entrance_pupil(optic):
        source = "the file's entrance pupil diameter, the stop's size with nothing in front of it"
    return AirStop(aperture, number, file_number, source, from_file, face is not None)


def settle_stop_in_air(state: OpticalState, air_stop: AirStop, notes: list[str]) -> None:
    """Tell the user a stop in air was imported as an aperture (the fields fill it)."""
    aperture = air_stop.aperture
    in_what = "air" if aperture.medium_after == AIR else "a medium"
    notes.append(
        f"The stop (surface {air_stop.file_number}) is in {in_what} and was imported as an "
        f"aperture, the stop, {aperture.diameter_mm:g} mm across ({air_stop.size_source})."
    )
