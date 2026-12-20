"""Build an Optiland ``Optic`` from the bench state.

A fresh Optiland system is built from ``OpticalState`` for every update, rather than
editing a long-lived one (see agent_docs/optics.md, "Rebuild the OL system on every change"). The
glasses are the exception: each is loaded once and shared by every system (see ``glass``).

Most analyses launch each field's rays themselves (``raycrafter.core.ray_launch``), so the
system they use (``build_optic``) has its object at infinity and Optiland's own fields and
aperture play no part in them. The MTF and the Zemax export (``zmx_export``) need Optiland's
object and entrance pupil model instead (``build_optic_for_beam``): there a collimated beam is an
object at infinity with an entrance pupil diameter equal to the beam diameter, and a
converging or diverging beam moves the object to a finite (possibly virtual) distance.

A set aperture is a flat surface; an open one is left out, as it blocks nothing. A fold mirror
is a tilted flat surface, which blocks rays outside its outline and reflects none: the design is
traced unfolded (see ``fold_mirrors``). A curved mirror is a conic surface in air that reflects
and then unfolds the rays (``mirror_optiland``). Behind each element is the medium of its gap, air
unless it is filled (``media``, #186), and the object surface is in the medium of the source
plane.

A design with build errors (``perturbation.PerturbedState``, for tolerancing) has its misaligned
lenses moved and turned once every surface is added (``perturbation.misalign``).

Every lens surface is given its clear aperture, so rays that pass outside a lens's rim are
blocked: Optiland sets their intensity to zero, and the analyses leave them out. Without
this, a beam wider than a lens was traced through the (non-existent) continuation of its
surfaces, giving wrong results or NaN where a sphere does not reach that far (issue #3).

A cylindrical surface (#365) is Optiland's toroid with a flat x-z section, turned about the
axis with its lens by 0 or 90 degrees (``rz``, in radians); a rectangular lens's surfaces are
clipped to its rectangle, turned with it. Optiland's paraxial trace sees only a surface's ``radius`` (see
``_paraxial_section``).
"""

from __future__ import annotations

import contextlib
import functools
import math
import warnings
from collections.abc import Iterator
from dataclasses import replace

import numpy as np
from optiland.geometries import EvenAsphere, Plane, StandardGeometry
from optiland.materials import Material, MaterialFile
from optiland.materials.base import BaseMaterial
from optiland.materials.warnings import OptilandMaterialWarning
from optiland.optic import Optic
from optiland.physical_apertures import (
    BaseAperture,
    EllipticalAperture,
    RadialAperture,
    RectangularAperture,
)
from optiland.rays import RealRays
from optiland.surfaces import Surface

from raycrafter.core import cage_cubes, glass_catalogues, materials, obstructions
from raycrafter.core.aberrated_lens import give_aberrations, set_arriving_vergences
from raycrafter.core.black_box import (
    BlackBoxInteraction,
    BlackBoxSurface,
    check_black_box_wavelengths,
)
from raycrafter.core.black_box_paraxial import use_black_box_paraxial
from raycrafter.core.cylinders import is_quarter_turned
from raycrafter.core.image_surface import (
    image_shape,
)
from raycrafter.core.mirror_optiland import give_curved_mirror, give_off_axis_parabola
from raycrafter.core.model_glass import ZemaxModelGlass, d_line_numbers_of_e_line_glass
from raycrafter.core.objective_optiland import give_objective
from raycrafter.core.perturbation import misalign
from raycrafter.core.plate_tilt import turn_tilted_plates
from raycrafter.core.prescription import (
    E_LINE,
    LensSurface,
    model_glass_line,
    model_glass_numbers,
    model_glass_offset,
)
from raycrafter.core.scanner_optiland import give_scanning_mirror
from raycrafter.core.state import (
    AXIS_START_Z,
    AnyElement,
    BeamField,
    MirrorShape,
    ObjectPoint,
    OpticalState,
    PlacedAperture,
    PlacedCubeSection,
    PlacedLens,
    PlacedMirror,
    PlacedObstruction,
)
from raycrafter.core.stop import filled_stop, stop_surface_number
from raycrafter.lenscatalog import whitebox

# How closely a ray is placed on a toroidal image; Optiland's own default is 1e-6 mm.
TOROID_TOLERANCE_MM = 1e-10
MAX_REMEMBERED_INDICES = 100  # sets of wavelengths a shared glass remembers (see ``glass``)
CLOSED_INNER_RADIUS_MM = 1.0  # any value above 0 makes a closed aperture block every ray
AFOCAL_FOCAL_LENGTH_MM = 1e9  # a focal length this long (1000 km) counts as infinite

# Rims are inclusive, to this much (#390). A ray meant to sit exactly on a rim (a beam as wide
# as the iris or mirror) can land one rounding error outside it (1e-14 mm for 100 cos t); it
# must still pass. Far below anything physical, and above the rounding of any trace.
RIM_TOLERANCE_MM = 1e-9


class _InclusiveRim:
    """Mixin for an Optiland aperture that keeps its nominal size (which the ZMX export and
    the drawings read) but tests rays against one ``RIM_TOLERANCE_MM`` wider (#390).

    RayCrafter rebuilds its Optiland systems rather than scaling or serialising them, so these
    subclasses do not support Optiland's ``scale``, ``to_dict`` or ``from_dict``: scaling would
    leave the widened copy at the old size, and ``from_dict`` would call the wrong constructor.
    """

    _widened: BaseAperture

    def contains(self, x, y):
        """True for each point inside the rim, to ``RIM_TOLERANCE_MM``."""
        return self._widened.contains(x, y)


class _InclusiveRadial(_InclusiveRim, RadialAperture):
    def __init__(self, r_max: float) -> None:
        super().__init__(r_max=r_max)
        self._widened = RadialAperture(r_max=r_max + RIM_TOLERANCE_MM)


class _InclusiveRectangle(_InclusiveRim, RectangularAperture):
    def __init__(self, x_min: float, x_max: float, y_min: float, y_max: float) -> None:
        super().__init__(x_min, x_max, y_min, y_max)
        tolerance = RIM_TOLERANCE_MM
        self._widened = RectangularAperture(
            x_min - tolerance, x_max + tolerance, y_min - tolerance, y_max + tolerance
        )


class _InclusiveEllipse(_InclusiveRim, EllipticalAperture):
    def __init__(self, a: float, b: float, offset_y: float = 0.0) -> None:
        super().__init__(a=a, b=b, offset_y=offset_y)
        self._widened = EllipticalAperture(
            a=a + RIM_TOLERANCE_MM, b=b + RIM_TOLERANCE_MM, offset_y=offset_y
        )


def _radial_aperture(r_max_mm: float) -> RadialAperture:
    """An Optiland round opening of this radius, inclusive to ``RIM_TOLERANCE_MM``."""
    return _InclusiveRadial(r_max_mm)


def glass(name: str) -> BaseMaterial:
    """Optiland's material for a glass, loaded the first time it is asked for, then reused.

    Given a glass by name, Optiland searches its database and reads a file, which takes about
    4 ms for each glass surface: nearly all the time of a rebuild. The glass itself does not
    change once loaded, so every system can share it.
    """
    material = _load_glass(name)
    # A material also remembers its index for every set of wavelengths it has been asked for.
    # Now that it outlives its system, that would grow for as long as wavelengths are being
    # changed, so it is emptied now and then. Optiland has no public method for this.
    if len(material._n_cache) > MAX_REMEMBERED_INDICES:
        material._n_cache.clear()
        material._k_cache.clear()
    return material


@functools.cache
def _load_glass(name: str) -> BaseMaterial:
    """Look a glass up in the glass catalogues (``glass_catalogues``), or make a model glass
    from the numbers in its name (once for each name; see ``glass``).

    Raises
    ------
    ValueError
        If no catalogue has a glass of this exact name: another glass is not put in its place.
    """
    numbers = model_glass_numbers(name)
    if numbers is not None:
        # Zemax's model glass formula (``model_glass``); Optiland's own, from two numbers, is not it.
        offset = model_glass_offset(name)
        if model_glass_line(name) == E_LINE:
            numbers = d_line_numbers_of_e_line_glass(*numbers, offset)
        return ZemaxModelGlass(*numbers, offset)
    source = materials.optiland_source(name)
    with warnings.catch_warnings():
        # Optiland warns where a name has several matches. A material of ``materials`` is
        # named by a data set that has a single one.
        warnings.simplefilter("ignore", OptilandMaterialWarning)
        if source is not None and source.file is not None:  # data RayCrafter ships
            material = MaterialFile(str(source.file))
        elif source is not None:  # a material whose data set RayCrafter chooses, e.g. diamond
            material = Material(source.optiland_name, reference=source.reference)
        else:
            entry = glass_catalogues.find_glass(name)
            if entry is None:
                raise ValueError(glass_catalogues.unknown_glass_message(name))
            material = glass_catalogues.material_of(entry)
    # A glass without absorption data (CaF2, MgF2) makes Optiland print a warning to standard
    # output the first time it is traced, which would corrupt the channel agents talk to
    # RayCrafter on. Optiland has no public way to stop it (see optiland_fix.md).
    material._k_warning_printed = True
    return material


def object_distance_mm(beam_vergence: float) -> float:
    """Distance (mm) from the object to the first lens surface that gives the beam its vergence.

    A collimated beam (vergence 0) comes from infinity. A diverging beam (negative vergence)
    comes from a real point source 1000/|V| mm in front of the first surface. A converging
    beam (positive vergence) is aimed at a point 1000/V mm behind the first surface, which is
    a virtual object, i.e. a negative object distance.

    Parameters
    ----------
    beam_vergence : float
        Vergence in dioptres (1/m).
    """
    if beam_vergence == 0.0:
        return np.inf
    return -1000.0 / beam_vergence


def is_afocal(focal_length_mm: float) -> bool:
    """True for a system with no power: an infinite focal length, or one so long
    (AFOCAL_FOCAL_LENGTH_MM or more) that it is only rounding away from infinite (#57)."""
    return not abs(focal_length_mm) < AFOCAL_FOCAL_LENGTH_MM


def build_optic(state: OpticalState) -> Optic:
    """The Optiland system for tracing rays launched by ``ray_launch``.

    For beams the object is at infinity, so that it does not get in the way of rays that
    start at the start of the axis. For a finite object it is at the source plane (see
    ``build_optic_for_object``), where those rays start. Optiland's single field (on axis),
    aperture and wavelength are set from the selected field only because its paraxial
    calculations (the focal lengths and magnification) need them.
    """
    beam = state.selected_field
    if isinstance(beam, ObjectPoint):
        return build_optic_for_object(state, beam, field_heights_mm=[0.0])
    optic = Optic()
    optic.surfaces.add(
        index=0, radius=np.inf, thickness=np.inf, **_material(state.medium_at_source())
    )
    _add_element_and_image_surfaces(optic, state, beam.wavelength_um)
    optic.set_aperture("EPD", beam.diameter_mm)
    optic.fields.set_type("angle")
    optic.fields.add(y=0.0)
    optic.wavelengths.add(beam.wavelength_um, is_primary=True)
    return optic


def is_diverging(lens: PlacedLens) -> bool:
    """True if the lens on its own has a negative focal length.

    Used for lenses whose sign is not given by the catalogue (imported lenses, and lenses
    read from a project file). A block with no power (a flat plate or a beam-splitter cube)
    is not diverging, although Optiland gives its focal length as minus infinity. A cylinder's
    sign is that of its power section, its own y-z section, however it is turned (#365).
    """
    if lens.paraxial_focal_length_mm is not None:
        return lens.paraxial_focal_length_mm < 0
    alone = OpticalState(elements=[replace(lens, rotation_deg=0.0)], image_z=lens.back_z + 10.0)
    with np.errstate(divide="ignore"):  # no power: Optiland divides by a slope of 0
        focal_length_mm = float(build_optic(alone).paraxial.f2())
    return bool(np.isfinite(focal_length_mm) and focal_length_mm < 0)


def build_optic_for_beam(
    state: OpticalState,
    beam: BeamField,
    field_angles: list[float] | None = None,
    beam_diameter_mm: float | None = None,
    field_angles_x: list[float] | None = None,
) -> Optic:
    """The Optiland system with Optiland's own object, pupil and field set up for one beam.

    The beam's offset cannot be described this way, so it is left out (the beam is centred
    on the first lens).

    Parameters
    ----------
    state : OpticalState
        The lenses and image plane.
    beam : BeamField
        Sets the object distance (from the vergence), the entrance pupil diameter and the
        wavelength.
    field_angles : list of float, optional
        Field angles in y, in degrees. By default there is one field, at the beam's angle to
        the axis (which for a beam tilted in x too is a turn in y: a bench of round lenses
        gives the same, turned about the axis).
    beam_diameter_mm : float, optional
        Use this entrance pupil diameter instead of the beam's (the MTF uses the part of the
        beam that gets through; see ``analysis.transmitted_beam_diameter``).
    field_angles_x : list of float, optional
        The fields' angles in x, one for each of ``field_angles``; by default all 0.

    Returns
    -------
    optiland.optic.Optic
        The system, ready to trace.
    """
    optic = Optic()
    # The beam is described at the first lens; a set aperture in front of that lens is the
    # first surface, so the object is that much nearer to it.
    lens_offset_mm = (
        state.first_lens_z() - state.first_surface_z() if state.focusing_elements else 0.0
    )
    object_to_surface_mm = object_distance_mm(beam.vergence_dioptres) - lens_offset_mm
    optic.surfaces.add(
        index=0,
        radius=np.inf,
        thickness=object_to_surface_mm,
        **_material(state.medium_at_source()),
    )
    _add_element_and_image_surfaces(optic, state, beam.wavelength_um)
    _set_pupil(
        optic, state, "EPD", beam.diameter_mm if beam_diameter_mm is None else beam_diameter_mm
    )
    optic.fields.set_type("angle")
    angles = field_angles if field_angles is not None else [beam.angle_to_axis_deg]
    angles_x = field_angles_x if field_angles_x is not None else [0.0] * len(angles)
    for angle, angle_x in zip(angles, angles_x, strict=True):
        optic.fields.add(x=angle_x, y=angle)
    optic.wavelengths.add(beam.wavelength_um, is_primary=True)
    return optic


def build_optic_for_object(
    state: OpticalState,
    point: ObjectPoint,
    field_heights_mm: list[float] | None = None,
) -> Optic:
    """The Optiland system with its object at the source plane, set up for one object point.

    The object surface is the source plane, the aperture is the point's object-space NA and
    the fields are object heights. The point's x height cannot be described this way, so the
    field is at its distance from the axis, in y.

    Parameters
    ----------
    state : OpticalState
        The lenses, source plane and image plane.
    point : ObjectPoint
        Sets the NA and the wavelength.
    field_heights_mm : list of float, optional
        Object heights. By default there is one field, at the point's distance from the axis.

    Returns
    -------
    optiland.optic.Optic
        The system, ready to trace.
    """
    if field_heights_mm is None:
        field_heights_mm = [float(np.hypot(point.height_x_mm, point.height_y_mm))]
    optic = Optic()
    object_distance = max(state.first_surface_z() - state.source_z, 0.0)
    optic.surfaces.add(
        index=0, radius=np.inf, thickness=object_distance, **_material(state.medium_at_source())
    )
    _add_element_and_image_surfaces(optic, state, point.wavelength_um)
    _set_pupil(optic, state, "objectNA", point.numerical_aperture)
    optic.fields.set_type("object_height")
    for height_mm in field_heights_mm:
        optic.fields.add(y=height_mm)
    optic.wavelengths.add(point.wavelength_um, is_primary=True)
    return optic


def _set_pupil(optic: Optic, state: OpticalState, kind: str, value: float) -> None:
    """Set Optiland's system aperture: the field's own (``kind`` and ``value``), or, when
    the fields fill the stop, whatever fills the stop."""
    stop = filled_stop(state)
    if stop is None:
        optic.set_aperture(kind, value)
    else:
        optic.set_aperture("float_by_stop_size", 2.0 * stop.radius_mm)


def _add_element_and_image_surfaces(
    optic: Optic, state: OpticalState, wavelength_um: float
) -> None:
    """Add the surfaces of every lens and set aperture, then the image surface. A curved
    mirror's paraxial focal length allows for the index of its medium at ``wavelength_um``
    (the primary wavelength, ``mirror_optiland``).

    Elements are chained left to right; a paraxial lens is a single Optiland paraxial
    surface, a set aperture a flat surface in air, a fold mirror a tilted one and a curved mirror
    (on or off axis) a conic carrying ``mirror_optiland``'s model. An open aperture blocks nothing and
    is left out. The last surface of each element is followed by air up to the next one (or
    the image plane). Each lens surface has its clear aperture (its own, or else the
    lens's), which blocks rays outside the rim. The stop is on the element the fields fill
    (``stop.filled_stop``), at the surface ``stop.stop_surface_number`` gives, and otherwise
    the front surface of the first lens. With neither a lens nor a set
    aperture, a flat air surface at the start of the axis takes that role, so the beam still
    reaches the image.
    """
    surfaced = [element for element in state.elements if element.surface_count]
    if not surfaced:
        optic.surfaces.add(
            index=1,
            radius=np.inf,
            thickness=max(state.image_z - AXIS_START_Z, 0.0),
            is_stop=True,
            **_material(state.medium_at_source()),
        )
        _add_image_surface(optic, state, 2, state.medium_at_source())
        return

    first_lens = next((element for element in surfaced if isinstance(element, PlacedLens)), None)
    # An obstruction is never the stop (#374), nor a cage cube's section (#450), unless nothing
    # else has a surface.
    unobstructing = [
        e for e in surfaced if not isinstance(e, (PlacedObstruction, PlacedCubeSection))
    ] or surfaced
    stop_element = unobstructing[0] if first_lens is None else first_lens
    stop = filled_stop(state)
    if stop is not None:
        stop_element = state.elements[stop.element_index]
    surface_index = 1
    for element_number, element in enumerate(surfaced):
        is_last_element = element_number == len(surfaced) - 1
        next_front_z = state.image_z if is_last_element else surfaced[element_number + 1].z
        gap_after = max(next_front_z - element.back_z, 0.0)
        is_stop = element is stop_element
        medium = _material(_medium_behind(state, element))

        if isinstance(element, PlacedAperture):
            optic.surfaces.add(
                index=surface_index,
                radius=np.inf,
                thickness=gap_after,
                is_stop=is_stop,
                aperture=_opening(element),
                **medium,
            )
            surface_index += 1
            continue

        if isinstance(element, PlacedObstruction):
            optic.surfaces.add(
                index=surface_index,
                radius=np.inf,
                thickness=gap_after,
                is_stop=is_stop,
                aperture=ObstructionAperture(element),
                **medium,
            )
            surface_index += 1
            continue

        if isinstance(element, PlacedCubeSection):
            # A cage cube's openings (#450): a flat surface in air at the section's front (so
            # that its first surface is where every element's is), then one at each opening
            # plane, which blocks the rays outside the opening's outline.
            planes = cage_cubes.section_apertures(element)
            optic.surfaces.add(
                index=surface_index,
                radius=np.inf,
                thickness=planes[0][0] if planes else element.thickness + gap_after,
                is_stop=False,
                **medium,
            )
            surface_index += 1
            for plane_number, (depth_mm, opening) in enumerate(planes):
                if plane_number + 1 < len(planes):
                    thickness = planes[plane_number + 1][0] - depth_mm
                else:
                    thickness = element.back_z - (element.z + depth_mm) + gap_after
                optic.surfaces.add(
                    index=surface_index,
                    radius=np.inf,
                    thickness=thickness,
                    is_stop=False,  # a cube is never the stop
                    aperture=opening,
                    **medium,
                )
                surface_index += 1
            continue

        if isinstance(element, PlacedMirror) and element.is_off_axis:
            # An off-axis parabola (#376): its axes' origin where the path's axis meets the
            # face; the decentred parent, its round cut-out and the unfolding are
            # ``mirror_optiland``'s.
            optic.surfaces.add(
                index=surface_index, radius=np.inf, thickness=gap_after, is_stop=is_stop, **medium
            )
            give_off_axis_parabola(
                optic.surfaces.surfaces[surface_index],
                element,
                RIM_TOLERANCE_MM,
                _mirror_medium_index(state, element, wavelength_um),
            )
            surface_index += 1
            continue

        if isinstance(element, PlacedMirror) and element.is_curved:
            # A curved mirror at normal incidence (#373): the real face as the incoming light
            # sees it (Optiland's radius is -radius_mm), reflecting and unfolding the rays
            # (``mirror_optiland``), clipped by its round outline.
            assert element.radius_mm is not None
            optic.surfaces.add(
                index=surface_index,
                radius=-element.radius_mm,
                conic=element.conic,
                thickness=gap_after,
                is_stop=is_stop,
                aperture=_face_outline(element),
                **medium,
            )
            give_curved_mirror(
                optic.surfaces.surfaces[surface_index],
                element.focal_length_mm,
                _mirror_medium_index(state, element, wavelength_um),
            )
            surface_index += 1
            continue

        if isinstance(element, PlacedMirror):
            optic.surfaces.add(
                index=surface_index,
                radius=np.inf,
                thickness=gap_after,
                is_stop=is_stop,
                aperture=_face_outline(element),
                # Optiland turns a surface about x first and then about z
                # (``fold_mirrors.face_axes`` is the same).
                rx=math.radians(element.incidence_deg),
                rz=math.radians(element.turn_deg - 90.0),
                **medium,
            )
            mirror_surface = optic.surfaces.surfaces[surface_index]
            mirror_surface.geometry = _MirrorFace(mirror_surface.geometry.cs)
            if element.scan is not None:  # a scanning mirror (#375): turned ray by ray
                give_scanning_mirror(
                    mirror_surface, element.element_id, element.scan.pivot_depth_mm
                )
            surface_index += 1
            continue

        if element.objective is not None:
            # A datasheet objective (#355): a sphere about its object focus that bends the rays
            # by the sine condition (``objective_optiland``), clipped by its own back aperture.
            optic.surfaces.add(
                index=surface_index,
                radius=-element.objective.object_sphere_radius_mm,
                thickness=gap_after,
                is_stop=is_stop,
                **medium,
            )
            give_objective(optic.surfaces.surfaces[surface_index], element.objective)
            surface_index += 1
            continue

        if element.is_paraxial:
            # An ideal thin lens is one flat Optiland "paraxial" surface that bends every
            # ray as a perfect lens of focal length f would.
            optic.surfaces.add(
                index=surface_index,
                surface_type="paraxial",
                f=element.paraxial_focal_length_mm,
                thickness=gap_after,
                is_stop=is_stop,
                aperture=_radial_aperture(element.semi_aperture),
                **medium,
            )
            if element.aberrations is not None:  # a paraxial lens with aberrations (#323)
                give_aberrations(optic.surfaces.surfaces[surface_index], element)
            surface_index += 1
            continue

        if element.is_black_box:
            _add_black_box(optic, state, element, surface_index, gap_after, is_stop)
            surface_index += element.surface_count
            continue

        surfaces = element.surfaces_in_use()
        semi_apertures_mm = element.surface_semi_apertures_mm()
        # Fields launched as typed are centred on the first lens's front, where Optiland's
        # pupil must then be too (MTF, ZMX export); a filled stop is where it is.
        stop_surface = 0 if stop is None else stop_surface_number(element)
        for surface_number, surface in enumerate(surfaces):
            is_last_surface = surface_number == len(surfaces) - 1
            surface_settings: dict[str, object] = dict(
                **_shape_settings(surface),
                index=surface_index,
                thickness=gap_after if is_last_surface else surface.thickness_after,
                is_stop=is_stop and surface_number == stop_surface,
                aperture=_lens_aperture(element, semi_apertures_mm[surface_number]),
            )
            if element.rotation_deg != 0.0:  # turned about the axis (#365): Optiland's rz
                surface_settings["rz"] = math.radians(element.rotation_deg)
            # Behind the last surface is the gap's medium.
            surface_settings.update(
                medium if is_last_surface else _material(surface.material_after)
            )
            optic.surfaces.add(**surface_settings)
            if surface.is_cylinder:
                _paraxial_section(optic, surface_index, surface, is_quarter_turned(element))
            elif surface.aspheric_coefficients:
                _check_asphere_intersections(optic, surface_index)
            else:
                _meet_overlapping_surfaces(optic, surface_index)
            surface_index += 1
    # The image is in the gap's medium too: a ray's slope there is its slope in that medium.
    _add_image_surface(optic, state, surface_index, state.image_medium())
    # Optiland's paraxial calculations do not see a black box (``black_box_paraxial``).
    use_black_box_paraxial(optic)
    # A paraxial lens with aberrations takes its field from the light arriving (#323), found by
    # a paraxial trace of the centred system, before any lens is misaligned.
    set_arriving_vergences(optic, state)
    # Tilted flat plates (#425) are turned about their centres; a build with misaligned lenses
    # (a tolerance analysis, ``perturbation``) has them moved and turned.
    turn_tilted_plates(optic, state)
    misalign(optic, state)


def _add_black_box(
    optic: Optic,
    state: OpticalState,
    box: PlacedLens,
    surface_index: int,
    gap_after: float,
    is_stop: bool,
) -> None:
    """Add a black box (#266): the front of its body, where the surrogate bends the rays
    (``black_box.BlackBoxInteraction``), and its output plane, from which they go on. Turned
    round (``flipped``, #299) the light meets the output plane first, and leaves at the body's
    other end.

    Neither surface has a rim: what the lens blocks, the surrogate blocks. A surrogate was
    fitted in air, at its own wavelengths, so a box with another medium either side, or a
    beam of a wavelength it has no data for, is refused with ``ValueError``.

    Raises
    ------
    ValueError
        For a box in a medium other than air, or a field the box has no data for.
    """
    assert box.black_box is not None  # only boxes come here
    surrogate = whitebox.surrogate(box.black_box)
    index = state.elements.index(box)
    in_front = state.medium_at_source() if index == 0 else state.elements[index - 1].medium_after
    if in_front != materials.AIR or box.medium_after != materials.AIR:
        # Refused earlier wherever a bench is edited or opened (#270); this is the last guard
        raise ValueError(f"The black box {box.name} must have air on both sides.")
    check_black_box_wavelengths([box], [light.wavelength_nm for light in state.fields])
    optic.surfaces.add(
        index=surface_index,
        radius=np.inf,
        thickness=surrogate.body_length_mm,
        is_stop=is_stop,
        **_material(materials.AIR),
    )
    box_surface = optic.surfaces.surfaces[surface_index]
    # A plain Optiland surface that records where rays arrive, not where they leave from
    assert type(box_surface) is Surface
    box_surface.__class__ = BlackBoxSurface
    # Turned round, the first surface is the output plane, where the light arrives (#299)
    box_surface.interaction_model = BlackBoxInteraction(
        box_surface,
        surrogate,
        surrogate.output_plane_z_mm if box.flipped else surrogate.lens_front_z_mm,
        reverse=box.flipped,
    )
    optic.surfaces.add(
        index=surface_index + 1, radius=np.inf, thickness=gap_after, **_material(materials.AIR)
    )


def _add_image_surface(optic: Optic, state: OpticalState, index: int, medium: str) -> None:
    """Add the image surface, in ``medium``: flat or a sphere as a standard surface, and with
    unequal radii as a toroid (``image_surface``). It has no aperture: the image's clear opening
    (``OpticalState.image_semi_aperture_mm``) stops no ray in the trace, as Zemax's spot
    operands; the ray fan and the analyses of the light that gets through apply it
    (``image_surface.inside_image_aperture``)."""
    shape = image_shape(state)
    if shape.is_spherical:
        optic.surfaces.add(index=index, radius=shape.tangential_radius_mm, **_material(medium))
        return
    optic.surfaces.add(
        index=index,
        surface_type="toroidal",
        radius_x=shape.sagittal_radius_mm,  # Optiland's "radius of rotation"
        radius_y=shape.tangential_radius_mm,
        tol=TOROID_TOLERANCE_MM,
        **_material(medium),
    )


def _material(name: str) -> dict[str, BaseMaterial]:
    """The setting of ``surfaces.add`` for the material behind a surface. Optiland uses air
    when none is given, and rejects ``material=None``."""
    return {} if name == "air" else {"material": glass(name)}


def _mirror_medium_index(state: OpticalState, mirror: PlacedMirror, wavelength_um: float) -> float:
    """The index (at ``wavelength_um``) of the medium a curved mirror is in (#382).

    A mirror sends the light back into the medium in front of it, so unfolded the gaps either
    side of it hold one medium (``media.joined_gaps``).

    Raises
    ------
    ValueError
        If they do not: refused wherever a bench is edited or opened; this is the last guard.
    """
    index = next(number for number, element in enumerate(state.elements) if element is mirror)
    in_front = state.medium_behind(index - 1)
    behind = mirror.medium_after
    if in_front != behind:
        raise ValueError(
            f"The curved mirror {mirror.name} has {materials.material_label(in_front)} in front "
            f"and {materials.material_label(behind)} behind it: a mirror sends the light back "
            "into the medium in front of it, so give both gaps the same medium."
        )
    medium = _medium_behind(state, mirror)  # the medium the surface is given
    if medium == materials.AIR:
        return 1.0
    return float(np.ravel(glass(medium).n(wavelength_um))[0])


def _medium_behind(state: OpticalState, element: AnyElement) -> str:
    """The medium the light goes on in behind an element: its gap's. An element in front of
    the source plane (an aperture, with beams) only clips the rays, which start at the source
    plane, so for them it is the medium there."""
    if element.back_z <= state.source_z:
        return state.medium_at_source()
    return element.medium_after


def _lens_aperture(lens: PlacedLens, semi_aperture_mm: float) -> BaseAperture:
    """Optiland's aperture for a lens surface of this clear radius: round, or the lens's
    rectangle (in the surface's own axes, which are turned with the lens)."""
    if lens.rectangle_mm is None:
        return _radial_aperture(semi_aperture_mm)
    half_width, half_height = (size / 2.0 for size in lens.rectangle_mm)
    return _InclusiveRectangle(-half_width, half_width, -half_height, half_height)


def _shape_settings(surface: LensSurface) -> dict[str, object]:
    """The settings of ``surfaces.add`` that give a lens surface its shape."""
    if surface.is_cylinder:
        # Optiland's toroid: the curve in the y-z section, turned about an axis parallel to y
        # at ``radius_x``; flat in x-z, a cylinder, is ``inf`` (0 gives NaN).
        return {
            "surface_type": "toroidal",
            "radius_x": math.inf,
            "radius_y": surface.radius,
            "conic": surface.conic,
            "toroidal_coeffs_poly_y": list(surface.aspheric_coefficients),
            "tol": TOROID_TOLERANCE_MM,
        }
    settings: dict[str, object] = {"radius": surface.radius}
    if surface.conic != 0.0:
        settings["conic"] = surface.conic
    if surface.aspheric_coefficients:
        # Optiland finds where a ray meets an even asphere by iteration, which is slower, so
        # only a surface with aspheric terms is made one. A plain conic is solved exactly.
        settings["surface_type"] = "even_asphere"
        settings["coefficients"] = list(surface.aspheric_coefficients)
    return settings


# ------------------------------------------------ Optiland's paraxial trace of a cylinder
# Workaround for Optiland 0.6.3 (see optiland_fix.md): its paraxial trace is of the y-z section
# only, and reads a surface's ``geometry.radius`` alone, ignoring a toroid's x-z radius and the
# surface's turn about the axis (``rz``). A cylinder turned by 90 degrees would still have its
# power in y. So the ``radius`` of each cylinder's geometry is set to that of its section along
# y: its own radius unturned, flat turned by 90 degrees (``cylinders``). Every paraxial result
# (focal lengths, focal points, pupils, f-number) is then that of the y-z section, the one the
# side view shows. The real trace does not read ``radius``, beyond starting its iteration on the
# sphere of that radius. The x-z section's paraxial values come from a system with every lens
# turned a further 90 degrees (``cylinder_focus``). Not an Optiland bug: its paraxial trace is
# meant for systems of revolution. Keep this while Optiland has no paraxial trace of two
# sections.


def _paraxial_section(
    optic: Optic, surface_index: int, surface: LensSurface, quarter_turned: bool
) -> None:
    """Give a cylinder's Optiland geometry the radius of its section along y, for the
    paraxial trace (see above)."""
    radius = math.inf if quarter_turned else surface.radius
    optic.surfaces.surfaces[surface_index].geometry.radius = radius


# ------------------------------------------------------------ Optiland's even asphere
# Workaround for Optiland 0.6.3 (see optiland_fix.md; fixed upstream, not yet released). It
# finds where a ray meets an even asphere by iteration, and a ray for which that fails keeps
# the last guess: it is bent at a point off the surface, by up to hundreds of mm, and counts
# as light that gets through.
#
# The iteration also steps every ray until all have arrived, so a ray that misses the surface
# keeps the whole trace going to the last step (``max_iter``, 100): hundreds of ms a redraw
# with wide beams on a strongly aspheric lens (#161). So we iterate in two passes: all rays for
# a few steps, then, from the start and with all ``max_iter`` steps, only the rays still on
# their way. A ray whose distance or position on the surface has become NaN (it has left the
# region where the surface is defined) has missed: a Newton step keeps NaN as NaN, so it is not
# traced again. Each ray's iteration does not depend on the others, so every ray ends where it
# would in one pass of ``max_iter`` steps. Optiland's fix (PR #1192) stops misses early itself;
# remove the passes with the rest of this workaround.

# Steps in the first pass. Nearly every ray that meets the surface arrives within it; a few from
# far off axis need up to about 30 (ACL2520U-A and Edmund 85301 with 30 mm beams at 24 deg).
_FIRST_PASS_STEPS = 12


class _CheckedEvenAsphere(EvenAsphere):
    """Optiland's even asphere, with a ray it cannot place on the surface counted as missing."""

    def distance(self, rays, aperture=None):
        """How far each ray travels to the surface; NaN if no meeting point was found."""
        all_steps = self.max_iter
        # A ray far outside the lens can send the iteration to overflow. It is dropped here.
        with np.errstate(invalid="ignore", over="ignore"):
            self.max_iter = min(_FIRST_PASS_STEPS, all_steps)
            try:
                distance = np.array(super().distance(rays, aperture=aperture), dtype=float)
            finally:
                self.max_iter = all_steps
            off_surface_mm = self._off_surface_mm(rays, distance)
            on_the_way = np.isfinite(off_surface_mm) & (off_surface_mm >= self.tol)
            if all_steps > _FIRST_PASS_STEPS and on_the_way.any():
                distance[on_the_way] = super().distance(
                    _some_rays(rays, on_the_way), aperture=aperture
                )
                off_surface_mm = self._off_surface_mm(rays, distance)
        # ``tol`` is Optiland's own test (in mm) of whether the iteration has arrived.
        return np.where(off_surface_mm < self.tol, distance, np.nan)

    def _off_surface_mm(self, rays, distance):
        """How far from the surface (along z) each ray ends after travelling ``distance``."""
        sag = self.sag(rays.x + distance * rays.L, rays.y + distance * rays.M)
        return np.abs(sag - (rays.z + distance * rays.N))


def _some_rays(rays: RealRays, chosen: np.ndarray) -> RealRays:
    """A copy of the chosen rays (a boolean mask), for a later pass on the asphere."""
    return RealRays(
        *(np.asarray(getattr(rays, name))[chosen] for name in "xyzLMN"),
        intensity=np.asarray(rays.i)[chosen],
        wavelength=np.asarray(rays.w)[chosen],
    )


def _check_asphere_intersections(optic: Optic, surface_index: int) -> None:
    """Give one even-asphere surface of the system the geometry above."""
    surface = optic.surfaces.surfaces[surface_index]
    geometry = surface.geometry
    surface.geometry = _CheckedEvenAsphere(
        geometry.cs,
        geometry.radius,
        geometry.k,
        tol=geometry.tol,
        max_iter=geometry.max_iter,
        coefficients=geometry.coefficients,
    )


# ------------------------------------------------ Optiland's sphere where lens rims overlap
# Workaround for Optiland 0.6.3 (see optiland_fix.md; evaluation Upstream issue). A ray goes to
# the nearer root of a sphere or conic only if that root lies ahead of it. Where one lens
# surface bulges past the vertex plane of the next (rims that touch or overlap: the sag of
# the first at the rim is more than the gap), the ray leaves the first surface a little beyond
# the second. The meeting point is then a short way back along the ray, Optiland takes the far
# side of the sphere instead, and the ray is lost at its aperture. Zemax meets the surface
# nearest its vertex plane, forward or back, and passes the ray (US08964096-2: 9 of the 331 rays
# of the 16 degree field, #226).


class _ConicNearestVertexPlane(StandardGeometry):
    """Optiland's sphere or conic, where a ray that started just beyond the surface meets the
    point on the surface nearest its vertex plane, as in Zemax, not the far side."""

    def distance(self, rays, aperture=None):
        """How far each ray travels to the surface (negative for a short way back)."""
        distance = np.asarray(super().distance(rays, aperture=aperture), dtype=float)
        radius, conic_plus_one = float(self.radius), 1.0 + float(self.k)
        x, y, z, L, M, N = (np.asarray(getattr(rays, name), dtype=float) for name in "xyzLMN")
        # The two roots of the ray's meeting with the surface, a t^2 + b t + c = 0 as Optiland
        # writes it, and where along z each is.
        quadratic = L * L + M * M + conic_plus_one * N * N
        linear = 2.0 * (L * x + M * y + N * (conic_plus_one * z - radius))
        constant = x * x + y * y + z * (conic_plus_one * z - 2.0 * radius)
        with np.errstate(invalid="ignore", divide="ignore"):
            root = np.sqrt(linear * linear - 4.0 * quadratic * constant)
            candidates = [(-linear + sign * root) / (2.0 * quadratic) for sign in (-1.0, 1.0)]
            height = [z + root_distance * N for root_distance in candidates]
            # Only the half of the sphere that holds the vertex counts.
            on_vertex_side = [1.0 - conic_plus_one * h / radius >= 0.0 for h in height]
            nearer_vertex = [
                np.where(ok, np.abs(h), np.inf) for ok, h in zip(on_vertex_side, height)
            ]
        pick = np.argmin(nearer_vertex, axis=0)
        nearest = np.where(pick == 0, candidates[0], candidates[1])
        # Only a short way back is changed: a ray that is on the surface already (a zero
        # distance, as at cemented surfaces) or has one ahead of it keeps Optiland's answer.
        roundoff = 4.0 * np.finfo(float).eps * (x * x + y * y + np.abs(z) * (2.0 * abs(radius)))
        behind = np.isfinite(nearest) & (nearest < 0.0) & (np.abs(constant) > roundoff)
        return np.where(behind & (nearest < distance), nearest, distance)


def _meet_overlapping_surfaces(optic: Optic, surface_index: int) -> None:
    """Give one sphere or conic surface of the system the geometry above."""
    surface = optic.surfaces.surfaces[surface_index]
    geometry = surface.geometry
    if type(geometry) is StandardGeometry:  # not an even asphere, which has its own solve
        surface.geometry = _ConicNearestVertexPlane(geometry.cs, geometry.radius, geometry.k)


class _MirrorFace(Plane):
    """The plane of a fold mirror's face: a ray that would meet its back does not meet it.

    Traced unfolded, light goes on through the face, so a ray on the wrong side of it (its
    angle to the normal 90 degrees or more, as with a steep mirror and a wide field) would
    count as reflected. It gets NaN, as any ray that misses a surface does.
    """

    def distance(self, rays):
        """How far each ray travels to the face; NaN if it would meet the back of it."""
        # In the face's own axes its z is the side the unfolded light goes on to.
        return np.where(rays.N > 0.0, super().distance(rays), np.nan)


def _face_outline(mirror: PlacedMirror) -> BaseAperture:
    """Optiland's aperture for a fold mirror, in the face's own axes: x across the tilt and y
    along it (+y towards the side the light turns to, so an offset face's centre is at
    -``offset_mm``, as in ``fold_mirrors.rim_points``)."""
    half_width, half_length = mirror.half_width_mm, mirror.half_length_mm
    centre_y = -mirror.offset_mm
    if mirror.shape == MirrorShape.RECTANGLE:
        return _InclusiveRectangle(
            -half_width, half_width, centre_y - half_length, centre_y + half_length
        )
    if mirror.shape == MirrorShape.ELLIPSE or centre_y != 0.0:  # a round face off centre too
        return _InclusiveEllipse(a=half_width, b=half_length, offset_y=centre_y)
    return _radial_aperture(half_width)


class ObstructionAperture(BaseAperture):
    """Optiland's aperture for an obstruction (#374): it lets through every ray but those that
    meet the body or a vane (``obstructions.blocked``).

    Optiland's own apertures are openings; this is the reverse, with spider vanes, so it is
    RayCrafter's. ``r_max`` is the largest float, so that code reading a rim's radius (for a
    flat surface, which has no sag) finds one.
    """

    r_max = float(np.finfo(float).max)

    def __init__(self, obstruction: PlacedObstruction) -> None:
        self.obstruction = obstruction
        self.seen_through = False  # set by ``obstructions_seen_through``

    @property
    def extent(self) -> tuple[float, float, float, float]:
        """The body's extent in x and y (mm); the vanes have no end."""
        half_width = self.obstruction.half_width_mm
        half_height = self.obstruction.half_height_mm
        x, y = self.obstruction.centre_x_mm, self.obstruction.centre_y_mm
        return x - half_width, x + half_width, y - half_height, y + half_height

    def contains(self, x, y):
        """True for each point the light gets through: not on the body or a vane."""
        if self.seen_through:
            return np.ones(np.broadcast(np.asarray(x), np.asarray(y)).shape, dtype=bool)
        # Inclusive like every rim: a ray exactly on the obstruction's edge passes, so the
        # tolerance shrinks the obstruction (it widens the openings).
        return ~obstructions.blocked(
            self.obstruction, np.asarray(x), np.asarray(y), shrink_mm=RIM_TOLERANCE_MM
        )

    def scale(self, scale_factor: float) -> None:
        """Not used: RayCrafter rebuilds the system rather than scaling it."""
        raise NotImplementedError("An obstruction is not scaled")


@contextlib.contextmanager
def obstructions_seen_through(optic: Optic) -> Iterator[None]:
    """Within this block, the system's obstructions block nothing (#374).

    For the rays that are references rather than light: chief rays (field curvature,
    distortion, telecentricity, the image heights of the summary) and the rays that find the
    pupils, the f-number and the glass path. A central obstruction blocks every chief ray, and
    Zemax traces those through obscurations too. The light itself (spots, wavefront, PSF, MTF,
    vignetting, detector) is always traced with them blocking.
    """
    apertures = [
        surface.aperture
        for surface in optic.surfaces.surfaces
        if isinstance(surface.aperture, ObstructionAperture)
    ]
    for aperture in apertures:
        aperture.seen_through = True
    try:
        yield
    finally:
        for aperture in apertures:
            aperture.seen_through = False


def _opening(aperture: PlacedAperture) -> RadialAperture:
    """Optiland's aperture for a set iris."""
    assert aperture.diameter_mm is not None  # open ones have no surface
    if aperture.diameter_mm == 0.0:
        # r_max=0 alone would let a ray exactly on the axis through; asking for a radius of at
        # least CLOSED_INNER_RADIUS_MM as well leaves no ray that qualifies.
        return RadialAperture(r_max=0.0, r_min=CLOSED_INNER_RADIUS_MM)
    return _radial_aperture(aperture.diameter_mm / 2.0)
