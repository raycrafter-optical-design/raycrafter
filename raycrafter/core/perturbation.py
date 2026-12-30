"""Build errors applied to a design: what a real build of it differs by (#252).

A tolerance analysis (``tolerancing``) asks how a design performs when each lens is a little off
where and what it should be. Those errors are given per element as ``ElementErrors`` and
applied by ``perturbed``, which returns a copy of the design; the bench itself never holds them
and the window never shows them.

Two kinds of error are applied in two places:

- **Changes of a lens and of the spacing** go into the copy itself. A focal-length error
  scales every radius of the lens by (1 + error), so every curvature by 1 / (1 + error), which
  scales the focal length of a thin lens by exactly that and of a thick one very nearly; a
  conic constant and aspheric terms are left as they are. A centre-thickness error thickens
  the first glass the light meets. Both it and a gap error move every element behind (and the
  image plane) along the axis, as a thicker lens or spacer would in a lens tube. A separate
  evaluation plane (#245) goes with the lens behind it (``_evaluation_plane_shift``).
- **Misalignments** (decentre, tilt and wedge) cannot be described by the bench, which holds
  only centred surfaces. They go with the copy (``PerturbedState.misalignments``) and are
  applied when its Optiland system is built (``optic_builder`` calls ``misalign``), by moving
  and turning each surface's coordinate system. A decentre moves the whole lens across the
  axis. A tilt turns the whole lens about its centre (the middle of its thickness, on the
  axis), as a lens rocking in its seat would. A wedge turns the back surface alone about its
  vertex: a centring error of the glass, as a vendor's "centration" or "wedge" figure gives it.
  A turn turns the whole lens about its own axis, after the way it is placed: a cylinder whose
  axis is set a little off 0 or 90 degrees (#402); nothing for a round lens.

Directions: x and y are as on the bench (y up). "Tilt x" turns the lens about the x axis and
"tilt y" about the y axis, both by the right-hand rule (Optiland's ``rx`` and ``ry``); the
sign matters only to tell two errors apart, as tolerances are symmetric.

**The source** (#254) takes errors too, under the key ``SOURCE_INDEX`` (-1, as
``gaps.SOURCE_GAP_INDEX`` names the gap in front of the first lens): where the light comes
from, the scanner, the input beam or the object, placed by hand. Its decentre moves the light
across the axis, its tilt turns it, and its ``gap_mm`` moves the source plane away from the
first lens (``perturbed``), so these are errors of the source against the lenses and the image
plane, which stay where they are. The decentre and tilt change the light itself, not the
design, so they are applied to the fields traced (``moved_light``): a beam's offset, angle and
vergence, or an object point's position.

A tilt turns all the beams together, as one body (the laser and the scanner on one plate, or a
collimated scene), about the point where the axis crosses the source plane. That is not the same as
adding the tilt to each beam's two angles: for a beam off the axis in both x and y the sum is out
by about tilt x tan(angle_x) x tan(angle_y) (#257). The tilt of an object is left out: a point
sends light every way, so for it alone a tilt changes nothing, but a tilted object would also have
its points off the axis nearer to the lens or further from it, by their height times the tilt, and
every object point here is on the one source plane (``tolerance_analyses`` says so in its notes).

**Light sent back through the same lenses** (#588): a lens met twice has one set of errors, given for
its first pass, and the way back is made from the first pass as built (``return_pass_errors``).

**An assembly** moved as one body (#611) has errors under a key of its own, given to its lenses first
(``assembly_errors``).

**Mirrors** (#613), flat, scanning, curved or off-axis, are moved and turned as one rigid body while
the axis and the parts behind stay where they are, so an error steers the light (``mirror_errors``).

Lenses, mirrors and the source take errors. An aperture, an obstruction, a part of a cage cube and a
beam splitter cube are left as they are: only the gap behind one may be wrong, and any other error
given for it is refused. It has no Qt code.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field, fields, replace
from typing import Any

import numpy as np
from optiland.optic import Optic

from raycrafter.core.mirror_errors import (
    MirrorMisalignment,
    changed_mirror,
    mirror_error_problem,
    mirror_misalignment,
)
from raycrafter.core.mirror_optiland import displace_mirror
from raycrafter.core.plate_tilt import own_turn, place_turned, rotation_xy, rotation_z
from raycrafter.core.prescription import LensSurface
from raycrafter.core.state import (
    ON_PLANE_TOLERANCE_MM,
    AnyElement,
    AnyField,
    BeamField,
    EvaluatedState,
    OpticalState,
    PlacedLens,
    PlacedMirror,
    is_beam_splitter_cube,
)
from raycrafter.lenscatalog import cousa

# The key of the source's errors in a build's errors (see the module docstring): not an element.
SOURCE_INDEX = -1
MOST_GLASSES_LOOSE = 4  # in one part with air inside: more is an objective, aligned by its maker
SOURCE_KEY = "source"  # its key in errors given in plain numbers (``errors_from_plain``)

# The errors of ``ElementErrors``, by name; each is a number that is 0 for a perfect build.
ERROR_KINDS = (
    "decentre_x_mm",
    "decentre_y_mm",
    "decentre_z_mm",
    "tilt_x_deg",
    "tilt_y_deg",
    "wedge_x_deg",
    "wedge_y_deg",
    "focal_length_percent",
    "centre_thickness_mm",
    "gap_mm",
    "turn_deg",
)


@dataclass(frozen=True)
class ElementErrors:
    """How one element of a build differs from the design. All are 0 for a perfect build.

    Attributes
    ----------
    decentre_x_mm, decentre_y_mm : float
        The lens or mirror moved across the axis, in x and y.
    tilt_x_deg, tilt_y_deg : float
        The lens turned about its centre, about the x and the y axis; a mirror about the point
        where the axis meets its face.
    wedge_x_deg, wedge_y_deg : float
        The back surface turned about its vertex, about the x and the y axis (a centring
        error of the glass).
    focal_length_percent : float
        The focal length longer by this percentage: the shape of every surface scaled by
        (1 + it / 100), aspheric terms included, and the air inside the lens.
    centre_thickness_mm : float
        The first glass of the lens thicker by this much.
    gap_mm : float
        The air gap behind the element longer by this much.
    turn_deg : float
        The lens turned about its own axis (from +x towards +y), as a cylinder set off its
        place in its holder; a mirror turned in its mount, about the axis in front of it.
    decentre_z_mm : float
        The lens or mirror alone moved along the axis, towards +z; everything else stays put
        (unlike ``gap_mm``). A tolerance analysis draws it for mirrors only.
    """

    decentre_x_mm: float = 0.0
    decentre_y_mm: float = 0.0
    tilt_x_deg: float = 0.0
    tilt_y_deg: float = 0.0
    wedge_x_deg: float = 0.0
    wedge_y_deg: float = 0.0
    focal_length_percent: float = 0.0
    centre_thickness_mm: float = 0.0
    gap_mm: float = 0.0
    turn_deg: float = 0.0
    decentre_z_mm: float = 0.0

    @property
    def is_zero(self) -> bool:
        """True if the element is as designed."""
        return all(getattr(self, name) == 0.0 for name in ERROR_KINDS)

    def plus(self, other: ElementErrors) -> ElementErrors:
        """Both sets of errors together (each error the sum of the two)."""
        return ElementErrors(
            **{name: getattr(self, name) + getattr(other, name) for name in ERROR_KINDS}
        )

    def to_dict(self) -> dict[str, float]:
        """The errors that are not 0, by name (``ERROR_KINDS``)."""
        return {name: getattr(self, name) for name in ERROR_KINDS if getattr(self, name) != 0.0}


def errors_from_plain(data: Mapping[Any, Mapping[str, float]]) -> dict[int, ElementErrors]:
    """Build errors given in plain numbers, e.g. ``{2: {"decentre_y_mm": 0.08}}``, as
    ``perturbed`` takes them (for scripts and agents). The keys are element indices, as
    numbers or as text (from JSON), or ``SOURCE_KEY`` ("source") for the source's errors.

    Raises
    ------
    ValueError
        For a name that is not one of ``ERROR_KINDS``, or a value that is not a number.
    """
    errors = {}
    for key, values in data.items():
        index = SOURCE_INDEX if key == SOURCE_KEY else key
        unknown = [name for name in values if name not in ERROR_KINDS]
        if unknown:
            raise ValueError(
                f"Unknown build errors {unknown}: choose from {', '.join(ERROR_KINDS)}"
            )
        try:
            errors[int(index)] = ElementErrors(**{name: float(v) for name, v in values.items()})
        except (TypeError, ValueError) as error:
            raise ValueError(f"The errors of element {index} must be numbers") from error
    return errors


@dataclass(frozen=True)
class Misalignment:
    """Where one lens's surfaces are moved and turned to (see the module docstring).
    ``wedge_is_in_front`` is for a lens met again from behind: its wedged surface comes first."""

    decentre_x_mm: float = 0.0
    decentre_y_mm: float = 0.0
    tilt_x_deg: float = 0.0
    tilt_y_deg: float = 0.0
    wedge_x_deg: float = 0.0
    wedge_y_deg: float = 0.0
    turn_deg: float = 0.0
    wedge_is_in_front: bool = False
    decentre_z_mm: float = 0.0


@dataclass
class PerturbedState(OpticalState):
    """A design with misaligned parts: what ``perturbed`` returns when some lens is decentred,
    tilted or wedged, or some mirror is off its place.

    Attributes
    ----------
    misalignments : dict
        By element id, each misaligned lens's ``Misalignment`` or mirror's ``MirrorMisalignment``,
        applied by ``optic_builder`` (``misalign``). Compared, so that two designs that differ
        only in them are not taken for the same.
    """

    misalignments: dict[str, Misalignment | MirrorMisalignment] = field(default_factory=dict)


@dataclass
class PerturbedEvaluatedState(EvaluatedState, PerturbedState):
    """A design with misaligned lenses, cut off at its evaluation plane: what
    ``evaluation_plane.cut_off`` returns for a ``PerturbedState``, so that the misalignments
    of the lenses kept are still applied when it is built."""


def perturbed(state: OpticalState, errors: Mapping[int, ElementErrors]) -> OpticalState:
    """A copy of the design with build errors applied (see the module docstring).

    Parameters
    ----------
    state : OpticalState
        The design; it is not changed.
    errors : mapping of int to ElementErrors
        By element index, the errors of that element. An element left out is perfect. Under
        ``SOURCE_INDEX``, the source's: only its ``gap_mm`` changes the design (the source plane
        moved that much further from the first lens); its decentre and tilt are applied to the
        light (``moved_light``).

    Raises
    ------
    ValueError
        If a lens is left with no glass, an error is given for an element that cannot have it
        (``_error_problem``), or for the way back of a return pass
        when it belongs to the first pass (``return_pass_errors.misplaced_error``).

    Returns
    -------
    OpticalState
        A ``PerturbedState`` if some lens or mirror is misaligned, else a plain copy. Elements without
        errors are shared with ``state``, not copied: the result is for analyses, which do not
        change it.
    """
    # Imported here: it needs the media, whose module needs ``optic_builder``, which needs this one
    from raycrafter.core import assembly_errors, return_pass_errors
    from raycrafter.core.return_pass import layout

    errors = assembly_errors.spread(state, errors)

    if problem := return_pass_errors.misplaced_error(state, errors) or _error_problem(
        state, errors
    ):
        raise ValueError(problem)
    places = layout(state)
    elements: list[AnyElement] = []
    misalignments: dict[str, Misalignment | MirrorMisalignment] = {}
    shift_mm = 0.0  # how far the elements from here on have moved along the axis
    front_shift_mm = []  # how far the front of each element has moved along the axis
    back_shift_mm = []  # and its back
    for index, element in enumerate(state.elements):
        element_errors = errors.get(index, ElementErrors())
        if places is not None and places.is_return(index):
            if index == places.mirror + 1:
                elements += return_pass_errors.way_back(state, elements, misalignments)
            made = elements[index]
            front_shift_mm.append(made.z - element.z)
            back_shift_mm.append(made.back_z - element.back_z)
            if index == places.last:
                shift_mm = return_pass_errors.shift_behind_mm(state, elements, back_shift_mm)
                shift_mm += element_errors.gap_mm
            continue
        moved = element if shift_mm == 0.0 else replace(element, z=element.z + shift_mm)
        front_shift_mm.append(shift_mm)
        if isinstance(moved, PlacedLens) and not element_errors.is_zero:
            moved = _changed_lens(moved, element_errors)
            shift_mm += moved.thickness - element.thickness
            misalignment = _misalignment(element_errors)
            if misalignment is not None and moved.surface_count:
                misalignments[moved.element_id] = misalignment
        elif isinstance(moved, PlacedMirror) and not element_errors.is_zero:
            moved = changed_mirror(moved, element_errors)
            displaced = mirror_misalignment(element_errors)
            if displaced is not None:
                misalignments[moved.element_id] = displaced
        back_shift_mm.append(shift_mm)
        shift_mm += element_errors.gap_mm
        elements.append(moved)
    # The last gap moves the image plane with the elements, so the distance from the last
    # element to it is kept; a refocus (``tolerancing``) then sets it.
    values = {each.name: getattr(state, each.name) for each in fields(OpticalState) if each.init}
    values.update(elements=elements, image_z=state.image_z + shift_mm)
    source_errors = errors.get(SOURCE_INDEX)
    if source_errors is not None and source_errors.gap_mm != 0.0:
        values.update(source_z=state.source_z - source_errors.gap_mm)
    if state.evaluation_z is not None:
        values.update(
            evaluation_z=state.evaluation_z
            + _evaluation_plane_shift(state, state.evaluation_z, front_shift_mm, back_shift_mm)
        )
    if not misalignments:
        return OpticalState(**values)
    return PerturbedState(**values, misalignments=misalignments)


def _error_problem(state: OpticalState, errors: Mapping[int, ElementErrors]) -> str | None:
    """Why these errors cannot be a build's, for one given to an element that cannot have it; None
    if they can. Leaving it out would hide that it was not tried. A beam splitter cube (#592) moved
    or turned would move or turn the light at its diagonal, which the straight path has no place
    for; apertures, obstructions and the parts of a cage cube are not moved."""
    for index, given in errors.items():
        if index == SOURCE_INDEX:
            continue
        element = state.elements[index]
        if isinstance(element, PlacedMirror):
            if problem := mirror_error_problem(element, given):
                return problem
            continue
        can_be_off = isinstance(element, PlacedLens) and not is_beam_splitter_cube(element)
        if not can_be_off and not replace(given, gap_mm=0.0).is_zero:
            return (
                f"{element.name} is taken as perfectly made and placed: only the gap "
                "behind it (gap_mm) can have an error"
            )
    return None


def _evaluation_plane_shift(
    state: OpticalState, plane_z: float, front_shift_mm: list[float], back_shift_mm: list[float]
) -> float:
    """How far a separate evaluation plane moves along the axis with the build's errors: it
    goes with the element behind it, so it keeps its distance from that lens (Rob, #253; a
    detector or relay held from the lens it feeds), and so an error of the gap it is in, a
    thickness or a gap in front of it carries it along.

    Two edges. With no element behind it (the plane is beyond the last lens) it keeps its
    distance from the back of the element in front, as the image plane does from the last lens.
    A plane on the back face of the element in front keeps to that face (zero distance, so a
    negative gap error cannot push it into the lens), unless it is also on the front face of
    the element behind (touching lenses), where it goes with that one as a plane on its front
    face does. An element is in front when its back is at or before the plane
    (``evaluation_plane.cut_off``). A plane near a face, closer than a gap error, is kept out
    of the lens in front too: inside it, that lens would count as behind it and be cut off.
    """
    behind = next(
        (i for i, e in enumerate(state.elements) if e.back_z > plane_z + ON_PLANE_TOLERANCE_MM),
        len(state.elements),
    )  # the first element behind the plane
    if behind == len(state.elements):
        return back_shift_mm[-1] if back_shift_mm else 0.0
    on_back_face = (
        behind > 0 and plane_z - state.elements[behind - 1].back_z <= ON_PLANE_TOLERANCE_MM
    )
    on_front_face = state.elements[behind].z - plane_z <= ON_PLANE_TOLERANCE_MM
    if on_back_face and not on_front_face:
        return back_shift_mm[behind - 1]
    if behind == 0:
        return front_shift_mm[0]
    back_of_lens_in_front_z = state.elements[behind - 1].back_z + back_shift_mm[behind - 1]
    return max(plane_z + front_shift_mm[behind], back_of_lens_in_front_z) - plane_z


def moved_light(light: AnyField, errors: ElementErrors) -> AnyField:
    """A field as a source with ``errors`` sends it (see the module docstring): a beam turned
    with the source by the tilt (``_turned_beam``), then moved across the axis by the decentre.
    Tilt x turns about the x axis by the right-hand rule, so a positive one sends a beam down
    (-y); tilt y sends it to +x, as for a lens (``misalign``)."""
    if isinstance(light, BeamField):
        beam = _turned_beam(light, errors.tilt_x_deg, errors.tilt_y_deg)
        return replace(
            beam,
            offset_x_mm=beam.offset_x_mm + errors.decentre_x_mm,
            offset_mm=beam.offset_mm + errors.decentre_y_mm,
            pivot_z_mm=None,  # its offset is now set, not worked out from a pivot
        )
    return replace(
        light,
        height_x_mm=light.height_x_mm + errors.decentre_x_mm,
        height_y_mm=light.height_y_mm + errors.decentre_y_mm,
    )


def _turned_beam(beam: BeamField, tilt_x_deg: float, tilt_y_deg: float) -> BeamField:
    """A beam turned with its source, as one body with the other beams, about the point where the
    axis crosses the source plane (x first, then y, as ``misalign`` turns a lens).

    A beam is described where it crosses the source plane, so its turned central ray is followed
    from where its start was carried to (in front of the plane or behind it, for a beam off the
    axis) back to that plane. The point a beam with vergence comes from or goes to is turned too,
    which changes its distance from the plane.

    Its diameter and vignetting stay as they are. (The turned beam's cut through the plane is
    very slightly oval, by the tilt times the beam's slope: 0.03 % for 5 arcminutes at 10 degrees.)
    """
    if tilt_x_deg == 0.0 and tilt_y_deg == 0.0:
        return beam
    turn = rotation_xy(tilt_x_deg, tilt_y_deg)
    slopes = np.tan(np.radians([beam.angle_x_deg, beam.angle_deg]))
    along = turn @ np.array([*slopes, 1.0])  # its central ray, over 1 mm of z
    start = turn @ np.array([beam.offset_x_mm, beam.offset_mm, 0.0])
    turned_slopes = along[:2] / along[2]
    offset_x_mm, offset_y_mm = start[:2] - start[2] * turned_slopes
    angle_x_deg, angle_y_deg = np.degrees(np.arctan(turned_slopes))
    # The common point is start + along / vergence, so this far in z from the plane
    vergence_per_mm = beam.vergence_dioptres / 1000.0
    vergence_dioptres = beam.vergence_dioptres / (along[2] + vergence_per_mm * start[2])
    return replace(
        beam,
        angle_x_deg=float(angle_x_deg),
        angle_deg=float(angle_y_deg),
        offset_x_mm=float(offset_x_mm),
        offset_mm=float(offset_y_mm),
        vergence_dioptres=float(vergence_dioptres),
    )


def glass_count(lens: PlacedLens) -> int:
    """How many glasses a lens is made of: 1 for a singlet, 2 for a doublet; 0 if ideal."""
    return sum(surface.material_after != "air" for surface in lens.surfaces[:-1])


def is_known_only_as_a_whole(lens: PlacedLens) -> bool:
    """True for a lens whose insides are not toleranced, only how it is mounted: a black box, and an
    objective from its published lenses (as ``cousa``: one part of more than ``MOST_GLASSES_LOOSE`` glasses
    with air between them), which is bought as one aligned body."""
    if lens.is_black_box or cousa.is_cousa(lens.part_number):
        return True
    has_air_inside = any(surface.material_after == "air" for surface in lens.surfaces[:-1])
    return has_air_inside and glass_count(lens) > MOST_GLASSES_LOOSE


def _changed_lens(lens: PlacedLens, errors: ElementErrors) -> PlacedLens:
    """The lens with its focal length and centre thickness changed. A flipped lens comes back
    unflipped with its surfaces in the order the light meets them, so that "first glass" means
    the first the light meets."""
    scale = 1.0 + errors.focal_length_percent / 100.0
    if lens.is_black_box:
        return lens  # its surrogate is as fitted: its power and length cannot be changed
    if is_known_only_as_a_whole(lens):
        return lens  # one bought body, aligned by its maker (``tolerances``)
    if lens.objective is not None:
        # The datasheet's focal length is the error's: a stated pupil stays, an unstated one (2 f NA,
        # f behind) follows the new f; NA, index and working distance stay
        scaled = replace(lens.objective, focal_length_mm=lens.objective.focal_length_mm * scale)
        return replace(lens, objective=scaled, paraxial_focal_length_mm=scaled.focal_length_mm)
    if lens.is_paraxial:
        assert lens.paraxial_focal_length_mm is not None  # a paraxial lens has one
        return replace(lens, paraxial_focal_length_mm=lens.paraxial_focal_length_mm * scale)
    used = lens.surfaces_in_use()
    # A part with air inside is scaled with its spaces: its lenses belong together (#611)
    has_air_inside = any(surface.material_after == "air" for surface in used[:-1])
    surfaces: list[LensSurface] = [
        replace(
            surface,
            radius=surface.radius * scale,
            thickness_after=surface.thickness_after * (scale if has_air_inside else 1.0),
            # The same shape, larger: otherwise an asphere no longer corrects itself (#611)
            aspheric_coefficients=tuple(
                value * scale ** (1 - 2 * power)
                for power, value in enumerate(surface.aspheric_coefficients, start=1)
            ),
        )
        for surface in used
    ]
    if errors.centre_thickness_mm != 0.0:
        first_glass = next(
            number for number, surface in enumerate(surfaces) if surface.material_after != "air"
        )
        thickness_mm = surfaces[first_glass].thickness_after + errors.centre_thickness_mm
        if thickness_mm <= 0.0:
            raise ValueError(
                f"A centre-thickness error of {errors.centre_thickness_mm:g} mm leaves "
                f"{lens.name} no glass"
            )
        surfaces[first_glass] = replace(surfaces[first_glass], thickness_after=thickness_mm)
    return replace(lens, surfaces=surfaces, flipped=False)


def _misalignment(errors: ElementErrors) -> Misalignment | None:
    """The misalignment part of a set of errors; None if there is none."""
    misalignment = Misalignment(
        **{
            each.name: getattr(errors, each.name)
            for each in fields(Misalignment)
            if each.name in ERROR_KINDS
        }
    )
    return None if misalignment == Misalignment() else misalignment


def misalign(optic: Optic, state: OpticalState) -> None:
    """Move and turn the surfaces of the misaligned lenses and mirrors of a ``PerturbedState`` in its
    Optiland system (see the module docstring); nothing for any other design.

    Each lens is turned as one body about its centre (``plate_tilt.place_turned``): by its
    tilt error, after the way it is placed on the bench (turned about the axis, a flat plate
    tilted, ``plate_tilt.own_turn``), which its turn error adds to; its back surface further by
    the wedge. A mirror is moved and turned by ``mirror_optiland.displace_mirror``. Called by ``optic_builder``
    once every surface is added.
    """
    misalignments = getattr(state, "misalignments", None)
    if not misalignments:
        return
    for index, element in enumerate(state.elements):
        misalignment = misalignments.get(element.element_id)
        if misalignment is None:
            continue
        first, last = state.surface_range(index)
        if isinstance(misalignment, MirrorMisalignment):
            displace_mirror(
                optic.surfaces.surfaces[first],
                np.array(misalignment.offset_mm),
                np.array(misalignment.turn),
            )
            continue
        assert isinstance(element, PlacedLens)  # only lenses and mirrors are misaligned
        place_turned(
            optic,
            first,
            last,
            rotation_xy(misalignment.tilt_x_deg, misalignment.tilt_y_deg)
            @ own_turn(element)
            @ rotation_z(misalignment.turn_deg),
            offset=np.array(
                [
                    misalignment.decentre_x_mm,
                    misalignment.decentre_y_mm,
                    misalignment.decentre_z_mm,
                ]
            ),
            wedge=rotation_xy(misalignment.wedge_x_deg, misalignment.wedge_y_deg),
            wedge_is_in_front=misalignment.wedge_is_in_front,
        )
