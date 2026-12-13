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

Directions: x and y are as on the bench (y up). "Tilt x" turns the lens about the x axis and
"tilt y" about the y axis, both by the right-hand rule (Optiland's ``rx`` and ``ry``); the
sign matters only to tell two errors apart, as tolerances are symmetric.

**The source** (#254) takes errors too, under the key ``SOURCE_INDEX`` (-1, as
``gaps.SOURCE_GAP_INDEX`` names the gap in front of the first lens): where the light comes
from, the scanner, the input beam or the object, placed by hand. Its decentre moves the light
across the axis, its tilt turns it, and its ``gap_mm`` moves the source plane away from the
first lens (``perturbed``), so these are errors of the source against the lenses and the image
plane, which stay where they are. The decentre and tilt change the light itself, not the
design, so they are applied to the fields traced (``moved_light``): a beam's offset and angle,
or an object point's position (its tilt changes nothing: its rays fill the pupil whatever way
it faces). With the scan mirror on, a beam's offset moves the mirror across
(``ray_launch.launch_rays``) and its angle turns the scan: a scanner placed off the axis, or
turned in its mount. A tilt turns the light about where it crosses the source plane.

Only lenses and the source take errors; apertures and fold mirrors are left as they are. It
has no Qt code.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field, fields, replace
from typing import Any

import numpy as np
from optiland.optic import Optic

from raycrafter.core.prescription import LensSurface
from raycrafter.core.state import (
    ON_PLANE_TOLERANCE_MM,
    AnyField,
    BeamField,
    EvaluatedState,
    OpticalState,
    PlacedLens,
)

# The key of the source's errors in a build's errors (see the module docstring): not an element.
SOURCE_INDEX = -1
SOURCE_KEY = "source"  # its key in errors given in plain numbers (``errors_from_plain``)

# The errors of ``ElementErrors``, by name; each is a number that is 0 for a perfect build.
ERROR_KINDS = (
    "decentre_x_mm",
    "decentre_y_mm",
    "tilt_x_deg",
    "tilt_y_deg",
    "wedge_x_deg",
    "wedge_y_deg",
    "focal_length_percent",
    "centre_thickness_mm",
    "gap_mm",
)


@dataclass(frozen=True)
class ElementErrors:
    """How one element of a build differs from the design. All are 0 for a perfect build.

    Attributes
    ----------
    decentre_x_mm, decentre_y_mm : float
        The lens moved across the axis, in x and y.
    tilt_x_deg, tilt_y_deg : float
        The lens turned about its centre, about the x and the y axis.
    wedge_x_deg, wedge_y_deg : float
        The back surface turned about its vertex, about the x and the y axis (a centring
        error of the glass).
    focal_length_percent : float
        The focal length longer by this percentage: every radius scaled by (1 + it / 100).
    centre_thickness_mm : float
        The first glass of the lens thicker by this much.
    gap_mm : float
        The air gap behind the element longer by this much.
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
    """Where one lens's surfaces are moved and turned to (see the module docstring)."""

    decentre_x_mm: float = 0.0
    decentre_y_mm: float = 0.0
    tilt_x_deg: float = 0.0
    tilt_y_deg: float = 0.0
    wedge_x_deg: float = 0.0
    wedge_y_deg: float = 0.0


@dataclass
class PerturbedState(OpticalState):
    """A design with misaligned lenses: what ``perturbed`` returns when some lens is decentred,
    tilted or wedged.

    Attributes
    ----------
    misalignments : dict
        By element id (``PlacedLens.element_id``), each misaligned lens's ``Misalignment``,
        applied by ``optic_builder`` (``misalign``). Compared, so that two designs that differ
        only in them are not taken for the same.
    """

    misalignments: dict[str, Misalignment] = field(default_factory=dict)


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
        By element index, the errors of that element. An element left out is perfect. Errors
        given for an element that is not a lens are ignored, but for ``gap_mm``. Under
        ``SOURCE_INDEX``, the source's: only its ``gap_mm`` changes the design (the source plane
        moved that much further from the first lens); its decentre and tilt are applied to the
        light (``moved_light``).

    Returns
    -------
    OpticalState
        A ``PerturbedState`` if some lens is misaligned, else a plain copy. Elements without
        errors are shared with ``state``, not copied: the result is for analyses, which do not
        change it.
    """
    elements = []
    misalignments: dict[str, Misalignment] = {}
    shift_mm = 0.0  # how far the elements from here on have moved along the axis
    front_shift_mm = []  # how far the front of each element has moved along the axis
    back_shift_mm = []  # and its back
    for index, element in enumerate(state.elements):
        element_errors = errors.get(index, ElementErrors())
        moved = element if shift_mm == 0.0 else replace(element, z=element.z + shift_mm)
        front_shift_mm.append(shift_mm)
        if isinstance(moved, PlacedLens) and not element_errors.is_zero:
            moved = _changed_lens(moved, element_errors)
            shift_mm += moved.thickness - element.thickness
            misalignment = _misalignment(element_errors)
            if misalignment is not None and moved.surface_count:
                misalignments[moved.element_id] = misalignment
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
    """A field as a source with ``errors`` sends it (see the module docstring): moved across
    the axis by the decentre, and (a beam) turned by the tilt about where it crosses the source
    plane. Tilt x turns about the x axis by the right-hand rule, so a positive one sends a beam
    down (-y); tilt y sends it to +x, as for a lens (``misalign``)."""
    if isinstance(light, BeamField):
        return replace(
            light,
            offset_x_mm=light.offset_x_mm + errors.decentre_x_mm,
            offset_mm=light.offset_mm + errors.decentre_y_mm,
            angle_deg=light.angle_deg - errors.tilt_x_deg,
            angle_x_deg=light.angle_x_deg + errors.tilt_y_deg,
            pivot_z_mm=None,  # its offset is now set, not worked out from a pivot
        )
    return replace(
        light,
        height_x_mm=light.height_x_mm + errors.decentre_x_mm,
        height_y_mm=light.height_y_mm + errors.decentre_y_mm,
    )


def _changed_lens(lens: PlacedLens, errors: ElementErrors) -> PlacedLens:
    """The lens with its focal length and centre thickness changed. A flipped lens comes back
    unflipped with its surfaces in the order the light meets them, so that "first glass" means
    the first the light meets."""
    scale = 1.0 + errors.focal_length_percent / 100.0
    if lens.is_black_box:
        return lens  # its surrogate is as fitted: its power and length cannot be changed
    if lens.objective is not None:
        # The datasheet's focal length is the error's: a stated pupil stays, an unstated one (2 f NA,
        # f behind) follows the new f; NA, index and working distance stay
        scaled = replace(lens.objective, focal_length_mm=lens.objective.focal_length_mm * scale)
        return replace(lens, objective=scaled, paraxial_focal_length_mm=scaled.focal_length_mm)
    if lens.is_paraxial:
        assert lens.paraxial_focal_length_mm is not None  # a paraxial lens has one
        return replace(lens, paraxial_focal_length_mm=lens.paraxial_focal_length_mm * scale)
    surfaces: list[LensSurface] = [
        replace(surface, radius=surface.radius * scale) for surface in lens.surfaces_in_use()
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
        **{each.name: getattr(errors, each.name) for each in fields(Misalignment)}
    )
    return None if misalignment == Misalignment() else misalignment


def misalign(optic: Optic, state: OpticalState) -> None:
    """Move and turn the surfaces of the misaligned lenses of a ``PerturbedState`` in its
    Optiland system (see the module docstring); nothing for any other design.

    Optiland places each surface by its own coordinate system: rays are taken into it by
    moving them by -(x, y, z) and turning them by -rz, -ry, then -rx, and back out by the
    reverse. So a surface turned by the rotation Q = Rz Ry Rx and placed at p has its points
    at p + Q (local point). A surface is not linked to the next, so each is set on its own.
    Called by ``optic_builder`` once every surface is added.
    """
    misalignments = getattr(state, "misalignments", None)
    if not misalignments:
        return
    surfaces = optic.surfaces.surfaces
    for index, element in enumerate(state.elements):
        misalignment = misalignments.get(element.element_id)
        if misalignment is None:
            continue
        first, last = state.surface_range(index)
        vertices_z = [float(surfaces[number].geometry.cs.z) for number in range(first, last + 1)]
        # The lens turns about the middle of its thickness, on the axis.
        pivot = np.array([0.0, 0.0, 0.5 * (vertices_z[0] + vertices_z[-1])])
        offset = np.array([misalignment.decentre_x_mm, misalignment.decentre_y_mm, 0.0])
        whole = _rotation(misalignment.tilt_x_deg, misalignment.tilt_y_deg)
        for number, vertex_z in zip(range(first, last + 1), vertices_z, strict=True):
            place = pivot + whole @ np.array([0.0, 0.0, vertex_z - pivot[2]]) + offset
            turn = whole
            if number == last:  # the wedge: the back surface turned about its own vertex
                turn = whole @ _rotation(misalignment.wedge_x_deg, misalignment.wedge_y_deg)
            angle_x, angle_y, angle_z = _optiland_angles(turn)
            cs = surfaces[number].geometry.cs
            # The first surface's z anchors where the rays are launched (``ray_launch``); a
            # tilt moves it by T (1 - cos tilt) / 2, a nanometre for 3' and T = 10 mm.
            cs.x, cs.y, cs.z = (float(value) for value in place)
            cs.rx, cs.ry, cs.rz = angle_x, angle_y, angle_z


def _rotation(angle_x_deg: float, angle_y_deg: float) -> np.ndarray:
    """The rotation by ``angle_x_deg`` about x, then ``angle_y_deg`` about y (Ry Rx), each by
    the right-hand rule, as Optiland turns a surface by ``rx`` and ``ry``."""
    a, b = math.radians(angle_x_deg), math.radians(angle_y_deg)
    about_x = np.array(
        [[1.0, 0.0, 0.0], [0.0, math.cos(a), -math.sin(a)], [0.0, math.sin(a), math.cos(a)]]
    )
    about_y = np.array(
        [[math.cos(b), 0.0, math.sin(b)], [0.0, 1.0, 0.0], [-math.sin(b), 0.0, math.cos(b)]]
    )
    return about_y @ about_x


def _optiland_angles(rotation: np.ndarray) -> tuple[float, float, float]:
    """Optiland's ``rx``, ``ry``, ``rz`` (radians) of a rotation matrix: those with
    Rz(rz) Ry(ry) Rx(rx) equal to it (z-y-x Euler angles; the turns here are far from 90 deg)."""
    angle_y = math.asin(max(-1.0, min(1.0, -float(rotation[2, 0]))))
    angle_x = math.atan2(float(rotation[2, 1]), float(rotation[2, 2]))
    angle_z = math.atan2(float(rotation[1, 0]), float(rotation[0, 0]))
    return angle_x, angle_y, angle_z
