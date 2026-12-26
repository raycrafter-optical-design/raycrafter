"""Air gaps: the distances along the axis between one element and the next, and to the image.

The elements of the bench are lenses and apertures. A gap is measured from the back vertex
of one element to the front vertex of the next or, behind the last one, to the image plane.
Each gap is identified by the index of the element in front of it. The gap in front of the
first lens, from the source plane where the fields are defined (``OpticalState.source_z``),
is ``source_gap``; it has the index SOURCE_GAP_INDEX. It has no Qt code.

A gap can be locked, so that it keeps its length while the rest of the design is edited.
Elements joined by locked gaps form a *block* that moves as one (``block_indices``); an
element on its own is a block of one. The gaps inside an assembly (such as a Plossl pair)
are always locked. A locked gap to the image plane makes the image plane move with the last
element, and a locked gap from the source plane makes the source plane move with the first
lens.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from raycrafter.core import plate_tilt
from raycrafter.core.materials import AIR
from raycrafter.core.prescription import LensSurface, face_sag
from raycrafter.core.state import (
    AnyElement,
    OpticalState,
    PlacedCubeSection,
    PlacedLens,
    PlacedMirror,
)

MIN_IMAGE_GAP_MM = 1.0  # the image plane stays at least this far behind the last lens
# ... or this far in water, oil or glass: a sample's depth under a cover glass is a real distance
MIN_DEPTH_IN_MEDIUM_MM = 0.05
SURFACE_SAMPLE_COUNT = 200  # heights at which two facing surfaces are compared
GAP_TOLERANCE_MM = 1e-9  # gaps may differ by rounding
SOURCE_GAP_INDEX = -1  # the element_index of the gap from the source plane to the first lens
# What a paraxial lens presents to its neighbours: a plane.
FLAT_SURFACE = LensSurface(math.inf, 0.0, "air")


@dataclass(frozen=True)
class AirGap:
    """The air gap behind one element, or in front of the first lens (from the source plane).

    Attributes
    ----------
    element_index : int
        The element in front of the gap; SOURCE_GAP_INDEX for the gap from the source plane.
    start_z : float
        z of that element's back vertex, or of the source plane (mm).
    end_z : float
        z of the next element's front vertex (for a source gap, the first lens's), or of the
        image plane (mm).
    to_image : bool
        True for the gap between the last element and the image plane.
    in_assembly : bool
        True for a gap inside an assembly (such as a Plossl pair), which is always locked.
    locked : bool
        True if the gap is locked, so that it cannot be changed.
    from_source : bool
        True for the gap from the source plane to the first lens.
    """

    element_index: int
    start_z: float
    end_z: float
    to_image: bool
    in_assembly: bool
    locked: bool
    from_source: bool = False

    @property
    def width_mm(self) -> float:
        """The length of the gap (mm)."""
        return self.end_z - self.start_z


def air_gaps(state: OpticalState) -> list[AirGap]:
    """The gap behind every element, left to right; empty if the bench is empty."""
    elements = state.elements
    gaps = []
    for index, element in enumerate(elements):
        to_image = index == len(elements) - 1
        neighbour = None if to_image else elements[index + 1]
        gaps.append(
            AirGap(
                element_index=index,
                start_z=element.back_z,
                end_z=state.image_z if neighbour is None else neighbour.z,
                to_image=to_image,
                in_assembly=neighbour is not None
                and element.assembly_id is not None
                and element.assembly_id == neighbour.assembly_id,
                locked=state.image_gap_locked if to_image else element.locked_to_next,
            )
        )
    return gaps


def source_gap(state: OpticalState) -> AirGap | None:
    """The gap from the source plane to the first lens; None if there are no lenses.

    Any apertures in between do not divide it.
    """
    if not state.focusing_elements:
        return None
    return AirGap(
        element_index=SOURCE_GAP_INDEX,
        start_z=state.source_z,
        end_z=state.first_lens_z(),
        to_image=False,
        in_assembly=False,
        locked=state.source_gap_locked,
        from_source=True,
    )


def gap_index_at(state: OpticalState, z: float) -> int | None:
    """The gap at a z on the axis (mm): the element in front of it, ``SOURCE_GAP_INDEX`` in
    front of the first element, the last element beyond it; None inside an element, or with
    none on the bench. Gaps are taken from vertex to vertex."""
    elements = state.elements
    if not elements:
        return None
    if z < elements[0].z:
        return SOURCE_GAP_INDEX
    for index, element in enumerate(elements):
        if element.z <= z <= element.back_z:
            return None
        next_front_z = elements[index + 1].z if index + 1 < len(elements) else math.inf
        if element.back_z < z < next_front_z:
            return index
    return None


def set_source_gap(state: OpticalState, gap_mm: float) -> None:
    """Set the gap from the source plane to the first lens, moving every element and the image.

    The source plane stays where it is, and no other gap changes.

    Raises
    ------
    ValueError
        If there are no lenses, the gap is locked, or it is negative or not a number.
        Nothing is changed then.
    """
    gap = source_gap(state)
    if gap is None:
        raise ValueError("There is no lens, so there is no gap from the source plane")
    if gap.locked:
        raise ValueError("The gap from the source plane is locked: unlock it to change it")
    if not math.isfinite(gap_mm) or gap_mm < 0.0:
        raise ValueError("The gap from the source plane must be 0 mm or more")
    shift_mm = gap_mm - gap.width_mm
    for element in state.elements:
        element.z += shift_mm
    state.image_z += shift_mm


def block_indices(state: OpticalState, element_index: int) -> list[int]:
    """The indices of the elements joined to this one by locked gaps, in order (the block).

    The gap to the image plane is not counted: the image plane is not an element.
    """
    _check_element_index(state, element_index)
    elements = state.elements
    first = element_index
    while first > 0 and elements[first - 1].locked_to_next:
        first -= 1
    last = element_index
    while last < len(elements) - 1 and elements[last].locked_to_next:
        last += 1
    return list(range(first, last + 1))


def blocks(state: OpticalState) -> list[list[int]]:
    """Every block of elements joined by locked gaps, left to right (see ``block_indices``)."""
    found = []
    element_index = 0
    while element_index < len(state.elements):
        members = block_indices(state, element_index)
        found.append(members)
        element_index = members[-1] + 1
    return found


def set_gap_locked(state: OpticalState, element_index: int, locked: bool) -> None:
    """Lock or unlock the gap behind an element (behind the last: the gap to the image plane).

    Raises
    ------
    IndexError
        If there is no such element.
    ValueError
        If asked to unlock a gap inside an assembly, which is always locked.
    """
    _check_element_index(state, element_index)
    gap = air_gaps(state)[element_index]
    if gap.in_assembly and not locked:
        raise ValueError(fixed_in_assembly_reason(state, element_index))
    if gap.to_image:
        state.image_gap_locked = locked
    else:
        state.elements[element_index].locked_to_next = locked


def fixed_in_assembly_reason(state: OpticalState, element_index: int) -> str:
    """Why the gap behind an element inside an assembly cannot be typed or unlocked: split the
    assembly first, or, for a live instrument (#398), whose split is refused too, change its
    inputs or Detach it."""
    assembly_id = state.elements[element_index].assembly_id
    if assembly_id in state.instruments:
        from raycrafter.core.instruments import kind_of  # it imports this module

        name = state.assembly_names[assembly_id]
        if kind_of(state.instruments[assembly_id].kind).single_part:
            return f"The {name} is one part: the gaps inside it are its own"
        return (
            f"The gaps inside the {name} are set by its inputs: change those, or Detach it "
            "to edit it freely"
        )
    return "The gaps inside an assembly are fixed: split it to change them"


def closest_sag_difference_mm(left: AnyElement, right: AnyElement) -> float:
    """How much closer than their vertices two facing surfaces come, as a number <= 0 (mm).

    The facing surfaces are the back of ``left`` and the front of ``right`` in their current
    orientations. The separation along z at height h is the vertex gap plus
    ``front_sag(h) - back_sag(h)``; this returns the smallest value of that difference out to
    where the narrower of the two glass elements ends. A surface narrower than its glass
    element is flat beyond its own clear aperture. The result is zero for two convex or flat
    surfaces (closest at the vertices) and negative if the surfaces approach each other
    towards the rim.

    An aperture is flat. Its mount is taken to be at least as wide as the lens it faces,
    whatever its opening, so it cannot sit inside a concave surface. A cage cube's section
    keeps no clearance at all (#450): a curved lens may reach a little into the cube's bore,
    and the cube's own optic sits between its sections. A curved mirror's face
    is a surface as a lens's is (``facing_surface``).
    """
    if isinstance(left, PlacedCubeSection) or isinstance(right, PlacedCubeSection):
        # A cage cube's section has no faces, only openings in metal around the light; its
        # optic sits in a holder between the two sections, which has room for it (#450).
        return 0.0
    back = facing_surface(left, at_back=True)
    front = facing_surface(right, at_back=False)
    element_radii = [face[2] for face in (back, front) if face is not None]
    if not element_radii:
        return 0.0  # two apertures: both flat
    heights = np.linspace(0.0, min(element_radii), SURFACE_SAMPLE_COUNT)
    back_sag, front_sag = (
        np.zeros_like(heights) if face is None else face_sag(face[0], heights, face[1])
        for face in (back, front)
    )
    # A tilted plate's rim reaches beyond its untilted faces (#425), out to the narrower rim.
    reach_mm = _tilted_reach_mm(left, back, right, front)
    reach_mm += _tilted_reach_mm(right, front, left, back)
    return float((front_sag - back_sag).min()) - reach_mm


def _tilted_reach_mm(
    plate: AnyElement,
    plate_face: tuple[LensSurface, float, float] | None,
    neighbour: AnyElement,
    neighbour_face: tuple[LensSurface, float, float] | None,
) -> float:
    """``plate_tilt.rim_reach_mm`` of ``plate`` as far out as ``neighbour`` goes across its
    tilt: the neighbour's glass radius, or half its rectangle's extent that way (#438). The
    faces are their ``facing_surface``."""
    if not isinstance(plate, PlacedLens) or not plate.is_tilted:
        return 0.0
    radii_mm = []
    if isinstance(neighbour, PlacedLens) and neighbour.rectangle_mm is not None:
        tilt_axis = "x" if plate.tilt_x_deg != 0.0 else "y"
        radii_mm.append(plate_tilt.half_extent_mm(neighbour, tilt_axis))
    elif neighbour_face is not None:
        radii_mm.append(neighbour_face[2])
    # A round plate's own glass radius; a rectangle's extent is taken by ``rim_reach_mm``.
    if plate.rectangle_mm is None and plate_face is not None:
        radii_mm.append(plate_face[2])
    return plate_tilt.rim_reach_mm(plate, min(radii_mm, default=None))


def turning_reaches_a_neighbour(state: OpticalState, index: int, before: AnyElement) -> bool:
    """True if the element at ``index``, tilted or turned about the axis in place from how it
    was (``before``, a copy), now reaches further into a neighbour (``new_overlap_mm``)."""
    element, elements = state.elements[index], state.elements
    pairs: list[tuple[AnyElement, AnyElement, AnyElement, AnyElement]] = []
    if index > 0:
        pairs.append((elements[index - 1], element, elements[index - 1], before))
    if index + 1 < len(elements):
        pairs.append((element, elements[index + 1], before, elements[index + 1]))
    return any(new_overlap_mm(*pair) > plate_tilt.ROOM_TOLERANCE_MM for pair in pairs)


def facing_surface(element: AnyElement, at_back: bool) -> tuple[LensSurface, float, float] | None:
    """An element's front or back surface, its clear radius and the radius of the glass
    element it bounds (mm); None for an aperture, a flat mirror or an obstruction, which are
    flat and have no size of its own here. A paraxial lens is flat.

    A curved mirror on the axis (#384) faces both its neighbours with its face, which both see
    from the side the light is on: in front, the real face (a concave one curves back towards
    the light by its sag at the rim, a convex one bulges towards it from its vertex); behind,
    in the unfolded path, its mirror image (``fold_mirrors.face_sag_mm``). An off-axis
    parabola is tilted, and kept clear of nothing, as a fold mirror is.
    """
    if isinstance(element, PlacedMirror):
        if not element.is_curved or element.is_off_axis:
            return None
        assert element.radius_mm is not None
        radius_mm = element.radius_mm if at_back else -element.radius_mm
        face = LensSurface(radius_mm, 0.0, "air", conic=element.conic)
        return face, element.half_width_mm, element.half_width_mm
    if not isinstance(element, PlacedLens):
        return None
    if element.is_paraxial:
        return FLAT_SURFACE, element.semi_aperture, element.semi_aperture
    element = element.whole_glass()  # the rims that would touch, not the clear faces (#145)
    surface_number, neighbour = (-1, -2) if at_back else (0, 1)
    clear_radii = element.surface_semi_apertures_mm()
    element_radius = max(clear_radii[surface_number], clear_radii[neighbour])
    return element.surfaces_in_use()[surface_number], clear_radii[surface_number], element_radius


def minimum_image_gap_mm(state: OpticalState) -> float:
    """The nearest the image plane may be behind the last element (mm): MIN_IMAGE_GAP_MM in air,
    MIN_DEPTH_IN_MEDIUM_MM in anything else, where it is a depth in the sample."""
    return MIN_IMAGE_GAP_MM if state.image_medium() == AIR else MIN_DEPTH_IN_MEDIUM_MM


def minimum_gap_mm(state: OpticalState, element_index: int) -> float:
    """The smallest vertex-to-vertex gap allowed behind an element (mm).

    Between two elements it is the gap at which their facing surfaces just touch, which is
    more than zero if either surface is concave. Behind the last one it is
    ``minimum_image_gap_mm``.
    """
    _check_element_index(state, element_index)
    if element_index == len(state.elements) - 1:
        return minimum_image_gap_mm(state)
    return touching_gap_mm(state.elements[element_index], state.elements[element_index + 1])


def touching_gap_mm(front: AnyElement, back: AnyElement) -> float:
    """The vertex-to-vertex gap (mm) at which the facing surfaces of two elements, ``front``
    just before ``back``, touch: 0 unless either surface is concave."""
    return max(0.0, -closest_sag_difference_mm(front, back))


def new_overlap_mm(
    front: AnyElement, back: AnyElement, front_before: AnyElement, back_before: AnyElement
) -> float:
    """How much further (mm) two facing surfaces would need to be moved apart after an edit
    that changes their shapes, such as turning a lens round or replacing it; 0 if it fits.

    ``front_before`` and ``back_before`` are the pair that stood there before the edit. If
    their surfaces already overlapped (as in an imported design), the new pair may overlap
    by as much. (``Clearances`` is for edits that only move elements.)
    """
    overlap_mm = touching_gap_mm(front, back) - (back.z - front.back_z)
    overlap_before_mm = touching_gap_mm(front_before, back_before) - (
        back_before.z - front_before.back_z
    )
    excess_mm = overlap_mm - max(0.0, overlap_before_mm)
    return excess_mm if excess_mm > GAP_TOLERANCE_MM else 0.0


class Clearances:
    """The shortest gap each pair of neighbouring elements may be left with by an edit.

    It is ``touching_gap_mm``, so that surfaces never come to overlap. A pair that already
    stood closer than that when this was made (as in an imported design) need only stay no
    closer than it was, so that such a bench can still be edited.

    Parameters
    ----------
    elements : list of AnyElement
        The elements as they are before the edit.
    """

    def __init__(self, elements: list[AnyElement]):
        self._gaps_before = {
            (front.element_id, back.element_id): back.z - front.back_z
            for front, back in zip(elements, elements[1:])
        }

    def gap_mm(self, front: AnyElement, back: AnyElement) -> float:
        """The shortest gap allowed with ``front`` just before ``back`` (mm)."""
        needed_mm = touching_gap_mm(front, back)
        return min(needed_mm, self._gaps_before.get((front.element_id, back.element_id), needed_mm))

    def too_close(self, front: AnyElement, back: AnyElement) -> bool:
        """True if the gap between two neighbours is now shorter than ``gap_mm``."""
        gap_mm = back.z - front.back_z
        had_mm = self._gaps_before.get((front.element_id, back.element_id))
        # Most pairs have not changed, and then their surfaces need not be compared (this
        # runs on every step of a drag).
        if had_mm is not None and gap_mm >= had_mm - GAP_TOLERANCE_MM:
            return False
        return gap_mm < self.gap_mm(front, back) - GAP_TOLERANCE_MM


def set_gap(state: OpticalState, element_index: int, gap_mm: float) -> None:
    """Set the gap behind an element, shifting everything downstream so no other gap changes.

    The later elements and the image plane move together. Behind the last element only the
    image plane moves.

    Parameters
    ----------
    state : OpticalState
        The bench to change.
    element_index : int
        The element in front of the gap.
    gap_mm : float
        Back vertex to the next front vertex (or the image plane), in mm.

    Raises
    ------
    IndexError
        If there is no such element.
    ValueError
        If the gap is locked (always so inside an assembly), is not a number, or is smaller
        than ``minimum_gap_mm``. Nothing is changed then.
    """
    _check_element_index(state, element_index)
    gap = air_gaps(state)[element_index]
    if gap.in_assembly:
        raise ValueError(fixed_in_assembly_reason(state, element_index))
    if gap.locked:
        raise ValueError("This gap is locked: unlock it to change it")
    if not math.isfinite(gap_mm):
        raise ValueError("A gap must be a finite number of mm")

    minimum_mm = minimum_gap_mm(state, element_index)
    if (
        gap_mm < minimum_mm - GAP_TOLERANCE_MM
    ):  # allow for rounding in a value computed to be the minimum
        shown_minimum = math.ceil(minimum_mm * 1000.0) / 1000.0  # rounded up, so it is accepted
        reason = (
            "to keep the image plane behind what is in front of it"
            if gap.to_image
            else "or the two elements would overlap"
        )
        raise ValueError(f"This gap must be at least {shown_minimum:g} mm, {reason}")

    shift_mm = gap_mm - gap.width_mm
    for downstream in state.elements[element_index + 1 :]:
        downstream.z += shift_mm
    state.image_z += shift_mm


def _check_element_index(state: OpticalState, element_index: int) -> None:
    if not 0 <= element_index < len(state.elements):
        raise IndexError(f"There is no element {element_index}")
