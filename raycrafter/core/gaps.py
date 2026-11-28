"""Air gaps: the distances along the axis between one lens and the next, and to the image.

A gap is measured vertex to vertex: from the back vertex of a lens to the front vertex of the
next one, or, behind the last lens, to the image plane. Each gap is identified by the index of
the lens in front of it. The gap in front of the first lens, from the source plane where the
beams are defined (``OpticalState.source_z``), is ``source_gap``; it has the index
SOURCE_GAP_INDEX. It has no Qt code.

A gap can be locked, so that it keeps its length while the rest of the design is edited.
Lenses joined by locked gaps form a *block* that moves as one (``block_indices``); a lens on
its own is a block of one. The gaps inside an assembly (such as a Plossl pair) are always
locked. A locked gap to the image plane makes the image plane move with the last lens, and a
locked gap from the source plane makes the source plane move with the first lens.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from raycrafter.core.prescription import surface_sag
from raycrafter.core.state import OpticalState, PlacedLens

MIN_IMAGE_GAP_MM = 1.0  # the image plane stays at least this far behind the last lens
SURFACE_SAMPLE_COUNT = 200  # heights at which two facing surfaces are compared
SOURCE_GAP_INDEX = -1  # the element_index of the gap from the source plane to the first lens


@dataclass(frozen=True)
class AirGap:
    """The air gap behind one lens, or in front of the first lens (from the source plane).

    Attributes
    ----------
    element_index : int
        The lens in front of the gap; SOURCE_GAP_INDEX for the gap from the source plane.
    start_z : float
        z of that lens's back vertex, or of the source plane (mm).
    end_z : float
        z of the next lens's front vertex, or of the image plane (mm).
    to_image : bool
        True for the gap between the last lens and the image plane.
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
    """The gap behind every lens, left to right; empty if there are no lenses."""
    elements = state.elements
    gaps = []
    for index, element in enumerate(elements):
        to_image = index == len(elements) - 1
        next_lens = None if to_image else elements[index + 1]
        gaps.append(
            AirGap(
                element_index=index,
                start_z=element.back_z,
                end_z=state.image_z if next_lens is None else next_lens.z,
                to_image=to_image,
                in_assembly=next_lens is not None
                and element.assembly_id is not None
                and element.assembly_id == next_lens.assembly_id,
                locked=state.image_gap_locked if to_image else element.locked_to_next,
            )
        )
    return gaps


def source_gap(state: OpticalState) -> AirGap | None:
    """The gap from the source plane to the first lens; None if there are no lenses."""
    if not state.elements:
        return None
    return AirGap(
        element_index=SOURCE_GAP_INDEX,
        start_z=state.source_z,
        end_z=state.elements[0].z,
        to_image=False,
        in_assembly=False,
        locked=state.source_gap_locked,
        from_source=True,
    )


def set_source_gap(state: OpticalState, gap_mm: float) -> None:
    """Set the gap from the source plane to the first lens, moving every lens and the image.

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
    """The indices of the lenses joined to this one by locked gaps, in order (the block).

    The gap to the image plane is not counted: the image plane is not a lens.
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
    """Every block of lenses joined by locked gaps, left to right (see ``block_indices``)."""
    found = []
    element_index = 0
    while element_index < len(state.elements):
        members = block_indices(state, element_index)
        found.append(members)
        element_index = members[-1] + 1
    return found


def set_gap_locked(state: OpticalState, element_index: int, locked: bool) -> None:
    """Lock or unlock the gap behind a lens (behind the last lens: the gap to the image plane).

    Raises
    ------
    IndexError
        If there is no such lens.
    ValueError
        If asked to unlock a gap inside an assembly, which is always locked.
    """
    _check_element_index(state, element_index)
    gap = air_gaps(state)[element_index]
    if gap.in_assembly and not locked:
        raise ValueError("The gaps inside an assembly are always locked: split it first")
    if gap.to_image:
        state.image_gap_locked = locked
    else:
        state.elements[element_index].locked_to_next = locked


def closest_sag_difference_mm(left: PlacedLens, right: PlacedLens) -> float:
    """How much closer than their vertices two facing surfaces come, as a number <= 0 (mm).

    The facing surfaces are the back of ``left`` and the front of ``right`` in their current
    orientations. The separation along z at height h is the vertex gap plus
    ``front_sag(h) - back_sag(h)``; this returns the smallest value of that difference across
    the smaller clear aperture. It is zero for two convex or flat surfaces (closest at the
    vertices) and negative if the surfaces approach each other towards the rim.
    """
    heights = np.linspace(0.0, min(left.semi_aperture, right.semi_aperture), SURFACE_SAMPLE_COUNT)
    # A paraxial lens has no surfaces: it is flat.
    back_radius = np.inf if left.is_paraxial else left.surfaces_in_use()[-1].radius
    front_radius = np.inf if right.is_paraxial else right.surfaces_in_use()[0].radius
    difference = surface_sag(front_radius, heights) - surface_sag(back_radius, heights)
    return float(difference.min())


def minimum_gap_mm(state: OpticalState, element_index: int) -> float:
    """The smallest vertex-to-vertex gap allowed behind a lens (mm).

    Between two lenses it is the gap at which their facing surfaces just touch, which is more
    than zero if either surface is concave. Behind the last lens it is MIN_IMAGE_GAP_MM.
    """
    _check_element_index(state, element_index)
    if element_index == len(state.elements) - 1:
        return MIN_IMAGE_GAP_MM
    left, right = state.elements[element_index], state.elements[element_index + 1]
    return max(0.0, -closest_sag_difference_mm(left, right))


def set_gap(state: OpticalState, element_index: int, gap_mm: float) -> None:
    """Set the gap behind a lens, shifting everything downstream so no other gap changes.

    The later lenses and the image plane move together. Behind the last lens only the image
    plane moves.

    Parameters
    ----------
    state : OpticalState
        The bench to change.
    element_index : int
        The lens in front of the gap.
    gap_mm : float
        Back vertex to the next front vertex (or the image plane), in mm.

    Raises
    ------
    IndexError
        If there is no such lens.
    ValueError
        If the gap is locked (always so inside an assembly), is not a number, or is smaller
        than ``minimum_gap_mm``. Nothing is changed then.
    """
    _check_element_index(state, element_index)
    gap = air_gaps(state)[element_index]
    if gap.in_assembly:
        raise ValueError("The gaps inside an assembly are fixed: split it to change them")
    if gap.locked:
        raise ValueError("This gap is locked: unlock it to change it")
    if not math.isfinite(gap_mm):
        raise ValueError("A gap must be a finite number of mm")

    minimum_mm = minimum_gap_mm(state, element_index)
    if gap_mm < minimum_mm - 1e-9:  # allow for rounding in a value computed to be the minimum
        shown_minimum = math.ceil(minimum_mm * 1000.0) / 1000.0  # rounded up, so it is accepted
        reason = (
            "to keep the image plane behind the lens"
            if gap.to_image
            else "or the two lenses would overlap"
        )
        raise ValueError(f"This gap must be at least {shown_minimum:g} mm, {reason}")

    shift_mm = gap_mm - gap.width_mm
    for downstream in state.elements[element_index + 1 :]:
        downstream.z += shift_mm
    state.image_z += shift_mm


def _check_element_index(state: OpticalState, element_index: int) -> None:
    if not 0 <= element_index < len(state.elements):
        raise IndexError(f"There is no lens {element_index}")
