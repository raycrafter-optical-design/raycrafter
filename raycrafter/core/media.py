"""Immersion media: water, oil or another medium filling a gap instead of air (#186).

Any gap may be filled: between two elements, from the source plane to the first element (an
object in a medium, as under a dipping objective), and from the last element to the image
plane (an image in a medium, as in a light-sheet sample chamber). Nothing is traced beyond
those planes, so a medium that "goes through" one needs nothing more.

Where a medium is kept
----------------------
Each gap's medium is ``medium_after`` of the element in front of it, as its lock is; the gap
from the source plane has ``OpticalState.source_medium``. So the medium of a gap stays with
the element in front of it as elements move. The edits that change the order keep the rule
that a medium belongs to the gap:

- an element put into a gap fills it on both sides: it takes the gap's medium behind it
  (``placement.insert_elements``; a run of elements, such as a user part, keeps its own
  inner gaps);
- but a medium that fills the whole bench, with no lens or window on it to end it (an empty
  bench, or one of apertures, obstructions and mirrors only), was set for the source: it
  stays in front of the first lens or window put there, and behind that is air
  (``medium_behind_added``);
- deleting an element keeps the medium of the gap in front of it;
- swapping two blocks, or turning an assembly round, takes each gap's medium with it
  (``moving``'s swaps, ``assemblies``);
- a replaced lens hands on the medium behind it (``replacement``).

A medium changes only at a surface. An open aperture has none, so the gaps either side of it
always hold the same medium: filling one fills the other (``set_gap_medium``), and an aperture
between two different media cannot be opened (``open_aperture_problem``). An obstruction is no
interface either (#374): the gaps either side of it are joined in the same way. Nor is a mirror,
curved (#382) or flat (#432): it sends the light back into the medium in front of it, so unfolded
the gap behind it holds that medium too. An edit that would leave joined gaps with different
media (a move or a deletion) is followed by ``join_gap_media``: the gap in front decides. A
curved mirror's paraxial focal length allows for the index (``mirror_optiland``). A live
instrument's inside is its own (#398): the gaps inside it keep the media it was built with
(air), so an aperture, obstruction or mirror at its front or back joins nothing across its edge,
and filling the gaps around it, or an edit followed by ``join_gap_media``, never changes its
inside. An edit that would leave such a mirror between two media is refused
(``edge_mirror_problem``).

The numerical aperture of an object point is n sin(theta) in the medium it is in, so it must
be less than that medium's index (``check_numerical_apertures``). Beam angles are angles in
the medium. An ideal (paraxial) lens keeps Optiland's meaning: its focal length is its power
in air, so in a medium of index n it focuses n f behind it. It has no Qt code.
"""

from __future__ import annotations

import copy

import numpy as np

from raycrafter.core.black_box import check_black_box_media
from raycrafter.core.gaps import SOURCE_GAP_INDEX
from raycrafter.core.materials import AIR, check_medium, material_in_text, material_label
from raycrafter.core.optic_builder import glass
from raycrafter.core.state import (
    AnyElement,
    ObjectPoint,
    OpticalState,
    PlacedAperture,
    PlacedMirror,
    PlacedObstruction,
)


def medium_index(medium: str, wavelength_nm: float) -> float:
    """The refractive index of a medium at a wavelength (nm); 1 for air."""
    if medium == AIR:
        return 1.0
    return float(np.ravel(glass(medium).n(wavelength_nm / 1000.0))[0])


def image_index(state: OpticalState, wavelength_nm: float) -> float:
    """The refractive index of the medium the image is in (1 in air), at a wavelength (nm)."""
    return medium_index(state.image_medium(), wavelength_nm)


def _joins_gaps(state: OpticalState, element_index: int) -> bool:
    """True for an open aperture, an obstruction (#374) or a mirror (#382, #432): none is an
    interface between two media. Not for the first or last element of a live instrument
    (#398): the gaps inside it keep the media it was built with, whatever is around it."""
    element = state.elements[element_index]
    if element.assembly_id in state.instruments and _on_instrument_edge(state, element_index):
        return False
    if isinstance(element, (PlacedObstruction, PlacedMirror)):
        return True
    return isinstance(element, PlacedAperture) and element.is_open


def _on_instrument_edge(state: OpticalState, element_index: int) -> bool:
    """True if this element of an instrument has a gap outside the instrument beside it."""
    assembly_id = state.elements[element_index].assembly_id
    neighbours = [element_index - 1, element_index + 1]
    return any(
        not 0 <= index < len(state.elements) or state.elements[index].assembly_id != assembly_id
        for index in neighbours
    )


def joined_gaps(state: OpticalState, gap_index: int) -> list[int]:
    """The gaps that hold one medium with this one: it, and those beside it across open
    apertures, obstructions and mirrors (``SOURCE_GAP_INDEX`` for the gap from the
    source plane)."""
    first = last = gap_index
    while first >= 0 and _joins_gaps(state, first):
        first -= 1
    while last + 1 < len(state.elements) and _joins_gaps(state, last + 1):
        last += 1
    return list(range(first, last + 1))


def _could_end_medium(element: AnyElement) -> bool:
    """True for a lens or a window (a cube, a plate): a medium has a surface to end at. An
    aperture of any size and an obstruction stand in the medium, and a mirror sends the light
    back into it."""
    return not isinstance(element, (PlacedAperture, PlacedObstruction, PlacedMirror))


def _medium_end(state: OpticalState, gap_index: int) -> int | None:
    """The first element behind a gap at which the gap's medium ends, as it could end it or as
    another medium is behind it (an iris the user, or an instrument, has holding two media
    apart); None if that medium reaches the image plane."""
    medium = state.medium_behind(gap_index)
    for index in range(gap_index + 1, len(state.elements)):
        element = state.elements[index]
        if _could_end_medium(element) or element.medium_after != medium:
            return index
    return None


def medium_filling_bench(state: OpticalState) -> str | None:
    """The medium that fills the bench from the source plane to the image plane, with no
    element between them that could end it (an empty bench, or one of apertures, obstructions
    and mirrors only); None if there is one, or if there is only air."""
    medium = state.medium_at_source()
    reaches_image = _medium_end(state, state.gap_at_source()) is None
    return medium if medium != AIR and reaches_image else None


def medium_behind_added(
    state: OpticalState, with_new: OpticalState, first_new: int, last_new: int
) -> str:
    """What fills the gap behind elements put on the bench: the medium of the gap they go
    into, on both sides of them, except where that medium fills the whole bench
    (``medium_filling_bench``). It was then set for the source (an object in water), so behind
    the first element that could end it is air, as behind one added after it.

    Parameters
    ----------
    state : OpticalState
        The bench without the new elements.
    with_new : OpticalState
        The bench with them, and the source plane where it will then be.
    first_new, last_new : int
        Their indices on ``with_new``.
    """
    medium = state.medium_behind(first_new - 1)
    if medium_filling_bench(state) is None:
        return medium
    if with_new.is_in_front_of_source(with_new.elements[last_new]):
        return medium  # the light starts behind them, in the medium
    new_indices = range(first_new, last_new + 1)
    if any(_could_end_medium(with_new.elements[index]) for index in new_indices):
        return AIR
    # A run with an iris in it (an instrument, a user part) keeps the air it was built with
    # inside, so the medium ends at its front
    if len(new_indices) > 1 and not all(_joins_gaps(with_new, index) for index in new_indices):
        return AIR
    return medium


def empty_gaps_behind(state: OpticalState, element_index: int) -> None:
    """Leave air behind every element after this one, once it ends a medium that filled the
    bench (``medium_filling_bench``): only apertures, obstructions and mirrors are there."""
    for element in state.elements[element_index + 1 :]:
        element.medium_after = AIR


def added_medium_note(medium: str | None, state: OpticalState) -> str | None:
    """What to say of the medium once elements were put on a bench that it filled: where it
    now ends, or that it still does not. None if there is nothing to say.

    Parameters
    ----------
    medium : str or None
        ``medium_filling_bench`` before they were added.
    state : OpticalState
        The bench with them.
    """
    if medium is None or not state.elements:
        return None
    label = material_label(medium)
    gap_index = state.gap_at_source()
    if state.medium_behind(gap_index) != medium:  # an instrument with the source inside it
        gap_index = SOURCE_GAP_INDEX
    end = _medium_end(state, gap_index)
    if end is None:
        return (
            f"{label} is still everywhere on the bench: an aperture or obstruction does not end "
            "it, and a mirror sends the light back into it. It will end at the first lens or "
            "window put on the bench; behind that is air"
        )
    first, last = state.elements[end], state.elements[-1]
    if first.medium_after == AIR:
        return f"{label} stays in front of {first.name}; behind it is air"
    if last.medium_after == AIR:  # a part with a medium of its own inside
        return f"{label} stays in front of {first.name}; behind {last.name} is air"
    return None


def set_gap_medium(state: OpticalState, gap_index: int, medium: str) -> None:
    """Fill a gap with a medium ("air" to empty it), with the gaps joined to it across open
    apertures, obstructions and mirrors (``joined_gaps``).

    Parameters
    ----------
    gap_index : int
        The element in front of the gap, or ``SOURCE_GAP_INDEX`` for the gap from the source
        plane.
    medium : str
        A medium's name (``materials.check_medium``): one offered, a custom one, or a glass of
        the catalogues.

    Raises
    ------
    ValueError
        If there is no such gap, the medium is not offered, or an object point's NA would no
        longer be less than the index of the medium it is in, or the gap is beside a black box
        (which needs air on both sides), or a mirror at the edge of an instrument would be
        between two media (``edge_mirror_problem``). Nothing is changed then.
    """
    if not SOURCE_GAP_INDEX <= gap_index < len(state.elements):
        raise ValueError(f"There is no gap {gap_index}")
    medium = check_medium(medium)
    trial = copy.copy(state)
    trial.elements = [copy.copy(element) for element in state.elements]
    for index in joined_gaps(state, gap_index):
        _set_medium_behind(trial, index, medium)
    check_numerical_apertures(trial)
    check_black_box_media(trial)  # a box has air on both sides (#270)
    if problem := edge_mirror_problem(trial):
        raise ValueError(f"{problem}.")
    at_source = state.medium_at_source()
    for index in joined_gaps(state, gap_index):
        _set_medium_behind(state, index, medium)
    if state.medium_at_source() != at_source:
        # A new medium at the source is no longer the tissue a phantom put there
        # (``phantom_settings.set_tissue_phantom`` records it again after this)
        state.source_gap_tissue = None


def _set_medium_behind(state: OpticalState, gap_index: int, medium: str) -> None:
    if gap_index == SOURCE_GAP_INDEX:
        state.source_medium = medium
    else:
        state.elements[gap_index].medium_after = medium


def open_aperture_problem(state: OpticalState, element_index: int) -> str | None:
    """Why this aperture cannot be opened, as it holds two media apart; None if it can."""
    in_front = state.medium_behind(element_index - 1)
    behind = state.medium_behind(element_index)
    if in_front == behind:
        return None
    return (
        f"It holds {material_label(in_front)} and {material_label(behind)} apart, and an open "
        "aperture has no surface: give both gaps the same medium first"
    )


def join_gap_media(state: OpticalState) -> None:
    """Make the gaps joined across each open aperture, obstruction and mirror hold one
    medium again (``joined_gaps``): the gap in front decides, as each takes the medium of the
    gap before it, front to back. The source plane's medium never changes.

    Edits that reorder or remove elements (a move past a lens, deleting the lens in front of a
    curved mirror in water) can leave two such gaps with different media, which the build
    refuses; ``model_guards.keeps_instruments`` runs this after every edit of the elements.
    """
    for index in range(len(state.elements)):
        if _joins_gaps(state, index):
            state.elements[index].medium_after = state.medium_behind(index - 1)


def mirror_problem(state: OpticalState, element_index: int) -> str | None:
    """Why this mirror cannot stand here, as it holds two media apart; None if it can (#382,
    #432)."""
    in_front = state.medium_behind(element_index - 1)
    behind = state.medium_behind(element_index)
    if in_front == behind:
        return None
    return (
        f"It holds {material_label(in_front)} and {material_label(behind)} apart, and a mirror "
        "sends the light back into the medium in front of it: give both gaps the same medium"
    )


def edge_mirror_problem(state: OpticalState) -> str | None:
    """Why some mirror would be between two media; None if none would (#432).

    ``join_gap_media`` sees to a mirror on its own, so this can only be one at the front or back
    of a live instrument, whose inside stays in air.
    """
    for index, element in enumerate(state.elements):
        if isinstance(element, PlacedMirror) and (problem := mirror_problem(state, index)):
            return (
                f"{element.name} would be between two media. {problem} (an instrument is built "
                "in air; a new medium can start at a window or aperture behind its mirror)"
            )
    return None


def check_numerical_apertures(state: OpticalState) -> None:
    """Refuse a design in which an object point's NA is not less than the index of the
    medium it is in (at the point's wavelength).

    Raises
    ------
    ValueError
        Naming the first such point.
    """
    medium = state.medium_at_source()
    for number, light in enumerate(state.fields):
        if not isinstance(light, ObjectPoint) or light.in_tissue is not None:
            continue  # a phantom's points follow the media (``emitter_points.objective_cone``)
        index = medium_index(medium, light.wavelength_nm)
        if not light.numerical_aperture < index:
            raise ValueError(
                f"Object point {number} has NA {light.numerical_aperture:g}, which must be less "
                f"than the index of the {material_in_text(medium)} it is in ({index:.4f})"
            )
