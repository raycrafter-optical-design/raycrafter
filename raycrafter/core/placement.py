"""Where elements and the source plane may go on the axis: making, adding, inserting, deleting.

Every function works on an ``OpticalState`` and has no Qt code. ``OpticalModel``
(``raycrafter.core.model``) offers them as methods; the rules are documented here. Lenses
are made here; apertures in ``raycrafter.core.apertures``.

At the front of the bench:

- Nothing comes closer than FIRST_ELEMENT_MIN_Z to the start of the axis, so that it can
  still be dragged.
- The source plane, where the fields are defined (``OpticalState.source_z``), is never
  behind the first lens, mirror or scanner (``first_path_element``). While the gap from the
  source plane is locked, the source plane keeps its distance in front of whichever lens is
  first (``keep_source_gap``). If a mirror or scanner then lands in front of a source plane
  held that way, the lock cannot hold: it is released and the source plane goes back to where
  it was, or to the start of the axis if that is behind the new element
  (``release_source_behind_front``; #486).
- The lock on the gap from the source plane holds on an empty bench only where the source
  plane has no place of its own (collimated beams at one angle). The pivot of
  beams at several angles, a point source or an object plane stand where they are, so there is
  no gap to keep (``source_gap_holds``): the first lens leaves the source plane where it is,
  and the gap is then unlocked (#265, #286, #300).
- With beams, apertures and obstructions may stand in front of the source plane. With object
  points the source plane is the object plane, and nothing may stand in front of it.

``source_plane_problem`` checks these; every edit that could break them calls it.

Surfaces never overlap: where facing surfaces are concave, elements are placed no closer than
where they touch towards the rim (``gaps.touching_gap_mm``).

Locked gaps (see ``gaps``):

- A lens, real or paraxial, cannot be put into a locked gap, as that would split it: unlock
  the gap first.
- An aperture has no thickness, so a single one *can* be put into a locked gap, or into the
  locked gap to the image plane, or inside an assembly. Nothing else moves: the gap becomes
  two locked gaps with the same total, and the aperture joins the assembly around it.
  Deleting it leaves the lenses locked and their assembly whole (``delete_element``), and
  dragging it moves it alone, out of the gap or into another (``moving``).
"""

from __future__ import annotations

import copy
import math
from dataclasses import replace

import numpy as np

from raycrafter.core import assemblies, diode_windows, gaps, media, scanners
from raycrafter.core.aberrated_lens import check_aberrations
from raycrafter.core.black_box import check_black_box_media, check_black_box_wavelengths
from raycrafter.core.fields import source_plane_is_placeless
from raycrafter.core.materials import AIR
from raycrafter.core.objective import AplanaticObjective
from raycrafter.core.prescription import prescription_from_zmx_text
from raycrafter.core.state import (
    AXIS_START_Z,
    AnyElement,
    LensAberrations,
    LensSurface,
    OpticalState,
    PlacedAperture,
    PlacedLens,
    PlacedMirror,
    PlacedObstruction,
    is_focusing,
    is_thin_insert,
    new_element_id,
)
from raycrafter.core.stop import has_own_stop, light_set_elsewhere, stop_index, take_up_own_stop
from raycrafter.lenscatalog import whitebox
from raycrafter.lenscatalog.catalog import CatalogEntry

INITIAL_LENS_Z = 100.0  # mm, front vertex of the first lens
LENS_GAP_MM = 10.0  # air gap left between a new lens and its left neighbour
IMAGE_CLEARANCE_MM = 50.0  # a new lens pushes the image plane at least this far behind it
# Nothing can be placed or dragged closer to the start of the axis than this. It is small, so
# that a short focal length lens (e.g. an objective) can stand close to an object there.
FIRST_ELEMENT_MIN_Z = AXIS_START_Z + 1.0
PARAXIAL_SEMI_APERTURE_MM = 25.4  # paraxial lenses are by default the size of a 2-inch optic
Z_TOLERANCE_MM = 1e-9  # positions may differ by rounding


# ---------------------------------------------------------------------- making lenses


def make_lens(entry: CatalogEntry, front_z: float = INITIAL_LENS_Z) -> PlacedLens:
    """A catalogue lens at the given front-vertex z, not yet on the bench: the lens alone, without
    the diode window its vendor's file may include (``diode_windows``). A black-box tube lens
    comes flipped, its image side to the light (``whitebox.is_usually_flipped``)."""
    lens = _lens_from_file(entry, front_z)
    window = diode_windows.diode_window(entry)
    return lens if window is None else diode_windows.lens_without_window(lens, window)


def make_catalogue_elements(
    entry: CatalogEntry, front_z: float = INITIAL_LENS_Z
) -> tuple[list[AnyElement], str | None]:
    """What a catalogue lens is on the bench, not yet placed, the first one's front at
    ``front_z``, and the name of the assembly they make (None for one element).

    Usually the lens alone (``make_lens``). A collimating asphere whose vendor's file holds a
    laser diode's window is the lens and that window, at the vendor's spacing, as an assembly
    named after the part (``diode_windows``, #144).
    """
    window = diode_windows.diode_window(entry)
    if window is None:
        return [make_lens(entry, front_z)], None
    lens = diode_windows.lens_without_window(_lens_from_file(entry, front_z), window)
    elements: list[AnyElement] = list(diode_windows.catalogue_elements(lens, window))
    return elements, entry.part_number


def _lens_from_file(entry: CatalogEntry, front_z: float) -> PlacedLens:
    """A catalogue lens with every surface of its file."""
    is_black_box = entry.vendor == whitebox.VENDOR_NAME
    return PlacedLens(
        part_number=entry.part_number,
        surfaces=(
            black_box_surfaces(entry.part_number)
            if is_black_box
            else prescription_from_zmx_text(entry.zmx_text, entry.per_surface_apertures)
        ),
        semi_aperture=entry.semi_aperture,
        z=front_z,
        is_negative=entry.is_negative,
        vendor=entry.vendor,
        mount_type=entry.mount_type,
        black_box=entry.part_number if is_black_box else None,
        flipped=is_black_box and whitebox.is_usually_flipped(entry.part_number),
        rectangle_mm=entry.rectangle_mm,
        outside_diameter_mm=entry.outside_diameter_mm,
    )


def black_box_surfaces(part_number: str) -> list[LensSurface]:
    """A black box's two flat surfaces in air: the front of its body and its output plane.

    The part is as long as the body, so it is spaced and drawn as such; the rays are bent by
    the box (``black_box.BlackBoxInteraction``, put on the first in ``optic_builder``).
    """
    length_mm, semi_aperture_mm = whitebox.body(part_number)
    return [
        LensSurface(math.inf, length_mm, "air", semi_aperture_mm=semi_aperture_mm),
        LensSurface(math.inf, 0.0, "air", semi_aperture_mm=semi_aperture_mm),
    ]


def make_paraxial_lens(
    focal_length_mm: float,
    z: float = INITIAL_LENS_Z,
    diameter_mm: float = 2.0 * PARAXIAL_SEMI_APERTURE_MM,
    aberrations: LensAberrations | None = None,
) -> PlacedLens:
    """An ideal thin lens of the given focal length and clear diameter at ``z``.

    The lens is not yet on the bench. A paraxial lens focuses perfectly (no aberrations) and
    has zero thickness. By default it is as wide as a 2-inch optic. With ``aberrations`` it is
    a paraxial lens with aberrations (#323, ``raycrafter.core.aberrated_lens``).

    Raises
    ------
    ValueError
        If the focal length is zero, the diameter is not positive or the aberrations are not
        valid (``aberrated_lens.check_aberrations``).
    """
    if aberrations is not None:
        check_aberrations(aberrations)
    lens = PlacedLens(
        part_number="",
        surfaces=[],
        semi_aperture=PARAXIAL_SEMI_APERTURE_MM,
        z=z,
        is_negative=False,
        aberrations=aberrations,
    )
    _set_paraxial_properties(lens, focal_length_mm, diameter_mm)
    return lens


def make_objective(
    objective: AplanaticObjective,
    z: float = INITIAL_LENS_Z,
    label: str = "",
    to_sample: bool = False,
) -> PlacedLens:
    """A datasheet objective (#355) with its principal plane at ``z``, not yet on the bench.

    It is a paraxial lens of the objective's focal length (zero thickness, no surfaces) as wide
    as its back aperture, which the objective's own mapping bends the rays by
    (``raycrafter.core.objective_optiland``). Its object focus is ``n f`` in front of ``z``.
    With ``to_sample`` it is turned round, for light that goes to the sample: its focus is ``n f``
    behind ``z``. ``objective`` is checked when it is made (``AplanaticObjective``).
    """
    lens = PlacedLens(
        part_number="",
        surfaces=[],
        semi_aperture=1.0,
        z=z,
        objective=objective,
        label=label,
        flipped=to_sample,
    )
    _set_objective_properties(lens, objective)
    return lens


def light_goes_to_sample_at(state: OpticalState, z: float) -> bool:
    """Whether a new datasheet objective at ``z`` is there to send light to a sample (#648): the
    light is beams, and a lens or a mirror stands before it. On an empty bench, behind no more than
    a cover glass or an iris, or for light from the points of an object, the sample is taken to be
    in front of it."""
    return not state.has_finite_object and any(
        element.z < z
        and (
            isinstance(element, PlacedMirror)
            or (isinstance(element, PlacedLens) and element.window is None)
        )
        for element in state.elements
    )


def make_ideal_objective(focal_length_mm: float, z: float, diameter_mm: float) -> PlacedLens:
    """An ideal lens that sends parallel light to its focus as an objective does, by the sine
    condition (``raycrafter.core.sine_lens``), at ``z``, not yet on the bench.

    Raises
    ------
    ValueError
        If the focal length or the diameter is not positive.
    """
    lens = make_paraxial_lens(focal_length_mm, z, diameter_mm)
    lens.sine_condition = True
    _set_paraxial_properties(lens, focal_length_mm, diameter_mm)  # its name
    return lens


def make_ideal_relay_lens(focal_length_mm: float, z: float, diameter_mm: float) -> PlacedLens:
    """An ideal lens that obeys the sine condition for light from either side
    (``sine_lens.FourierLens``), at ``z``, not yet on the bench: two of them make a relay with no
    errors. Refused as ``make_ideal_objective`` refuses."""
    lens = make_ideal_objective(focal_length_mm, z, diameter_mm)
    lens.both_ways = True
    _set_paraxial_properties(lens, focal_length_mm, diameter_mm)  # its name
    return lens


def set_objective(state: OpticalState, element_index: int, objective: AplanaticObjective) -> None:
    """Give a datasheet objective on the bench new values (it stays at its principal plane).

    Raises
    ------
    ValueError
        If the element is not a datasheet objective.
    """
    lens = state.elements[element_index]
    if not isinstance(lens, PlacedLens) or not lens.is_objective:
        raise ValueError(f"{lens.name} is not a datasheet objective")
    _set_objective_properties(lens, objective)


def _set_objective_properties(lens: PlacedLens, objective: AplanaticObjective) -> None:
    """Set an objective lens's values, its name that shows them, and its size (the back
    aperture)."""
    lens.objective = objective
    lens.part_number = objective_name(objective)
    lens.paraxial_focal_length_mm = objective.focal_length_mm
    lens.is_negative = False
    lens.semi_aperture = objective.back_aperture_diameter_mm / 2.0


def objective_name(objective: AplanaticObjective) -> str:
    """What a datasheet objective is called until the user names it, e.g.
    "Objective f=9 mm NA 0.8"."""
    return f"Objective f={objective.focal_length_mm:g} mm NA {objective.numerical_aperture:g}"


def set_paraxial_lens(
    state: OpticalState, element_index: int, focal_length_mm: float, diameter_mm: float
) -> None:
    """Give a paraxial lens on the bench a new focal length and clear diameter.

    It stays where it is: a paraxial lens has no thickness, so neither change moves it or
    its neighbours.

    Raises
    ------
    ValueError
        If the lens is not paraxial, the focal length is zero or the diameter not positive.
    """
    lens = state.elements[element_index]
    if not isinstance(lens, PlacedLens) or not lens.is_paraxial or lens.is_objective:
        raise ValueError(f"{lens.name} is not a paraxial lens")
    _set_paraxial_properties(lens, focal_length_mm, diameter_mm)


def set_lens_aberrations(
    state: OpticalState, element_index: int, aberrations: LensAberrations | None
) -> None:
    """Give a paraxial lens on the bench aberrations (it becomes a paraxial lens with
    aberrations, #323), new ones, or none (None: a plain paraxial lens again). Its name
    follows; nothing moves.

    Raises
    ------
    ValueError
        If the element is not a paraxial lens, or the aberrations are not valid
        (``aberrated_lens.check_aberrations``).
    """
    lens = state.elements[element_index]
    if not isinstance(lens, PlacedLens) or not lens.is_paraxial or lens.is_objective:
        raise ValueError(f"{lens.name} is not a paraxial lens")
    if aberrations is not None:
        check_aberrations(aberrations)
    lens.aberrations = aberrations
    lens.sine_condition = lens.sine_condition and aberrations is None
    assert lens.paraxial_focal_length_mm is not None  # a paraxial lens has one
    _set_paraxial_properties(lens, lens.paraxial_focal_length_mm, 2.0 * lens.semi_aperture)


def _set_paraxial_properties(lens: PlacedLens, focal_length_mm: float, diameter_mm: float) -> None:
    """Set a paraxial lens's focal length and diameter, and the name that shows them (and
    whether it has aberrations, #323)."""
    if not math.isfinite(focal_length_mm):
        # An infinite focal length would pass no light (#324); use a very long one instead.
        raise ValueError(
            "A paraxial lens needs a finite focal length (for almost no power, use a very long one)"
        )
    if focal_length_mm == 0.0:
        raise ValueError("A paraxial lens needs a non-zero focal length")
    if diameter_mm <= 0.0:
        raise ValueError("A paraxial lens needs a diameter greater than 0 mm")
    if lens.sine_condition and focal_length_mm < 0.0:
        raise ValueError("An ideal objective needs a positive focal length")
    kind = "Paraxial" if lens.aberrations is None else "Aberrated"
    lens.part_number = f"{kind} f={focal_length_mm:+g} mm"
    if lens.sine_condition:
        what = "Perfect lens" if lens.both_ways else "Ideal objective"
        lens.part_number = f"{what} f={focal_length_mm:.4g} mm"
    lens.paraxial_focal_length_mm = focal_length_mm
    lens.is_negative = focal_length_mm < 0
    lens.semi_aperture = diameter_mm / 2.0


# ---------------------------------------------------------------------- the front limits


def source_gap_mm(state: OpticalState) -> float:
    """The gap from the source plane to the first lens (mm); 0 with no lenses."""
    gap = gaps.source_gap(state)
    return 0.0 if gap is None else gap.width_mm


def keep_source_gap(state: OpticalState, gap_mm: float) -> None:
    """After the first lens may have changed: with the source gap locked, put the source
    plane ``gap_mm`` in front of the first lens (if there is one)."""
    lenses = state.focusing_elements
    if state.source_gap_locked and lenses:
        state.source_z = lenses[0].z - gap_mm


def first_path_element(state: OpticalState) -> AnyElement | None:
    """The first element the source plane must stay in front of: the first lens, mirror or
    scanner; with object points the first element of any kind. None if there is none.

    Beams may start behind an aperture or an obstruction (they have no effect on a ray there
    that the source plane could miss), so those do not count.
    """
    return _first_path_element(state.elements, state.has_finite_object)


def _first_path_element(elements: list[AnyElement], any_kind: bool) -> AnyElement | None:
    """See ``first_path_element``; ``any_kind``: apertures count too (object points)."""
    for element in elements:
        if any_kind or not isinstance(element, (PlacedAperture, PlacedObstruction)):
            return element
    return None


def release_source_behind_front(state: OpticalState, source_z_before: float) -> bool:
    """After an element may have landed in front of a source plane that a lock tied to the
    first lens (#486): if the source plane is now behind the first element on the path, release
    the lock and put the source plane back at ``source_z_before``, or at the start of the axis
    if that too is behind it. Returns True if it did. Nothing changes if the source plane is
    where it may be or the gap is not locked (an unlocked source plane behind a new element is
    refused by ``source_plane_problem`` instead)."""
    if not state.source_gap_locked:
        return False
    return put_source_in_front(state, source_z_before)


def put_source_in_front(
    state: OpticalState, preferred_z: float, mirrors_only: bool = False
) -> bool:
    """If the source plane is behind the first element on the path, unlock its gap and move it
    to ``preferred_z`` (mm), or to the start of the axis if that is behind the element too.
    Returns True if it moved it. Object points are not touched (the plane is theirs). With
    ``mirrors_only`` it acts only where that element is a flat mirror or scanner (a source plane
    behind a lens is a mistake the caller reports)."""
    front = first_path_element(state)
    if front is None or state.has_finite_object or state.source_z <= front.z + Z_TOLERANCE_MM:
        return False
    if mirrors_only and not (isinstance(front, PlacedMirror) and not front.is_curved):
        return False
    state.source_gap_locked = False
    fits = preferred_z <= front.z + Z_TOLERANCE_MM
    state.source_z = preferred_z if fits else AXIS_START_Z
    return True


def source_gap_holds(state: OpticalState) -> bool:
    """True if the source gap's lock ties the source plane to the first lens, also to one
    yet to be placed.

    With a lens on the bench the lock is the user's. With none it holds only where the source
    plane has no place of its own (``fields.source_plane_is_placeless``: collimated beams at
    one angle): any other source (scanner, beams at several angles, a point source, an object
    plane) stays where it is and the first lens goes where it is put (#265, #286, #300).
    """
    return state.source_gap_locked and (
        bool(state.focusing_elements) or source_plane_is_placeless(state)
    )


def source_plane_problem(state: OpticalState) -> str | None:
    """Why the source plane cannot be where it is, in words for the user; None if it can."""
    if state.source_z < AXIS_START_Z - Z_TOLERANCE_MM:
        return "The source plane cannot be in front of the start of the axis"
    front = first_path_element(state)
    if front is not None and state.source_z > front.z + Z_TOLERANCE_MM:
        if state.has_finite_object:
            return "Nothing can go in front of the object plane"
        if isinstance(front, PlacedMirror) and not front.is_curved:
            return "A mirror cannot go in front of the source plane"
        return "A lens cannot go in front of the source plane"
    return None


def lens_offset_mm(run: list[AnyElement]) -> float | None:
    """How far behind the front of a run of elements its first lens is (mm); None if the run
    has no lens."""
    for element in run:
        if isinstance(element, PlacedLens):
            return element.z - run[0].z
    return None


def front_limits(
    state: OpticalState, gap_index: int, first_lens_offset_mm: float | None
) -> tuple[float, float]:
    """The range of front z that the front of the bench allows for a run of elements.

    This is the effect of the rules in the module docstring on a run put behind the first
    ``gap_index`` elements; the neighbouring elements limit it too, which is the caller's
    business.

    Parameters
    ----------
    state : OpticalState
        The bench, without the run.
    gap_index : int
        How many of its elements would be in front of the run.
    first_lens_offset_mm : float or None
        See ``lens_offset_mm``: where the run's first lens is, or None if it has none.

    Returns
    -------
    tuple of float
        The lowest and highest z of the run's front (empty if lowest > highest).
    """
    lowest = FIRST_ELEMENT_MIN_Z if gap_index == 0 else -np.inf
    highest = np.inf
    lens_in_front = any(isinstance(element, PlacedLens) for element in state.elements[:gap_index])
    source_moves = False
    if first_lens_offset_mm is not None and not lens_in_front:  # it becomes the first lens
        in_front = _first_path_element(state.elements[:gap_index], state.has_finite_object)
        source_moves = source_gap_holds(state) and in_front is None  # no mirror in front
        if source_moves:
            # The source plane goes its gap in front of this lens, and not past the axis start.
            gap_mm = source_gap_mm(state)
            lowest = max(lowest, AXIS_START_Z + gap_mm - first_lens_offset_mm)
            if state.has_finite_object:  # nor behind whatever stays in front of the run
                first_z = state.elements[0].z if gap_index else np.inf
                highest = first_z + gap_mm - first_lens_offset_mm
                if gap_index == 0 and first_lens_offset_mm > gap_mm + Z_TOLERANCE_MM:
                    highest = -np.inf  # the run itself would stand in front of the object
        else:
            lowest = max(lowest, state.source_z - first_lens_offset_mm)
    if state.has_finite_object and gap_index == 0 and not source_moves:
        lowest = max(lowest, state.source_z)
    return lowest, highest


def highest_source_z(state: OpticalState) -> float:
    """The largest z (mm) the source plane can be moved to (infinite on an empty bench)."""
    front = first_path_element(state)
    return np.inf if front is None else front.z


def refuse_if_image_gap_locked(state: OpticalState, action: str) -> None:
    """Raise ValueError, saying the user cannot do ``action``, if the image gap is locked."""
    if state.elements and state.image_gap_locked:
        raise ValueError(f"The gap to the image plane is locked: unlock it to {action}")


def shortest_source_gap_mm(state: OpticalState) -> float:
    """The shortest gap (mm) the source plane can have to the first lens, where it stands.

    A shorter one would bring the front of the bench closer than FIRST_ELEMENT_MIN_Z to the
    start of the axis or, with object points, in front of the object plane. 0 with no lenses.
    """
    gap = gaps.source_gap(state)
    if gap is None:
        return 0.0
    front_z = state.elements[0].z
    lowest_front_z = max(FIRST_ELEMENT_MIN_Z, state.source_z)  # nothing stands in front of it
    return max(0.0, gap.width_mm + lowest_front_z - front_z)


def set_source_gap(state: OpticalState, gap_mm: float) -> None:
    """Set the gap from the source plane to the first lens (see ``gaps.set_source_gap``).

    Raises
    ------
    ValueError
        As ``gaps.set_source_gap``, and also if the gap is shorter than
        ``shortest_source_gap_mm``. Nothing is changed then.
    """
    gap = gaps.source_gap(state)
    if gap is not None and not gap.locked:
        shortest_mm = shortest_source_gap_mm(state)
        if 0.0 <= gap_mm < shortest_mm - Z_TOLERANCE_MM:
            raise ValueError(
                f"This gap must be at least {shortest_mm:g} mm, to keep the front of the bench "
                f"{FIRST_ELEMENT_MIN_Z - AXIS_START_Z:g} mm from the start of the axis and "
                "behind an object plane; move the source plane forward first"
            )
    gaps.set_source_gap(state, gap_mm)


def set_source_z(state: OpticalState, source_z: float) -> None:
    """Move the source plane, where every field is defined, to ``source_z`` (mm).

    Raises
    ------
    ValueError
        If the gap from the source plane is locked, or ``source_z`` is in front of the
        start of the axis or behind the first lens (for object points, behind anything).
    """
    if state.source_gap_locked:
        raise ValueError("The gap from the source plane is locked: unlock it to move it")
    highest_z = highest_source_z(state)
    if not AXIS_START_Z <= source_z <= highest_z + Z_TOLERANCE_MM:
        first = "element" if state.has_finite_object else "lens or mirror"
        raise ValueError(
            f"The source plane must be between the start of the axis ({AXIS_START_Z:g} mm) "
            f"and the first {first} ({highest_z:g} mm)"
        )
    state.source_z = min(source_z, highest_z)


def set_gap(state: OpticalState, element_index: int, gap_mm: float) -> None:
    """Set the gap behind an element (see ``gaps.set_gap``), keeping to the rules for the
    front of the bench: where the first lens moves, a locked source plane moves with it.

    Raises
    ------
    IndexError
        If there is no such element.
    ValueError
        As ``gaps.set_gap``, and also if the first lens or the source plane would end up
        where it cannot be. Nothing is changed then.
    """
    gap_from_source_mm = source_gap_mm(state)
    # Tried on a copy first, so that nothing changes if it is refused.
    trial = replace(state, elements=[copy.copy(element) for element in state.elements])
    for bench in (trial, state):
        gaps.set_gap(bench, element_index, gap_mm)
        keep_source_gap(bench, gap_from_source_mm)
        problem = source_plane_problem(bench)
        if problem is not None:  # found on the trial copy, so the bench is not touched
            raise ValueError(problem)


def check_position(z_mm: float) -> None:
    """Raise ValueError unless a position along the axis is a finite number."""
    if not math.isfinite(z_mm):
        raise ValueError("A position must be a finite number of mm")


# ---------------------------------------------------------------------- adding and removing


def _give_own_ids(state: OpticalState, new_elements: list[AnyElement]) -> None:
    """Give a new id to any element about to join the bench whose id is already taken, as
    one copied from an element on the bench would be: no two elements share an id."""
    taken = {element.element_id for element in state.elements}
    for element in new_elements:
        if element.element_id in taken:
            element.element_id = new_element_id()
        taken.add(element.element_id)


def _hand_on_roles(state: OpticalState, new_elements: list[AnyElement]) -> None:
    """Keep the stop and back-aperture marks the new elements bring (a user part's, #308) only
    where the bench has no such element yet, and only the first of each.

    A kept stop that is a lens's own (a complete design's, ``has_own_stop``) has the fields fill
    it, as ``take_up_own_stop`` does for one with no mark. Otherwise whether the fields fill
    the stop is left as it was (an aperture moved by ``moving`` is put back this way, and keeps
    its setting).
    """
    bench_has = {
        "is_stop": stop_index(state) is not None,
        "is_back_aperture": any(element.is_back_aperture for element in state.elements),
    }
    for role, taken in bench_has.items():
        for element in new_elements:
            if getattr(element, role):
                setattr(element, role, not taken)
                taken = True
    if any(element.is_stop and has_own_stop(element) for element in new_elements):
        state.fields_fill_stop = not light_set_elsewhere(state)


def append_element(state: OpticalState, new_element: AnyElement) -> None:
    """Put an element just to the right of the rightmost one (``_append_element``), and make
    the fields of a scanning mirror among them (``scanners.sync_fields``)."""
    _refuse_scanner_if_not_allowed(state, [new_element])
    had_scanners = scanners.has_scanners(state)
    _append_element(state, new_element)
    scanners.start_scanning(state, had_scanners)
    scanners.sync_fields(state)
    _fit_beams_to_scanners(state, [new_element])


def place_run(
    state: OpticalState,
    new_elements: list[AnyElement],
    front_z: float | None = None,
    assembly_name: str | None = None,
) -> list[int]:
    """Put a run of elements (a catalogue lens with its diode window, say) on the bench as one
    block, its front as near ``front_z`` as it fits; with no ``front_z``, just behind the
    last element (as ``append_element`` puts one). Two or more become an assembly called
    ``assembly_name`` (``insert_elements``). Returns the new elements' indices.

    Raises
    ------
    ValueError
        If there is no room, or as ``insert_elements``; with no ``front_z``, also if the gap to
        the image plane is locked. Nothing is changed then.
    """
    if front_z is None:
        refuse_if_image_gap_locked(state, "add an element behind the last one")
        front_z = INITIAL_LENS_Z if not state.elements else state.elements[-1].back_z + LENS_GAP_MM
    free_z = free_front_z(state, new_elements, front_z, into_locked_gaps=False)
    if free_z is None:
        raise ValueError("There is no room for it on the bench")
    shift_mm = free_z - new_elements[0].z
    for element in new_elements:
        element.z += shift_mm
    return insert_elements(state, new_elements, assembly_name=assembly_name)


def _refuse_scanner_if_not_allowed(state: OpticalState, new_elements: list[AnyElement]) -> None:
    """ValueError if a new element scans and the design cannot have a scanner, or the scan
    would then make more fields than ``scanners.MAX_FIELD_COUNT``."""
    if any(isinstance(element, PlacedMirror) and element.scan for element in new_elements):
        scanners.check_design_may_scan(state)
        with_new = replace(state, elements=[*state.elements, *new_elements])
        scanners.start_scanning(with_new, scanners.has_scanners(state))
        scanners.check_field_count(with_new)


def _append_element(state: OpticalState, new_element: AnyElement) -> None:
    """Put an element just to the right of the rightmost one (at INITIAL_LENS_Z on an empty
    bench).

    The element's own z is replaced: it goes LENS_GAP_MM behind the last element, or further
    if their concave surfaces need it. The image plane is pushed back if the new element would
    otherwise end up beyond it. An aperture put into a locked image gap goes in front of the
    image plane, which stays where it is. As in ``insert_elements``, a design may become the
    stop.

    Raises
    ------
    ValueError
        If the new element is a lens and the gap to the image plane is locked, as it would
        split that gap, or an aperture and that gap has no room for it.
    """
    check_black_box_wavelengths([new_element], [light.wavelength_nm for light in state.fields])
    check_black_box_media(replace(state, elements=[*state.elements, new_element]))
    _give_own_ids(state, [new_element])
    elements = state.elements
    filling_medium = media.medium_filling_bench(state)
    if filling_medium is not None and is_thin_insert(new_element):
        new_element.medium_after = filling_medium  # an iris put in it does not end it
    splits_image_gap = is_thin_insert(new_element) and bool(elements) and state.image_gap_locked
    if not splits_image_gap:
        refuse_if_image_gap_locked(state, "add an element behind the last one")
    clearance_mm = gaps.touching_gap_mm(elements[-1], new_element) if elements else 0.0
    spacing_mm = max(LENS_GAP_MM, clearance_mm)
    if splits_image_gap:
        furthest_z = state.image_z - gaps.MIN_IMAGE_GAP_MM
        new_element.z = min(elements[-1].back_z + spacing_mm, furthest_z)
        if new_element.z < elements[-1].back_z + clearance_mm - Z_TOLERANCE_MM:
            raise ValueError("The locked gap to the image plane has no room for it")
        elements.append(new_element)
        _split_locked_gap(state, len(elements) - 1)
        return
    first_lens = is_focusing(new_element) and not state.focusing_elements
    # A lock ties the source plane to a first lens with no mirror in front of it (#486).
    holds = source_gap_holds(state) and first_path_element(state) is None
    if elements:
        new_element.z = elements[-1].back_z + spacing_mm
    else:
        lowest_z, _highest_z = front_limits(state, 0, lens_offset_mm([new_element]))
        new_element.z = max(INITIAL_LENS_Z, lowest_z)
    if first_lens and not holds:  # it goes behind the source plane, which stays
        new_element.z = max(new_element.z, state.source_z)
    elements.append(new_element)
    if first_lens:
        state.source_gap_locked = holds
        keep_source_gap(state, 0.0)  # a locked source plane starts at the first lens
        if state.has_finite_object:  # but nothing goes in front of an object plane
            state.source_z = min(state.source_z, elements[0].z)
    state.image_z = max(state.image_z, new_element.back_z + IMAGE_CLEARANCE_MM)
    take_up_own_stop(state, [new_element])


def free_front_z(
    state: OpticalState,
    new_elements: list[AnyElement],
    requested_front_z: float,
    max_back_z: float = np.inf,
    into_locked_gaps: bool = True,
) -> float | None:
    """The front z nearest the request at which new elements fit without overlap.

    The free stretches of axis are the gaps between the elements on the bench, plus the
    stretch before the first one and after the last one (up to ``max_back_z``), within what
    ``front_limits`` allows. For lenses a locked gap (such as the one inside a Plossl pair)
    is not free, as they would split it; nor is the stretch behind the last element if the
    gap to the image plane is locked. A single aperture may go into either (see the module
    docstring). New elements may touch their neighbours, as dragged ones may, but surfaces
    do not overlap (``gaps.touching_gap_mm``).

    Parameters
    ----------
    state : OpticalState
        The bench.
    new_elements : list of AnyElement
        What is to be placed: one element, or a run of them (their z are only relative).
    requested_front_z : float
        Where its front is wanted (e.g. under the pointer).
    max_back_z : float
        Its back must not go beyond this z.
    into_locked_gaps : bool
        False to keep even an aperture out of locked gaps (as when one is dragged along
        the bench).

    Returns
    -------
    float or None
        The nearest allowed front z, or None if it fits nowhere.
    """
    check_position(requested_front_z)
    elements = state.elements
    thickness_mm = new_elements[-1].back_z - new_elements[0].z
    first_lens_offset_mm = lens_offset_mm(new_elements)
    lone_aperture = len(new_elements) == 1 and is_thin_insert(new_elements[0])
    may_split = into_locked_gaps and lone_aperture
    # Occupied stretches of axis: one per element for what may go between locked ones, and
    # otherwise one per block of elements joined by locked gaps.
    blocks = [[index] for index in range(len(elements))] if may_split else gaps.blocks(state)
    occupied = [(elements[members[0]].z, elements[members[-1]].back_z) for members in blocks]

    gap_starts = [-np.inf] + [back for _front, back in occupied]
    gap_ends = [block_front for block_front, _back in occupied] + [max_back_z]
    elements_in_front = [0] + [members[-1] + 1 for members in blocks]
    if elements and state.image_gap_locked:
        if may_split:  # but the image plane stays where it is
            gap_ends[-1] = min(max_back_z, state.image_z - gaps.MIN_IMAGE_GAP_MM)
        else:
            gap_starts, gap_ends = gap_starts[:-1], gap_ends[:-1]

    # In each gap that is long enough, the closest position to the request; then the closest
    # of those.
    candidates = []
    for gap_start, gap_end, gap_index in zip(gap_starts, gap_ends, elements_in_front):
        lowest_z, highest_z = front_limits(state, gap_index, first_lens_offset_mm)
        if gap_index > 0:
            gap_start += gaps.touching_gap_mm(elements[gap_index - 1], new_elements[0])
        if gap_index < len(elements):
            gap_end -= gaps.touching_gap_mm(new_elements[-1], elements[gap_index])
        earliest_front_z = max(gap_start, lowest_z)
        latest_front_z = min(gap_end - thickness_mm, highest_z)
        if latest_front_z >= earliest_front_z:
            candidates.append(float(np.clip(requested_front_z, earliest_front_z, latest_front_z)))
    if not candidates:
        return None
    return min(candidates, key=lambda front_z: abs(front_z - requested_front_z))


def _insertion_index(elements: list[AnyElement], new_elements: list[AnyElement]) -> int:
    """How many elements the new ones, at their own z, go behind.

    "Fit" means without their surfaces overlapping. Their z alone does not settle it where
    apertures or mirrors stand exactly at their front, e.g. touching the back of a lens: the
    new elements go in front of those if they fit there, and otherwise behind as many of them
    as it takes. If they fit nowhere, the first place is returned, for the caller to say why.
    """
    front_z = new_elements[0].z
    lone_aperture = len(new_elements) == 1 and is_thin_insert(new_elements[0])
    first_index = sum(1 for element in elements if element.z < front_z)
    for index in range(first_index, len(elements) + 1):
        splits_a_lock = (
            0 < index < len(elements) and elements[index - 1].locked_to_next and not lone_aperture
        )
        if not splits_a_lock and not _overlaps_at(elements, new_elements, index):
            return index
        if index == len(elements) or elements[index].back_z > front_z + Z_TOLERANCE_MM:
            break
    return first_index


def _overlaps_at(elements: list[AnyElement], new_elements: list[AnyElement], index: int) -> bool:
    """True if the new elements, at their own z and put behind the first ``index`` elements,
    would overlap the element in front or behind, at the vertices or towards the rim."""
    pairs = []
    if index > 0:
        pairs.append((elements[index - 1], new_elements[0]))
    if index < len(elements):
        pairs.append((new_elements[-1], elements[index]))
    # Allow for rounding, as an element may be placed exactly touching its neighbours.
    return any(
        back.z - front.back_z < gaps.touching_gap_mm(front, back) - Z_TOLERANCE_MM
        for front, back in pairs
    )


def insert_elements(
    state: OpticalState,
    new_elements: list[AnyElement],
    max_image_z: float = np.inf,
    assembly_name: str | None = None,
) -> list[int]:
    """As ``_insert_elements``, then make the fields of a scanning mirror among them
    (``scanners.sync_fields``) and, for a catalogue scanner, the beams as wide as it is rated for
    (``scanner_parts.fit_beams_to_scanners``)."""
    _refuse_scanner_if_not_allowed(state, new_elements)
    had_scanners = scanners.has_scanners(state)
    new_indices = _insert_elements(state, new_elements, max_image_z, assembly_name)
    scanners.start_scanning(state, had_scanners)
    scanners.sync_fields(state)
    _fit_beams_to_scanners(state, new_elements)
    return new_indices


def _fit_beams_to_scanners(state: OpticalState, new_elements: list[AnyElement]) -> None:
    """Make the beams as wide as the catalogue scanners among the new elements are rated for
    (``scanner_parts.fit_beams_to_scanners``)."""
    from raycrafter.core import scanner_parts  # here: scanner_parts imports this module

    scanner_parts.fit_beams_to_scanners(state, new_elements)


def _insert_elements(
    state: OpticalState,
    new_elements: list[AnyElement],
    max_image_z: float = np.inf,
    assembly_name: str | None = None,
) -> list[int]:
    """Put a run of elements (one, or a user part) on the bench at their own z, as one block.

    The elements must follow each other without overlapping; the caller chooses a free
    position (see ``free_front_z``). Two or more become an assembly called
    ``assembly_name``. Elements marked as the stop or the back aperture (a user part's) keep
    the mark only if the bench has none (``_hand_on_roles``). If they land behind the image
    plane, the image plane is pushed back to IMAGE_CLEARANCE_MM behind them, but not beyond
    ``max_image_z`` (unless even that is too close, in which case it goes just behind them). A
    design with a stop of its own may become the stop (``stop.take_up_own_stop``).

    Returns
    -------
    list of int
        The indices of the new elements.

    Raises
    ------
    ValueError
        If lenses would land in a locked gap, or the elements would overlap what is on the
        bench or break the rules for the front of the bench; nothing is changed then.
    """
    for element in new_elements:
        check_position(element.z)
    check_black_box_wavelengths(new_elements, [light.wavelength_nm for light in state.fields])
    elements = state.elements
    lone_aperture = len(new_elements) == 1 and is_thin_insert(new_elements[0])
    new_index = _insertion_index(elements, new_elements)
    if new_index == 0 and new_elements[0].z < FIRST_ELEMENT_MIN_Z - Z_TOLERANCE_MM:
        raise ValueError(
            f"Nothing can go closer than {FIRST_ELEMENT_MIN_Z - AXIS_START_Z:g} mm to the start "
            "of the axis"
        )
    if new_index == len(elements):
        if elements and not lone_aperture:
            refuse_if_image_gap_locked(state, "add an element behind the last one")
        furthest_z = state.image_z - gaps.MIN_IMAGE_GAP_MM
        if elements and state.image_gap_locked and new_elements[0].z > furthest_z:
            raise ValueError(
                "The gap to the image plane is locked: the new element must go in front of it"
            )
    elif new_index > 0 and elements[new_index - 1].locked_to_next and not lone_aperture:
        raise ValueError("That gap is locked: unlock it to put a lens in it")
    if _overlaps_at(elements, new_elements, new_index):
        raise ValueError("The new elements would overlap what is on the bench")

    # Check the source plane on a copy of the bench, so a refusal changes nothing.
    widened = replace(state, elements=elements[:new_index] + new_elements + elements[new_index:])
    if lens_offset_mm(new_elements) is not None:  # a lone scanner is not tied to its first lens
        widened.source_gap_locked = source_gap_holds(state)
    keep_source_gap(widened, source_gap_mm(state))
    release_source_behind_front(widened, state.source_z)  # a mirror in front of a locked source
    problem = source_plane_problem(widened)
    if problem is not None:
        raise ValueError(problem)

    # It fills the gap it lands in on both sides (``media``), unless the medium there is the
    # source's and no lens or window ended it yet. Its own inner gaps are its own.
    # A black box needs air on both sides (#270): refuse before anything is changed.
    medium_before = new_elements[-1].medium_after
    last_new_index = new_index + len(new_elements) - 1
    filled_bench = media.medium_filling_bench(state) is not None
    new_elements[-1].medium_after = media.medium_behind_added(
        state, widened, new_index, last_new_index
    )
    try:
        check_black_box_media(replace(widened, source_medium=state.source_medium))
    except ValueError:
        new_elements[-1].medium_after = medium_before
        raise
    _give_own_ids(state, new_elements)
    _hand_on_roles(state, new_elements)
    elements[new_index:new_index] = new_elements
    if filled_bench and new_elements[-1].medium_after == AIR:
        media.empty_gaps_behind(state, last_new_index)
    state.source_z = widened.source_z
    state.source_gap_locked = widened.source_gap_locked
    new_indices = list(range(new_index, new_index + len(new_elements)))
    if len(new_elements) > 1:
        assemblies.make_assembly(state, new_indices[0], new_indices[-1], assembly_name)
    elif lone_aperture:
        _split_locked_gap(state, new_index)

    minimum_image_z = state.last_back_z() + gaps.MIN_IMAGE_GAP_MM
    if state.image_z < minimum_image_z:
        pushed_image_z = min(new_elements[-1].back_z + IMAGE_CLEARANCE_MM, max_image_z)
        state.image_z = max(pushed_image_z, minimum_image_z)
    take_up_own_stop(state, new_elements)
    return new_indices


def _split_locked_gap(state: OpticalState, element_index: int) -> None:
    """An aperture just put on the bench: if it landed in a locked gap, lock it to both
    sides, and make it part of the assembly around it."""
    elements = state.elements
    is_last = element_index == len(elements) - 1
    if element_index == 0:
        return
    in_front, aperture = elements[element_index - 1], elements[element_index]
    if not (in_front.locked_to_next or (is_last and state.image_gap_locked)):
        return
    in_front.locked_to_next = True
    # Behind the last element it is the image gap's lock that holds, not the element's.
    aperture.locked_to_next = not is_last
    if not is_last and in_front.assembly_id == elements[element_index + 1].assembly_id:
        aperture.assembly_id = in_front.assembly_id


def delete_element(state: OpticalState, element_index: int) -> None:
    """Remove one element (``_delete_element``); the fields of a scanning mirror go with it
    (``scanners.sync_fields``)."""
    _delete_element(state, element_index)
    scanners.sync_fields(state)


def _delete_element(state: OpticalState, element_index: int) -> None:
    """Remove one element.

    Removing a lens unlocks the gaps either side of it and dissolves its assembly (the other
    gaps inside that stay locked). Removing an aperture, which has no thickness, leaves the
    elements either side locked together if both its gaps were locked, and its assembly
    stays while two elements of it remain.

    The gap from the source plane is the exception: if it is locked, the source plane keeps
    the same distance in front of whichever lens is now first (but never goes behind an
    element in front of an object plane).

    Raises
    ------
    ValueError
        If it would leave a black box beside an immersion medium (#270): the gap in front of the
        element takes the place of the two either side of it, with its medium. Nothing is
        changed then.
    """
    elements = state.elements
    check_black_box_media(
        replace(
            state,
            elements=[other for index, other in enumerate(elements) if index != element_index],
        )
    )
    element = elements[element_index]
    is_last = element_index == len(elements) - 1
    stays_locked = False  # whether what was either side of it is now joined by a locked gap
    if is_thin_insert(element):
        locked_behind = state.image_gap_locked if is_last else element.locked_to_next
        stays_locked = (
            element_index > 0 and elements[element_index - 1].locked_to_next and locked_behind
        )
        shared_by = [other for other in elements if other.assembly_id == element.assembly_id]
        if element.assembly_id is not None and len(shared_by) <= 2:
            assemblies.split_assembly(state, element_index, unlock=False)
    else:
        assemblies.split_assembly(state, element_index, unlock=False)

    gap_from_source_mm = source_gap_mm(state)
    if element_index > 0:
        elements[element_index - 1].locked_to_next = stays_locked and not is_last
    if is_last:
        state.image_gap_locked = stays_locked
    del elements[element_index]
    if element.is_stop:
        state.fields_fill_stop = False  # the stop has gone, and with it what was to be filled
    keep_source_gap(state, gap_from_source_mm)
    state.source_z = max(AXIS_START_Z, min(state.source_z, highest_source_z(state)))
