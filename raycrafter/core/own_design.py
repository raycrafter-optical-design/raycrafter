"""A design of the user's own, made ready to be judged beside those that a search found (#609).

The searches for lenses judge every design in the light of their form: this beam, these angles and
colours, from this mirror or pupil. ``own_lenses`` takes a bench and keeps only what is the design:
its lenses and windows, with the distances between them, coatings and names. What makes the light or
ends it is left out, as the form's own takes its place: the source, the scanner or stop in front, an
objective, ideal lenses at either end, the detector, a next mirror. How far these stood from the lenses
is kept (``mirror_mm``, ``onward_mm``), as it belongs to the design.

``in_light`` puts such lenses on a bench of their own with the light of a search. The judging itself is
each search's own code (``own_design_judged``, ``own_design_collected``). The user's bench is never
changed. It has no Qt code.

The search for a relay between scan mirrors also takes a relay of off-axis parabolas
(``own_design_parabolas``, #631), which then stand for its lenses in all that is said here.
"""

from __future__ import annotations

import copy
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace

from raycrafter.core import beam_expander_parts, sealed_parts
from raycrafter.core.back_aperture import back_aperture_index
from raycrafter.core.fast_trace import Light
from raycrafter.core.instruments import kind_of
from raycrafter.core.model import OpticalModel
from raycrafter.core.own_design_parabolas import relay_parabolas, turned_to_scan
from raycrafter.core.scattered_collection import oba_z_mm
from raycrafter.core.searched_design import PlacedPart, set_light
from raycrafter.core.state import (
    AnyElement,
    BeamField,
    Instrument,
    OpticalState,
    PlacedCubeSection,
    PlacedLens,
    PlacedMirror,
)
from raycrafter.core.windows import is_window
from raycrafter.lenscatalog.catalog import LensCatalog
from raycrafter.lenscatalog.vendors import load_catalog

RETURNS = "Its light comes back through the lenses: such a design cannot be judged here"
NO_LENS = "There is no lens in it to judge"
IDEAL_BETWEEN = "An ideal lens stands between its lenses: put a real one there first"
CURVED_MIRROR = "It has a curved mirror, and this search judges lenses only"
NO_PARABOLA = "Of curved mirrors, this search judges off-axis parabolas only"
SCANNER_BETWEEN = "A scan mirror stands between its lenses: add the part before or behind it alone"
AT_THE_LENS_MM = 1.0
SAME_ANGLE_DEG = 1e-6  # beams that differ by less go the same way
# On a bench of the lenses alone: where the beams start, which leaves room for the source of a scanner
# in front of that, and how far behind it the first lens is until that is set
SOURCE_Z_MM, FIRST_LENS_MM = 100.0, 100.0
# What the light turns about in front of the lenses
AT_OBJECTIVE, AT_SCANNER, AT_CROSSING = "objective", "scanner", "crossing"
IDEAL_BEHIND = "The ideal lens behind its lenses is left out"


@dataclass(frozen=True)
class OwnLenses:
    """The lenses of a bench, without its light.

    Attributes
    ----------
    elements : tuple of PlacedLens, PlacedMirror or PlacedCubeSection
        In order, where they stand on the bench. Sections of cage cubes only if they were asked for;
        mirrors only as the off-axis parabolas of a relay, which has no lenses then.
    bench : OpticalState
        The bench they are from.
    mirror_mm : float or None
        From where the light turns (the scan mirror, the back aperture of an objective in front, the
        marked stop, or where beams at several angles cross) to the first lens; None if the bench has
        none of these.
    onward_mm : float or None
        From the last lens to the back aperture or the next mirror; None if there is none.
    notes : tuple of str
        What was left out.
    turns_at : str
        What stands ``mirror_mm`` in front: ``AT_OBJECTIVE``, ``AT_SCANNER``, or ``AT_CROSSING`` for
        a stop or where the beams cross. Empty with no ``mirror_mm``.
    ideal_behind : bool
        True if ``onward_mm`` is that of an ideal lens which is not marked as the back aperture: the
        searches with nothing behind their lenses say that it is left out (``IDEAL_BEHIND``).
    next_mirror_mm : float or None
        From the last lens to a mirror that a relay may be meant for: the first scan mirror behind it,
        or else the first flat one (then ``next_is_plain``), which may as well only fold the light.
    """

    elements: tuple[AnyElement, ...]
    bench: OpticalState
    mirror_mm: float | None
    onward_mm: float | None
    notes: tuple[str, ...] = ()
    turns_at: str = ""
    ideal_behind: bool = False
    next_mirror_mm: float | None = None
    next_is_plain: bool = False

    @property
    def lenses(self) -> list[PlacedLens | PlacedMirror]:
        """Without the cubes; the parabolas of a relay of those."""
        return [each for each in self.elements if isinstance(each, PlacedLens | PlacedMirror)]

    @property
    def instruments(self) -> dict[int, Instrument]:
        """The parts in one housing (``sealed_parts``) among them, by assembly."""
        return sealed_parts.kept_instruments(self.bench, self.elements)

    @property
    def groups(self) -> list[range]:
        """Which of ``lenses`` are each part to buy: one each, or all those in one housing."""
        sealed, lenses = self.instruments, self.lenses
        found: list[range] = []
        for index, lens in enumerate(lenses):
            if (
                index
                and lens.assembly_id in sealed
                and lenses[index - 1].assembly_id == lens.assembly_id
            ):
                found[-1] = range(found[-1].start, index + 1)
            else:
                found.append(range(index, index + 1))
        return found

    @property
    def parts(self) -> list[PlacedPart]:
        """What to buy. A lens that no catalogue has goes by its name."""
        sealed, lenses = self.instruments, self.lenses
        found = []
        for group in self.groups:
            lens = lenses[group[0]]
            recipe = None if lens.assembly_id is None else sealed.get(lens.assembly_id)
            found.append(_part_of(lens) if recipe is None else _sealed_part(recipe, lens))
        return found

    @property
    def name(self) -> str:
        """The part numbers, as those of a found design."""
        return " + ".join(
            part.part_number + (" (turned round)" if part.reversed else "") for part in self.parts
        )


def _part_of(element: PlacedLens | PlacedMirror) -> PlacedPart:
    if isinstance(element, PlacedMirror):
        part = element.oap_part
        if part is None:
            return PlacedPart("", element.usual_name, False)
        return PlacedPart(part.vendor, part.part_number, False)
    return PlacedPart(element.vendor or "", element.part_number or element.name, is_turned(element))


def _sealed_part(recipe: Instrument, first: PlacedLens | PlacedMirror) -> PlacedPart:
    """A part in one housing, as it is sold. It is turned round if ``first``, the element of it that the
    light meets first, is not the one it is built with in front (``turned_design.mirrored``)."""
    kind = kind_of(recipe.kind)
    vendor = beam_expander_parts.VENDOR if recipe.kind == beam_expander_parts.KIND_NAME else ""
    turned = kind.build(recipe.inputs)[0].name != first.name
    return PlacedPart(vendor, kind.default_name(recipe.inputs), turned)


def is_turned(lens: PlacedLens) -> bool:
    """True if it stands turned round from how the catalogue has it."""
    return bool(lens.flipped)


def is_real(element: AnyElement) -> bool:
    """True for a lens or window of glass: not an ideal lens or a datasheet objective."""
    return isinstance(element, PlacedLens) and not element.is_paraxial


def has_power(element: AnyElement) -> bool:
    """True for a real lens that is not a window."""
    return is_real(element) and not is_window(element)


def own_lenses(
    bench: OpticalState, with_cubes: bool = False, with_parabolas: bool = False
) -> OwnLenses:
    """The lenses of a bench (module docstring). ``with_cubes`` keeps its cage cubes too;
    ``with_parabolas`` takes a relay of off-axis parabolas in place of lenses.

    Raises
    ------
    ValueError
        If they cannot be judged, with the reason in words for the user.
    """
    if bench.return_passes:
        raise ValueError(RETURNS)
    relay = relay_parabolas(bench) if with_parabolas else []
    belongs: Callable[[AnyElement], bool] = is_real
    if relay:
        parabola_ids = {bench.elements[place].element_id for place in relay}

        def belongs(element: AnyElement) -> bool:
            return element.element_id in parabola_ids

    ends = _ends(bench, belongs)
    first, last, turn_z, onward_z = ends.first, ends.last, ends.turn_z, ends.onward_z
    kept: list[AnyElement] = []
    left_out = set()
    between = bench.elements[first : last + 1]
    cubes = {each.assembly_id for each in between if isinstance(each, PlacedCubeSection)}
    for element in between:
        if with_cubes and isinstance(element, PlacedMirror) and element.assembly_id in cubes:
            continue  # the cube's own, which goes with it
        if belongs(element) or (with_cubes and isinstance(element, PlacedCubeSection)):
            kept.append(_as_a_lens(element))
        elif is_real(element):
            left_out.add("windows")  # between parabolas
        elif isinstance(element, PlacedLens):
            raise ValueError(IDEAL_BETWEEN)
        elif isinstance(element, PlacedMirror):
            if element.radius_mm is not None:
                raise ValueError(NO_PARABOLA if with_parabolas else CURVED_MIRROR)
            if element.scan is not None:
                raise ValueError(SCANNER_BETWEEN)
            left_out.add("fold mirrors")
        elif isinstance(element, PlacedCubeSection):
            left_out.add("cage cubes")
        else:
            left_out.add("apertures")
    notes = _left_out_around(bench, ends, with_cubes)
    if left_out:
        named = " and ".join(sorted(left_out))
        notes.append(
            f"The {named} between its lenses are left out: they are taken to block no light"
        )
    parabolas = [each for each in kept if isinstance(each, PlacedMirror)]
    if parabolas:
        turned, said = turned_to_scan(parabolas, bench, first)
        kept = [*turned]
        notes += said
    return OwnLenses(
        tuple(kept),
        bench,
        None if turn_z is None else float(kept[0].z - turn_z),
        None if onward_z is None else float(onward_z - bench.elements[last].back_z),
        tuple(notes),
        ends.turns_at,
        ends.ideal_behind,
        None if ends.mirror_z is None else float(ends.mirror_z - bench.elements[last].back_z),
        ends.mirror_is_plain,
    )


def _as_a_lens(element: AnyElement) -> AnyElement:
    """A copy that has no part in the light of its bench any more."""
    return replace(copy.deepcopy(element), is_stop=False, is_back_aperture=False)


@dataclass
class _Ends:
    """Where the design begins and ends on its bench.

    Attributes
    ----------
    first, last : int
        The places of its first and its last lens.
    start, end : int
        Of all that belongs to it, ``end`` not included: from behind an objective in front, up to one
        behind.
    turn_z, onward_z : float or None
        Where the light in front of it turns, and where the back aperture or next mirror behind it
        is; None where there is none.
    turns_at : str
    ideal_behind : bool
        As in ``OwnLenses``.
    mirror_z : float or None
    mirror_is_plain : bool
        The mirror of ``OwnLenses.next_mirror_mm``.
    """

    first: int
    last: int
    start: int
    end: int
    turn_z: float | None = None
    onward_z: float | None = None
    turns_at: str = ""
    ideal_behind: bool = False
    mirror_z: float | None = None
    mirror_is_plain: bool = False


def _ends(bench: OpticalState, belongs: Callable[[AnyElement], bool]) -> _Ends:
    """The first and the last lens of the design, and what stands on either side. ``belongs`` is true
    for its lenses, or for the parabolas of a relay of those."""
    elements = bench.elements
    start, end = 0, len(elements)
    turn_z = onward_z = None
    turns_at = ""
    marked = back_aperture_index(bench)
    if marked is not None and not is_real(elements[marked]):  # a real lens is one of the design's
        if _places(elements, marked + 1, end, belongs) and not _goes_into(bench, marked):
            start, turn_z, turns_at = marked + 1, _back_aperture_z(bench, marked), AT_OBJECTIVE
        else:
            end, onward_z = marked, float(elements[marked].z)
    real = _places(elements, start, end, belongs)
    if not real:
        curved = any(isinstance(each, PlacedMirror) and each.is_curved for each in elements)
        raise ValueError(CURVED_MIRROR if curved else NO_LENS)
    in_front = [place for place in range(start, real[0]) if _scans(elements[place])]
    if in_front:
        turn_z, turns_at = float(elements[in_front[-1]].z), AT_SCANNER
    ideal_behind = False
    behind = [
        elements[place]
        for place in range(real[-1] + 1, end)
        if _scans(elements[place]) or isinstance(elements[place], PlacedLens)
    ]
    if behind and onward_z is None:
        onward_z, ideal_behind = float(behind[0].z), isinstance(behind[0], PlacedLens)
    if turn_z is None:
        turn_z = _where_beams_cross(bench, real[0])
        turns_at = "" if turn_z is None else AT_CROSSING
    flat = [
        each
        for each in elements[real[-1] + 1 : end]
        if isinstance(each, PlacedMirror) and each.radius_mm is None
    ]
    next_mirror = next((each for each in flat if _scans(each)), flat[0] if flat else None)
    return _Ends(
        real[0],
        real[-1],
        start,
        end,
        turn_z,
        onward_z,
        turns_at,
        ideal_behind,
        None if next_mirror is None else float(next_mirror.z),
        next_mirror is not None and not _scans(next_mirror),
    )


def _goes_into(bench: OpticalState, marked: int) -> bool:
    """True if the light goes into the objective at this place, as from a scanner; False if it comes
    from a sample in front of it."""
    elements = bench.elements
    if any(_scans(each) for each in elements[:marked]):
        return True
    from_sample = bench.tissue_phantom is not None or any(
        not isinstance(light, BeamField) for light in bench.fields
    )
    return not from_sample and any(has_power(each) for each in elements[:marked])


def _left_out_around(bench: OpticalState, ends: _Ends, with_cubes: bool) -> list[str]:
    """What is not judged of what stands in front of the lenses and behind them, where that would
    change the light."""
    notes = []
    around = [*range(ends.start, ends.first), *range(ends.last + 1, ends.end)]
    outside = [*range(ends.start), *range(ends.end + 1, len(bench.elements))]
    if any(has_power(bench.elements[place]) for place in outside):
        notes.append("The lenses on the other side of the objective are left out")
    others = [bench.elements[place] for place in around]
    # In front of where the light turns it is only made, as by the mirror of a collimator
    behind_turn = [each for each in others if ends.turn_z is None or each.z > ends.turn_z]
    if any(isinstance(each, PlacedMirror) and each.radius_mm is not None for each in behind_turn):
        notes.append("The curved mirror outside its lenses is left out: only its lenses are judged")
    if any(
        isinstance(each, PlacedLens) and each.z < bench.elements[ends.first].z
        for each in behind_turn
    ):
        notes.append("The ideal lens in front of its lenses is left out")
    if with_cubes and any(isinstance(each, PlacedCubeSection) for each in others):
        notes.append(
            "A cage cube in front of its first lens or behind its last is left out: it is taken to "
            "block no light"
        )
    return notes


def _places(
    elements: Sequence[AnyElement], start: int, end: int, belongs: Callable[[AnyElement], bool]
) -> list[int]:
    """The places of the design's lenses among these."""
    return [place for place in range(start, end) if belongs(elements[place])]


def _scans(element: AnyElement) -> bool:
    """True for a scan mirror."""
    return isinstance(element, PlacedMirror) and element.scan is not None


def _back_aperture_z(bench: OpticalState, marked: int) -> float:
    """Where the back aperture of the objective in front is."""
    if bench.tissue_phantom is not None:
        return float(oba_z_mm(bench))
    return float(bench.elements[marked].back_z)


def _where_beams_cross(bench: OpticalState, first_lens: int) -> float | None:
    """The marked stop in front of the first lens, or the source plane if beams at several angles
    start there; None if the bench says nothing of it."""
    for element in bench.elements[:first_lens]:
        if element.is_stop:
            return float(element.z)
    lights = [light for light in bench.fields if isinstance(light, BeamField)]
    if len(lights) < len(bench.fields):
        return None
    angles = [light.angle_deg for light in lights]
    crosses = max(angles) - min(angles) > SAME_ANGLE_DEG
    # Where they start on the lens, as on a new bench, nobody has said where they come from
    in_front = bench.source_z < bench.elements[first_lens].z - AT_THE_LENS_MM
    return float(bench.source_z) if crosses and in_front else None


def on_a_bench(
    own: OwnLenses,
    catalog: LensCatalog | None = None,
    wavelength_nm: float | None = None,
    in_front_mm: float = FIRST_LENS_MM,
) -> OpticalModel:
    """The lenses alone on a new bench, ``in_front_mm`` behind its source, so that a scanner has
    room in front wherever they stood. Their own light and tolerances are gone.
    ``wavelength_nm``: of its beam, as a black box is refused at one it is not known at."""
    model = OpticalModel(load_catalog() if catalog is None else catalog, empty=True)
    if wavelength_nm is not None:
        model.set_field_values(0, {"wavelength_nm": wavelength_nm})
    model.state.source_z = SOURCE_Z_MM
    shift_mm = SOURCE_Z_MM + in_front_mm - own.elements[0].z
    model.state.elements = [
        replace(copy.deepcopy(each), z=each.z + shift_mm) for each in own.elements
    ]
    # Lenses that belong together are mounted as one, as on the user's bench
    grouped = {each.assembly_id for each in own.elements}
    model.state.assembly_names = {
        number: name for number, name in own.bench.assembly_names.items() if number in grouped
    }
    model.state.next_assembly_id = own.bench.next_assembly_id
    model.state.instruments = own.instruments  # still one part, with its focus
    sealed_parts.lock_inside(model.state)
    return model


def in_light(
    own: OwnLenses, light: Light, mirror_mm: float, image_behind_mm: float
) -> OpticalState:
    """The lenses with the beams of a search, which cross ``mirror_mm`` in front of the first, and the
    image plane ``image_behind_mm`` behind the last; as ``searched_design.build_design`` makes a found
    design.

    Raises
    ------
    ValueError
        If a lens does not take this light, with the reason.
    """
    wavelength_nm = float(light.wavelengths_nm[light.reference])
    model = on_a_bench(own, wavelength_nm=wavelength_nm, in_front_mm=mirror_mm)
    set_light(model, light, mirror_mm)
    model.set_image_z(model.state.elements[-1].back_z + float(image_behind_mm))
    return model.state
