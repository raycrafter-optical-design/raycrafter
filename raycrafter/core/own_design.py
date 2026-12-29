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
"""

from __future__ import annotations

import copy
from collections.abc import Sequence
from dataclasses import dataclass, replace

from raycrafter.core.back_aperture import back_aperture_index
from raycrafter.core.fast_trace import Light
from raycrafter.core.model import OpticalModel
from raycrafter.core.scattered_collection import oba_z_mm
from raycrafter.core.searched_design import PlacedPart, set_light
from raycrafter.core.state import (
    AXIS_START_Z,
    AnyElement,
    BeamField,
    OpticalState,
    PlacedCubeSection,
    PlacedLens,
    PlacedMirror,
)
from raycrafter.lenscatalog.catalog import LensCatalog
from raycrafter.lenscatalog.vendors import load_catalog

RETURNS = "Its light comes back through the lenses: such a design cannot be judged here"
NO_LENS = "There is no lens in it to judge"
IDEAL_BETWEEN = "An ideal lens stands between its lenses: put a real one there first"
CURVED_MIRROR = "It has a curved mirror, and the search judges lenses only"
SCANNER_BETWEEN = "A scan mirror stands between its lenses: add the part before or behind it alone"
AT_THE_LENS_MM = 1.0
SAME_ANGLE_DEG = 1e-6  # beams that differ by less go the same way


@dataclass(frozen=True)
class OwnLenses:
    """The lenses of a bench, without its light.

    Attributes
    ----------
    elements : tuple of PlacedLens or PlacedCubeSection
        In order, where they stand on the bench. Sections of cage cubes only if they were asked for.
    bench : OpticalState
        The bench they are from.
    mirror_mm : float or None
        From where the light turns (the scan mirror, the back aperture of an objective in front, the
        marked stop, or where beams at several angles cross) to the first lens; None if the bench has
        none of these.
    onward_mm : float or None
        From the last lens to the back aperture or the next mirror; None if there is none.
    notes : tuple of str
        What was left out from between the lenses.
    """

    elements: tuple[AnyElement, ...]
    bench: OpticalState
    mirror_mm: float | None
    onward_mm: float | None
    notes: tuple[str, ...] = ()

    @property
    def lenses(self) -> list[PlacedLens]:
        """Without the cubes."""
        return [each for each in self.elements if isinstance(each, PlacedLens)]

    @property
    def gaps_mm(self) -> list[float]:
        """Between the lenses, vertex to vertex."""
        lenses = self.lenses
        return [float(back.z - front.back_z) for front, back in zip(lenses, lenses[1:])]

    @property
    def parts(self) -> list[PlacedPart]:
        """What to buy. A lens that no catalogue has goes by its name."""
        return [
            PlacedPart(each.vendor or "", each.part_number or each.name, is_turned(each))
            for each in self.lenses
        ]

    @property
    def name(self) -> str:
        """The part numbers, as those of a found design."""
        return " + ".join(
            part.part_number + (" (turned round)" if part.reversed else "") for part in self.parts
        )


def is_turned(lens: PlacedLens) -> bool:
    """True if it stands turned round from how the catalogue has it."""
    return bool(lens.flipped)


def is_real(element: AnyElement) -> bool:
    """True for a lens or window of glass: not an ideal lens or a datasheet objective."""
    return isinstance(element, PlacedLens) and not element.is_paraxial


def own_lenses(bench: OpticalState, with_cubes: bool = False) -> OwnLenses:
    """The lenses of a bench (module docstring). ``with_cubes`` keeps its cage cubes too.

    Raises
    ------
    ValueError
        If they cannot be judged, with the reason in words for the user.
    """
    if bench.return_passes:
        raise ValueError(RETURNS)
    first, last, turn_z, onward_z = _ends(bench)
    kept: list[AnyElement] = []
    left_out = set()
    between = bench.elements[first : last + 1]
    cubes = {each.assembly_id for each in between if isinstance(each, PlacedCubeSection)}
    for element in between:
        if with_cubes and isinstance(element, PlacedMirror) and element.assembly_id in cubes:
            continue  # the cube's own, which goes with it
        if is_real(element) or (with_cubes and isinstance(element, PlacedCubeSection)):
            kept.append(_as_a_lens(element))
        elif isinstance(element, PlacedLens):
            raise ValueError(IDEAL_BETWEEN)
        elif isinstance(element, PlacedMirror):
            if element.radius_mm is not None:
                raise ValueError(CURVED_MIRROR)
            if element.scan is not None:
                raise ValueError(SCANNER_BETWEEN)
            left_out.add("fold mirrors")
        elif isinstance(element, PlacedCubeSection):
            left_out.add("cage cubes")
        else:
            left_out.add("apertures")
    notes = []
    if left_out:
        named = " and ".join(sorted(left_out))
        notes.append(
            f"The {named} between its lenses are left out: they are taken to block no light"
        )
    return OwnLenses(
        tuple(kept),
        bench,
        None if turn_z is None else float(kept[0].z - turn_z),
        None if onward_z is None else float(onward_z - bench.elements[last].back_z),
        tuple(notes),
    )


def _as_a_lens(element: AnyElement) -> AnyElement:
    """A copy that has no part in the light of its bench any more."""
    return replace(copy.deepcopy(element), is_stop=False, is_back_aperture=False)


def _ends(bench: OpticalState) -> tuple[int, int, float | None, float | None]:
    """The first and the last lens of the design, by their places; where the light in front of it
    turns, and where the back aperture or next mirror behind it is (z), None where there is none."""
    elements = bench.elements
    start, end = 0, len(elements)
    turn_z = onward_z = None
    marked = back_aperture_index(bench)
    scanning = [
        place
        for place, each in enumerate(elements)
        if isinstance(each, PlacedMirror) and each.scan is not None
    ]
    if marked is not None:
        scans_in_front = any(place < marked for place in scanning)
        # Light from the sample comes out of the objective; light from a scanner goes into it
        if not scans_in_front and _reals(elements, marked + 1, end):
            start, turn_z = marked + 1, _back_aperture_z(bench, marked)
        else:
            end, onward_z = marked, float(elements[marked].z)
    real = _reals(elements, start, end)
    if not real:
        raise ValueError(NO_LENS)
    in_front = [place for place in scanning if start <= place < real[0]]
    if in_front:
        turn_z = float(elements[in_front[-1]].z)
    behind = [place for place in range(real[-1] + 1, end) if _receives(elements[place])]
    if behind and onward_z is None:
        onward_z = float(elements[behind[0]].z)
    if turn_z is None:
        turn_z = _where_beams_cross(bench, real[0])
    return real[0], real[-1], turn_z, onward_z


def _reals(elements: Sequence[AnyElement], start: int, end: int) -> list[int]:
    """The places of the real lenses among these."""
    return [place for place in range(start, end) if is_real(elements[place])]


def _receives(element: AnyElement) -> bool:
    """True for what the light may go onto behind a design: an ideal objective, a next scan mirror."""
    return isinstance(element, PlacedLens) or (
        isinstance(element, PlacedMirror) and element.radius_mm is None
    )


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
    own: OwnLenses, catalog: LensCatalog | None = None, wavelength_nm: float | None = None
) -> OpticalModel:
    """The lenses alone on a new bench, where they stood. Their own light and tolerances are gone.
    ``wavelength_nm``: of its beam, as a black box is refused at one it is not known at."""
    model = OpticalModel(load_catalog() if catalog is None else catalog, empty=True)
    if wavelength_nm is not None:
        model.set_field_values(0, {"wavelength_nm": wavelength_nm})
    model.state.elements = [copy.deepcopy(each) for each in own.elements]
    # Lenses that belong together are mounted as one, as on the user's bench
    grouped = {each.assembly_id for each in own.elements}
    model.state.assembly_names = {
        number: name for number, name in own.bench.assembly_names.items() if number in grouped
    }
    model.state.next_assembly_id = own.bench.next_assembly_id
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
    model = on_a_bench(own, wavelength_nm=float(light.wavelengths_nm[light.reference]))
    # The beams start at the mirror: were they to start further in front, and the lenses to move up
    # to them, there might be no room at the start of the axis
    model.state.source_z = max(model.state.elements[0].z - mirror_mm, AXIS_START_Z)
    set_light(model, light, mirror_mm)
    model.set_image_z(model.state.elements[-1].back_z + float(image_behind_mm))
    return model.state
