"""Catalogue wave plates, polarisers and beam splitter cubes on the bench (#592).

A part of ``raycrafter.lenscatalog.polarisation_parts`` is placed as the plate or cube it is
(``polarisation_plates``, ``beam_splitter_cube``) with its maker's figures, and with its vendor and
part number, which a custom one does not have. A variable beam splitter is a half-wave plate and a
cube in one assembly.

**A part's figures are its maker's**, so of a placed one only what a user can do to the real thing can be
changed: the axis of a plate, and which way the light goes in a cube. A project file holds its part number
and those.

**What is taken from the maker's figures.** A limit ("> 95%") is taken as the value, so the light left is
the least it should be. A cube lets through Tp of p light and Tp / extinction ratio of s light, and
turns the rest, unless it absorbs. A zero-order plate of two quartz plates with air between them is one plate
of glass here, with the four coated faces' reflections on its two. Of a Glan prism only the light that
goes straight on is followed, and the air gap inside it takes no light. How far a variable beam
splitter's plate is from its cube is not stated: ``PLATE_TO_CUBE_MM``.
"""

from __future__ import annotations

from dataclasses import replace

from raycrafter.core import beam_splitter_cube, placement, polarisation_plates, replacement
from raycrafter.core.state import (
    AnyElement,
    BeamSplitterCube,
    OpticalState,
    PlacedLens,
    PolarisationPlateKind,
)
from raycrafter.lenscatalog.polarisation_parts import (
    PolarisationPart,
    find_polarisation_part,
    get_polarisation_part,
)

PLATE_TO_CUBE_MM = 10.0
DEFAULT_AXIS_DEG = 45.0
PLATE_SETTINGS = ("axis_deg",)  # what can be set of a placed part
CUBE_SETTINGS = ("side_deg", "turns", "turns_back")


def part_of(element: AnyElement) -> PolarisationPart | None:
    """The catalogue part a plate or cube on the bench is, or belongs to; None for a custom one
    and any other element."""
    if not isinstance(element, PlacedLens) or element.vendor is None:
        return None
    if element.cube is None and element.polarisation is None:
        return None
    return get_polarisation_part(element.part_number)


def make_part(
    part_number: str, z: float = 0.0, **settings: float | bool
) -> tuple[list[PlacedLens], str | None]:
    """A part with its front at ``z``, not yet on the bench, and the name of the assembly its
    elements make (None if it is one element).

    ``settings`` are those of ``PLATE_SETTINGS`` and ``CUBE_SETTINGS`` that the part has.

    Raises
    ------
    ValueError
        If there is no such part, or it does not have a setting that is given.
    """
    part = find_polarisation_part(part_number)
    allowed = (PLATE_SETTINGS if part.plate is not None else ()) + (
        CUBE_SETTINGS if part.cube is not None else ()
    )
    _refuse_others(part, settings, allowed)
    elements: list[PlacedLens] = []
    if part.plate is not None:
        axis_deg = settings.pop("axis_deg", DEFAULT_AXIS_DEG)
        elements.append(plate_of(part, axis_deg, z))
        z += part.plate.thickness_mm + PLATE_TO_CUBE_MM
    if part.cube is not None:
        elements.append(cube_of(part, z, **settings))
    return elements, part.part_number if len(elements) > 1 else None


def add_part(
    state: OpticalState, part_number: str, front_z: float | None = None, **settings: float | bool
) -> list[int]:
    """Put a part on the bench, its front as near ``front_z`` as it fits, or just behind the last
    element; the indices of its elements (``make_part``, ``placement.place_run``).

    Raises
    ------
    ValueError
        As these two do. Nothing is changed then.
    """
    elements, assembly_name = make_part(part_number, **settings)
    return placement.place_run(state, [*elements], front_z, assembly_name)


def plate_of(part: PolarisationPart, axis_deg: float, z: float = 0.0) -> PlacedLens:
    """The part's wave plate or polariser."""
    data = part.plate
    if data is None:
        raise ValueError(f"{part.part_number} is not a wave plate or polariser")
    given = {
        "design_wavelength_nm": data.design_wavelength_nm,
        "extinction_ratio": data.extinction_ratio,
    }
    lens = polarisation_plates.make_plate(
        PolarisationPlateKind(data.kind),
        axis_deg=axis_deg,
        diameter_mm=data.clear_mm,
        thickness_mm=data.thickness_mm,
        material=data.material,
        coating=data.coating,
        z=z,
        **{name: value for name, value in given.items() if value is not None},
    )
    assert lens.polarisation is not None  # as just made
    lens.polarisation = replace(
        lens.polarisation,
        waves=data.waves,
        crystal=data.crystal,
        achromatic_nm=part.wavelengths_nm if data.achromatic else None,
    )
    if part.cube is not None:
        lens.label = f"{part.part_number} plate"  # apart from its cube, in lists and tables
    if data.is_square:
        lens.rectangle_mm = (data.clear_mm, data.clear_mm)
    elif data.outside_mm > data.clear_mm:
        lens.outside_diameter_mm = data.outside_mm
    return _as_part(lens, part)


def cube_of(part: PolarisationPart, z: float = 0.0, **ways: float | bool) -> PlacedLens:
    """The part's cube; ``ways`` are ``CUBE_SETTINGS``, or ``turn_deg`` in place of the side."""
    data = part.cube
    if data is None:
        raise ValueError(f"{part.part_number} is not a beam splitter cube")
    if data.is_split:
        shares: dict = {"kind": "split", "turned_share": data.s_turned}
        rest: dict = {"straight_share": data.p_transmitted}
    else:
        shares = {
            "kind": "polarising",
            "p_transmitted": data.p_transmitted,
            "s_turned": data.s_turned,
        }
        rest = {"p_turned": data.p_turned, "s_transmitted": data.s_transmitted}
    lens = beam_splitter_cube.make_cube(
        data.size_mm,
        data.material,
        data.coating,
        z=z,
        **shares,  # type: ignore[arg-type]
        **ways,  # type: ignore[arg-type]
    )
    assert lens.cube is not None  # as just made
    lens.cube = replace(lens.cube, **rest)
    return _as_part(lens, part)


def _as_part(lens: PlacedLens, part: PolarisationPart) -> PlacedLens:
    lens.vendor, lens.part_number = part.vendor, part.part_number
    return lens


def set_plate(state: OpticalState, element_index: int, **changed: object) -> None:
    """As ``polarisation_plates.set_plate``, but of a catalogue part only the axis can be set."""
    old = state.elements[element_index]
    part = part_of(old)
    if part is None or not isinstance(old, PlacedLens) or old.polarisation is None:
        polarisation_plates.set_plate(state, element_index, **changed)
        return
    given = _changes(polarisation_plates.plate_settings(old), changed)
    _refuse_others(part, given, PLATE_SETTINGS)
    axis_deg = float(given.get("axis_deg", old.polarisation.axis_deg))  # type: ignore[arg-type]
    replacement.replace_lens(state, element_index, plate_of(part, axis_deg, old.z))


def set_cube(state: OpticalState, element_index: int, **changed: object) -> None:
    """As ``beam_splitter_cube.set_cube``, but of a catalogue part only which way the light goes
    can be set."""
    old = state.elements[element_index]
    part = part_of(old)
    if part is None or not isinstance(old, PlacedLens) or old.cube is None:
        beam_splitter_cube.set_cube(state, element_index, **changed)  # type: ignore[arg-type]
        return
    now = _cube_settings(old, old.cube)
    given = _changes(now, changed)
    _refuse_others(part, given, CUBE_SETTINGS)
    ways = {name: given.get(name, now[name]) for name in CUBE_SETTINGS}
    replacement.replace_lens(state, element_index, cube_of(part, old.z, **ways))  # type: ignore[arg-type]


def _cube_settings(lens: PlacedLens, cube: BeamSplitterCube) -> dict:
    assert lens.window is not None  # every cube has its glass
    return {
        "size_mm": lens.thickness,
        "material": lens.window.material,
        "coating": lens.window.coating,
        "side_deg": beam_splitter_cube.side_deg(cube),
        "turns": cube.turns,
        "turns_back": cube.turns_back,
        **beam_splitter_cube.sharing_of(cube),
    }


def _changes(now: dict, changed: dict) -> dict:
    """The settings given that are not as they are already."""
    return {
        name: value for name, value in changed.items() if value is not None and value != now[name]
    }


def _refuse_others(part: PolarisationPart, given: dict, allowed: tuple[str, ...]) -> None:
    """Refuse a setting that the maker, not the user, decides."""
    if others := [name for name in given if name not in allowed]:
        raise ValueError(
            f"{part.part_number} is a catalogue part: its {', '.join(others)} cannot be set, only "
            f"{', '.join(allowed)}"
        )
