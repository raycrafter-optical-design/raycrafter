"""User parts: lenses and assemblies saved by the user, to be inserted again like a catalogue
lens.

A user part is a single lens, or a named run of elements (lenses and apertures) with their
spacings and orientations saved from an assembly on the bench (``raycrafter.core.assemblies``);
``part_from_bench`` makes either. A part of one lens may record the lens's vendor and part
number, e.g. for one imported from another vendor's ZMX file. Each part is a small JSON file
(``PART_EXTENSION``) in the user's parts folder (``default_parts_folder``), so it is
available in every design, until it is renamed (``rename_part``) or deleted
(``delete_part``). Its elements are stored as in a project file
(``raycrafter.core.project_file.element_to_dict``), with the first element's front at
z = 0. A part keeps which of its elements is the stop and which the back aperture (an
objective's, say); inserted, it hands those on only to a design that has none
(``placement.insert_elements``, #308).

A part saved from a live instrument (``raycrafter.core.instruments``, #398) keeps its recipe,
the kind and inputs, beside its elements. A part is one lens or one whole assembly, and an
instrument is a whole assembly, so a part holds one instrument and nothing else, or none.
Reading it builds the elements again from the recipe (keeping the saved names and marks), and
placing it (``instruments.insert_instrument``) makes a live instrument again, as the
Instruments menu does. A part whose recipe this RayCrafter cannot build (an unknown kind, an
input it does not allow) is refused when read, with the reason. It has no Qt code.
"""

from __future__ import annotations

import copy
import json
import os
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

from raycrafter.core import instruments
from raycrafter.core.assemblies import assembly_indices
from raycrafter.core.lens_coating import keep_coating
from raycrafter.core.project_file import ProjectFileError, element_from_dict, element_to_dict
from raycrafter.core.state import (
    AnyElement,
    Instrument,
    OpticalState,
    PlacedLens,
    new_element_id,
    raycrafter_version,
)
from raycrafter.lenscatalog.catalog import LensCatalog

PART_EXTENSION = ".raycrafter-part"
FORMAT_NAME = "raycrafter-part"
# Parts of older versions are not read: open and save them with RayCrafter 0.0.15 first (#341).
FORMAT_VERSION = 13
# The elements are listed under "lenses", the name they had before apertures (#71).
PART_FILE_KEYS = ["format", "format_version", "written_by", "name", "lenses"]
# Keys added since the format version, which older parts lack (files.md "File format versions").
# "instrument": the recipe of a part saved from a live instrument (#398), written only then.
ADDED_PART_KEYS = ["instrument"]


class UserPartError(ValueError):
    """A user part cannot be saved or read; the message says why."""


@dataclass
class UserPart:
    """A saved lens or assembly: its name and its elements.

    Attributes
    ----------
    name : str
        What the user called it, e.g. ``"4f relay"``.
    elements : list of AnyElement
        In order along the axis, the first front vertex at z = 0. They are in no assembly
        and have no locks; inserting two or more makes them an assembly.
    file_path : Path or None
        The file the part was read from or saved to.
    instrument : Instrument or None
        The recipe of the live instrument the elements are (#398), or None for plain elements.
    note : str
        What was put right as the part was read: a part saved from an instrument of a kind
        that has been retired (``instruments.RETIRED_KINDS``) is its elements, plain. Empty
        if nothing.
    """

    name: str
    elements: list[AnyElement] = field(default_factory=list)
    file_path: Path | None = None
    instrument: Instrument | None = None
    note: str = ""

    @property
    def length_mm(self) -> float:
        """From the first front vertex to the last back vertex (mm)."""
        return self.elements[-1].back_z - self.elements[0].z

    def elements_at(self, front_z: float) -> list[AnyElement]:
        """Fresh copies of the elements, each with a new id, with the first front vertex at
        ``front_z`` (mm)."""
        placed = copy.deepcopy(self.elements)
        for element in placed:
            element.z += front_z
            element.element_id = new_element_id()
        return placed


def default_parts_folder() -> Path:
    """The folder user parts are kept in, in the usual place for application data.

    ``~/Library/Application Support/RayCrafter/parts`` on macOS, ``%APPDATA%/RayCrafter/parts``
    on Windows and ``$XDG_DATA_HOME/raycrafter/parts`` (by default
    ``~/.local/share/raycrafter/parts``) elsewhere. It may not exist yet.
    """
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Application Support" / "RayCrafter" / "parts"
    if sys.platform == "win32":
        app_data = os.environ.get("APPDATA") or str(Path.home() / "AppData" / "Roaming")
        return Path(app_data) / "RayCrafter" / "parts"
    data_home = os.environ.get("XDG_DATA_HOME") or str(Path.home() / ".local" / "share")
    return Path(data_home) / "raycrafter" / "parts"


def part_from_elements(name: str, elements: list[AnyElement]) -> UserPart:
    """A part made from copies of these elements, moved so the first front vertex is at 0.

    Raises
    ------
    UserPartError
        If the name is blank or there are no elements.
    """
    name = name.strip()
    if not name:
        raise UserPartError("A user part needs a name")
    if not elements:
        raise UserPartError("A user part needs at least one element")
    copies = copy.deepcopy(elements)
    start_z = copies[0].z
    for element in copies:
        element.z -= start_z
        element.assembly_id = None
        element.locked_to_next = False
    return UserPart(name=name, elements=copies)


def part_from_recipe(instrument: Instrument, name: str = "") -> UserPart:
    """A part that is a live instrument of this kind and inputs, not taken from a bench: a custom
    tunable lens designed in a form. A blank name gives the kind's (``InstrumentKind.default_name``).

    Raises
    ------
    ValueError
        If an input is not allowed, or the kind cannot be built from them.
    """
    kind = instruments.kind_of(instrument.kind)
    inputs = kind.checked_inputs(instrument.inputs)
    elements = instruments.built_elements(kind, inputs, 0.0)
    part = part_from_elements(name.strip() or kind.default_name(inputs), elements)
    part.instrument = Instrument(kind.name, inputs)
    return part


def part_from_bench(
    state: OpticalState,
    element_index: int,
    name: str,
    catalog: LensCatalog,
    vendor: str | None = None,
    part_number: str | None = None,
) -> UserPart:
    """A part made from the assembly this element is in, or from the lens alone if in none.

    An instrument's assembly gives a part that keeps its recipe (#398).

    Parameters
    ----------
    state : OpticalState
        The bench; it is not changed.
    element_index : int
        A lens, or any element of an assembly.
    name : str
        What to call the part.
    catalog : LensCatalog
        The lens catalogue, whose numbers may not be given to another lens.
    vendor : str or None
        Who makes a lens saved on its own. None keeps what the lens has; "" records none.
    part_number : str or None
        The part number of a lens saved on its own. None or "" keeps what the lens has.

    Raises
    ------
    UserPartError
        If the element is neither a lens nor in an assembly, the name is blank, a vendor or
        part number is given for an assembly, a window or a black box, or the new vendor and
        part number are those of a catalogue lens.
    """
    members = assembly_indices(state, element_index)
    element = state.elements[element_index]
    in_assembly = element.assembly_id is not None
    if not in_assembly and not isinstance(element, PlacedLens):
        raise UserPartError("Only a lens or an assembly can be saved as a user part")
    part = part_from_elements(name, [state.elements[index] for index in members])
    if element.assembly_id in state.instruments:
        part.instrument = copy.deepcopy(state.instruments[element.assembly_id])
    if vendor is None and part_number is None:
        return part

    if in_assembly:
        raise UserPartError("A vendor and part number can be recorded only for a single lens")
    lens = part.elements[0]
    assert isinstance(lens, PlacedLens)
    if lens.window is not None:  # its file entry holds only what it is made from
        raise UserPartError("A window has no vendor or part number to record")
    if lens.black_box is not None:  # its file entry holds only the surrogate's part number
        raise UserPartError("A black box keeps its vendor and part number: they name its surrogate")
    if lens.objective is not None:  # its file entry holds only its datasheet values
        raise UserPartError("A datasheet objective has no vendor or part number to record")
    new_vendor = lens.vendor if vendor is None else vendor.strip() or None
    new_number = (part_number or "").strip() or lens.part_number
    changed = (new_vendor, new_number) != (lens.vendor, lens.part_number)
    # A lens is looked up in the catalogue by these (its coating, focal length and glass
    # catalogue), so a lens of another make must not borrow a catalogue lens's.
    if changed and catalog.get(new_number, new_vendor) is not None:
        raise UserPartError(
            f"{new_number!r} is the number of a lens in the catalogue: record another one"
        )
    lens.vendor, lens.part_number = new_vendor, new_number
    return part


def copy_from_bench(state: OpticalState, element_index: int) -> UserPart:
    """An unsaved part holding a copy of this element, to paste back onto the bench.

    An element in an assembly copies the whole assembly, and an instrument keeps its recipe.
    Unlike ``part_from_bench``, any element may be copied.
    """
    members = assembly_indices(state, element_index)
    assembly_id = state.elements[element_index].assembly_id
    name = (
        state.elements[element_index].name
        if assembly_id is None
        else state.assembly_names[assembly_id]
    )
    part = part_from_elements(name, [state.elements[index] for index in members])
    if assembly_id in state.instruments:
        part.instrument = copy.deepcopy(state.instruments[assembly_id])
    return part


def part_file_path(name: str, folder: Path) -> Path:
    """The file a part of this name is saved in: the name with awkward characters replaced."""
    stem = re.sub(r"[^\w .()+-]", "_", name.strip()).strip(" .") or "part"
    return folder / f"{stem}{PART_EXTENSION}"


def save_part(part: UserPart, folder: Path, overwrite: bool = False) -> Path:
    """Write a part to its file in ``folder`` (made if needed) and return the file's path.

    Raises
    ------
    UserPartError
        If a part of that name already exists and ``overwrite`` is False.
    """
    file_path = part_file_path(part.name, folder)
    if file_path.exists() and not overwrite:
        raise UserPartError(f"There is already a user part called {part.name!r}")
    data = {
        "format": FORMAT_NAME,
        "format_version": FORMAT_VERSION,
        "written_by": raycrafter_version(),
        "name": part.name,
        "lenses": [element_to_dict(element, on_bench=False) for element in part.elements],
    }
    if part.instrument is not None:
        data["instrument"] = instruments.recipe_to_file(part.instrument)
    folder.mkdir(parents=True, exist_ok=True)
    _write_part_data(data, file_path)
    part.file_path = file_path
    return file_path


def _write_part_data(data: dict, file_path: Path) -> None:
    """Write the contents of a part file."""
    file_path.write_text(
        json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8"
    )


def load_part(file_path: Path) -> UserPart:
    """Read one part file.

    Raises
    ------
    UserPartError
        If the file cannot be read or is not a valid part.
    """
    try:
        data = json.loads(file_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise UserPartError(f"{file_path.name} could not be read: {error}") from error
    if not isinstance(data, dict) or data.get("format") != FORMAT_NAME:
        raise UserPartError(f"{file_path.name} is not a RayCrafter user part")
    version = data.get("format_version")
    if version != FORMAT_VERSION:
        raise UserPartError(
            f"{file_path.name} has format version {version!r}, written by "
            f"{data.get('written_by')}; this RayCrafter reads version {FORMAT_VERSION}. "
            + (
                "Update RayCrafter to open it."
                if isinstance(version, int) and version > FORMAT_VERSION
                else "Open and save it with RayCrafter 0.0.15 first."
            )
        )
    if not set(PART_FILE_KEYS) <= set(data) <= set(PART_FILE_KEYS + ADDED_PART_KEYS):
        raise UserPartError(
            f"{file_path.name} should have the keys {PART_FILE_KEYS}, and may have "
            f"{ADDED_PART_KEYS}"
        )
    element_list = data["lenses"]
    if not isinstance(data["name"], str) or not isinstance(element_list, list) or not element_list:
        raise UserPartError(f"{file_path.name} needs a name and at least one element")
    try:
        elements = [
            element_from_dict(element_data, f"element {index}", on_bench=False)
            for index, element_data in enumerate(element_list)
        ]
    except ProjectFileError as error:
        raise UserPartError(f"{file_path.name}: {error}") from error
    part = UserPart(name=data["name"], elements=elements, file_path=file_path)
    if "instrument" in data:
        _rebuild_instrument(part, data["instrument"])
    return part


def _rebuild_instrument(part: UserPart, recipe_data: object) -> None:
    """Give a part read from a file its instrument's recipe, and the elements that recipe builds
    now, each with the name, coating and marks of the saved element at its place (#398), if the
    saved elements are as many and of the same types; else with none.

    Building again, rather than keeping the saved elements, makes the part the instrument its
    inputs give, so changing an input after placing it never makes it jump.

    A recipe of a retired kind (``instruments.RETIRED_KINDS``) is dropped, with a note: the
    part is its saved elements, plain.

    Raises
    ------
    UserPartError
        If this RayCrafter cannot build the recipe.
    """
    assert part.file_path is not None  # it was read from a file
    if isinstance(recipe_data, dict) and recipe_data.get("kind") in instruments.RETIRED_KINDS:
        part.note = instruments.retired_note(recipe_data["kind"], f"part {part.name!r}")
        return  # its saved elements are the part, plain
    try:
        part.instrument = instruments.recipe_from_file(recipe_data)
        kind = instruments.kind_of(part.instrument.kind)
        built = instruments.built_elements(kind, part.instrument.inputs, 0.0)
    except ValueError as error:
        raise UserPartError(
            f"{part.file_path.name} holds an instrument that this RayCrafter cannot build: {error}"
        ) from error
    same_kinds = [type(element) for element in part.elements] == [
        type(element) for element in built
    ]
    if same_kinds:  # else the builder has changed since: the saved names may fit other elements
        for saved, element in zip(part.elements, built, strict=True):
            element.label = saved.label
            keep_coating(saved, element)
            element.is_stop = saved.is_stop
            element.is_back_aperture = saved.is_back_aperture
    part.elements = part_from_elements(part.name, built).elements


def load_parts(folder: Path) -> tuple[list[UserPart], list[str]]:
    """Every part in ``folder``, sorted by name, and a note on each file that could not be read.

    A folder that does not exist yet holds no parts.
    """
    parts, problems = [], []
    if folder.is_dir():
        for file_path in sorted(folder.glob(f"*{PART_EXTENSION}")):
            try:
                parts.append(load_part(file_path))
            except UserPartError as error:
                problems.append(str(error))
    parts.sort(key=lambda part: part.name.lower())
    return parts, problems


def find_part(name: str, folder: Path) -> UserPart:
    """The part in ``folder`` with this name.

    Raises
    ------
    UserPartError
        If there is none.
    """
    for part in load_parts(folder)[0]:
        if part.name == name:
            return part
    raise UserPartError(f"There is no user part called {name!r}")


def _file_of_part(name: str, folder: Path) -> Path:
    """The file of the part with this name (``find_part``)."""
    file_path = find_part(name, folder).file_path
    assert file_path is not None  # it was read from a file
    return file_path


def delete_part(name: str, folder: Path) -> None:
    """Delete the file of the part with this name; it cannot be recovered.

    Designs that already hold the part's elements keep them.

    Raises
    ------
    UserPartError
        If there is no such part.
    """
    _file_of_part(name, folder).unlink()


def rename_part(name: str, new_name: str, folder: Path, catalog: LensCatalog | None = None) -> Path:
    """Give a part another name, and its file the name that goes with it; return the file.

    Only the name stored in the file changes, and what a designed part names after it: the
    part number of a lone lens of no vendor whose number is the old name (a designed singlet,
    ``singlet_design``), and the label of a lone mirror labelled with the old name (a designed
    mirror). The rest is kept as it was written, in its format version. Assemblies and lenses
    already on a bench keep the name they were inserted with.

    Raises
    ------
    UserPartError
        If there is no part called ``name``, the new name is blank, another part (or another
        file in the folder) already has it, or a designed singlet's new name is the number of a
        lens in ``catalog`` (a lens is looked up by its number).
    """
    old_path = _file_of_part(name, folder)
    new_name = new_name.strip()
    if not new_name:
        raise UserPartError("A user part needs a name")
    if new_name == name:
        return old_path

    if any(part.name == new_name for part in load_parts(folder)[0]):
        raise UserPartError(f"There is already a user part called {new_name!r}")
    new_path = part_file_path(new_name, folder)
    # Names differing only in awkward characters (or, on macOS and Windows, in case) share a
    # file name. The part's own file may be taken over; any other file must be left alone.
    if new_path.exists() and not new_path.samefile(old_path):
        raise UserPartError(f"The name {new_name!r} needs the file {new_path.name}, which exists")

    data = json.loads(old_path.read_text(encoding="utf-8"))
    data["name"] = new_name
    # A designed part is named after its part: a singlet's number and a mirror's label follow.
    elements = data.get("lenses")
    if isinstance(elements, list) and len(elements) == 1 and isinstance(elements[0], dict):
        element = elements[0]
        lens_part = element.get("part")
        if element.get("type") == "lens" and isinstance(lens_part, dict):
            if lens_part.get("vendor") is None and lens_part.get("part_number") == name:
                if catalog is not None and catalog.get(new_name) is not None:
                    raise UserPartError(
                        f"{new_name!r} is the number of a lens in the catalogue: name it otherwise"
                    )
                lens_part["part_number"] = new_name
        if element.get("type") == "fold_mirror" and element.get("label") == name:
            element["label"] = new_name
    _write_part_data(data, old_path)
    old_path.replace(new_path)
    return new_path
