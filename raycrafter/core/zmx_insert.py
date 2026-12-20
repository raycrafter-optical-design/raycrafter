"""The lenses of a ZMX or Optiland JSON file, to be inserted into the open design (#479).

The file is read by the ordinary import (``zmx_import.load_zmx``), and its elements become a
part, as a user part is: placed as one assembly. Its fields, source plane and image plane are
left behind. It has no Qt code.
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

from raycrafter.core.optiland_json import write_zmx_from_optiland_json
from raycrafter.core.state import PlacedLens
from raycrafter.core.user_parts import UserPart, part_from_elements
from raycrafter.core.zmx_errors import ZmxImportError
from raycrafter.core.zmx_import import ZmxImport, load_zmx
from raycrafter.lenscatalog.catalog import LensCatalog

# The importer's name for a lens that is not in the catalogue (``zmx_import_lenses``).
UNMATCHED_NAME = "Imported lens "


def part_from_file(file_path: str, catalog: LensCatalog) -> tuple[UserPart, list[str]]:
    """The elements of a ``.zmx`` or Optiland ``.json`` file as a part, and the import's notes.

    The part is called after the file, and so are its lenses that are not in the catalogue
    ("name lens 1"), so that two files' lenses keep different names. It is not saved.

    Raises
    ------
    ZmxImportError
        If the file cannot be read, has nothing to insert, or has a scanning mirror.
    """
    path = Path(file_path)
    if path.suffix.lower() == ".json":
        imported = _load_optiland_json(str(path), catalog)
    else:
        imported = load_zmx(str(path), catalog)
    elements = imported.state.elements
    if not elements:
        raise ZmxImportError(f"{path.name} has no lenses or other elements to insert.")
    if any(getattr(element, "scan", None) is not None for element in elements):
        raise ZmxImportError(
            f"{path.name} has a scanning mirror, which can only be imported as a whole design."
        )

    name = path.stem
    for element in elements:
        if isinstance(element, PlacedLens) and element.part_number.startswith(UNMATCHED_NAME):
            element.part_number = f"{name} lens {element.part_number[len(UNMATCHED_NAME) :]}"
    notes = [note.replace(f'"{UNMATCHED_NAME}N"', f'"{name} lens N"') for note in imported.notes]
    return part_from_elements(name, elements), notes


def _load_optiland_json(json_path: str, catalog: LensCatalog) -> ZmxImport:
    """Import an Optiland JSON file by way of a temporary ZMX file."""
    handle, zmx_path = tempfile.mkstemp(suffix=".zmx")
    os.close(handle)
    try:
        write_zmx_from_optiland_json(json_path, zmx_path)
        return load_zmx(zmx_path, catalog)
    finally:
        os.unlink(zmx_path)
