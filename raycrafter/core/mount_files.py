"""Mounts in files, and the mounts there are to choose from (#117).

A *definition* describes a mount without saying where it stands: its name, envelope, bores
and, for a real part, its STEP file and mating frame. RayCrafter offers a few simple generic
ones (``GENERIC_MOUNTS``), and those the user saves, one small JSON file each
(``MOUNT_EXTENSION``) in the user's mounts folder (``default_mounts_folder``). It ships no
vendor's STEP files: a user's definition points to a file they have downloaded.

A project file keeps each mount of the design whole (``mount_to_dict``), so it opens
anywhere; only the STEP file itself stays outside, named by its path. It has no Qt code.
"""

from __future__ import annotations

import copy
import json
import math
import re
from pathlib import Path

from raycrafter.core import mounts
from raycrafter.core.data_folders import default_data_folder
from raycrafter.core.mount_state import Bore, MatingFrame, Mount, MountShape
from raycrafter.core.state import raycrafter_version

MOUNT_EXTENSION = ".raycrafter-mount"
FORMAT_NAME = "raycrafter-mount"
FORMAT_VERSION = 1

DEFINITION_KEYS = [
    "name",
    "shape",
    "length_mm",
    "outer_size_mm",
    "bores",
    "step_file",
    "frame",
]
PLACEMENT_KEYS = ["front_z_mm", "follows", "offset_mm"]
BORE_KEYS = ["offset_mm", "length_mm", "diameter_mm"]
FRAME_KEYS = ["origin_mm", "axis", "roll_deg"]
FILE_KEYS = ["format", "format_version", "written_by", *DEFINITION_KEYS]


def _tube(name: str, bore_mm: float, outer_mm: float, length_mm: float) -> Mount:
    return Mount(name, length_mm, outer_mm, [Bore(0.0, length_mm, bore_mm)])


# Plain shapes to start from. Their sizes are round numbers, not any vendor's part.
GENERIC_MOUNTS = {
    mount.name: mount
    for mount in [
        _tube("Tube for 12.7 mm optics", 12.7, 18.0, 15.0),
        _tube("Tube for 25.4 mm optics", 25.4, 30.5, 25.0),
        _tube("Tube for 50.8 mm optics", 50.8, 57.0, 25.0),
        Mount(
            "Plate for 25.4 mm optics",
            length_mm=9.0,
            outer_size_mm=41.0,
            bores=[Bore(0.0, 9.0, 25.4)],
            shape=MountShape.SQUARE,
        ),
    ]
}


class MountFileError(ValueError):
    """A mount cannot be saved or read; the message says why."""


def default_mounts_folder() -> Path:
    """The folder the user's mount definitions are kept in; it may not exist yet."""
    return default_data_folder("mounts")


def definition_to_dict(mount: Mount) -> dict:
    """The mount without its position, ready for JSON."""
    frame = None
    if mount.frame is not None:
        frame = {
            "origin_mm": list(mount.frame.origin_mm),
            "axis": mount.frame.axis,
            "roll_deg": mount.frame.roll_deg,
        }
    return {
        "name": mount.name,
        "shape": str(mount.shape),
        "length_mm": mount.length_mm,
        "outer_size_mm": mount.outer_size_mm,
        "bores": [{key: getattr(bore, key) for key in BORE_KEYS} for bore in mount.bores],
        "step_file": mount.step_file,
        "frame": frame,
    }


def mount_to_dict(mount: Mount) -> dict:
    """A mount of a design, with its position, ready for JSON."""
    return {
        **definition_to_dict(mount),
        "front_z_mm": mount.z_mm,
        "follows": mount.anchor_id,
        "offset_mm": mount.offset_mm,
    }


def mount_from_dict(data: object, where: str, placed: bool = True) -> Mount:
    """Rebuild a mount from ``mount_to_dict`` output, or with ``placed`` False from
    ``definition_to_dict`` output.

    Raises
    ------
    MountFileError
        If the data is not a mount that could exist; the message starts with ``where``.
    """
    data = _object(data, DEFINITION_KEYS + (PLACEMENT_KEYS if placed else []), where)
    if not isinstance(data["bores"], list):
        raise MountFileError(f"{where}: bores should be a list.")
    bores = []
    for number, bore_data in enumerate(data["bores"]):
        bore_where = f"{where} bore {number}"
        bore_data = _object(bore_data, BORE_KEYS, bore_where)
        bores.append(Bore(**{key: _number(bore_data[key], bore_where) for key in BORE_KEYS}))

    frame = None
    if data["frame"] is not None:
        frame_data = _object(data["frame"], FRAME_KEYS, f"{where} frame")
        origin = frame_data["origin_mm"]
        if not isinstance(origin, list) or len(origin) != 3:
            raise MountFileError(f"{where}: the frame's origin_mm should be three numbers.")
        x, y, z = (_number(value, f"{where} frame origin") for value in origin)
        frame = MatingFrame(
            (x, y, z),
            _text(frame_data["axis"], f"{where} frame axis"),
            _number(frame_data["roll_deg"], f"{where} frame roll_deg"),
        )

    try:
        shape = MountShape(data["shape"])
    except ValueError:
        raise MountFileError(f"{where} has shape {data['shape']!r}.") from None
    step_file = data["step_file"]
    mount = Mount(
        name=_text(data["name"], f"{where} name"),
        length_mm=_number(data["length_mm"], f"{where} length_mm"),
        outer_size_mm=_number(data["outer_size_mm"], f"{where} outer_size_mm"),
        bores=bores,
        shape=shape,
        step_file=None if step_file is None else _text(step_file, f"{where} step_file"),
        frame=frame,
    )
    if placed:
        follows = data["follows"]
        if follows is not None and (isinstance(follows, bool) or not isinstance(follows, int)):
            raise MountFileError(f"{where}: follows should be a whole number or null.")
        mount.anchor_id = follows
        mount.z_mm = _number(data["front_z_mm"], f"{where} front_z_mm")
        mount.offset_mm = _number(data["offset_mm"], f"{where} offset_mm")
    try:
        mounts.check_mount(mount)
    except ValueError as error:
        raise MountFileError(f"{where}: {error}.") from error
    return mount


# ------------------------------------------------------------------- the user's mounts


def definition_file_path(name: str, folder: Path) -> Path:
    """The file a definition of this name is saved in."""
    stem = re.sub(r"[^\w .()+-]", "_", name.strip()).strip(" .") or "mount"
    return folder / f"{stem}{MOUNT_EXTENSION}"


def save_definition(mount: Mount, folder: Path, overwrite: bool = False) -> Path:
    """Save a mount's definition in the user's folder, to be placed again in any design.

    Raises
    ------
    MountFileError
        If one of that name is saved already (unless ``overwrite``), the name is a generic
        mount's, or the file cannot be written.
    """
    mounts.check_mount(mount)
    if mount.name in GENERIC_MOUNTS:
        raise MountFileError(f"{mount.name!r} is a generic mount's name; choose another.")
    target = definition_file_path(mount.name, folder)
    if target.exists() and not overwrite:
        raise MountFileError(f"A mount is already saved in {target.name}.")
    data = {
        "format": FORMAT_NAME,
        "format_version": FORMAT_VERSION,
        "written_by": raycrafter_version(),
        **definition_to_dict(mount),
    }
    try:
        folder.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")
    except OSError as error:
        raise MountFileError(f"Could not save the mount: {error}") from error
    return target


def load_definition(file_path: Path) -> Mount:
    """Read one saved definition.

    Raises
    ------
    MountFileError
        If the file cannot be read or is not a mount.
    """
    try:
        data = json.loads(file_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise MountFileError(f"{file_path.name} could not be read: {error}") from error
    where = file_path.name
    data = _object(data, FILE_KEYS, where)
    if data["format"] != FORMAT_NAME or data["format_version"] != FORMAT_VERSION:
        raise MountFileError(f"{where} is not a mount this version of RayCrafter can read.")
    return mount_from_dict({key: data[key] for key in DEFINITION_KEYS}, where, placed=False)


def saved_definitions(folder: Path) -> tuple[list[Mount], list[str]]:
    """The mounts saved in ``folder``, by name, and a message for each unreadable file."""
    found, problems = [], []
    for file_path in sorted(folder.glob(f"*{MOUNT_EXTENSION}")):
        try:
            found.append(load_definition(file_path))
        except MountFileError as error:
            problems.append(str(error))
    return sorted(found, key=lambda mount: mount.name.lower()), problems


def available_mounts(folder: Path) -> dict[str, Mount]:
    """Every mount there is to place, by name: the generic ones, then the user's."""
    saved, _problems = saved_definitions(folder)
    return copy.deepcopy({**GENERIC_MOUNTS, **{mount.name: mount for mount in saved}})


# -------------------------------------------------------------- checking each value


def _object(data: object, keys: list[str], where: str) -> dict:
    """``data`` as a dictionary with exactly these keys."""
    if not isinstance(data, dict):
        raise MountFileError(f"{where} is not a JSON object.")
    missing = [key for key in keys if key not in data]
    unknown = [key for key in data if key not in keys]
    if missing or unknown:
        problems = [f"is missing {', '.join(missing)}"] if missing else []
        problems += [f"has unknown {', '.join(unknown)}"] if unknown else []
        raise MountFileError(f"{where} {' and '.join(problems)}.")
    return data


def _number(value: object, where: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise MountFileError(f"{where} should be a number, not {value!r}.")
    return float(value)


def _text(value: object, where: str) -> str:
    if not isinstance(value, str):
        raise MountFileError(f"{where} should be text, not {value!r}.")
    return value
