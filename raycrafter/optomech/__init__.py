"""Optomechanical parts (#450): cage cubes the light passes through, from vendors' STEP files.

Each part is a gzipped JSON file in ``raycrafter/optomech/data``, made offline by
``scripts/make_optomech.py`` (its docstring says how). Nothing here imports Qt or OCP.

A part is described in its own axes, with the origin at its centre, where the axes of its bores
cross. Its faces are named by the outward axis: ``"+x"``, ``"-y"`` and so on. A channel is a
path the light can take through the part: in at one face and out at another, straight on or
turned by the 45-degree optic at the centre. Along a channel, the opening the light meets is
known at each depth from the entry face, as a radius at each of a fixed set of angles about
the light's axis. Angle 0 is along ``transverse_axes(direction)[0]`` and 90 degrees along the
second: the same two axes continue unchanged past a turn, as the bench traces a fold unfolded.
"""

from __future__ import annotations

import dataclasses
import functools
import gzip
import json
import math
from dataclasses import dataclass
from importlib import resources

import numpy as np

# Each face's outward direction, in the part's own axes.
FACES: dict[str, tuple[int, int, int]] = {
    "+x": (1, 0, 0),
    "-x": (-1, 0, 0),
    "+y": (0, 1, 0),
    "-y": (0, -1, 0),
    "+z": (0, 0, 1),
    "-z": (0, 0, -1),
}

# What a channel's part holds at its centre: nothing (a C4W with no clip) or its optic.
EMPTY = "empty"
OPTIC = "optic"


def transverse_axes(direction: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The two axes across a path travelling along ``direction``, at angles 0 and 90 degrees.

    The first is +y, or +z for a path along y; the second completes a right-handed set
    (first x second = direction).
    """
    direction = np.asarray(direction, dtype=float)
    first = np.array([0.0, 0.0, 1.0]) if abs(direction[1]) > 0.5 else np.array([0.0, 1.0, 0.0])
    return first, np.cross(direction, first)


@dataclass(frozen=True)
class OpeningRun:
    """Depths along a channel over which the opening stays the same.

    ``radii_mm[k]`` is the opening's radius at angle ``2 pi k / len(radii_mm)``.
    """

    from_mm: float
    to_mm: float
    radii_mm: np.ndarray


@dataclass(frozen=True)
class Channel:
    """A path the light can take through a part (see the module docstring)."""

    entry_face: str
    exit_face: str
    holder: str  # EMPTY or OPTIC
    turned: bool
    length_mm: float  # from the entry face to the exit face, along the light
    turn_depth_mm: float | None  # from the entry face to the optic's face, if turned
    runs: tuple[OpeningRun, ...]

    @property
    def direction(self) -> np.ndarray:
        """Which way the light travels as it enters, in the part's axes."""
        return -np.array(FACES[self.entry_face], dtype=float)

    def narrowest_radius_mm(self) -> float:
        """The smallest radius of any opening along the channel."""
        return min(float(run.radii_mm.min()) for run in self.runs)


@dataclass(frozen=True)
class Shape:
    """A triangle mesh and its cuts through the centre."""

    vertices_mm: np.ndarray  # (n, 3)
    triangles: np.ndarray  # (m, 3), outward facing
    # The cuts through the centre, by the axis each is across ("x", "y", "z"): rings of points
    # (n, 2) in the plane's two other axes, in order (x, y for the cut across z). The metal is
    # what they enclose, filled even-odd (a ring inside another is a hole).
    cuts: dict[str, tuple[np.ndarray, ...]]


@dataclass(frozen=True)
class OptomechPart:
    """One optomechanical part: its body, its optic's holder and the light's channels."""

    part_number: str
    cage: str
    extent_mm: np.ndarray  # (3, 2): the body's low and high end along each axis
    body: Shape
    clip: Shape | None  # a made-up holder (C4W), shown only when the part holds an optic
    holder_normal: np.ndarray  # the optic's face: through the centre, towards the optic
    optic_mm: tuple[float, float, float]  # the optic's width, length and thickness
    # The diameter of its internal bore, which limits the light (Rob, 261220): nothing in
    # the cube clips the light narrower than this, however its holder is shaped.
    bore_mm: float
    channels: tuple[Channel, ...]

    def channels_from(self, entry_face: str) -> tuple[Channel, ...]:
        """The channels that enter through ``entry_face``."""
        return tuple(channel for channel in self.channels if channel.entry_face == entry_face)


def _shape(record: dict) -> Shape:
    return Shape(
        vertices_mm=np.asarray(record["mesh"]["vertices_mm"], dtype=float),
        triangles=np.asarray(record["mesh"]["triangles"], dtype=np.int32),
        cuts={
            axis: tuple(np.asarray(ring, dtype=float) for ring in rings)
            for axis, rings in record["cuts"].items()
        },
    )


def _channel(record: dict) -> Channel:
    return Channel(
        entry_face=record["entry_face"],
        exit_face=record["exit_face"],
        holder=record["holder"],
        turned=record["turned"],
        length_mm=record["length_mm"],
        turn_depth_mm=record["turn_depth_mm"],
        runs=tuple(
            OpeningRun(run["from_mm"], run["to_mm"], np.asarray(run["radii_mm"], dtype=float))
            for run in record["runs"]
        ),
    )


def _file_name(part_number: str) -> str:
    return part_number.replace("/", "_") + ".json.gz"


# What each part is, in a few words, for the drawer's list (Thorlabs' names for them).
DESCRIPTIONS = {
    "C4W": "Cage cube, four open bores; a clip holds a \u00d81\" optic",
    "DFM05R1": "Kinematic fold cube with DFM05T1 insert",
    "DFM1/M": "Kinematic fold cube, 25 \u00d7 36 mm optics",
    "DFM1L/M": "Kinematic fold cube, turning the other way",
    "DFM2": "Kinematic fold cube, 50.8 \u00d7 72 mm optics",
    "DFM32R1/M": "Kinematic fold cube, 32 \u00d7 44 mm optics",
}


@functools.cache
def part_numbers() -> tuple[str, ...]:
    """The part numbers of every packaged part, in the order their files sort."""
    folder = resources.files(__package__) / "data"
    names = sorted(entry.name for entry in folder.iterdir() if entry.name.endswith(".json.gz"))
    return tuple(_load_record(name)["part_number"] for name in names)


@functools.cache
def _load_record(file_name: str) -> dict:
    data = (resources.files(__package__) / "data" / file_name).read_bytes()
    return json.loads(gzip.decompress(data).decode("utf-8"))


@functools.cache
def load_part(part_number: str) -> OptomechPart:
    """The packaged part with this part number (``KeyError`` if there is none)."""
    try:
        record = _load_record(_file_name(part_number))
    except FileNotFoundError:
        raise KeyError(f"No optomechanical part {part_number!r}") from None
    channels = tuple(_channel(channel) for channel in record["channels"])
    if not record["clip"]:
        channels += _channels_with_no_optic(channels)
    return OptomechPart(
        part_number=record["part_number"],
        cage=record["cage"],
        extent_mm=np.asarray(record["extent_mm"], dtype=float),
        body=_shape(record),
        clip=_shape(record["clip"]) if record["clip"] else None,
        holder_normal=np.asarray(record["holder_normal"], dtype=float),
        optic_mm=tuple(record["optic_mm"]),
        bore_mm=float(record["bore_mm"]),
        channels=channels,
    )


def _channels_with_no_optic(channels: tuple[Channel, ...]) -> tuple[Channel, ...]:
    """The channels of a part whose holder is part of its body (the DFM cubes) with nothing in
    it: the light goes straight on, meeting what it meets when it passes a dichroic. Such a part
    has no channel of its own for it (the optic is not in the vendor's file)."""
    return tuple(
        dataclasses.replace(channel, holder=EMPTY)
        for channel in channels
        if channel.holder == OPTIC and not channel.turned
    )


def opening_angles(count: int) -> np.ndarray:
    """The angles (radians) at which a run with ``count`` radii gives them."""
    return np.arange(count) * 2 * math.pi / count
