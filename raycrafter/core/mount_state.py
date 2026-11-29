"""Mechanical mounts: the data of a mount and the simple geometry that follows from it (#117).

A mount is a piece of hardware about the optical axis, such as a lens tube, a cage plate or a
cube. It is described by its envelope (round or square, an outer size and a length) and its
bores: the round openings the light passes through. A mount may also name a vendor's STEP file
with a mating frame saying how that file sits on the axis; the views draw the simple envelope,
and the STEP export and the clash check use the file.

Lengths are in mm. Along the axis a mount runs from its front face, its origin, to
``length_mm`` behind it. ``raycrafter.core.state`` holds the mounts of a design and
``raycrafter.core.mounts`` edits them. These classes hold data only. It has no Qt code.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from enum import StrEnum

# The directions of a STEP file that can be laid along the optical axis.
FRAME_AXES = ("+x", "-x", "+y", "-y", "+z", "-z")


class MountShape(StrEnum):
    """The outline of a mount seen along the axis."""

    ROUND = "round"
    SQUARE = "square"


@dataclass(frozen=True)
class Bore:
    """A round opening through (part of) a mount, centred on the optical axis.

    Attributes
    ----------
    offset_mm : float
        Where it starts, from the mount's front face.
    length_mm : float
        How far it runs along the axis; 0 for a thin ring.
    diameter_mm : float
        Its diameter. Light further than half of this from the axis is blocked.
    """

    offset_mm: float
    length_mm: float
    diameter_mm: float


@dataclass(frozen=True)
class MatingFrame:
    """How a vendor's STEP file sits on the optical axis.

    Attributes
    ----------
    origin_mm : tuple of three float
        The point of the file, in its own coordinates, that goes to the mount's origin: on
        the optical axis, at the front face.
    axis : str
        The direction of the file that points along the optical axis (the way the light
        goes): one of FRAME_AXES.
    roll_deg : float
        A turn about the optical axis, applied after ``axis``.
    """

    origin_mm: tuple[float, float, float]
    axis: str = "+z"
    roll_deg: float = 0.0


@dataclass
class Mount:
    """One mount of a design.

    Attributes
    ----------
    name : str
        What it is, e.g. a part number.
    length_mm : float
        Its length along the axis.
    outer_size_mm : float
        Its outer diameter if round, or the length of its side if square.
    bores : list of Bore
        Its openings; at least one.
    shape : MountShape
        ROUND or SQUARE.
    z_mm : float
        z of its front face on the bench, unless it follows a lens.
    anchor_id : int or None
        If set, the mount follows the lens with the same ``anchor_id``: its front face stays
        ``offset_mm`` behind that lens's front vertex.
    offset_mm : float
        From the followed lens's front vertex to the mount's front face; negative if the
        mount starts in front of the lens.
    step_file : str or None
        A STEP file of the real part.
    frame : MatingFrame or None
        How the STEP file sits; set whenever ``step_file`` is.
    """

    name: str
    length_mm: float
    outer_size_mm: float
    bores: list[Bore] = field(default_factory=list)
    shape: MountShape = MountShape.ROUND
    z_mm: float = 0.0
    anchor_id: int | None = None
    offset_mm: float = 0.0
    step_file: str | None = None
    frame: MatingFrame | None = None


@dataclass(frozen=True)
class WallSection:
    """A stretch of a mount along the axis with one opening, for drawing and for solids.

    Attributes
    ----------
    start_mm, end_mm : float
        Along the axis, from the mount's front face.
    inner_diameter_mm : float
        The opening there.
    """

    start_mm: float
    end_mm: float
    inner_diameter_mm: float


def frame_rotation(frame: MatingFrame) -> tuple[tuple[float, ...], ...]:
    """The rows of the rotation that turns a STEP file's directions into the mount's.

    A point p of the file goes to R (p - origin), where the mount's z is along the optical
    axis. ``frame.axis`` is turned onto z by the shortest turn (a half turn about y for
    "-z"), then the roll is applied about z.
    """
    rows = {
        "+z": ((1, 0, 0), (0, 1, 0), (0, 0, 1)),
        "-z": ((-1, 0, 0), (0, 1, 0), (0, 0, -1)),
        "+x": ((0, 0, -1), (0, 1, 0), (1, 0, 0)),
        "-x": ((0, 0, 1), (0, 1, 0), (-1, 0, 0)),
        "+y": ((1, 0, 0), (0, 0, -1), (0, 1, 0)),
        "-y": ((1, 0, 0), (0, 0, 1), (0, -1, 0)),
    }[frame.axis]
    cos, sin = math.cos(math.radians(frame.roll_deg)), math.sin(math.radians(frame.roll_deg))
    x_row, y_row, z_row = rows
    return (
        tuple(cos * x - sin * y for x, y in zip(x_row, y_row)),
        tuple(sin * x + cos * y for x, y in zip(x_row, y_row)),
        tuple(float(value) for value in z_row),
    )


def mount_front_z(mount: Mount, elements: Sequence) -> float:
    """z of the mount's front face (mm): behind the lens it follows, or where it was put.

    ``elements`` are those on the bench. A mount that follows a lens no longer there stands
    where it was last put.
    """
    if mount.anchor_id is not None:
        for element in elements:
            if getattr(element, "anchor_id", None) == mount.anchor_id:
                return element.z + mount.offset_mm
    return mount.z_mm


def wall_sections(mount: Mount) -> list[WallSection]:
    """The mount cut along the axis wherever its opening changes, front to back.

    Where several bores overlap, the narrowest is the opening. A stretch that no bore covers
    is drawn, and made solid, with the mount's widest opening. Bores of no length (thin
    rings) do not make a section.
    """
    inside = [(bore, bore.offset_mm, bore.offset_mm + bore.length_mm) for bore in mount.bores]
    cuts = {0.0, mount.length_mm}
    cuts.update(
        edge for _bore, start, end in inside for edge in (start, end) if 0 < edge < mount.length_mm
    )
    edges = sorted(cuts)
    widest = max(bore.diameter_mm for bore in mount.bores)

    sections: list[WallSection] = []
    for start, end in zip(edges[:-1], edges[1:]):
        middle = 0.5 * (start + end)
        covering = [bore.diameter_mm for bore, low, high in inside if low < middle < high]
        diameter = min(covering) if covering else widest
        if sections and sections[-1].inner_diameter_mm == diameter:
            start = sections.pop().start_mm  # the same opening carries on
        sections.append(WallSection(start, end, diameter))
    return sections
