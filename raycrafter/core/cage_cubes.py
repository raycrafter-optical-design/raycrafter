"""Cage cubes on the bench (#450): a vendor's cube that the light passes through, as a live
instrument.

A cube is one of the packaged parts of ``raycrafter.optomech`` (Thorlabs cage cubes made from
their STEP files), turned so that the light enters one of its open faces, and holding a fold
mirror, a dichroic or nothing. It is a live instrument
(``raycrafter.core.instruments``), so the user sees and edits one thing; its elements are

- a front section (``PlacedCubeSection``): the cube's openings from the entry face to its optic,
- the optic: a fold mirror (``PlacedMirror``, for a mirror or a dichroic that reflects) at the
  cube's centre, or a window tilted by 45 degrees (``plate_tilt``, a dichroic the light passes),
  or none,
- a back section: the openings from the optic to the exit face.

**Openings.** A section clips the light where it meets the cube's metal, at each opening plane
in its length (``section_planes``): the opening's outline, a radius at each angle about the
light's axis, as the part's channel gives it. A channel has an opening at every 0.2 mm; only
the planes that clip more than their neighbours are kept (``channel_planes``). Past a turn the channel is unfolded, as
the bench traces a fold mirror, so the back section's planes lie straight on.

**Orientation.** The cube's own axes are turned onto the bench's by ``bench_rotation``: the
light enters through ``entry_face`` along the bench's +z, and ``roll`` quarter turns about the
axis set which way up it is. Only orientations whose channel exists are offered (the light
enters and leaves through open bores; Rob, 261219): ``orientation_problem`` says why another is
refused.

**Approximations.** A dichroic the light passes is a round plate as wide as the optic is long
(#425); the cube's holder clips the light before the plate's edge
would. Its two faces lie either side of the cube's centre, so the openings within half its
thickness of the centre are left out. The optic's face lies through the cube's centre. The
plate is N-BK7 with a generic anti-reflection coating (``windows.DICHROIC_COATING``, 0.5 %
a face at every wavelength): a dichroic is coated for what it passes. A dichroic that
reflects is a fold mirror, as reflective as one. The bore limits the light: the optic, traced
at least as large as the bore needs, never does, and the holder's openings are widened to the
bore (``channel_planes``).

Inside the cube is air: a medium filling the gap behind it begins at its back face.

This module has no Qt code.
"""

from __future__ import annotations

import functools
import math
from collections.abc import Mapping
from dataclasses import replace

import numpy as np
from optiland.optic import Optic
from optiland.physical_apertures.base import BaseAperture

from raycrafter.core.instrument_kinds import InputSpec, InstrumentKind, InstrumentResult
from raycrafter.core.state import (
    AnyElement,
    InstrumentInput,
    MirrorShape,
    OpticalState,
    PlacedAperture,
    PlacedCubeSection,
    PlacedMirror,
)
from raycrafter.optomech import (
    EMPTY,
    FACES,
    OPTIC,
    Channel,
    load_part,
    part_numbers,
    transverse_axes,
)

KIND_NAME = "cage_cube"

# What the cube holds (the "insert" input).
NOTHING = "nothing"  # no optic (and a C4W has no clip)
MIRROR = "mirror"
DICHROIC_REFLECTS = "dichroic_reflects"
DICHROIC_PASSES = "dichroic_passes"
INSERTS = (MIRROR, DICHROIC_REFLECTS, DICHROIC_PASSES, NOTHING)
INSERT_LABELS = ("Mirror", "Dichroic, reflected", "Dichroic, transmitted", "Nothing")
ROLLS = ("0", "90", "180", "270")  # degrees about the light's axis

DICHROIC_GLASS = "N-BK7"
DEFAULT_DICHROIC_THICKNESS_MM = 1.0
MIN_DICHROIC_THICKNESS_MM = 0.1
MAX_DICHROIC_THICKNESS_MM = 5.0

# A channel's openings are taken in bins along its length (``channel_planes``): at most this
# many, and none shorter than MIN_BIN_MM.
BIN_COUNT = 20
MIN_BIN_MM = 1.0
# An opening plane is left out if no ray passing the planes kept either side of it could come
# nearer than this to its metal (mm).
PLANE_TOLERANCE_MM = 0.1
# An opening is a full ring of metal (a port's bore) if its radius varies round the axis by no
# more than this (mm).
RING_MM = 0.2
# A ray exactly on an opening's edge passes, as at every rim (``optic_builder``).
RIM_TOLERANCE_MM = 1e-9


# ------------------------------------------------------------------ orientation


def bench_rotation(entry_face: str, roll: int) -> np.ndarray:
    """The rotation (3 x 3) from the cube's own axes to the bench's.

    The light enters through ``entry_face`` travelling along the bench's +z. With ``roll`` 0
    the first axis across the path (``transverse_axes``: the cube's +y, its top, unless the
    light goes along y) points up the bench (+y), and the second to -x; each quarter turn of
    ``roll`` turns the cube a further 90 degrees about +z, from +x towards +y.
    """
    direction = -np.array(FACES[entry_face], dtype=float)
    first, second = transverse_axes(direction)
    own = np.column_stack([first, second, direction])  # the cube's axes for the path
    bench = np.column_stack([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    angle = math.radians(90.0 * roll)
    turn = np.array(
        [
            [math.cos(angle), -math.sin(angle), 0.0],
            [math.sin(angle), math.cos(angle), 0.0],
            [0.0, 0.0, 1.0],
        ]
    )
    return turn @ bench @ own.T


def orientation_of(rotation: np.ndarray) -> tuple[str, int]:
    """The entry face and roll whose ``bench_rotation`` is ``rotation`` (a turn by quarter
    turns). Raises ValueError for any other."""
    for face in FACES:
        for roll in range(len(ROLLS)):
            if np.allclose(bench_rotation(face, roll), rotation, atol=1e-9):
                return face, roll
    raise ValueError("A cube is turned only by quarter turns")


def turned(
    part_number: str, insert: str, entry_face: str, roll: int, about: str
) -> tuple[str, int]:
    """The cube's entry face and roll after a quarter turn about the light's axis
    (``about`` "beam") or the bench's vertical ("vertical"), from +x towards +y and from +z
    towards +x. Turns on to the next orientation the light can pass (``orientation_problem``).
    About the vertical, if no quarter turn reaches another such face, the cube is turned to
    the next face that can take the light, keeping its roll. The same orientation if no
    other can.

    Raises
    ------
    ValueError
        If ``about`` is neither.
    """
    if about not in ("beam", "vertical"):
        raise ValueError(f'A cube is turned about the "beam" or the "vertical", not {about!r}')
    quarter = np.array(
        [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]
        if about == "beam"
        else [[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]]
    )
    rotation = bench_rotation(entry_face, roll)
    for _turn in range(3):
        rotation = quarter @ rotation
        face, new_roll = orientation_of(rotation)
        if not orientation_problem(part_number, face, insert):
            return face, new_roll
    if about == "vertical":
        # No other face of this ring can take the light (a fold cube rolled on its side):
        # the next face that can, as it stands.
        faces = usable_entry_faces(part_number, insert)
        if entry_face in faces and len(faces) > 1:
            return faces[(faces.index(entry_face) + 1) % len(faces)], roll
    return entry_face, roll


def holder_and_turn(insert: str) -> tuple[str, bool]:
    """Which channel an insert uses: what it holds (``EMPTY`` or ``OPTIC``) and whether the
    light is turned."""
    if insert == NOTHING:
        return EMPTY, False
    return OPTIC, insert in (MIRROR, DICHROIC_REFLECTS)


def channel_of(part_number: str, entry_face: str, holder: str, turned: bool) -> Channel | None:
    """The part's channel entering through ``entry_face`` with this holder and turn; None if
    the light cannot take that path."""
    for channel in load_part(part_number).channels_from(entry_face):
        if channel.holder == holder and channel.turned == turned:
            return channel
    return None


def orientation_problem(part_number: str, entry_face: str, insert: str) -> str:
    """Why a cube cannot stand so (the light entering through ``entry_face``, holding
    ``insert``), or "" if it can."""
    holder, turned = holder_and_turn(insert)
    if channel_of(part_number, entry_face, holder, turned) is not None:
        return ""
    if turned:
        return (
            f"Light entering a {part_number} through its {entry_face} face cannot be turned by "
            "its optic: it would meet the optic's back or leave through no bore"
        )
    return f"Light entering a {part_number} through its {entry_face} face meets no bore"


def usable_entry_faces(part_number: str, insert: str) -> list[str]:
    """The faces light may enter a cube through, holding ``insert``, in ``FACES`` order. Every
    roll of each is usable."""
    return [face for face in FACES if not orientation_problem(part_number, face, insert)]


# ------------------------------------------------------------------ openings


@functools.cache
def channel_planes(
    part_number: str, entry_face: str, holder: str, turned: bool
) -> tuple[tuple[float, np.ndarray], ...]:
    """The opening planes of a channel that clip the light: (depth from the entry face in mm,
    radius at each angle in mm), in order of depth.

    The channel is cut into bins along its length, each at most ``BIN_COUNT``-th of it and
    no shorter than ``MIN_BIN_MM``; a bin becomes one plane at its middle, as narrow at each
    angle as the narrowest opening within it, so that it clips at least as much as the
    metal does (and a ray slanting by s more by at most s times half a bin). The cube's
    holder and side ports sweep round the axis with depth, so there is no handful of planes
    that would do. The bores limit the light, and the optic and its holder are made not to
    (Rob, 261220), so each opening is widened to the bores' floor where it is narrower
    (``_bore_floor_mm``). Then most planes are not
    needed: a straight ray's distance from the axis changes convexly along it, so between two
    planes it is nowhere further out than the straight line between its distances at them; a
    plane clips nothing more than its neighbours if it is, at every angle, at least as wide as
    that line between theirs (``_needed_planes``, to within ``PLANE_TOLERANCE_MM``; exact for
    round openings, and close for the others, whose rays turn little about the axis between
    planes).
    """
    channel = channel_of(part_number, entry_face, holder, turned)
    if channel is None:
        raise ValueError(f"A {part_number} has no such channel from its {entry_face} face")
    bore_radius_mm = load_part(part_number).bore_mm / 2.0
    bin_count = max(1, min(BIN_COUNT, int(channel.length_mm / MIN_BIN_MM)))
    edges = np.linspace(0.0, channel.length_mm, bin_count + 1)
    candidates: list[tuple[float, np.ndarray]] = []
    for start_mm, end_mm in zip(edges, edges[1:]):
        within = [
            run.radii_mm for run in channel.runs if run.to_mm >= start_mm and run.from_mm <= end_mm
        ]
        radii_mm = np.maximum(np.min(within, axis=0), bore_radius_mm)
        candidates.append((0.5 * (start_mm + end_mm), radii_mm))
    floor_mm = _bore_floor_mm(candidates, bore_radius_mm, channel.length_mm)
    candidates = [
        (depth_mm, np.maximum(radii_mm, floor))
        for (depth_mm, radii_mm), floor in zip(candidates, floor_mm, strict=True)
    ]
    return tuple(candidates[index] for index in _needed_planes(candidates))


def _bore_floor_mm(
    candidates: list[tuple[float, np.ndarray]], bore_radius_mm: float, length_mm: float
) -> list[float]:
    """The radius below which nothing clips, at each candidate plane (mm).

    Each half of the path has its port's bore: its narrowest full ring of metal (``RING_MM``),
    none narrower than the part's bore (``bore_mm``), which is the narrowest of them. Between
    the two ports' bores the floor runs straight from one to the other; outside them it is
    their radius. So where the ports differ (the DFM32R1/M's, Ø29.2 and Ø30.1), what lies
    between them, the holder and the insert, clips no more than the two bores do (Rob,
    261220). Without a ring in a half, that half's floor is the part's bore.
    """

    def port(depths_and_radii: list[tuple[float, np.ndarray]]) -> tuple[float, float] | None:
        rings = [
            (float(radii.max()), depth)
            for depth, radii in depths_and_radii
            if radii.max() - radii.min() <= RING_MM
        ]
        return None if not rings else (min(rings)[1], min(rings)[0])

    front = port([plane for plane in candidates if plane[0] <= length_mm / 2.0])
    back = port([plane for plane in candidates if plane[0] > length_mm / 2.0])
    front_depth_mm, front_mm = front if front else (0.0, bore_radius_mm)
    back_depth_mm, back_mm = back if back else (length_mm, bore_radius_mm)
    return [
        float(np.interp(depth_mm, [front_depth_mm, back_depth_mm], [front_mm, back_mm]))
        for depth_mm, _radii in candidates
    ]


def _needed_planes(candidates: list[tuple[float, np.ndarray]]) -> list[int]:
    """Which of the candidate planes to keep (indices, in order): the fewest, the first and
    last among them, such that no candidate between two kept planes lies inside the line
    between them (see ``channel_planes``) by more than ``PLANE_TOLERANCE_MM`` at any angle.

    The fewest are found as a shortest path from the first candidate to the last, a step
    allowed between two planes whose candidates between them all pass that test (there are at
    most ``BIN_COUNT`` candidates). Adding planes one by one does worse: where the side ports
    break the bore at different angles at different depths, it keeps planes that the bore's
    two ends would have made needless.
    """
    radii = np.array([radii_mm for _depth, radii_mm in candidates])
    depths = np.array([depth_mm for depth_mm, _radii in candidates])

    def can_skip_between(before: int, after: int) -> bool:
        if after - before < 2:
            return True
        fraction = (depths[before + 1 : after] - depths[before]) / (depths[after] - depths[before])
        bound = radii[before] + fraction[:, None] * (radii[after] - radii[before])
        return float((bound - radii[before + 1 : after]).max()) <= PLANE_TOLERANCE_MM

    # fewest[i]: the fewest planes from the first to candidate i, kept; previous[i]: the one
    # kept before i on that path.
    count = len(candidates)
    fewest = [0] + [count + 1] * (count - 1)
    previous = [0] * count
    for after in range(1, count):
        for before in range(after):
            if fewest[before] + 1 < fewest[after] and can_skip_between(before, after):
                fewest[after], previous[after] = fewest[before] + 1, before
    kept = [count - 1]
    while kept[-1] != 0:
        kept.append(previous[kept[-1]])
    return kept[::-1]


@functools.cache
def _section_planes(
    part_number: str, entry_face: str, holder: str, turned: bool, from_mm: float, to_mm: float
) -> tuple[tuple[float, np.ndarray], ...]:
    return tuple(
        (depth - from_mm, radii)
        for depth, radii in channel_planes(part_number, entry_face, holder, turned)
        if from_mm <= depth < to_mm
    )


def section_problem(section: PlacedCubeSection) -> str:
    """Why a section names no part or channel this RayCrafter has, or "" if it is one."""
    if section.part_number not in part_numbers():
        return (
            f"there is no cage cube {section.part_number!r} (there are {', '.join(part_numbers())})"
        )
    if section.entry_face not in FACES:
        return f"a cube's face is one of {', '.join(FACES)}, not {section.entry_face!r}"
    if section.roll not in range(len(ROLLS)):
        return f"a cube's roll is 0 to {len(ROLLS) - 1} quarter turns, not {section.roll}"
    channel = channel_of(section.part_number, section.entry_face, section.holder, section.turned)
    if channel is None:
        return f"a {section.part_number} has no such path from its {section.entry_face} face"
    if not 0.0 <= section.from_mm < section.to_mm <= channel.length_mm + 1e-6:
        return f"a section of a {section.part_number} lies within its length"
    return ""


def section_planes(section: PlacedCubeSection) -> tuple[tuple[float, np.ndarray], ...]:
    """A section's opening planes: (distance from the section's front in mm, radius at each
    angle in mm), in order. Cached: cheap on the fast path."""
    return _section_planes(
        section.part_number,
        section.entry_face,
        section.holder,
        section.turned,
        section.from_mm,
        section.to_mm,
    )


def section_clear_diameter_mm(section: PlacedCubeSection) -> float:
    """The widest round beam a section passes on its axis (mm): twice its narrowest opening;
    infinite if it has no opening plane."""
    planes = section_planes(section)
    if not planes:
        return math.inf
    return 2.0 * min(float(radii.min()) for _depth, radii in planes)


def transverse_on_bench(section: PlacedCubeSection) -> tuple[np.ndarray, np.ndarray]:
    """The bench's (x, y) directions of a section's angles 0 and 90 degrees."""
    direction = -np.array(FACES[section.entry_face], dtype=float)
    first, second = transverse_axes(direction)
    rotation = bench_rotation(section.entry_face, section.roll)
    return (rotation @ first)[:2], (rotation @ second)[:2]


class CubeOpening(BaseAperture):
    """Optiland's aperture for one opening plane of a cube: it lets through the rays inside
    the opening's outline (a radius at each angle about the axis, straight between them).

    ``r_max`` is the widest radius, so that code reading a rim's radius finds one.
    """

    def __init__(self, radii_mm: np.ndarray, first: np.ndarray, second: np.ndarray) -> None:
        self.radii_mm = np.asarray(radii_mm, dtype=float)
        self.first, self.second = first, second
        self.r_max = float(self.radii_mm.max())

    @property
    def extent(self) -> tuple[float, float, float, float]:
        """The opening's widest extent in x and y (mm)."""
        return -self.r_max, self.r_max, -self.r_max, self.r_max

    def radius_at(self, angle: np.ndarray) -> np.ndarray:
        """The opening's radius (mm) at each angle (radians, from the first axis towards the
        second), straight between the measured angles."""
        count = len(self.radii_mm)
        position = np.mod(angle, 2.0 * math.pi) * count / (2.0 * math.pi)
        # A ray that the trace has already stopped has no place (NaN), and no radius either
        below = np.floor(np.nan_to_num(position)).astype(int) % count
        above = (below + 1) % count
        fraction = position - np.floor(position)
        return (1.0 - fraction) * self.radii_mm[below] + fraction * self.radii_mm[above]

    def contains(self, x, y):
        """True for each point (bench x, y in mm) inside the opening."""
        x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
        along_first = x * self.first[0] + y * self.first[1]
        along_second = x * self.second[0] + y * self.second[1]
        radius = np.hypot(along_first, along_second)
        angle = np.arctan2(along_second, along_first)
        return radius <= self.radius_at(angle) + RIM_TOLERANCE_MM

    def scale(self, scale_factor: float) -> None:
        """Not used: RayCrafter rebuilds the system rather than scaling it."""
        raise NotImplementedError("A cube's opening is not scaled")


def section_apertures(section: PlacedCubeSection) -> tuple[tuple[float, CubeOpening], ...]:
    """Each opening plane of a section as (distance from its front in mm, Optiland aperture).

    They are made once for each section's part, orientation and extent, and shared between
    the systems built on every trace (a ``CubeOpening`` never changes once made).
    """
    return _section_apertures(
        section.part_number,
        section.entry_face,
        section.roll,
        section.holder,
        section.turned,
        section.from_mm,
        section.to_mm,
    )


@functools.cache
def _section_apertures(
    part_number: str,
    entry_face: str,
    roll: int,
    holder: str,
    turned: bool,
    from_mm: float,
    to_mm: float,
) -> tuple[tuple[float, CubeOpening], ...]:
    direction = -np.array(FACES[entry_face], dtype=float)
    first, second = transverse_axes(direction)
    rotation = bench_rotation(entry_face, roll)
    first_on_bench, second_on_bench = (rotation @ first)[:2], (rotation @ second)[:2]
    return tuple(
        (depth, CubeOpening(radii, first_on_bench, second_on_bench))
        for depth, radii in _section_planes(part_number, entry_face, holder, turned, from_mm, to_mm)
    )


def with_round_openings(state: OpticalState) -> OpticalState:
    """A copy of the bench with a round aperture for each opening of its cubes, for a file that
    holds no other outline: a ZMX file (#471). The same state if it has no cube.

    Each aperture is the largest circle inside the opening. Light along the axis loses nothing:
    in every packaged part the outlines that are not round stand beside round openings of the same
    smallest radius. Only light off the axis inside the cube can be stopped at a notch it would
    have passed: sloping rays, or a beam that a dichroic's tilted plate has shifted sideways
    (0.5 % of a beam wider than the bore in the DFM1L/M, 0.01 % or less in the others).
    """
    if not any(isinstance(element, PlacedCubeSection) for element in state.elements):
        return state
    elements: list[AnyElement] = []
    for index, element in enumerate(state.elements):
        if isinstance(element, PlacedCubeSection):
            elements += _round_openings(element, state.medium_behind(index - 1))
        else:
            elements.append(element)
    return replace(state, elements=elements)


def _round_openings(section: PlacedCubeSection, medium_before: str) -> list[PlacedAperture]:
    """A section's openings as round apertures on the bench (``with_round_openings``).

    Inside the cube is air, so a medium in front of it (``medium_before``) ends at its front
    face and one behind it begins at its back face. Each then gets an aperture there too, too
    wide to stop a ray that the opening next to it passes at up to 45 degrees.
    """
    openings = [
        PlacedAperture(z=section.z + depth_mm, diameter_mm=2.0 * float(radii.min()))
        for depth_mm, radii in section_planes(section)
    ]

    def face(z_mm: float, opening: PlacedAperture | None, medium_after: str) -> PlacedAperture:
        if opening is None or opening.diameter_mm is None:  # a stretch with no opening of its own
            width_mm = load_part(section.part_number).bore_mm + 2.0 * section.thickness
        else:
            width_mm = opening.diameter_mm + 2.0 * abs(z_mm - opening.z)
        return PlacedAperture(z=z_mm, diameter_mm=width_mm, medium_after=medium_after)

    apertures = list(openings)
    if medium_before != "air":
        apertures.insert(0, face(section.z, openings[0] if openings else None, "air"))
    if section.has_exit_surface:
        apertures.append(
            face(section.back_z, openings[-1] if openings else None, section.medium_after)
        )
    return apertures


def cube_count(state: OpticalState) -> int:
    """How many cage cubes are on the bench."""
    return sum(instrument.kind == KIND_NAME for instrument in state.instruments.values())


# ------------------------------------------------------------------ the instrument


def _centre_depth_mm(part_number: str, entry_face: str) -> float:
    """How far the cube's centre is from its entry face (mm)."""
    extent = load_part(part_number).extent_mm
    outward = np.array(FACES[entry_face])
    axis = int(np.argmax(np.abs(outward)))
    return float(extent[axis, 1] if outward[axis] > 0 else -extent[axis, 0])


def _turn_deg(channel: Channel, rotation: np.ndarray) -> float:
    """The fold mirror's ``turn_deg``: the bench direction the light leaves the cube in."""
    leaving = rotation @ np.array(FACES[channel.exit_face], dtype=float)
    turn_deg = math.degrees(math.atan2(leaving[1], leaving[0])) % 360.0
    return 0.0 if turn_deg == 360.0 else turn_deg  # as a tiny negative angle rounds to


def _plate_tilts_deg(part_number: str, rotation: np.ndarray) -> tuple[float, float]:
    """The tilts (about x, about y; degrees) that lay a plate on the cube's optic's face."""
    normal = rotation @ load_part(part_number).holder_normal
    if normal[2] < 0:
        normal = -normal  # a plate's two faces are alike
    if abs(normal[1]) > abs(normal[0]):
        # Turning (0, 0, 1) about x by a gives (0, -sin a, cos a) (``plate_tilt.rotation_xy``).
        return -math.degrees(math.atan2(normal[1], normal[2])), 0.0
    return 0.0, math.degrees(math.atan2(normal[0], normal[2]))


def _section(
    part_number: str,
    channel: Channel,
    roll: int,
    from_mm: float,
    to_mm: float,
) -> PlacedCubeSection:
    return PlacedCubeSection(
        z=from_mm,
        part_number=part_number,
        entry_face=channel.entry_face,
        roll=roll,
        holder=channel.holder,
        turned=channel.turned,
        from_mm=from_mm,
        to_mm=to_mm,
    )


def build(inputs: Mapping[str, InstrumentInput]) -> list[AnyElement]:
    """The cube's elements, its entry face at z = 0: front section, optic (if any), back
    section (see the module docstring)."""
    part_number, entry_face = str(inputs["part"]), str(inputs["entry_face"])
    insert, roll = str(inputs["insert"]), ROLLS.index(str(inputs["roll"]))
    problem = orientation_problem(part_number, entry_face, insert)
    if problem:
        raise ValueError(problem)
    holder, turned = holder_and_turn(insert)
    channel = channel_of(part_number, entry_face, holder, turned)
    assert channel is not None  # ``orientation_problem`` found it
    part = load_part(part_number)
    rotation = bench_rotation(entry_face, roll)
    width_mm, length_mm, _thickness = part.optic_mm
    # The optic, at 45 degrees, must not clip inside the bore either: what is traced is at
    # least as large as the bore needs (the drawings show the optic's real size).
    width_mm = max(width_mm, part.bore_mm)
    length_mm = max(length_mm, part.bore_mm * math.sqrt(2.0))
    if turned:
        assert channel.turn_depth_mm is not None
        centre_mm = channel.turn_depth_mm
        mirror = PlacedMirror(
            z=centre_mm,
            incidence_deg=45.0,
            turn_deg=_turn_deg(channel, rotation),
            label="Dichroic" if insert == DICHROIC_REFLECTS else "",
        )
        if part.optic_mm[0] == part.optic_mm[1]:  # a round optic, as the C4W's clip holds
            mirror.shape, mirror.diameter_mm = MirrorShape.ROUND, length_mm
        else:
            mirror.shape, mirror.width_mm, mirror.length_mm = (
                MirrorShape.RECTANGLE,
                width_mm,
                length_mm,
            )
        return [
            _section(part_number, channel, roll, 0.0, centre_mm),
            mirror,
            _section(part_number, channel, roll, centre_mm, channel.length_mm),
        ]
    centre_mm = _centre_depth_mm(part_number, entry_face)
    if insert == NOTHING:
        return [
            _section(part_number, channel, roll, 0.0, centre_mm),
            _section(part_number, channel, roll, centre_mm, channel.length_mm),
        ]
    # windows imports the optic builder
    from raycrafter.core.windows import DICHROIC_COATING, make_window

    thickness_mm = float(inputs["dichroic_thickness_mm"])
    front_mm, back_mm = centre_mm - thickness_mm / 2.0, centre_mm + thickness_mm / 2.0
    plate = make_window(
        diameter_mm=length_mm,
        thickness_mm=thickness_mm,
        material=DICHROIC_GLASS,
        coating=DICHROIC_COATING.key,
        z=front_mm,
    )
    plate.label = "Dichroic"
    plate.tilt_x_deg, plate.tilt_y_deg = _plate_tilts_deg(part_number, rotation)
    back = _section(part_number, channel, roll, back_mm, channel.length_mm)
    return [_section(part_number, channel, roll, 0.0, front_mm), plate, back]


def clear_diameter_mm(inputs: Mapping[str, InstrumentInput]) -> float:
    """The widest round beam the cube passes on its axis (mm): twice its narrowest opening."""
    holder, turned = holder_and_turn(str(inputs["insert"]))
    channel = channel_of(str(inputs["part"]), str(inputs["entry_face"]), holder, turned)
    if channel is None:
        raise ValueError(
            orientation_problem(
                str(inputs["part"]), str(inputs["entry_face"]), str(inputs["insert"])
            )
        )
    return 2.0 * channel.narrowest_radius_mm()


# Where the light leaves a turning cube, by the fold's turn_deg (the side view is seen from -x).
_TURN_WORDS = {0: "+x", 90: "+y", 180: "-x", 270: "-y"}


def summary(inputs: Mapping[str, InstrumentInput]) -> str:
    """What the cube holds and where it sends the light, in a few words for its name tag and
    list row, e.g. "mirror, turns the light to +y" or "1 mm dichroic, light passes"."""
    insert = str(inputs["insert"])
    if insert == NOTHING:
        return "empty"
    if insert == DICHROIC_PASSES:
        return f"{float(inputs['dichroic_thickness_mm']):g} mm dichroic, light passes"
    optic_name = "mirror" if insert == MIRROR else "dichroic"
    holder, turned = holder_and_turn(insert)
    part_number, face = str(inputs["part"]), str(inputs["entry_face"])
    rotation = bench_rotation(face, ROLLS.index(str(inputs["roll"])))
    channel = channel_of(part_number, face, holder, turned)
    if channel is None:  # inputs that ``checked_inputs`` would refuse
        return optic_name
    turn = round(_turn_deg(channel, rotation)) % 360
    way = _TURN_WORDS.get(turn, f"{turn}\u00b0")
    return f"{optic_name}, turns the light to {way}"


def results(inputs: Mapping[str, InstrumentInput]) -> list[InstrumentResult]:
    """Its clear diameter and its length along the light."""
    holder, turned = holder_and_turn(str(inputs["insert"]))
    channel = channel_of(str(inputs["part"]), str(inputs["entry_face"]), holder, turned)
    if channel is None:
        return []
    return [
        InstrumentResult("clear_diameter_mm", "clear ⌀", clear_diameter_mm(inputs), "mm"),
        InstrumentResult("length_mm", "length", channel.length_mm, "mm"),
    ]


def assembly_name(inputs: Mapping[str, InstrumentInput]) -> str:
    """What a cube is called on the bench: its part number."""
    return str(inputs["part"])


def _kind() -> InstrumentKind:
    parts = part_numbers()
    return InstrumentKind(
        name=KIND_NAME,
        title="Cage cube",
        description=(
            "A vendor's cage cube the light passes through, turned so that the light enters one "
            "of its open faces; it holds a fold mirror, a dichroic that reflects or passes the "
            "light, or nothing. Its bores clip the light as the real cube's do."
        ),
        inputs=(
            InputSpec(
                "part",
                "Part",
                "DFM1/M" if "DFM1/M" in parts else parts[0],
                choices=parts,
                description="The cube's part number",
            ),
            InputSpec(
                "insert",
                "Holds",
                MIRROR,
                choices=INSERTS,
                choice_labels=INSERT_LABELS,
                description="What the cube holds at its centre",
            ),
            InputSpec(
                "entry_face",
                "Entry face",
                "-x",
                choices=tuple(FACES),
                description="The cube's face the light enters, in its own axes",
            ),
            InputSpec(
                "roll",
                "Roll",
                "90",  # the default cube turns the light up, in the side view's plane
                choices=ROLLS,
                choice_labels=("0°", "90°", "180°", "270°"),
                description="How far the cube is turned about the light's axis",
            ),
            InputSpec(
                "dichroic_thickness_mm",
                "Dichroic thickness",
                DEFAULT_DICHROIC_THICKNESS_MM,
                "mm",
                MIN_DICHROIC_THICKNESS_MM,
                MAX_DICHROIC_THICKNESS_MM,
                decimals=2,
                description="Thickness of the dichroic the light passes",
            ),
        ),
        build=build,
        results=results,
        assembly_name=assembly_name,
        in_instruments_menu=False,
        single_part=True,
        summary=summary,
    )


KIND = _kind()


def add_section_surfaces(
    optic: Optic, section: PlacedCubeSection, surface_index: int, gap_after_mm: float, medium: dict
) -> int:
    """Add a cube section's surfaces to the Optiland system being built (``optic_builder``),
    from ``surface_index`` on; return the index after them.

    A flat surface at the section's front (so that its first surface is where every element's
    is), then one at each opening plane, which blocks the rays outside the opening's outline.
    Inside the cube is air (no material is given); a medium behind it (``medium``, the keyword
    ``optic_builder`` gives every surface) begins at its back face, with a surface of its own
    there. ``PlacedCubeSection.surface_count`` counts them. A cube is never the stop.
    """
    planes = section_apertures(section)
    exit_surface = section.has_exit_surface
    depths = [0.0] + [depth_mm for depth_mm, _opening in planes]
    openings: list[BaseAperture | None] = [None] + [opening for _depth_mm, opening in planes]
    for plane_number, (depth_mm, opening) in enumerate(zip(depths, openings, strict=True)):
        if plane_number + 1 < len(depths):
            thickness = depths[plane_number + 1] - depth_mm
        else:
            thickness = section.thickness - depth_mm + (0.0 if exit_surface else gap_after_mm)
        optic.surfaces.add(
            index=surface_index,
            radius=np.inf,
            thickness=thickness,
            is_stop=False,
            **({} if opening is None else {"aperture": opening}),
        )
        surface_index += 1
    if exit_surface:
        optic.surfaces.add(
            index=surface_index, radius=np.inf, thickness=gap_after_mm, is_stop=False, **medium
        )
        surface_index += 1
    return surface_index
