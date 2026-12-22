"""What is drawn of a cage cube (#450): its cut on the bench, and its picture in the drawer.

**The cut on the bench.** The side view is the bench's y-z plane, the path unfolded at each
fold mirror. A cube is drawn cut through its centre by that plane: the metal around the light,
filled even-odd from the part's packaged cuts (``raycrafter.optomech``; a ring inside another
is a hole). With a fold, the side view shows the real cut only in front of the mirror's plane;
beyond it, the unfolded path sees the real cube reflected in that plane, so what is drawn there
is the cut through the plane the mirror reflects the y-z plane onto, reflected back. That plane
is again through the cube's centre and across one of its axes, as every fold is by 45 degrees
between faces. This is how the cube's openings were measured (unfolded), so the drawing and the
clipping agree.

**The picture in the drawer.** ``picture_faces`` turns the part's mesh to the bench and
projects it for a three-quarter view, seen from the side the side view is seen from (-x),
lit from above. The half of the cube nearer the viewer than the side view's plane is left
out, so that the cut face shows: the same cut as on the bench, seen in the cube.

This module has no Qt code.
"""

from __future__ import annotations

import functools
import math
from dataclasses import dataclass

import numpy as np
from scipy.spatial import ConvexHull

from raycrafter.core.cage_cubes import (
    DICHROIC_PASSES,
    MIRROR,
    NOTHING,
    bench_rotation,
    holder_and_turn,
)
from raycrafter.core.state import PlacedCubeSection
from raycrafter.optomech import EMPTY, FACES, OptomechPart, Shape, load_part

AXES = ("x", "y", "z")
# A ring with fewer points than this after clipping encloses nothing.
_RING_POINTS = 3
# The direction the picture is seen from (bench axes). The side view (z to the right, y up)
# looks along +x, from -x; the picture is seen from that side too, from above and a little
# from where the light comes, so that the light runs left to right as on the bench.
VIEW_FROM = np.array([-0.95, 0.55, -0.6])
LIGHT_FROM = np.array([0.35, 0.9, -0.45])  # the light on the picture: from above


# ------------------------------------------------------------------ placing the part


def centre_depth_mm(part: OptomechPart, entry_face: str) -> float:
    """How far the cube's centre (where its bores' axes cross) is from its entry face (mm)."""
    outward = np.array(FACES[entry_face])
    axis = int(np.argmax(np.abs(outward)))
    return float(part.extent_mm[axis, 1] if outward[axis] > 0 else -part.extent_mm[axis, 0])


def mirror_normal_on_bench(part: OptomechPart, rotation: np.ndarray) -> np.ndarray:
    """The unit normal of the optic's face in bench axes, pointing towards the light that
    meets it."""
    normal = rotation @ np.asarray(part.holder_normal, dtype=float)
    normal /= np.linalg.norm(normal)
    return normal if normal[2] < 0 else -normal  # the light arrives along +z


def _reflection(normal: np.ndarray) -> np.ndarray:
    """The reflection in the plane through the origin with this unit normal."""
    return np.eye(3) - 2.0 * np.outer(normal, normal)


def _shapes(part: OptomechPart, holds_optic: bool) -> list[Shape]:
    """The part's body, and the C4W's made-up clip when it holds an optic."""
    return [part.body] + ([part.clip] if holds_optic and part.clip is not None else [])


def _cut_points(shape: Shape, normal_in_part: np.ndarray) -> list[np.ndarray]:
    """The shape's cut across the part axis along ``normal_in_part``, as rings of points in
    part axes (n, 3), on the plane through the centre."""
    axis = int(np.argmax(np.abs(normal_in_part)))
    others = [index for index in range(3) if index != axis]
    rings = []
    for ring in shape.cuts[AXES[axis]]:
        points = np.zeros((len(ring), 3))
        points[:, others[0]] = ring[:, 0]
        points[:, others[1]] = ring[:, 1]
        rings.append(points)
    return rings


def _clipped(
    ring: np.ndarray, keep: np.ndarray, offset: float
) -> tuple[np.ndarray, np.ndarray] | None:
    """The part of a closed ring (n, 2) where ``keep @ point >= offset`` (one edge of
    Sutherland-Hodgman), and which of its points lie on the clipping line; None if too little
    is left. Rings filled even-odd stay so when each is clipped by the same half-plane."""
    kept, on_line = [], []
    count = len(ring)
    for index in range(count):
        here, after = ring[index], ring[(index + 1) % count]
        here_in = keep @ here >= offset
        after_in = keep @ after >= offset
        if here_in:
            kept.append(here)
            on_line.append(False)
        if here_in != after_in:
            fraction = (offset - keep @ here) / (keep @ (after - here))
            kept.append(here + fraction * (after - here))
            on_line.append(True)
    if len(kept) < _RING_POINTS:
        return None
    return np.array(kept), np.array(on_line)


MIN_EDGE_MM = 0.3  # shorter inked edges are left out
MIN_RING_AREA_MM2 = 0.05  # smaller pieces of a cut are left out


def _outline(ring: np.ndarray, on_line: np.ndarray) -> list[np.ndarray]:
    """A closed ring's edges as polylines, leaving out each edge along the clipping line (both
    its ends on it): the metal is not cut there, only the drawing is."""
    count = len(ring)
    drawn = [not (on_line[index] and on_line[(index + 1) % count]) for index in range(count)]
    if all(drawn):
        return [np.vstack([ring, ring[:1]])]
    start = drawn.index(False) + 1  # begin just after an edge that is left out
    lines: list[np.ndarray] = []
    current: list[np.ndarray] = []
    for step in range(count):
        index = (start + step) % count
        if drawn[index]:
            if not current:
                current.append(ring[index])
            current.append(ring[(index + 1) % count])
        elif current:
            lines.append(np.array(current))
            current = []
    if current:
        lines.append(np.array(current))
    # A stub between two clipped edges (at a corner the clipping line meets) would show as a dot.
    return [line for line in lines if _length_mm(line) >= MIN_EDGE_MM]


def _area_mm2(ring: np.ndarray) -> float:
    """A closed ring's area (the shoelace formula)."""
    z, y = ring[:, 0], ring[:, 1]
    return 0.5 * abs(float(np.dot(z, np.roll(y, -1)) - np.dot(y, np.roll(z, -1))))


def _length_mm(line: np.ndarray) -> float:
    return float(np.linalg.norm(np.diff(line, axis=0), axis=1).sum())


@dataclass(frozen=True)
class CubeCut:
    """A cube's cut as drawn: ``rings`` (closed, (n, 2) of (z, y) in mm) enclose the metal,
    filled even-odd; ``edges`` (polylines) are its outline, without the lines where the
    unfolded drawing meets at the optic's plane."""

    rings: tuple[np.ndarray, ...]
    edges: tuple[np.ndarray, ...]

    def footprint(self) -> np.ndarray:
        """The cube's base as a closed outline (n, 2) of (z, y) in mm: the convex hull of the
        whole cut. It follows the cube's real outside, rounded corners included, and is drawn as
        a light fill under the cut, so that the pieces read as one cube."""
        points = np.vstack(self.rings)
        hull = points[ConvexHull(points).vertices]  # counter-clockwise
        return np.vstack([hull, hull[:1]])

    def moved(self, dz_mm: float) -> CubeCut:
        """The same cut moved along z by ``dz_mm``."""
        shift = np.array([dz_mm, 0.0])
        return CubeCut(
            tuple(ring + shift for ring in self.rings),
            tuple(edge + shift for edge in self.edges),
        )


@functools.cache
def _cut_mm(
    part_number: str, entry_face: str, roll: int, insert: str, unfolded: bool = True
) -> CubeCut:
    """The cube's drawn cut in path coordinates (z from the entry face, y), mm; cached. With
    ``unfolded`` False, the real cut through the side view's plane, whole, for a view that
    draws the path folded."""
    part = load_part(part_number)
    holder, turned = holder_and_turn(insert)
    rotation = bench_rotation(entry_face, roll)
    shapes = _shapes(part, holder != "empty")
    across_view = np.array([1.0, 0.0, 0.0])  # the side view's plane is across bench x
    if not turned or not unfolded:
        pieces = [(np.eye(3), None)]
    else:
        normal = mirror_normal_on_bench(part, rotation)
        # In front: the real cut, kept where the light has not met the mirror. Beyond: the
        # cut through the reflected plane, reflected into line with the unfolded path.
        pieces = [(np.eye(3), normal), (_reflection(normal), -normal)]
    depth = centre_depth_mm(part, entry_face)
    rings: list[np.ndarray] = []
    edges: list[np.ndarray] = []
    for unfold, keep_towards in pieces:
        plane_normal = rotation.T @ unfold @ across_view  # across a part axis
        for shape in shapes:
            for points in _cut_points(shape, plane_normal):
                on_path = (unfold @ rotation @ points.T).T  # x is 0: the side view's plane
                flat = np.column_stack([on_path[:, 2] + depth, on_path[:, 1]])  # (z, y)
                on_line = np.zeros(len(flat), dtype=bool)
                if keep_towards is not None:
                    keep = np.array([keep_towards[2], keep_towards[1]])
                    clipped = _clipped(flat, keep, keep @ np.array([depth, 0.0]))
                    if clipped is None:
                        continue
                    flat, on_line = clipped
                if _area_mm2(flat) < MIN_RING_AREA_MM2:
                    continue  # a sliver where the clipping line grazes a corner: a dot
                rings.append(flat)
                edges.extend(_outline(flat, on_line))
    return CubeCut(tuple(rings), tuple(edges))


def cut_on_bench_mm(
    part_number: str, entry_face: str, roll: int, insert: str, entry_z_mm: float
) -> CubeCut:
    """The cube's cut through its centre as the side view draws it, with its entry face at
    ``entry_z_mm`` (see the module docstring)."""
    return _cut_mm(part_number, entry_face, roll, insert).moved(entry_z_mm)


def folded_section_cut(section: PlacedCubeSection) -> CubeCut | None:
    """The real cut through a cube (not unfolded at its mirror), on its entry leg's path
    coordinates, for the folded side view; on the front section only, as ``section_cut``."""
    if section.from_mm != 0.0:
        return None
    cut = _cut_mm(section.part_number, section.entry_face, section.roll, _insert_of(section), False)
    return cut.moved(section.z)


def section_cut(section: PlacedCubeSection) -> CubeCut | None:
    """What a cube's section draws: the whole cube's cut for its front section (the one at the
    entry face), nothing (None) for the back one, so that the cube is drawn once."""
    if section.from_mm > 0.0:
        return None
    return cut_on_bench_mm(
        section.part_number, section.entry_face, section.roll, _insert_of(section), section.z
    )


def _insert_of(section: PlacedCubeSection) -> str:
    """An insert that gives the section's holder and turn (the metal is the same for both
    dichroics and the mirror)."""
    if section.holder == EMPTY:
        return NOTHING
    return MIRROR if section.turned else DICHROIC_PASSES


# ------------------------------------------------------------------ the drawer's picture


@dataclass(frozen=True)
class PictureFace:
    """One piece of the picture, projected: a triangle of the surface, the cut face, or an
    inked edge (``is_edge``: its two ends). ``corners`` (n, 2) are on the page (x right, y up,
    mm); ``brightness`` (0 to 1) is how brightly a triangle is lit."""

    corners: np.ndarray
    brightness: float
    is_cut: bool = False
    is_clip: bool = False
    is_edge: bool = False


# A crease is inked where the faces either side of an edge turn by more than this.
CREASE_DEG = 35.0


@functools.cache
def _creases(part_number: str, is_clip: bool) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The mesh's edges: (k, 2) vertex indices, (k, 2) the triangles either side (-1 where an
    edge has only one, a border), and (k,) the cosine of the turn between those triangles (1
    for a border). Which are inked depends on the view (``_inked_edges``)."""
    part = load_part(part_number)
    shape = part.clip if is_clip else part.body
    assert shape is not None
    triangles = shape.triangles
    vertices = shape.vertices_mm
    normals = np.cross(
        vertices[triangles[:, 1]] - vertices[triangles[:, 0]],
        vertices[triangles[:, 2]] - vertices[triangles[:, 0]],
    )
    normals /= np.maximum(np.linalg.norm(normals, axis=1), 1e-12)[:, None]
    edges = np.concatenate([triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]]])
    owners = np.tile(np.arange(len(triangles)), 3)
    edges = np.sort(edges, axis=1)
    order = np.lexsort((edges[:, 1], edges[:, 0]))
    edges, owners = edges[order], owners[order]
    same_as_next = np.all(edges[1:] == edges[:-1], axis=1)
    pairs, sides = [], []
    index = 0
    while index < len(edges):
        if index + 1 < len(edges) and same_as_next[index]:
            first, second = owners[index], owners[index + 1]
            pairs.append(edges[index])
            sides.append((first, second))
            index += 2
        else:
            pairs.append(edges[index])
            sides.append((owners[index], -1))
            index += 1
    pairs_array, sides_array = np.array(pairs), np.array(sides)
    paired = sides_array[:, 1] >= 0
    turn = np.ones(len(pairs_array))
    turn[paired] = np.einsum(
        "ij,ij->i", normals[sides_array[paired, 0]], normals[sides_array[paired, 1]]
    )
    return pairs_array, sides_array, turn


def _inked_edges(
    part_number: str, is_clip: bool, rotation: np.ndarray, towards: np.ndarray
) -> list[np.ndarray]:
    """The edges to ink in this view, in bench axes (each (2, 3)): creases and borders with a
    face towards the viewer, and silhouettes (one face towards, one away), behind the cut."""
    part = load_part(part_number)
    shape = part.clip if is_clip else part.body
    assert shape is not None
    pairs, sides, turn = _creases(part_number, is_clip)
    vertices = (rotation @ shape.vertices_mm.T).T
    corners = vertices[shape.triangles]
    normals = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    facing = normals @ towards > 0.0
    kept_triangle = corners[:, :, 0].min(axis=1) >= 0.0
    first_facing = facing[sides[:, 0]] & kept_triangle[sides[:, 0]]
    second = np.where(sides[:, 1] >= 0, sides[:, 1], 0)
    second_facing = (sides[:, 1] >= 0) & facing[second] & kept_triangle[second]
    crease = turn < math.cos(math.radians(CREASE_DEG))
    silhouette = first_facing != second_facing
    shown = (crease & (first_facing | second_facing)) | silhouette
    ends = vertices[pairs[shown]]
    return [pair for pair in ends if pair[:, 0].min() >= 0.0]


def _view_axes() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The page's right, up and towards-the-viewer directions, in bench axes."""
    towards = VIEW_FROM / np.linalg.norm(VIEW_FROM)
    right = np.cross(np.array([0.0, 1.0, 0.0]), towards)
    right /= np.linalg.norm(right)
    up = np.cross(towards, right)
    return right, up, towards


def project_mm(points: np.ndarray) -> np.ndarray:
    """Bench points (n, 3) on the picture's page (n, 2), mm."""
    right, up, _towards = _view_axes()
    return np.column_stack([points @ right, points @ up])


@functools.cache
def picture_faces(
    part_number: str, entry_face: str, roll: int, insert: str
) -> tuple[PictureFace, ...]:
    """The cube turned onto the bench (its centre at the origin) and cut by the side view's
    plane, as faces to paint from the back to the front (painter's order).

    The metal in front of the plane (bench x < 0, towards the viewer) is left out; the cut
    face is added from the part's own cut, so the picture shows the cut the bench draws (in
    front of any fold; beyond it the bench draws the unfolded view, ``cut_on_bench_mm``).
    """
    part = load_part(part_number)
    holder, _turned = holder_and_turn(insert)
    rotation = bench_rotation(entry_face, roll)
    light = LIGHT_FROM / np.linalg.norm(LIGHT_FROM)
    _right, _up, towards = _view_axes()
    faces: list[tuple[float, PictureFace]] = []
    for shape, is_clip in [(part.body, False)] + (
        [(part.clip, True)] if holder != "empty" and part.clip is not None else []
    ):
        vertices = (rotation @ shape.vertices_mm.T).T
        corners = triangles_behind_cut(vertices[shape.triangles])  # (m, 3, 3)
        normals = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
        lengths = np.linalg.norm(normals, axis=1)
        usable = lengths > 0
        corners, normals = corners[usable], normals[usable] / lengths[usable, None]
        # The vendors' STEP files leave faces out (threads, a mirror seat's slot), so the solid
        # is open there. A back face seen through such a gap is the metal's inside, not the
        # paper: it is painted first, under everything, and lit as seen from inside (its normal
        # turned). Where the solid is closed a front face covers it.
        facing = normals @ towards > 0.0
        normals = np.where(facing[:, None], normals, -normals)
        brightness = 0.35 + 0.65 * np.clip(normals @ light, 0.0, 1.0)
        depth = corners.mean(axis=1) @ towards - np.where(facing, 0.0, 1e4)
        page = project_mm(corners.reshape(-1, 3)).reshape(-1, 3, 2)
        for index in range(len(corners)):
            faces.append(
                (
                    float(depth[index]),
                    PictureFace(page[index], float(brightness[index]), False, is_clip),
                )
            )
        for ends in _inked_edges(part_number, is_clip, rotation, towards):
            # A hair in front of the faces it borders, so that they do not cover it.
            depth_of_edge = float(ends.mean(axis=0) @ towards) + 0.05
            faces.append((depth_of_edge, PictureFace(project_mm(ends), 0.0, False, is_clip, True)))
        across = rotation.T @ np.array([1.0, 0.0, 0.0])
        for points in _cut_points(shape, across):
            on_bench = (rotation @ points.T).T
            depth_of_cut = float(on_bench.mean(axis=0) @ towards) + 1e3  # in front of the rest
            faces.append((depth_of_cut, PictureFace(project_mm(on_bench), 1.0, True, is_clip)))
    faces.sort(key=lambda item: item[0])
    return tuple(face for _depth, face in faces)


def triangles_behind_cut(corners: np.ndarray) -> np.ndarray:
    """The parts of triangles (m, 3, 3) behind the side view's plane (x >= 0), as triangles.

    A triangle across the plane is clipped there, not dropped: the mesh's flat walls are a few
    long triangles, and dropping those leaves wedge-shaped holes at rounded corners. Winding
    (so the outward normal) is kept.
    """
    behind = corners[:, :, 0] >= 0.0
    count = behind.sum(axis=1)
    pieces = [corners[count == 3]]
    for triangle in corners[(count == 1) | (count == 2)]:
        polygon = behind_cut(triangle, minimum_points=3)
        if polygon is not None:
            # A convex polygon of 3 or 4 points: a fan of triangles.
            pieces.append(
                np.array(
                    [[polygon[0], polygon[k], polygon[k + 1]] for k in range(1, len(polygon) - 1)]
                )
            )
    return np.concatenate(pieces)


def light_path_mm(part_number: str, entry_face: str, roll: int, insert: str) -> np.ndarray:
    """The light's path through the turned cube, in bench axes with the centre at the origin:
    from in front of the entry face to the centre, then out, straight on or as the optic turns
    it (3, 3)."""
    part = load_part(part_number)
    reach = 1.5 * centre_depth_mm(part, entry_face)
    _holder, turned = holder_and_turn(insert)
    leaving = np.array([0.0, 0.0, 1.0])
    if turned:
        normal = mirror_normal_on_bench(part, bench_rotation(entry_face, roll))
        leaving = _reflection(normal) @ leaving
    return np.array([[0.0, 0.0, -reach], [0.0, 0.0, 0.0], reach * leaving])


def optic_corners_mm(part_number: str, entry_face: str, roll: int) -> np.ndarray:
    """The four corners (4, 3) of the cube's optic, in bench axes with the centre at the
    origin: its width across the turn, its length along the 45-degree slope."""
    part = load_part(part_number)
    rotation = bench_rotation(entry_face, roll)
    normal = np.asarray(part.holder_normal, dtype=float)
    normal /= np.linalg.norm(normal)
    across = np.zeros(3)
    across[int(np.argmin(np.abs(normal)))] = 1.0  # the part axis the slope does not turn
    along = np.cross(normal, across)
    width_mm, length_mm, _thickness = part.optic_mm
    corners = [
        0.5 * (side * width_mm * across + end * length_mm * along)
        for side, end in ((-1, -1), (1, -1), (1, 1), (-1, 1))
    ]
    return (rotation @ np.array(corners).T).T


def behind_cut(polygon: np.ndarray, minimum_points: int = _RING_POINTS) -> np.ndarray | None:
    """The part of a flat polygon (n, 3), in bench axes about the cube's centre, behind the
    side view's plane as the picture sees it (x >= 0); None if it has fewer than
    ``minimum_points`` points left (by default, too few to enclose anything)."""
    kept = []
    count = len(polygon)
    for index in range(count):
        here, after = polygon[index], polygon[(index + 1) % count]
        if here[0] >= 0.0:
            kept.append(here)
        if (here[0] >= 0.0) != (after[0] >= 0.0):
            fraction = here[0] / (here[0] - after[0])
            kept.append(here + fraction * (after - here))
    return np.array(kept) if len(kept) >= minimum_points else None


def optic_in_view_mm(part_number: str, entry_face: str, roll: int) -> np.ndarray | None:
    """Where the side view's plane (x = 0) cuts the cube's optic: the ends (2, 2) of that line
    as (z, y) about the cube's centre, mm; None if the plane misses it."""
    corners = optic_corners_mm(part_number, entry_face, roll)
    points = []
    for index in range(4):
        here, after = corners[index], corners[(index + 1) % 4]
        if abs(here[0]) < 1e-9 and abs(after[0]) < 1e-9:
            points += [here, after]  # an edge in the plane
        elif (here[0] >= 0.0) != (after[0] >= 0.0):
            fraction = here[0] / (here[0] - after[0])
            points.append(here + fraction * (after - here))
    if len(points) < 2:
        return None
    points_array = np.array(points)
    # The two points furthest apart: the plane meets the rectangle's outline twice.
    ends = max(
        ((a, b) for a in range(len(points)) for b in range(a + 1, len(points))),
        key=lambda pair: np.linalg.norm(points_array[pair[0]] - points_array[pair[1]]),
    )
    return np.array([[points_array[i][2], points_array[i][1]] for i in ends])


@functools.cache
def picture_bounds_mm(
    part_number: str, entry_face: str, roll: int
) -> tuple[np.ndarray, np.ndarray]:
    """The lowest and highest page coordinates (x, y; mm) of the whole turned cube in the
    picture, so that it fits whatever is cut away."""
    part = load_part(part_number)
    vertices = (bench_rotation(entry_face, roll) @ part.body.vertices_mm.T).T
    page = project_mm(vertices)
    return page.min(axis=0), page.max(axis=0)


SHARP_EDGE_DEG = 60.0  # the 3D views ink an edge whose faces turn by more than this


@functools.cache
def edge_polylines_mm(part_number: str) -> tuple[np.ndarray, ...]:
    """The body's sharp edges and borders (in the part's axes, mm), chained into polylines,
    for the 3D views: a few hundred lines rather than thousands of segments."""
    pairs, _sides, turn = _creases(part_number, False)
    shown = pairs[turn < math.cos(math.radians(SHARP_EDGE_DEG))]
    neighbours: dict[int, list[int]] = {}
    for first, second in shown:
        neighbours.setdefault(int(first), []).append(int(second))
        neighbours.setdefault(int(second), []).append(int(first))
    used: set[tuple[int, int]] = set()
    vertices = load_part(part_number).body.vertices_mm
    lines = []
    # Start at the ends of open chains first, then go round the closed loops left.
    starts = sorted(neighbours, key=lambda vertex: len(neighbours[vertex]) == 2)
    for start in starts:
        for following in neighbours[start]:
            if (min(start, following), max(start, following)) in used:
                continue
            chain = [start]
            here, there = start, following
            while (min(here, there), max(here, there)) not in used:
                used.add((min(here, there), max(here, there)))
                chain.append(there)
                onward = [vertex for vertex in neighbours[there] if vertex != here]
                if len(neighbours[there]) != 2 or not onward:
                    break  # a branch or an end: the chain stops here
                here, there = there, onward[0]
            lines.append(vertices[chain])
    return tuple(lines)


def half_size_mm(part_number: str) -> float:
    """Half the cube's largest size (mm): how much room its picture needs about its centre."""
    extent = load_part(part_number).extent_mm
    return float(np.abs(extent).max()) * math.sqrt(3.0)


def placed_body(
    section: PlacedCubeSection,
) -> tuple[np.ndarray, np.ndarray, tuple[np.ndarray, ...]]:
    """The cube's whole body for a 3D view (#450), in the path coordinates of the leg its light
    enters on: its mesh's vertices (mm) and triangles, and its sharp edges as lines
    (``edge_polylines_mm``)."""
    part = load_part(section.part_number)
    rotation = bench_rotation(section.entry_face, section.roll)
    centre = np.array([0.0, 0.0, section.z + centre_depth_mm(part, section.entry_face)])

    def placed(points: np.ndarray) -> np.ndarray:
        return points @ rotation.T + centre

    edges = tuple(placed(line) for line in edge_polylines_mm(section.part_number))
    return placed(part.body.vertices_mm), part.body.triangles, edges
