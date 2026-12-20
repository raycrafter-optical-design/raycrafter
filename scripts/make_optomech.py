"""Make the packaged optomechanical parts (#450) from the vendors' STEP files.

Each part (a Thorlabs cage cube) becomes one gzipped JSON file in
``raycrafter/optomech/data``, read by ``raycrafter.optomech``. RayCrafter never reads STEP at
run time and does not ship the vendors' files: this script takes from them what it needs.

- the part's centre: where its bores' axes cross, which becomes the origin;
- its body's extent along each axis from there;
- a triangle mesh, for the 3D picture;
- the cuts through the centre in the three axis planes, for the 2D drawings;
- the open channel the light can use from each face: straight through, or turned by the
  45-degree mirror or dichroic. The channel is the opening's outline (a radius at each of
  ``ANGLE_COUNT`` angles about the light's axis) at depths along the path, found by casting
  rays outwards from the axis. A folded path is measured unfolded: the half of the part beyond
  the mirror is mirrored back, as the bench traces folds unfolded.

A part with no holder of its own (the C4W) gets a made-up clip, built here, that holds a
25.4 mm optic at 45 degrees. Its mesh, cuts and channels are kept apart from the part's, so
the window can show it only when the cube holds an optic.

The STEP files leave out the faces of threads, so they are not closed solids. A ray cast
across a missing face finds the next face behind it, so the opening there reads too wide.
That never matters for clipping: the opening a ray meets just before or after is narrower.
A ray that meets a face from inside the metal has crossed such a gap: the radius there is
taken from the nearest depth (``_fill_unknown``). The cuts are drawn from the channels, not by
cutting the faces (``drawn_cut``). Run it again when a part is added:

    uv run python scripts/make_optomech.py path/to/folder/of/step/files

Add ``--check FOLDER`` to also draw each part's cuts and channels, to check by eye. The
script needs the CAD extra (OCP), like the STEP export; it is the one place outside
``raycrafter.core.step_kernel`` that imports OCP, because it never runs inside RayCrafter.
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
from dataclasses import dataclass
from pathlib import Path

import contourpy
import numpy as np
from OCP.BRep import BRep_Builder, BRep_Tool
from OCP.BRepAdaptor import BRepAdaptor_Surface
from OCP.BRepAlgoAPI import BRepAlgoAPI_Cut
from OCP.BRepBuilderAPI import BRepBuilderAPI_Transform
from OCP.BRepGProp import BRepGProp
from OCP.BRepMesh import BRepMesh_IncrementalMesh
from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox, BRepPrimAPI_MakeCylinder
from OCP.GeomAbs import GeomAbs_Cylinder, GeomAbs_Plane
from OCP.gp import gp_Ax1, gp_Ax2, gp_Dir, gp_Lin, gp_Pnt, gp_Trsf, gp_Vec
from OCP.GProp import GProp_GProps
from OCP.IFSelect import IFSelect_RetDone
from OCP.IntCurvesFace import IntCurvesFace_ShapeIntersector
from OCP.IntCurveSurface import IntCurveSurface_TransitionOnCurve
from OCP.Message import Message, Message_Gravity
from OCP.STEPControl import STEPControl_Reader
from OCP.TopAbs import TopAbs_FACE, TopAbs_REVERSED
from OCP.TopExp import TopExp_Explorer
from OCP.TopLoc import TopLoc_Location
from OCP.TopoDS import TopoDS, TopoDS_Compound, TopoDS_Shape
from scipy import ndimage

from raycrafter.optomech import EMPTY, FACES, OPTIC, transverse_axes

OUTPUT_FOLDER = Path(__file__).parents[1] / "raycrafter" / "optomech" / "data"

# Angles about the light's axis at which the opening's radius is measured (every 3.75 degrees).
ANGLE_COUNT = 96
# Step between the depths at which the opening is measured along the path (mm).
DEPTH_STEP_MM = 0.2
# Two openings that differ by less than this at every angle are the same opening (mm).
SAME_OPENING_MM = 0.02
# A path is offered only if a beam this wide gets through it on the axis (mm).
SMALLEST_USEFUL_RADIUS_MM = 2.0
# Mesh fineness: the largest distance of the mesh from the true surface (mm), and angle (rad).
MESH_DEFLECTION_MM = 0.08
MESH_ANGLE_RAD = 0.3
# The cuts are worked out on a grid this fine, and their outlines simplified to this (mm).
CUT_STEP_MM = 0.05
CUT_TOLERANCE_MM = 0.02
# Gaps in the metal seen from outside narrower than this are seams between faces (mm).
SEAM_MM = 0.6

# The seat of a part's own holder (``holder_normal``): at least this large (mm2), this near
# the centre (mm).
SEAT_AREA_MM2 = 20.0
SEAT_REACH_MM = 1.0

# The made-up clip of a C4W (see the module docstring): a plate on the diagonal, behind the
# optic's front face, with a round hole a little smaller than the optic.
CLIP_HOLE_DIAMETER_MM = 22.9
CLIP_THICKNESS_MM = 2.0
CLIP_WIDTH_MM = 30.0
CLIP_LENGTH_MM = 40.0


@dataclass(frozen=True)
class PartSource:
    """What the script needs to know about a part beyond its STEP file."""

    part_number: str
    step_file: str
    cage: str
    holder: str  # "frame": the part holds its optic itself; "clip": the made-up clip
    # The largest rectangular optic the holder takes, (width, length, thickness) in mm, for
    # drawing it (the bore, not the optic, clips the light). The C4W's is the clip's round one.
    optic_mm: tuple[float, float, float]
    # The diameter of the internal bore, which limits the light (Rob, 261220): measured from
    # the STEP file, the narrowest round opening of the body's ports.
    bore_mm: float
    # The STEP file of an insert that holds the optic, if the part's own file has none. It
    # shares the part's axes: it is only moved so that its bores line up with the part's.
    insert_file: str | None = None


PARTS = [
    PartSource("C4W", "C4W-Step.step", "30 mm cage", "clip", (25.4, 25.4, 1.0), 26.28),
    PartSource(
        "DFM05R1",
        "DFM05R1-Step.step",
        "16 mm cage",
        "frame",
        (12.5, 17.6, 1.0),
        11.42,
        "DFM05T1-Step.step",
    ),
    PartSource("DFM1/M", "DFM1_M-Step.step", "30 mm cage", "frame", (25.0, 36.0, 1.0), 22.92),
    PartSource("DFM1L/M", "DFM1L_M-Step.step", "30 mm cage", "frame", (25.0, 36.0, 1.0), 22.92),
    PartSource("DFM2", "DFM2-Step.step", "60 mm cage", "frame", (50.8, 72.0, 1.0), 48.24),
    PartSource("DFM32R1/M", "DFM32R1_M-Step.step", "30 mm cage", "frame", (32.0, 44.0, 1.0), 29.2),
]


def faces_of(shape: TopoDS_Shape):
    """Each face of a shape."""
    explorer = TopExp_Explorer(shape, TopAbs_FACE)
    while explorer.More():
        yield TopoDS.Face(explorer.Current())
        explorer.Next()


def read_step(path: Path) -> TopoDS_Shape:
    """The whole shape in a STEP file."""
    reader = STEPControl_Reader()
    if reader.ReadFile(str(path)) != IFSelect_RetDone:
        raise ValueError(f"Cannot read {path}")
    reader.TransferRoots()
    return reader.OneShape()


def moved(shape: TopoDS_Shape, offset: np.ndarray) -> TopoDS_Shape:
    """The shape moved by ``offset`` (mm)."""
    transform = gp_Trsf()
    transform.SetTranslation(gp_Vec(*map(float, offset)))
    return BRepBuilderAPI_Transform(shape, transform, True).Shape()


def compound(*shapes: TopoDS_Shape) -> TopoDS_Shape:
    """The shapes together as one."""
    builder = BRep_Builder()
    together = TopoDS_Compound()
    builder.MakeCompound(together)
    for shape in shapes:
        builder.Add(together, shape)
    return together


def bore_centre(shape: TopoDS_Shape) -> np.ndarray:
    """Where the axes of the part's large bores cross.

    Each large cylindrical face along x or z gives a line; the centre is the median, weighted
    by area, of where those lines run (y and z from the x bores, x and y from the z bores).
    """
    across = {0: ([], []), 1: ([], []), 2: ([], [])}  # coordinate: (values, weights)
    for face in faces_of(shape):
        surface = BRepAdaptor_Surface(face)
        if surface.GetType() != GeomAbs_Cylinder or surface.Cylinder().Radius() < 4.5:
            continue
        axis = surface.Cylinder().Axis()
        direction = np.array([axis.Direction().X(), axis.Direction().Y(), axis.Direction().Z()])
        along = int(np.argmax(np.abs(direction)))
        if along == 1 or abs(direction[along]) < 0.999:
            continue
        location = axis.Location()
        point = np.array([location.X(), location.Y(), location.Z()])
        properties = GProp_GProps()
        BRepGProp.SurfaceProperties_s(face, properties)
        for coordinate in range(3):
            if coordinate != along:
                across[coordinate][0].append(point[coordinate])
                across[coordinate][1].append(properties.Mass())
    centre = np.zeros(3)
    for coordinate, (values, weights) in across.items():
        order = np.argsort(values)
        cumulative = np.cumsum(np.asarray(weights)[order])
        centre[coordinate] = np.asarray(values)[order][
            np.searchsorted(cumulative, cumulative[-1] / 2)
        ]
    return centre


def holder_normal(shape: TopoDS_Shape) -> np.ndarray:
    """The normal of the part's own 45-degree seat for its optic: of the flat faces at 45
    degrees between x and z, larger than ``SEAT_AREA_MM2`` and within ``SEAT_REACH_MM`` of
    the centre, the nearest to the centre (the largest of those as near).

    It points out of the holder, towards the optic, and the light the optic reflects comes
    from the holder's side (through the holder's opening). The optic's face itself is taken
    to pass through the centre, wherever the seat is: only then is the turned beam centred
    in the exit bore, as the cube is designed.
    """
    best_key, best_normal = None, None
    for face in faces_of(shape):
        surface = BRepAdaptor_Surface(face)
        if surface.GetType() != GeomAbs_Plane:
            continue
        plane = surface.Plane()
        # The face's outward normal: out of the holder, towards the optic it holds.
        outward = -1.0 if face.Orientation() == TopAbs_REVERSED else 1.0
        normal = outward * np.array(
            [plane.Axis().Direction().X(), 0.0, plane.Axis().Direction().Z()]
        )
        if abs(plane.Axis().Direction().Y()) > 1e-3 or abs(abs(normal[0]) - abs(normal[2])) > 1e-3:
            continue
        location = plane.Location()
        distance = abs(normal @ np.array([location.X(), location.Y(), location.Z()]))
        properties = GProp_GProps()
        BRepGProp.SurfaceProperties_s(face, properties)
        if distance > SEAT_REACH_MM or properties.Mass() < SEAT_AREA_MM2:
            continue
        key = (round(distance, 2), -properties.Mass())
        if best_key is None or key < best_key:
            best_key, best_normal = key, normal
    if best_normal is None:
        raise ValueError("No 45-degree seat through the centre")
    return best_normal / np.linalg.norm(best_normal)


def made_up_clip() -> TopoDS_Shape:
    """A C4W's clip: a plate with a round hole whose face is the plane through the centre with
    normal (1, 0, 1)/sqrt(2), lying on that plane's negative side.

    As in the DFM cubes' own holders, the optic lies against the plate's face, beyond it, and
    the light it reflects comes through the hole (``holder_normal``).
    """
    half_width, half_length = CLIP_WIDTH_MM / 2, CLIP_LENGTH_MM / 2
    # Built flat (front face z = 0, behind it z < 0), then turned onto the diagonal.
    plate = BRepPrimAPI_MakeBox(
        gp_Pnt(-half_length, -half_width, -CLIP_THICKNESS_MM),
        gp_Pnt(half_length, half_width, 0.0),
    ).Shape()
    hole = BRepPrimAPI_MakeCylinder(
        gp_Ax2(gp_Pnt(0, 0, -CLIP_THICKNESS_MM - 1), gp_Dir(0, 0, 1)),
        CLIP_HOLE_DIAMETER_MM / 2,
        CLIP_THICKNESS_MM + 2,
    ).Shape()
    clip = BRepAlgoAPI_Cut(plate, hole).Shape()
    # Turn the plate's normal (0, 0, 1) to (1, 0, 1)/sqrt(2): 45 degrees about y.
    turn = gp_Trsf()
    turn.SetRotation(gp_Ax1(gp_Pnt(0, 0, 0), gp_Dir(0, 1, 0)), math.radians(45))
    return BRepBuilderAPI_Transform(clip, turn, True).Shape()


def mesh(shape: TopoDS_Shape) -> tuple[np.ndarray, np.ndarray]:
    """The shape's triangles: vertices (n, 3) in mm and triangles (m, 3), outward facing,
    with the vertices shared between faces merged."""
    BRepMesh_IncrementalMesh(shape, MESH_DEFLECTION_MM, False, MESH_ANGLE_RAD, True)
    vertices, triangles, offset = [], [], 0
    for face in faces_of(shape):
        location = TopLoc_Location()
        triangulation = BRep_Tool.Triangulation_s(face, location)
        if triangulation is None:
            continue
        transform = location.Transformation()
        for index in range(1, triangulation.NbNodes() + 1):
            point = triangulation.Node(index).Transformed(transform)
            vertices.append((point.X(), point.Y(), point.Z()))
        reversed_face = face.Orientation() == TopAbs_REVERSED
        for index in range(1, triangulation.NbTriangles() + 1):
            a, b, c = triangulation.Triangle(index).Get()
            corners = (a, c, b) if reversed_face else (a, b, c)
            triangles.append([offset + corner - 1 for corner in corners])
        offset += triangulation.NbNodes()
    vertices = np.round(np.array(vertices), 3)
    unique, inverse = np.unique(vertices, axis=0, return_inverse=True)
    triangles = inverse.reshape(-1)[np.array(triangles)]
    keep = (
        (triangles[:, 0] != triangles[:, 1])
        & (triangles[:, 1] != triangles[:, 2])
        & (triangles[:, 0] != triangles[:, 2])
    )
    return unique, triangles[keep]


class ChannelCaster:
    """Finds the opening the light meets at each depth along a path through a part."""

    def __init__(self, shape: TopoDS_Shape, extent: np.ndarray) -> None:
        self.intersector = IntCurvesFace_ShapeIntersector()
        self.intersector.Load(shape, 1e-4)
        self.extent = extent  # (3, 2): the body's low and high end along each axis
        self.cap_mm = float(np.max(np.abs(extent)))

    def first_hit(self, start: np.ndarray, direction: np.ndarray, length: float) -> float:
        """How far along the line, up to ``length``, the first face is (``math.inf`` if none).

        NaN if the line meets that face from inside the metal: it began inside, because it
        crossed a face the STEP file leaves out (a thread's).
        """
        if length <= 0:
            return math.inf
        line = gp_Lin(gp_Pnt(*map(float, start)), gp_Dir(*map(float, direction)))
        self.intersector.Perform(line, 0.0, length)
        if not self.intersector.IsDone() or self.intersector.NbPnt() == 0:
            return math.inf
        first = min(range(1, self.intersector.NbPnt() + 1), key=self.intersector.WParameter)
        if (
            self.intersector.Transition(first)
            == IntCurveSurface_TransitionOnCurve.IntCurveSurface_Out
        ):
            return math.nan
        return self.intersector.WParameter(first)

    def face_distance(self, direction: np.ndarray) -> float:
        """How far the body's face is from the centre along ``direction`` (mm)."""
        along = int(np.argmax(np.abs(direction)))
        return float(self.extent[along, 1] if direction[along] > 0 else -self.extent[along, 0])

    def radius(
        self, point: np.ndarray, across: np.ndarray, normal: np.ndarray | None, entry_side: float
    ) -> float:
        """The open radius from ``point`` (unfolded) outwards along ``across``; NaN if unknown
        (see ``first_hit``).

        In a folded path, the part of the line beyond the mirror's plane is reflected into the
        part (an unfolded point there is the mirror image of a real one).
        """
        if normal is None:
            return min(self.first_hit(point, across, self.cap_mm), self.cap_mm)
        height, rate = float(normal @ point), float(normal @ across)
        crossing = -height / rate if abs(rate) > 1e-12 else math.inf
        if 0.0 < crossing < self.cap_mm:
            pieces = [(0.0, crossing), (crossing, self.cap_mm)]
        else:
            pieces = [(0.0, self.cap_mm)]
        for begin, end in pieces:
            start = point + begin * across
            direction = across
            middle = point + (begin + end) / 2 * across
            if np.sign(normal @ middle) != entry_side:
                start = start - 2 * (normal @ start) * normal
                direction = across - 2 * (normal @ across) * normal
            hit = self.first_hit(start, direction, end - begin)
            if math.isnan(hit) or hit < math.inf:
                return begin + hit
        return self.cap_mm

    def channel(self, entry_face: str, normal: np.ndarray | None) -> dict | None:
        """The openings along the path entering through ``entry_face``, straight on or turned
        by the plane through the centre with ``normal``; None if no beam gets through.

        Where a radius is unknown (``first_hit``), the nearest depth's at the same angle is
        used: a thread's missing face is part of a bore that goes on beside it.
        """
        direction = -np.array(FACES[entry_face], dtype=float)
        entry_distance = self.face_distance(-direction)
        if normal is None:
            exit_direction = direction
        else:
            if abs(normal @ direction) < 1e-6:
                return None
            exit_direction = direction - 2 * (normal @ direction) * normal
        exit_distance = self.face_distance(exit_direction)
        length = entry_distance + exit_distance
        entry_point = -entry_distance * direction
        if normal is not None and normal @ entry_point >= 0:
            return None  # the light would meet the optic's back
        entry_side = float(np.sign(normal @ entry_point)) if normal is not None else 0.0
        # A quick look along the axis first: most blocked paths are blocked there.
        legs = [
            (entry_point, direction, entry_distance),
            (np.zeros(3), exit_direction, exit_distance),
        ]
        if normal is None:
            legs = [(entry_point, direction, length)]
        for start, leg_direction, leg_length in legs:
            hit = self.first_hit(start + 0.01 * leg_direction, leg_direction, leg_length - 0.02)
            if hit < math.inf or math.isnan(hit):
                return None
        first_axis, second_axis = transverse_axes(direction)
        angles = np.arange(ANGLE_COUNT) * 2 * math.pi / ANGLE_COUNT
        depths = np.append(np.arange(0.01, length, DEPTH_STEP_MM), length - 0.01)
        radii = np.empty((len(depths), ANGLE_COUNT))
        for row, depth in enumerate(depths):
            point = entry_point + depth * direction
            for column, angle in enumerate(angles):
                across = math.cos(angle) * first_axis + math.sin(angle) * second_axis
                radii[row, column] = self.radius(point, across, normal, entry_side)
            if np.nanmin(radii[row]) < SMALLEST_USEFUL_RADIUS_MM:
                return None
        radii = _fill_unknown(radii)
        runs: list[dict] = []
        for depth, row in zip(depths, radii):
            if runs and np.max(np.abs(row - runs[-1]["radii"])) < SAME_OPENING_MM:
                runs[-1]["to_mm"] = float(depth)
            else:
                runs.append({"from_mm": float(depth), "to_mm": float(depth), "radii": row})
        exit_face = next(
            name for name, vector in FACES.items() if np.allclose(vector, exit_direction)
        )
        return {
            "entry_face": entry_face,
            "exit_face": exit_face,
            "length_mm": round(length, 3),
            "turn_depth_mm": round(entry_distance, 3) if normal is not None else None,
            "runs": [
                {
                    "from_mm": round(run["from_mm"], 2),
                    "to_mm": round(run["to_mm"], 2),
                    "radii_mm": np.round(run["radii"], 2).tolist(),
                }
                for run in runs
            ],
        }


def _fill_unknown(radii: np.ndarray) -> np.ndarray:
    """Each NaN radius (depth row, angle column) replaced by the nearest known depth's."""
    filled = radii.copy()
    depth_index = np.arange(len(radii))
    for column in range(radii.shape[1]):
        known = ~np.isnan(radii[:, column])
        if not known.any():
            raise ValueError("No depth of a channel has a known radius at one angle")
        nearest = np.abs(depth_index[:, None] - depth_index[known][None, :]).argmin(axis=1)
        filled[:, column] = radii[known, column][nearest]
    return filled


def drawn_cut(caster: ChannelCaster, axis: int, channels: list[dict]) -> list[list[list[float]]]:
    """The cut through the centre across ``axis``: the outlines of the metal, as rings of
    points in the plane's two other axes (x, y for the cut across z), to fill even-odd.

    The metal is what is neither seen from outside along the plane's axes (up to the first face)
    nor inside the straight channels along them. So the drawing shows the bores exactly as the
    light is clipped, and is not spoilt by the faces the STEP file leaves out.
    """
    first_axis, second_axis = [index for index in range(3) if index != axis]
    first_values = np.arange(
        caster.extent[first_axis, 0] - 1, caster.extent[first_axis, 1] + 1, CUT_STEP_MM
    )
    second_values = np.arange(
        caster.extent[second_axis, 0] - 1, caster.extent[second_axis, 1] + 1, CUT_STEP_MM
    )
    seen = np.zeros((len(second_values), len(first_values)), dtype=bool)
    for along, across_values, along_values in (
        (first_axis, second_values, first_values),
        (second_axis, first_values, second_values),
    ):
        other = second_axis if along == first_axis else first_axis
        for across_index, across in enumerate(across_values):
            reach = []
            for sign, start_value in ((1.0, along_values[0]), (-1.0, along_values[-1])):
                start = np.zeros(3)
                start[along], start[other] = start_value, across
                direction = np.zeros(3)
                direction[along] = sign
                hit = caster.first_hit(start, direction, along_values[-1] - along_values[0])
                reach.append(start_value + sign * (hit if not math.isnan(hit) else 0.0))
            line_seen = (along_values < reach[0]) | (along_values > reach[1])
            if along == first_axis:
                seen[across_index, :] |= line_seen
            else:
                seen[:, across_index] |= line_seen
    open_ = np.zeros_like(seen)
    for channel in channels:
        direction = -np.array(FACES[channel["entry_face"]], dtype=float)
        along = int(np.argmax(np.abs(direction)))
        if along == axis:
            continue
        other = second_axis if along == first_axis else first_axis
        transverse = transverse_axes(direction)
        angles = np.arange(ANGLE_COUNT) * 2 * math.pi / ANGLE_COUNT
        pointing = np.cos(angles)[:, None] * transverse[0] + np.sin(angles)[:, None] * transverse[1]
        plus = int(np.argmax(pointing[:, other]))
        minus = int(np.argmin(pointing[:, other]))
        entry = -caster.face_distance(-direction) * direction[along]
        along_values = first_values if along == first_axis else second_values
        across_values = second_values if along == first_axis else first_values
        for run in channel["runs"]:
            low = entry + direction[along] * run["from_mm"]
            high = entry + direction[along] * (run["to_mm"] + DEPTH_STEP_MM)
            inside_run = (along_values >= min(low, high)) & (along_values <= max(low, high))
            in_bore = (across_values < run["radii_mm"][plus]) & (
                across_values > -run["radii_mm"][minus]
            )
            block = inside_run[None, :] & in_bore[:, None]  # (across, along)
            open_ |= block if along == first_axis else block.T
    # A ray from outside can slip between two touching faces and "see" a hair-thin line
    # through the metal; an opening wider than SEAM_MM is real.
    seam_pixels = int(round(SEAM_MM / CUT_STEP_MM)) | 1
    seen = ndimage.binary_opening(seen, structure=np.ones((seam_pixels, seam_pixels), dtype=bool))
    metal = ~seen & ~open_
    generator = contourpy.contour_generator(
        first_values, second_values, metal.astype(float), line_type=contourpy.LineType.Separate
    )
    return [
        np.round(_simplified(ring, CUT_TOLERANCE_MM), 3).tolist()
        for ring in generator.lines(0.5)
        if len(ring) > 3
    ]


def _simplified(points: np.ndarray, tolerance: float) -> np.ndarray:
    """The polyline with the points dropped that lie within ``tolerance`` of the line through
    their neighbours that are kept (Douglas-Peucker)."""
    if len(points) < 3:
        return points
    start, end = points[0], points[-1]
    chord = end - start
    length = np.hypot(*chord)
    offsets = points - start
    if length < 1e-12:
        distances = np.hypot(offsets[:, 0], offsets[:, 1])
    else:
        distances = np.abs(chord[0] * offsets[:, 1] - chord[1] * offsets[:, 0]) / length
    farthest = int(np.argmax(distances))
    if distances[farthest] <= tolerance:
        return np.array([start, end])
    left = _simplified(points[: farthest + 1], tolerance)
    right = _simplified(points[farthest:], tolerance)
    return np.vstack([left[:-1], right])


def extent_of(vertices: np.ndarray) -> np.ndarray:
    """The low and high ends of the vertices along each axis, (3, 2) in mm."""
    return np.stack([vertices.min(axis=0), vertices.max(axis=0)], axis=1)


def make_part(source: PartSource, step_folder: Path) -> dict:
    """The packaged record of one part."""
    shape = read_step(step_folder / source.step_file)
    shape = moved(shape, -bore_centre(shape))
    if source.insert_file:
        insert = read_step(step_folder / source.insert_file)
        shape = compound(shape, moved(insert, -bore_centre(insert)))
    vertices, triangles = mesh(shape)
    extent = extent_of(vertices)
    record: dict = {
        "part_number": source.part_number,
        "cage": source.cage,
        "source_file": source.step_file,
        "extent_mm": np.round(extent, 3).tolist(),
        "mesh": {"vertices_mm": vertices.tolist(), "triangles": triangles.tolist()},
        "optic_mm": list(source.optic_mm),
        "bore_mm": source.bore_mm,
    }
    if source.holder == "frame":
        normal = holder_normal(shape)
        with_holder = shape
        record["clip"] = None
    else:
        normal = np.array([1.0, 0.0, 1.0]) / math.sqrt(2)
        clip = made_up_clip()
        clip_vertices, clip_triangles = mesh(clip)
        clip_caster = ChannelCaster(clip, extent)
        record["clip"] = {
            "mesh": {"vertices_mm": clip_vertices.tolist(), "triangles": clip_triangles.tolist()},
            "cuts": {name: drawn_cut(clip_caster, axis, []) for axis, name in enumerate("xyz")},
        }
        with_holder = compound(shape, clip)
    record["holder_normal"] = np.round(normal, 6).tolist()
    channels = []
    plain = ChannelCaster(shape, extent)
    holding = ChannelCaster(with_holder, extent)
    for face in FACES:
        if source.holder == "clip":
            empty = plain.channel(face, None)
            if empty:
                channels.append({"holder": EMPTY, "turned": False, **empty})
        for turned in (False, True):
            found = holding.channel(face, normal if turned else None)
            if found:
                channels.append({"holder": OPTIC, "turned": turned, **found})
        print(f"  {source.part_number} {face}: {len(channels)} channels so far")
    record["channels"] = channels
    # The body's drawing has the straight channels through it with nothing held (C4W) or with
    # its own holder (the DFM cubes, whose holder is part of the body).
    drawn_holder = EMPTY if source.holder == "clip" else OPTIC
    straight = [c for c in channels if not c["turned"] and c["holder"] == drawn_holder]
    record["cuts"] = {name: drawn_cut(plain, axis, straight) for axis, name in enumerate("xyz")}
    return record


def main() -> None:
    """Read the STEP files and write one packaged file per part."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("step_folder", type=Path)
    parser.add_argument("--part", action="append", help="remake only these parts")
    parser.add_argument("--check", type=Path, help="also draw each part here, to check by eye")
    arguments = parser.parse_args()
    # OpenCascade's messages would bury the script's own.
    for printer in Message.DefaultMessenger_s().Printers():
        printer.SetTraceLevel(Message_Gravity.Message_Fail)
    OUTPUT_FOLDER.mkdir(parents=True, exist_ok=True)
    for source in PARTS:
        if arguments.part and source.part_number not in arguments.part:
            continue
        print(source.part_number)
        record = make_part(source, arguments.step_folder)
        name = source.part_number.replace("/", "_") + ".json.gz"
        text = json.dumps(record, separators=(",", ":"))
        (OUTPUT_FOLDER / name).write_bytes(gzip.compress(text.encode("utf-8"), mtime=0))
        print(f"  wrote {name}: {len(record['channels'])} channels")
        if arguments.check:
            from optomech_check import draw_check  # scripts/optomech_check.py

            draw_check(record, arguments.check / name.replace(".json.gz", ".png"))


if __name__ == "__main__":
    main()
