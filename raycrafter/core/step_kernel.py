"""Everything that calls the CAD library: making solids and rays, reading and writing STEP
files, and measuring overlaps.

This is the only module that imports OCP, the Python bindings of the OpenCascade kernel, an
optional extra (``raycrafter[cad]``). Import it only through
``raycrafter.core.step_export``, which first checks that the library is there. In OCP's
names, a trailing ``_s`` marks a static method. It has no Qt code.
"""

from __future__ import annotations

import math
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from OCP.Bnd import Bnd_Box
from OCP.BRep import BRep_Builder
from OCP.BRepAdaptor import BRepAdaptor_Surface
from OCP.BRepAlgoAPI import BRepAlgoAPI_Common, BRepAlgoAPI_Cut
from OCP.BRepBndLib import BRepBndLib
from OCP.BRepBuilderAPI import (
    BRepBuilderAPI_MakeEdge,
    BRepBuilderAPI_MakeFace,
    BRepBuilderAPI_MakeWire,
    BRepBuilderAPI_Transform,
)
from OCP.BRepCheck import BRepCheck_Analyzer
from OCP.BRepGProp import BRepGProp, BRepGProp_Face
from OCP.BRepPrimAPI import (
    BRepPrimAPI_MakeBox,
    BRepPrimAPI_MakeCylinder,
    BRepPrimAPI_MakeRevol,
)
from OCP.BRepTools import BRepTools
from OCP.GC import GC_MakeArcOfCircle
from OCP.GeomAbs import GeomAbs_SurfaceType
from OCP.gp import gp_Ax1, gp_Ax2, gp_Dir, gp_Pnt, gp_Trsf, gp_Vec
from OCP.GProp import GProp_GProps
from OCP.IFSelect import IFSelect_RetDone
from OCP.Message import Message
from OCP.Quantity import Quantity_Color, Quantity_ColorRGBA, Quantity_TOC_sRGB
from OCP.STEPCAFControl import STEPCAFControl_Writer
from OCP.STEPControl import STEPControl_AsIs, STEPControl_Reader
from OCP.TCollection import TCollection_ExtendedString
from OCP.TDataStd import TDataStd_Name
from OCP.TDocStd import TDocStd_Document
from OCP.TopAbs import TopAbs_FACE, TopAbs_SOLID
from OCP.TopExp import TopExp_Explorer
from OCP.TopLoc import TopLoc_Location
from OCP.TopoDS import TopoDS, TopoDS_Compound, TopoDS_Shape
from OCP.XCAFDoc import XCAFDoc_ColorType, XCAFDoc_DocumentTool

from raycrafter.core.prescription import surface_sag

SAME_POINT_MM = 1e-6  # points this close are one point: no edge is made between them
SHORTEST_ROD_MM = 1e-3  # no rod is made for a shorter stretch of a ray


class SolidError(ValueError):
    """A glass element's surfaces do not enclose a solid; the message says why."""


@dataclass
class Part:
    """One named thing to write: a lens (its glass solids) or a field's rays.

    Attributes
    ----------
    name : str
        The part's name in the CAD tool.
    colour : str
        Hex colour, e.g. ``"#3b7dd8"``.
    shapes : list of (str, TopoDS_Shape)
        Named shapes, relative to the part's origin. More than one makes a sub-assembly.
    z_mm : float
        Where the part's origin is on the optical axis.
    opacity : float
        How opaque its surfaces are, 0 to 1.
    """

    name: str
    colour: str
    shapes: list[tuple[str, TopoDS_Shape]]
    z_mm: float = 0.0
    opacity: float = 1.0


def rods(lines: list[np.ndarray], diameter_mm: float) -> TopoDS_Shape:
    """Thin solid rods along lines through (x, y, z) points (mm), as one shape.

    Each line is an array of shape (n_points, 3), and each straight stretch of it becomes a
    cylinder. Solids, not bare lines, as many viewers draw only surfaces and solids. The
    cylinders are not mitred: where a ray bends, the notch left is far smaller than the rod.
    """
    builder = BRep_Builder()
    compound = TopoDS_Compound()
    builder.MakeCompound(compound)
    for points in lines:
        for start, end in zip(points[:-1], points[1:]):
            along = end - start
            length = float(np.linalg.norm(along))
            if length < SHORTEST_ROD_MM:
                continue  # one surface touching the next
            axis = gp_Ax2(
                gp_Pnt(*(float(value) for value in start)),
                gp_Dir(*(float(value) for value in along / length)),
            )
            cylinder = BRepPrimAPI_MakeCylinder(axis, diameter_mm / 2.0, length).Shape()
            builder.Add(compound, cylinder)
    return compound


def _point(z_mm: float, height_mm: float) -> gp_Pnt:
    """A point of the profile, in the y-z plane."""
    return gp_Pnt(0.0, float(height_mm), float(z_mm))


def _surface_profile(radius: float, vertex_z: float, semi_aperture: float) -> list:
    """One surface's profile from the axis to the rim, as (start, middle, end) pieces.

    The middle point is None for a straight piece. A surface whose sphere is narrower than
    the lens (a ball lens, say) ends in a flat ring out to the rim, as in the other views
    (``surface_sag`` clips the height).
    """
    sphere_height = min(semi_aperture, abs(radius))
    heights = np.array([0.0, 0.5 * sphere_height, sphere_height])
    points = [(vertex_z + z, height) for z, height in zip(surface_sag(radius, heights), heights)]
    middle = None if math.isinf(radius) else points[1]
    pieces = [(points[0], middle, points[2])]
    if sphere_height < semi_aperture:
        pieces.append((points[2], None, (points[2][0], semi_aperture)))
    return pieces


def glass_solid(
    front_radius: float,
    front_z: float,
    back_radius: float,
    back_z: float,
    semi_aperture: float,
) -> TopoDS_Shape:
    """The solid of one glass element: two spherical (or flat) surfaces and a round edge.

    Parameters
    ----------
    front_radius, back_radius : float
        Radii of curvature in mm; ``inf`` for a flat surface.
    front_z, back_z : float
        z of the two surfaces' vertices, in mm.
    semi_aperture : float
        Radius of the cylindrical edge, in mm.

    Raises
    ------
    SolidError
        If the surfaces cross inside the rim, or the kernel cannot close the solid.
    """
    front = _surface_profile(front_radius, front_z, semi_aperture)
    back = _surface_profile(back_radius, back_z, semi_aperture)
    front_rim, back_rim = front[-1][2], back[-1][2]
    if back_rim[0] < front_rim[0] - SAME_POINT_MM:
        raise SolidError("its two surfaces cross before the edge of the lens.")

    # Once round the profile: out along the front, across the edge, in along the back and
    # home along the axis.
    pieces = list(front)
    pieces.append((front_rim, None, back_rim))
    pieces += [(end, middle, start) for start, middle, end in reversed(back)]
    pieces.append((back[0][0], None, front[0][0]))

    wire = BRepBuilderAPI_MakeWire()
    for start, middle, end in pieces:
        if math.dist(start, end) < SAME_POINT_MM:
            continue  # a sharp edge: the two surfaces meet at the rim
        if middle is None:
            edge = BRepBuilderAPI_MakeEdge(_point(*start), _point(*end))
        else:
            arc = GC_MakeArcOfCircle(_point(*start), _point(*middle), _point(*end))
            edge = BRepBuilderAPI_MakeEdge(arc.Value())
        wire.Add(edge.Edge())
    if not wire.IsDone():
        raise SolidError("its outline does not close.")

    face = BRepBuilderAPI_MakeFace(wire.Wire(), True)
    axis = gp_Ax1(gp_Pnt(0.0, 0.0, 0.0), gp_Dir(0.0, 0.0, 1.0))
    solid = BRepPrimAPI_MakeRevol(face.Face(), axis).Shape()
    if not BRepCheck_Analyzer(solid).IsValid():
        raise SolidError("the CAD library finds the solid invalid.")
    return solid


# ------------------------------------------------------------------------- mounts


@dataclass(frozen=True)
class Hole:
    """A cylindrical face of a shape that faces its own axis, i.e. the wall of a round hole.

    Attributes
    ----------
    point : tuple of float
        A point on the hole's axis (mm).
    direction : tuple of float
        The unit direction of that axis.
    radius : float
        mm.
    low, high : float
        Where the face starts and ends along ``direction``, from ``point`` (mm).
    """

    point: tuple[float, float, float]
    direction: tuple[float, float, float]
    radius: float
    low: float
    high: float


def mount_solid(
    square: bool, outer_size: float, length: float, openings: list[tuple[float, float, float]]
) -> TopoDS_Shape:
    """A simple mount: a cylinder or square block along z from 0, with round openings cut out.

    Parameters
    ----------
    square : bool
        A square block of side ``outer_size``, rather than a cylinder of that diameter.
    outer_size, length : float
        mm.
    openings : list of (start, end, diameter)
        Each stretch along z with the diameter cut out of it (mm).
    """
    if square:
        corner = gp_Pnt(-outer_size / 2.0, -outer_size / 2.0, 0.0)
        shape = BRepPrimAPI_MakeBox(corner, outer_size, outer_size, length).Shape()
    else:
        shape = BRepPrimAPI_MakeCylinder(outer_size / 2.0, length).Shape()
    for start, end, diameter in openings:
        # A cut that stops exactly at an end face can leave a sliver, so it goes past it.
        start = start - 1.0 if start <= 0.0 else start
        end = end + 1.0 if end >= length else end
        axis = gp_Ax2(gp_Pnt(0.0, 0.0, start), gp_Dir(0.0, 0.0, 1.0))
        cylinder = BRepPrimAPI_MakeCylinder(axis, diameter / 2.0, end - start).Shape()
        shape = BRepAlgoAPI_Cut(shape, cylinder).Shape()
    return shape


def read_step(file_path: Path) -> TopoDS_Shape:
    """Everything in a STEP file as one shape, in mm.

    Raises
    ------
    OSError
        If the file cannot be read as STEP, or holds no shape.
    """
    _quiet_kernel()
    reader = STEPControl_Reader()
    if reader.ReadFile(str(file_path)) != IFSelect_RetDone:
        raise OSError(f"{file_path.name} could not be read as a STEP file.")
    reader.TransferRoots()
    if reader.NbShapes() == 0:
        raise OSError(f"{file_path.name} holds no shape.")
    return reader.OneShape()


def moved(
    shape: TopoDS_Shape,
    rotation: tuple[tuple[float, ...], ...] = ((1, 0, 0), (0, 1, 0), (0, 0, 1)),
    origin: tuple[float, float, float] = (0.0, 0.0, 0.0),
    z_mm: float = 0.0,
) -> TopoDS_Shape:
    """A copy of a shape with each point p moved to R (p - origin) + (0, 0, z)."""
    shift = np.array([0.0, 0.0, z_mm]) - np.array(rotation, dtype=float) @ np.array(origin)
    values = []
    for row, offset in zip(rotation, shift):
        values += [float(value) for value in row] + [float(offset)]
    transform = gp_Trsf()
    transform.SetValues(*values)
    return BRepBuilderAPI_Transform(shape, transform, True).Shape()


def bounding_box(shape: TopoDS_Shape) -> tuple[np.ndarray, np.ndarray]:
    """The smallest and largest (x, y, z) of a shape, in mm."""
    box = Bnd_Box()
    BRepBndLib.AddOptimal_s(shape, box, False, False)
    low, high = box.CornerMin(), box.CornerMax()
    return (
        np.array([low.X(), low.Y(), low.Z()]),
        np.array([high.X(), high.Y(), high.Z()]),
    )


def cylinders(shape: TopoDS_Shape) -> tuple[list[Hole], list[float]]:
    """The walls of the round holes of a shape, and the radii of its outward cylinders about
    the z axis (to tell a round part from a square one)."""
    holes: list[Hole] = []
    outer_radii: list[float] = []
    explorer = TopExp_Explorer(shape, TopAbs_FACE)
    while explorer.More():
        face = TopoDS.Face(explorer.Current())
        explorer.Next()
        surface = BRepAdaptor_Surface(face)
        if surface.GetType() != GeomAbs_SurfaceType.GeomAbs_Cylinder:
            continue
        cylinder = surface.Cylinder()
        location = cylinder.Axis().Location()
        point = np.array([location.X(), location.Y(), location.Z()])
        along = cylinder.Axis().Direction()
        direction = np.array([along.X(), along.Y(), along.Z()])
        u_low, u_high, v_low, v_high = BRepTools.UVBounds_s(face)
        on_face, normal = gp_Pnt(), gp_Vec()
        # The face's own normal, which points out of the material.
        BRepGProp_Face(face).Normal(0.5 * (u_low + u_high), 0.5 * (v_low + v_high), on_face, normal)
        from_axis = np.array([on_face.X(), on_face.Y(), on_face.Z()]) - point
        from_axis -= direction * (from_axis @ direction)
        if from_axis @ np.array([normal.X(), normal.Y(), normal.Z()]) < 0:
            holes.append(
                Hole(
                    tuple(point.tolist()),
                    tuple(direction.tolist()),
                    cylinder.Radius(),
                    v_low,
                    v_high,
                )
            )
        elif abs(direction[2]) > 0.999 and np.hypot(point[0], point[1]) < 0.05:
            outer_radii.append(cylinder.Radius())
    return holes, outer_radii


def common_volume(first: TopoDS_Shape, second: TopoDS_Shape) -> float:
    """The volume (mm^3) that two solid shapes both occupy; 0 if they only touch."""
    _quiet_kernel()
    common = BRepAlgoAPI_Common(first, second).Shape()
    volume = 0.0
    explorer = TopExp_Explorer(common, TopAbs_SOLID)
    while explorer.More():
        properties = GProp_GProps()
        BRepGProp.VolumeProperties_s(explorer.Current(), properties)
        volume += abs(properties.Mass())
        explorer.Next()
    return volume


# ------------------------------------------------------------------------- writing


def _quiet_kernel() -> None:
    """Stop OpenCascade printing to stdout, which is the MCP server's channel: statistics on
    writing and, for a bad file, parse errors. Failures are reported by exceptions instead."""
    Message.DefaultMessenger_s().ChangePrinters().Clear()


def _set_name(label, name: str) -> None:
    TDataStd_Name.Set_s(label, TCollection_ExtendedString(name))


def _colour(hex_colour: str, opacity: float) -> Quantity_ColorRGBA:
    red, green, blue = (int(hex_colour[i : i + 2], 16) / 255 for i in (1, 3, 5))
    return Quantity_ColorRGBA(Quantity_Color(red, green, blue, Quantity_TOC_sRGB), opacity)


def _translation(z_mm: float) -> TopLoc_Location:
    move = gp_Trsf()
    move.SetTranslation(gp_Vec(0.0, 0.0, float(z_mm)))
    return TopLoc_Location(move)


def write_assembly(assembly_name: str, parts: list[Part], file_path: Path) -> None:
    """Write the parts as one named assembly to a STEP file (AP214, mm).

    The file is written beside the target and then moved onto it, so that a failure leaves
    any existing file as it was.

    Raises
    ------
    OSError
        If the file cannot be written.
    """
    _quiet_kernel()
    document = TDocStd_Document(TCollection_ExtendedString("XmlXCAF"))
    shape_tool = XCAFDoc_DocumentTool.ShapeTool_s(document.Main())
    colour_tool = XCAFDoc_DocumentTool.ColorTool_s(document.Main())
    assembly = shape_tool.NewShape()
    _set_name(assembly, assembly_name)

    def add_shape(name: str, shape: TopoDS_Shape, part: Part):
        label = shape_tool.AddShape(shape, False)
        _set_name(label, name)
        colour = _colour(part.colour, part.opacity)
        colour_tool.SetColor(label, colour, XCAFDoc_ColorType.XCAFDoc_ColorSurf)
        return label

    def add_component(parent, label, name: str, location: TopLoc_Location) -> None:
        _set_name(shape_tool.AddComponent(parent, label, location), name)

    for part in parts:
        if len(part.shapes) == 1:
            label = add_shape(part.name, part.shapes[0][1], part)
        else:  # a sub-assembly, e.g. of a doublet's glass elements
            label = shape_tool.NewShape()
            _set_name(label, part.name)
            for name, shape in part.shapes:
                shape_label = add_shape(name, shape, part)
                add_component(label, shape_label, name, TopLoc_Location())
        add_component(assembly, label, part.name, _translation(part.z_mm))
    shape_tool.UpdateAssemblies()

    writer = STEPCAFControl_Writer()
    writer.SetNameMode(True)
    writer.SetColorMode(True)
    if not writer.Transfer(document, STEPControl_AsIs):
        raise OSError("The CAD library could not convert the design to STEP.")
    with tempfile.TemporaryDirectory(dir=file_path.parent) as folder:
        unfinished = Path(folder) / "export.step"
        if writer.Write(str(unfinished)) != IFSelect_RetDone:
            raise OSError("The CAD library could not write the file.")
        os.replace(unfinished, file_path)
