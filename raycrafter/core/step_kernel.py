"""Everything that calls the CAD library: making solids and rays, and writing STEP files.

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
from OCP.BRep import BRep_Builder
from OCP.BRepAlgoAPI import BRepAlgoAPI_Common
from OCP.BRepBuilderAPI import (
    BRepBuilderAPI_MakeEdge,
    BRepBuilderAPI_MakeFace,
    BRepBuilderAPI_MakePolygon,
    BRepBuilderAPI_MakeWire,
)
from OCP.BRepCheck import BRepCheck_Analyzer
from OCP.BRepPrimAPI import BRepPrimAPI_MakeCylinder, BRepPrimAPI_MakePrism, BRepPrimAPI_MakeRevol
from OCP.collections import HArray1_gp_Pnt
from OCP.GC import GC_MakeArcOfCircle
from OCP.GeomAPI import GeomAPI_Interpolate
from OCP.gp import gp_Ax1, gp_Ax2, gp_Dir, gp_Elips, gp_Pnt, gp_Trsf, gp_Vec
from OCP.IFSelect import IFSelect_RetDone
from OCP.Message import Message, Message_Gravity
from OCP.Quantity import Quantity_Color, Quantity_ColorRGBA, Quantity_TOC_sRGB
from OCP.STEPCAFControl import STEPCAFControl_Writer
from OCP.STEPControl import STEPControl_AsIs
from OCP.TCollection import TCollection_ExtendedString
from OCP.TDataStd import TDataStd_Name
from OCP.TDocStd import TDocStd_Document
from OCP.TopLoc import TopLoc_Location
from OCP.TopoDS import TopoDS_Compound, TopoDS_Shape
from OCP.XCAFDoc import XCAFDoc_ColorType, XCAFDoc_DocumentTool

from raycrafter.core.prescription import GlassElement, LensSurface, surface_sag

SAME_POINT_MM = 1e-6  # points this close are one point: no edge is made between them
SHORTEST_ROD_MM = 1e-3  # no rod is made for a shorter stretch of a ray
ASPHERE_PROFILE_POINTS = 100  # a conic or asphere's profile is a smooth curve through these
SLOPE_STEP_MM = 1e-6  # for the slope of such a profile at its ends
# How far behind an off-axis mirror's back its parent's solid reaches, before it is cut
MIRROR_BACK_MARGIN_MM = 1.0


class SolidError(ValueError):
    """A glass element's surfaces do not enclose a solid; the message says why."""


@dataclass
class Part:
    """One named thing to write: a lens (its glass solids), a mirror or a field's rays.

    Attributes
    ----------
    name : str
        The part's name in the CAD tool.
    colour : str
        Hex colour, e.g. ``"#3b7dd8"``.
    shapes : list of (str, TopoDS_Shape)
        Named shapes, relative to the part's origin. More than one makes a sub-assembly.
    origin_mm : tuple of float
        Where the part's origin is in space (x, y, z).
    rotation : numpy.ndarray, optional
        Shape (3, 3), a proper rotation (determinant +1): the part's own axes, as columns, in
        space. None for the identity. A reflection is refused by the kernel; a lens, which is
        symmetric about its axis, is placed by the rotation that has the same axis.
    opacity : float
        How opaque its surfaces are, 0 to 1.
    """

    name: str
    colour: str
    shapes: list[tuple[str, TopoDS_Shape]]
    origin_mm: tuple[float, float, float] = (0.0, 0.0, 0.0)
    rotation: np.ndarray | None = None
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


def plate(
    centre: np.ndarray,
    across: np.ndarray,
    along: np.ndarray,
    half_across_mm: float,
    half_along_mm: float,
    is_rectangle: bool,
    back: np.ndarray,
    thickness_mm: float,
) -> TopoDS_Shape:
    """A flat plate (a fold mirror) in space coordinates, as one solid.

    Its face is a rectangle or an ellipse about ``centre``, with the given half sizes along the
    unit vectors ``across`` and ``along``; the plate stands out from the face by
    ``thickness_mm`` in the direction of the unit vector ``back`` (perpendicular to both).
    Built where it stands, not moved: a mirror's axes may be left-handed, which no placement
    of a solid can have.
    """
    origin = gp_Pnt(*(float(value) for value in centre))
    if is_rectangle:
        corners = [
            centre + sign_across * half_across_mm * across + sign_along * half_along_mm * along
            for sign_across, sign_along in ((-1, -1), (1, -1), (1, 1), (-1, 1))
        ]
        if np.dot(np.cross(across, along), back) < 0.0:
            corners.reverse()  # the face must face the way the plate stands out
        polygon = BRepBuilderAPI_MakePolygon()
        for corner in corners:
            polygon.Add(gp_Pnt(*(float(value) for value in corner)))
        polygon.Close()
        wire = polygon.Wire()
    else:
        major_first = half_across_mm >= half_along_mm
        x_direction = across if major_first else along
        ellipse = gp_Elips(
            gp_Ax2(
                origin, gp_Dir(*(float(v) for v in back)), gp_Dir(*(float(v) for v in x_direction))
            ),
            max(half_across_mm, half_along_mm),
            min(half_across_mm, half_along_mm),
        )
        wire = BRepBuilderAPI_MakeWire(BRepBuilderAPI_MakeEdge(ellipse).Edge()).Wire()
    face = BRepBuilderAPI_MakeFace(wire, True).Face()
    step = gp_Vec(*(float(value) for value in back * thickness_mm))
    return BRepPrimAPI_MakePrism(face, step).Shape()


def _point(z_mm: float, height_mm: float) -> gp_Pnt:
    """A point of the profile, in the y-z plane."""
    return gp_Pnt(0.0, float(height_mm), float(z_mm))


def _surface_profile(
    surface: LensSurface, vertex_z: float, semi_aperture: float, outer_radius: float
) -> list:
    """One face's profile from the axis to the edge, as pieces of (z, height) points.

    A piece of two points is straight and one of three an arc through them (a sphere), both
    exact. A longer one is a conic or asphere, to be made a smooth curve through its points.
    A face with a narrower clear aperture than the glass element, or whose surface ends before
    it (a ball lens, say), ends in a flat ring out to the edge, as in the other views
    (``face_sag``).
    """
    end_height = min(semi_aperture, surface.reach_mm)
    if surface.is_flat:
        count = 2
    elif surface.is_spherical:
        count = 3
    else:
        count = ASPHERE_PROFILE_POINTS
    heights = np.linspace(0.0, end_height, count)
    points = [
        (float(vertex_z + sag), float(height))
        for sag, height in zip(surface_sag(surface, heights), heights)
    ]
    pieces = [points]
    if end_height < outer_radius:
        pieces.append([points[-1], (points[-1][0], outer_radius)])
    return pieces


def _edge(surface: LensSurface, piece: list):
    """The CAD edge for one piece of a profile (see ``_surface_profile``)."""
    if len(piece) == 2:
        return BRepBuilderAPI_MakeEdge(_point(*piece[0]), _point(*piece[1]))
    if len(piece) == 3:
        arc = GC_MakeArcOfCircle(*(_point(*point) for point in piece))
        return BRepBuilderAPI_MakeEdge(arc.Value())
    points = HArray1_gp_Pnt(1, len(piece))
    for number, point in enumerate(piece, start=1):  # OpenCascade counts from 1
        points.SetValue(number, _point(*point))
    spline = GeomAPI_Interpolate(points, False, SAME_POINT_MM)
    # The slope at both ends is given, so that the apex is smooth when turned about the axis.
    spline.Load(_tangent(surface, piece[0][1]), _tangent(surface, piece[-1][1]), True)
    spline.Perform()
    if not spline.IsDone():
        raise SolidError("the CAD library cannot draw an aspheric surface.")
    return BRepBuilderAPI_MakeEdge(spline.Curve())


def _tangent(surface: LensSurface, height: float) -> gp_Vec:
    """The direction of a surface's profile at a height, towards the rim."""
    lower = max(height - SLOPE_STEP_MM, -SLOPE_STEP_MM)
    upper = min(height + SLOPE_STEP_MM, surface.reach_mm)
    sags = surface_sag(surface, np.array([lower, upper]))  # even in height, so 0 slope at 0
    return gp_Vec(0.0, 1.0, float((sags[1] - sags[0]) / (upper - lower)))


def glass_solid(
    front: LensSurface,
    front_z: float,
    back: LensSurface,
    back_z: float,
    front_semi_aperture: float,
    back_semi_aperture: float,
) -> TopoDS_Shape:
    """The solid of one glass element: its two surfaces and a round edge.

    Parameters
    ----------
    front, back : LensSurface
        The two surfaces.
    front_z, back_z : float
        z of the two surfaces' vertices, in mm.
    front_semi_aperture, back_semi_aperture : float
        Clear radius of each face in mm. The cylindrical edge has the wider one; the narrower
        face is flat from its own rim out to it.

    Raises
    ------
    SolidError
        If the surfaces cross inside the edge, or the kernel cannot close the solid.
    """
    outer_radius = max(front_semi_aperture, back_semi_aperture)
    front_pieces = _surface_profile(front, front_z, front_semi_aperture, outer_radius)
    back_pieces = _surface_profile(back, back_z, back_semi_aperture, outer_radius)
    front_rim, back_rim = front_pieces[-1][-1], back_pieces[-1][-1]
    element = GlassElement(
        front, front_z, back, back_z, "", front_semi_aperture, back_semi_aperture
    )
    if element.thinnest_mm() < -SAME_POINT_MM:
        raise SolidError("its two surfaces cross before the edge of the lens.")

    # Once round the profile: out along the front, across the edge, in along the back and
    # home along the axis. The kernel turns each edge the way round it is needed.
    pieces = [(front, piece) for piece in front_pieces]
    pieces.append((front, [front_rim, back_rim]))
    pieces += [(back, piece) for piece in reversed(back_pieces)]
    pieces.append((back, [back_pieces[0][0], front_pieces[0][0]]))

    wire = BRepBuilderAPI_MakeWire()
    for surface, piece in pieces:
        if math.dist(piece[0], piece[-1]) < SAME_POINT_MM:
            continue  # a sharp edge: the two surfaces meet at the rim
        wire.Add(_edge(surface, piece).Edge())
    if not wire.IsDone():
        raise SolidError("its outline does not close.")

    face = BRepBuilderAPI_MakeFace(wire.Wire(), True)
    axis = gp_Ax1(gp_Pnt(0.0, 0.0, 0.0), gp_Dir(0.0, 0.0, 1.0))
    solid = BRepPrimAPI_MakeRevol(face.Face(), axis).Shape()
    if not BRepCheck_Analyzer(solid).IsValid():
        raise SolidError("the CAD library finds the solid invalid.")
    return solid


def mirror_solid(face: LensSurface, back_z: float, radius_mm: float) -> TopoDS_Shape:
    """A curved mirror centred on its axis (#385): its real face, of vertex at z = 0 and
    radius ``radius_mm``, a round edge and a flat back at ``back_z`` (mm, behind the whole
    face). Spheres are exact and conics a smooth curve, as a lens's faces (``glass_solid``).

    Raises
    ------
    SolidError
        If the back is not behind the face, or the kernel cannot close the solid.
    """
    flat = LensSurface(math.inf, 0.0, "air")
    return glass_solid(face, 0.0, flat, back_z, radius_mm, radius_mm)


def off_axis_mirror_solid(
    face: LensSurface,
    centre_xy_mm: tuple[float, float],
    radius_mm: float,
    lowest_z: float,
    back_z: float,
) -> TopoDS_Shape:
    """An off-axis piece of a curved mirror (#385), in its parent's axes (vertex at the
    origin, axis z): the parent's face inside the round cylinder of ``radius_mm`` about
    ``centre_xy_mm`` along z, with a flat back across the axis at ``back_z``, as vendors cut
    off-axis parabolas. ``lowest_z`` is below the face's lowest point inside the cylinder.

    Made as the parent's solid of revolution cut by the cylinder, so the face is the same
    curve as ``mirror_solid``'s.

    Raises
    ------
    SolidError
        If the kernel cannot make the solid.
    """
    centre_x, centre_y = (float(value) for value in centre_xy_mm)
    reach_mm = math.hypot(centre_x, centre_y) + radius_mm
    parent = mirror_solid(face, max(back_z, 0.0) + MIRROR_BACK_MARGIN_MM, reach_mm)
    cylinder = BRepPrimAPI_MakeCylinder(
        gp_Ax2(gp_Pnt(centre_x, centre_y, float(lowest_z)), gp_Dir(0.0, 0.0, 1.0)),
        float(radius_mm),
        float(back_z - lowest_z),
    ).Shape()
    common = BRepAlgoAPI_Common(parent, cylinder)
    if not common.IsDone():
        raise SolidError("the CAD library cannot cut the off-axis mirror from its parent.")
    solid = common.Shape()
    if not BRepCheck_Analyzer(solid).IsValid():
        raise SolidError("the CAD library finds the off-axis mirror invalid.")
    return solid


def _quiet_kernel() -> None:
    """Stop OpenCascade printing statistics to stdout, which is the MCP server's channel."""
    printers = Message.DefaultMessenger_s().Printers()
    for index in range(1, printers.Size() + 1):  # OpenCascade counts from 1
        printers.Value(index).SetTraceLevel(Message_Gravity.Message_Fail)


def _set_name(label, name: str) -> None:
    TDataStd_Name.Set_s(label, TCollection_ExtendedString(name))


def _colour(hex_colour: str, opacity: float) -> Quantity_ColorRGBA:
    red, green, blue = (int(hex_colour[i : i + 2], 16) / 255 for i in (1, 3, 5))
    return Quantity_ColorRGBA(Quantity_Color(red, green, blue, Quantity_TOC_sRGB), opacity)


def _location(
    origin_mm: tuple[float, float, float], rotation: np.ndarray | None
) -> TopLoc_Location:
    """Where a part's own axes are in space: rotated, then moved to ``origin_mm``."""
    matrix = np.eye(3) if rotation is None else np.asarray(rotation, dtype=float)
    place = gp_Trsf()
    # The kernel takes the three rows of the 3 x 4 matrix; it refuses one that is not a rotation.
    place.SetValues(
        *(float(value) for row, shift in zip(matrix, origin_mm) for value in (*row, shift))
    )
    return TopLoc_Location(place)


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
        add_component(assembly, label, part.name, _location(part.origin_mm, part.rotation))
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
