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
from collections.abc import Sequence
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
    BRepBuilderAPI_Transform,
)
from OCP.BRepCheck import BRepCheck_Analyzer
from OCP.BRepPrimAPI import (
    BRepPrimAPI_MakeBox,
    BRepPrimAPI_MakeCylinder,
    BRepPrimAPI_MakePrism,
    BRepPrimAPI_MakeRevol,
)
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

from raycrafter.core.prescription import GlassElement, LensSurface, surface_sag, surface_sag_xy

SAME_POINT_MM = 1e-6  # points this close are one point: no edge is made between them
SHORTEST_ROD_MM = 1e-3  # no rod is made for a shorter stretch of a ray
ASPHERE_PROFILE_POINTS = 100  # a conic or asphere's profile is a smooth curve through these
SLOPE_STEP_MM = 1e-6  # for the slope of such a profile at its ends
# How far behind an off-axis mirror's back its parent's solid reaches, before it is cut
MIRROR_BACK_MARGIN_MM = 1.0
# How far a shaped lens's face regions reach past its outline and its glass, before the
# outline cuts them (``shaped_glass_solid``)
SHAPED_MARGIN_MM = 1.0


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
        wire = _polygon_wire(corners, across, along, back)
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


def _polygon_wire(
    corners: list[np.ndarray], across: np.ndarray, along: np.ndarray, back: np.ndarray
):
    """The closed wire through the corners (points in space, in order), turned round if need be
    so that the face it bounds faces the way the plate stands out (``back``)."""
    if np.dot(np.cross(across, along), back) < 0.0:
        corners = corners[::-1]
    polygon = BRepBuilderAPI_MakePolygon()
    for corner in corners:
        polygon.Add(gp_Pnt(*(float(value) for value in corner)))
    polygon.Close()
    return polygon.Wire()


def polygon_plate(
    centre: np.ndarray,
    across: np.ndarray,
    along: np.ndarray,
    vertices_mm: Sequence[Sequence[float]],
    back: np.ndarray,
    thickness_mm: float,
) -> TopoDS_Shape:
    """A flat plate (a fold mirror or a scanner's) whose face is a polygon, as one solid.

    The corners are ``(u, v)`` pairs in mm from ``centre`` along the unit vectors ``across``
    (u) and ``along`` (v); the plate stands out from the face by ``thickness_mm`` along the unit
    vector ``back``, as ``plate``.
    """
    corners = [centre + u * across + v * along for u, v in vertices_mm]
    wire = _polygon_wire(corners, across, along, back)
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


def shaped_glass_solid(
    front: LensSurface,
    front_z: float,
    back: LensSurface,
    back_z: float,
    half_width_mm: float,
    half_height_mm: float,
    is_rectangle: bool,
) -> TopoDS_Shape:
    """The solid of one glass element of a lens that is not of revolution or not round (#365,
    #475), in the lens's own axes: a cylindrical face (``LensSurface.is_cylinder``) curves in y
    alone, the others with the distance from the axis.

    A rectangular element whose faces are all cylinders or flat, one ending at the outline (a
    rod), is its y-z section pushed along x (``_section_pushed_along_x``). Any other is made as
    the glass behind the front face, and in front of the back face, cut to the lens's
    outline: a rectangle of half sides ``half_width_mm`` (x) and ``half_height_mm`` (y), or a
    circle of radius ``half_height_mm`` (``is_rectangle`` False). Each face's region is its
    profile, closed far from it, turned about the axis or, for a cylinder, pushed along x, so
    each face is exact (an arc, a line or a smooth curve through points of its profile) as in
    ``glass_solid``. The faces run to the outline: no flat ring beyond a narrower face.

    Raises
    ------
    SolidError
        If a face does not reach the outline, the faces cross inside it, or the kernel cannot
        make the solid.
    """
    half_width_mm = half_width_mm if is_rectangle else half_height_mm
    corner_mm = math.hypot(half_width_mm, half_height_mm) if is_rectangle else half_height_mm
    # The faces' sags over the outline, for where to close their regions and to check that
    # they do not cross.
    across = np.linspace(-half_width_mm, half_width_mm, 41)
    x, y = (each.ravel() for each in np.meshgrid(across, across * half_height_mm / half_width_mm))
    if not is_rectangle:
        x, y = x[np.hypot(x, y) <= half_height_mm], y[np.hypot(x, y) <= half_height_mm]
    front_sag = front_z + surface_sag_xy(front, x, y)
    back_sag = back_z + surface_sag_xy(back, x, y)
    if np.min(back_sag - front_sag) < -SAME_POINT_MM:
        raise SolidError("its two surfaces cross before the edge of the lens.")
    # A cylinder face that ends at the outline (a rod's half-cylinders) leaves the cut no room:
    # the outline would meet it at a tangent.
    no_room = any(
        face.is_cylinder and face.reach_mm <= half_height_mm * (1.0 + 1e-9)
        for face in (front, back)
    )
    if is_rectangle and no_room and not any(_of_revolution(face) for face in (front, back)):
        glass = _section_pushed_along_x(front, front_z, back, back_z, half_width_mm, half_height_mm)
        if not BRepCheck_Analyzer(glass).IsValid():
            raise SolidError("the CAD library finds the solid invalid.")
        return glass
    front_reach = _region_reach_mm(front, half_height_mm, corner_mm)
    back_reach = _region_reach_mm(back, half_height_mm, corner_mm)
    rims = [
        front_z + float(surface_sag(front, np.array(front_reach))),
        back_z + float(surface_sag(back, np.array(back_reach))),
    ]
    low_z = float(min(front_sag.min(), back_sag.min(), *rims)) - SHAPED_MARGIN_MM
    high_z = float(max(front_sag.max(), back_sag.max(), *rims)) + SHAPED_MARGIN_MM

    behind_front = _face_region(front, front_z, front_reach, half_width_mm, high_z)
    before_back = _face_region(back, back_z, back_reach, half_width_mm, low_z)
    if is_rectangle:
        outline = BRepPrimAPI_MakeBox(
            gp_Pnt(-half_width_mm, -half_height_mm, low_z),
            gp_Pnt(half_width_mm, half_height_mm, high_z),
        ).Shape()
    else:
        axis = gp_Ax2(gp_Pnt(0.0, 0.0, low_z), gp_Dir(0.0, 0.0, 1.0))
        outline = BRepPrimAPI_MakeCylinder(axis, half_height_mm, high_z - low_z).Shape()
    glass = _common(_common(behind_front, before_back), outline)
    if not BRepCheck_Analyzer(glass).IsValid():
        raise SolidError("the CAD library finds the solid invalid.")
    return glass


def _of_revolution(surface: LensSurface) -> bool:
    """True for a curved face that is not a cylinder: it curves with the distance from the axis."""
    return not surface.is_flat and not surface.is_cylinder


def _section_pushed_along_x(
    front: LensSurface,
    front_z: float,
    back: LensSurface,
    back_z: float,
    half_width_mm: float,
    half_height_mm: float,
) -> TopoDS_Shape:
    """A rectangular element whose faces are cylinders or flat: its y-z section (the front
    across the height, the edge, the back and the other edge) pushed along x across its width.
    Exact, with no cut: a rod's two half-cylinders meet the outline at a tangent, where a cut
    is unsound (#475 review). The CAD kernel's own volume integration wanders on such a
    solid (by 0.1 % on LJ1075L1-A); a fine triangle mesh of it gives the exact volume."""
    low, high = -half_height_mm, half_height_mm
    front_ends = [front_z + float(surface_sag(front, np.array(y))) for y in (low, high)]
    back_ends = [back_z + float(surface_sag(back, np.array(y))) for y in (low, high)]
    edges = [_profile_edge(front, front_z, low, high)]
    edges.append((_point(front_ends[1], high), _point(back_ends[1], high)))
    edges.append(_profile_edge(back, back_z, low, high))
    edges.append((_point(back_ends[0], low), _point(front_ends[0], low)))
    wire = BRepBuilderAPI_MakeWire()
    for edge in edges:
        if isinstance(edge, tuple):
            if edge[0].Distance(edge[1]) < SAME_POINT_MM:
                continue  # the faces meet at the rim
            edge = BRepBuilderAPI_MakeEdge(*edge)
        wire.Add(edge.Edge())
    if not wire.IsDone():
        raise SolidError("its outline does not close.")
    face = BRepBuilderAPI_MakeFace(wire.Wire(), True).Face()
    moved = gp_Trsf()
    moved.SetTranslation(gp_Vec(-half_width_mm, 0.0, 0.0))
    face = BRepBuilderAPI_Transform(face, moved).Shape()
    return BRepPrimAPI_MakePrism(face, gp_Vec(2.0 * half_width_mm, 0.0, 0.0)).Shape()


def _common(first: TopoDS_Shape, second: TopoDS_Shape) -> TopoDS_Shape:
    """The part two solids share."""
    common = BRepAlgoAPI_Common(first, second)
    if not common.IsDone():
        raise SolidError("the CAD library cannot cut the lens to its outline.")
    return common.Shape()


def _region_reach_mm(surface: LensSurface, half_height_mm: float, corner_mm: float) -> float:
    """How far from the axis (in y for a cylindrical face) a face's region reaches: past the
    outline (its half height, or its corners for a face of revolution) by up to
    SHAPED_MARGIN_MM, so that the outline cuts it, but not past where the surface ends (the
    sphere of a steep face).

    Raises
    ------
    SolidError
        If the surface ends inside the outline.
    """
    needed_mm = half_height_mm if surface.is_cylinder else corner_mm
    if needed_mm > surface.reach_mm:
        raise SolidError("a surface does not reach the edge of the lens.")
    return needed_mm + min(SHAPED_MARGIN_MM, 0.5 * (surface.reach_mm - needed_mm))


def _face_region(
    surface: LensSurface, vertex_z: float, reach_mm: float, half_width_mm: float, far_z: float
) -> TopoDS_Shape:
    """The solid between a face and the plane z = ``far_z`` (beyond it, on the glass's side),
    wider than the outline: for a cylindrical face its profile across y to ``reach_mm`` either
    side, pushed along x past ``half_width_mm``; for any other its profile from the axis out to
    ``reach_mm``, turned about it."""
    heights = (-reach_mm, reach_mm) if surface.is_cylinder else (0.0, reach_mm)
    profile = _profile_edge(surface, vertex_z, *heights)
    start = _point(vertex_z + float(surface_sag(surface, np.array(heights[0]))), heights[0])
    end = _point(vertex_z + float(surface_sag(surface, np.array(heights[1]))), heights[1])
    far_end, far_start = _point(far_z, heights[1]), _point(far_z, heights[0])
    wire = BRepBuilderAPI_MakeWire()
    wire.Add(profile.Edge())
    for first, second in ((end, far_end), (far_end, far_start), (far_start, start)):
        wire.Add(BRepBuilderAPI_MakeEdge(first, second).Edge())
    if not wire.IsDone():
        raise SolidError("its outline does not close.")
    face = BRepBuilderAPI_MakeFace(wire.Wire(), True).Face()
    if not surface.is_cylinder:
        axis = gp_Ax1(gp_Pnt(0.0, 0.0, 0.0), gp_Dir(0.0, 0.0, 1.0))
        return BRepPrimAPI_MakeRevol(face, axis).Shape()
    length_mm = half_width_mm + SHAPED_MARGIN_MM
    moved = gp_Trsf()
    moved.SetTranslation(gp_Vec(-length_mm, 0.0, 0.0))
    face = BRepBuilderAPI_Transform(face, moved).Shape()
    return BRepPrimAPI_MakePrism(face, gp_Vec(2.0 * length_mm, 0.0, 0.0)).Shape()


def _profile_edge(surface: LensSurface, vertex_z: float, low: float, high: float):
    """A face's profile in the y-z plane from height ``low`` to ``high`` (mm, either side of
    the axis for a cylinder): a line if flat, an arc if spherical, else a smooth curve through
    ASPHERE_PROFILE_POINTS of it with its slope given at both ends."""
    if surface.is_flat:
        count = 2
    elif surface.is_spherical:
        count = 3
    else:
        count = ASPHERE_PROFILE_POINTS
    heights = np.linspace(low, high, count)
    points = [
        (float(vertex_z + sag), float(height))
        for sag, height in zip(surface_sag(surface, heights), heights)
    ]
    if count == 2:
        return BRepBuilderAPI_MakeEdge(_point(*points[0]), _point(*points[1]))
    if count == 3:
        return BRepBuilderAPI_MakeEdge(GC_MakeArcOfCircle(*(_point(*p) for p in points)).Value())
    array = HArray1_gp_Pnt(1, count)
    for number, point in enumerate(points, start=1):  # OpenCascade counts from 1
        array.SetValue(number, _point(*point))
    spline = GeomAPI_Interpolate(array, False, SAME_POINT_MM)
    spline.Load(_slope_along(surface, low), _slope_along(surface, high), True)
    spline.Perform()
    if not spline.IsDone():
        raise SolidError("the CAD library cannot draw an aspheric surface.")
    return BRepBuilderAPI_MakeEdge(spline.Curve())


def _slope_along(surface: LensSurface, height: float) -> gp_Vec:
    """The direction of a face's profile at a height (mm, either sign), towards larger y."""
    lower, upper = height - SLOPE_STEP_MM, height + SLOPE_STEP_MM
    sags = surface_sag(surface, np.array([lower, upper]))
    return gp_Vec(0.0, 1.0, float((sags[1] - sags[0]) / (upper - lower)))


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
