"""STEP export of the lenses (#115), checked by reading the files back with the CAD kernel."""

import math
import subprocess
import sys

import numpy as np
import pytest
from OCP.Bnd import Bnd_Box
from OCP.BRep import BRep_Tool
from OCP.BRepBndLib import BRepBndLib
from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeVertex
from OCP.BRepClass3d import BRepClass3d_SolidClassifier
from OCP.BRepExtrema import BRepExtrema_DistShapeShape
from OCP.BRepGProp import BRepGProp
from OCP.BRepMesh import BRepMesh_IncrementalMesh
from OCP.gp import gp_Pnt
from OCP.GProp import GProp_GProps
from OCP.STEPControl import STEPControl_Reader
from OCP.TopAbs import (
    TopAbs_FACE,
    TopAbs_IN,
    TopAbs_OUT,
    TopAbs_REVERSED,
    TopAbs_SHELL,
    TopAbs_SOLID,
)
from OCP.TopExp import TopExp_Explorer
from OCP.TopLoc import TopLoc_Location
from OCP.TopoDS import TopoDS

from raycrafter.core import fold_mirrors, fold_path, step_export, step_kernel
from raycrafter.core.analysis import trace_ray_bundles
from raycrafter.core.model import OpticalModel
from raycrafter.core.prescription import LensSurface, glass_elements, surface_sag, surface_sag_xy
from raycrafter.core.scene import build_scene, ray_lines, rays_in_space
from raycrafter.core.state import BeamField, PlacedAperture
from tests.act508 import act508_model


def surface(radius, **shape):
    return LensSurface(radius, 0.0, "air", **shape)


def read_back(file_path):
    """All the shapes of a STEP file as one, in the file's mm."""
    reader = STEPControl_Reader()
    reader.ReadFile(str(file_path))
    reader.TransferRoots()
    return reader.OneShape()


def volume_mm3(shape):
    properties = GProp_GProps()
    # Adaptive integration: the default is out by 0.03% on a solid with a spline surface.
    BRepGProp.VolumeProperties_s(shape, properties, 1e-9, False)
    return properties.Mass()


def bounding_box(shape):
    """The smallest and largest (x, y, z) of a shape, in mm."""
    box = Bnd_Box()
    BRepBndLib.AddOptimal_s(shape, box, False, False)
    low, high = box.CornerMin(), box.CornerMax()
    return (
        np.array([low.X(), low.Y(), low.Z()]),
        np.array([high.X(), high.Y(), high.Z()]),
    )


def z_limits_mm(shape):
    low, high = bounding_box(shape)
    return low[2], high[2]


def sag_mm(radius, height):
    if math.isinf(radius):
        return 0.0
    return radius - math.copysign(math.sqrt(radius**2 - height**2), radius)


def exact_volume_mm3(element, semi_aperture):
    """The volume of a glass element, from the textbook volume of a spherical cap."""

    def volume_under_surface(radius):
        # Between the vertex's plane and the surface, over a disc of the lens's radius: the
        # cylinder up to the rim's sag, less the cap of the sphere.
        sag = sag_mm(radius, semi_aperture)
        if sag == 0.0:
            return 0.0
        cap = math.pi * sag**2 * (3 * abs(radius) - abs(sag)) / 3
        return math.pi * semi_aperture**2 * sag - math.copysign(cap, sag)

    thickness = element.back_z - element.front_z
    cylinder = math.pi * semi_aperture**2 * thickness
    return (
        cylinder
        + volume_under_surface(element.back.radius)
        - volume_under_surface(element.front.radius)
    )


@pytest.fixture
def empty_model():
    model = act508_model()
    model.state.elements.clear()
    return model


@pytest.mark.parametrize(
    "part_number",
    ["ACT508-200-A", "LA1509", "LC1715", "LD1357"],  # doublet, plano-convex, -concave, bi-
)
@pytest.mark.parametrize("flipped", [False, True])
def test_a_lens_has_the_volume_and_place_its_prescription_says(
    empty_model, tmp_path, part_number, flipped
):
    empty_model.add_lens(part_number)
    if flipped:
        empty_model.flip_lens(0)
    lens = empty_model.state.elements[0]
    elements = glass_elements(lens.surfaces_in_use(), lens.semi_aperture)

    export = empty_model.save_step(tmp_path / "lens.step")

    shape = read_back(export.file_path)
    expected = sum(exact_volume_mm3(element, lens.semi_aperture) for element in elements)
    assert export.solid_count == len(elements) and export.left_out == []
    assert volume_mm3(shape) == pytest.approx(expected, rel=1e-7)
    # Along the axis the file spans from the first surface to the last, vertex or rim.
    first, last = elements[0], elements[-1]
    front = lens.z + first.front_z + min(0.0, sag_mm(first.front.radius, lens.semi_aperture))
    back = lens.z + last.back_z + max(0.0, sag_mm(last.back.radius, lens.semi_aperture))
    assert z_limits_mm(shape) == pytest.approx((front, back), abs=1e-5)


def test_the_file_is_in_mm_with_exact_surfaces_and_named_see_through_parts(empty_model, tmp_path):
    for part_number in ["ACT508-200-A", "LA1509", "LA1509"]:
        empty_model.add_lens(part_number)

    export = empty_model.save_step(tmp_path / "design")  # no extension

    assert export.file_path == tmp_path / "design.step" and export.solid_count == 4
    text = export.file_path.read_text()
    assert "SI_UNIT(.MILLI.,.METRE.)" in text
    assert "SPHERICAL_SURFACE" in text and "CYLINDRICAL_SURFACE" in text
    assert "SURFACE_STYLE_TRANSPARENT" in text
    for name in [
        "RayCrafter design",
        "ACT508-200-A",
        "ACT508-200-A element 1 (N-BK7)",
        "ACT508-200-A element 2 (N-SF2)",
        "LA1509 (1)",
        "LA1509 (2)",
    ]:
        assert f"'{name}'" in text


def test_what_has_no_glass_is_left_out_and_said_so(empty_model, tmp_path):
    empty_model.add_lens("LA1509")
    empty_model.insert_element(empty_model.make_paraxial_lens(50.0, z=200.0))
    empty_model.insert_element(PlacedAperture(diameter_mm=5.0, z=300.0))

    export = empty_model.save_step(tmp_path / "design.step")

    assert export.solid_count == 1
    assert len(export.left_out) == 2
    assert "Paraxial" in export.left_out[0] and "Apertures" in export.left_out[1]


def test_a_design_without_glass_is_refused(empty_model, tmp_path):
    empty_model.insert_element(empty_model.make_paraxial_lens(50.0, z=200.0))
    with pytest.raises(step_export.StepExportError, match="no lens with glass"):
        empty_model.save_step(tmp_path / "design.step")
    assert not (tmp_path / "design.step").exists()


def test_without_the_library_the_message_says_how_to_install_it(monkeypatch, tmp_path):
    monkeypatch.setattr(step_export, "step_available", lambda: False)
    with pytest.raises(step_export.StepExportError, match=r"raycrafter\[cad\]"):
        act508_model().save_step(tmp_path / "design.step")


def test_a_file_that_cannot_be_written_is_reported(tmp_path):
    with pytest.raises(step_export.StepExportError, match="Could not write"):
        act508_model().save_step(tmp_path / "no such folder" / "design.step")


def test_exporting_replaces_a_file_and_prints_nothing(tmp_path, capfd):
    """The MCP server talks on stdout, where OpenCascade prints statistics unless told not to."""
    target = tmp_path / "lentille été.step"  # a name that is not plain ASCII
    target.write_text("old")

    act508_model().save_step(target)

    assert target.read_text().startswith("ISO-10303-21;")
    assert list(tmp_path.iterdir()) == [target]  # no unfinished file is left behind
    assert capfd.readouterr().out == ""


def test_a_surface_narrower_than_the_lens_ends_in_a_flat_ring():
    # A hemisphere of radius 5 mm in a 6 mm radius cylinder, flat at the back.
    sphere, flat = surface(5.0), surface(math.inf)
    solid = step_kernel.glass_solid(sphere, 0.0, flat, 8.0, 6.0, 6.0)
    behind_the_ring = math.pi * 6.0**2 * (8.0 - 5.0)
    under_the_ring = math.pi * 6.0**2 * 5.0 - 2.0 / 3.0 * math.pi * 5.0**3
    flat_part = behind_the_ring
    hemisphere_part = math.pi * 6.0**2 * 5.0 - under_the_ring
    assert volume_mm3(solid) == pytest.approx(flat_part + hemisphere_part, rel=1e-7)


@pytest.mark.parametrize("flipped", [False, True])
@pytest.mark.parametrize("part_number", ["AL2550G-A", "ACL2520U-A", "67248"])
def test_an_aspheric_lens_has_the_volume_its_sag_says(empty_model, tmp_path, part_number, flipped):
    empty_model.add_lens(part_number)
    if flipped:
        empty_model.flip_lens(0)
    lens = empty_model.state.elements[0]
    (element,) = glass_elements(lens.surfaces_in_use(), lens.outside_semi_diameter_mm)

    export = empty_model.save_step(tmp_path / "asphere.step")

    # The volume between the two surfaces, summed over thin rings.
    edges = np.linspace(0.0, lens.outside_semi_diameter_mm, 200_001)
    heights = 0.5 * (edges[:-1] + edges[1:])
    thickness = (
        element.back_z
        + surface_sag(element.back, heights)
        - element.front_z
        - surface_sag(element.front, heights)
    )
    expected = np.sum(thickness * math.pi * np.diff(edges**2))
    assert volume_mm3(read_back(export.file_path)) == pytest.approx(expected, rel=1e-6)


@pytest.mark.parametrize("conic", [-2.0, -1.0, 0.8])
def test_a_conic_surface_makes_a_solid(conic):
    curved, flat = surface(10.0, conic=conic), surface(math.inf)
    solid = step_kernel.glass_solid(curved, 0.0, flat, 8.0, 6.0, 6.0)
    heights = np.linspace(0.0, 6.0, 200_001)
    middle = 0.5 * (heights[:-1] + heights[1:])
    sag = surface_sag(curved, middle)
    expected = np.sum((8.0 - sag) * math.pi * np.diff(heights**2))
    assert volume_mm3(solid) == pytest.approx(expected, rel=1e-6)


def test_a_narrower_face_is_flat_out_to_the_wider_one_s_edge():
    # Flat front 10 mm in radius; a back face of radius 20 mm that is clear to 6 mm (#146).
    solid = step_kernel.glass_solid(surface(math.inf), 0.0, surface(-20.0), 4.0, 10.0, 6.0)
    rim_depth = -sag_mm(-20.0, 6.0)
    cap = math.pi * rim_depth**2 * (3 * 20.0 - rim_depth) / 3
    under_sphere = math.pi * 6.0**2 * rim_depth - cap
    under_ring = math.pi * (10.0**2 - 6.0**2) * rim_depth
    expected = math.pi * 10.0**2 * 4.0 - under_sphere - under_ring
    assert volume_mm3(solid) == pytest.approx(expected, rel=1e-7)


def test_surfaces_that_cross_before_the_edge_are_refused():
    with pytest.raises(step_kernel.SolidError, match="cross"):
        step_kernel.glass_solid(surface(20.0), 0.0, surface(-20.0), 1.0, 10.0, 10.0)


def test_the_cad_library_is_not_loaded_until_a_file_is_written():
    code = "import sys, raycrafter.core.model; assert 'OCP' not in sys.modules"
    subprocess.run([sys.executable, "-c", code], check=True)


def solids_of(shape):
    """Every solid within a shape."""
    solids = []
    explorer = TopExp_Explorer(shape, TopAbs_SOLID)
    while explorer.More():
        solids.append(explorer.Current())
        explorer.Next()
    return solids


def centre_of(solid):
    properties = GProp_GProps()
    BRepGProp.VolumeProperties_s(solid, properties)
    centre = properties.CentreOfMass()
    return np.array([centre.X(), centre.Y(), centre.Z()])


def ray_segments(state, rings):
    """(start, end) of every straight stretch of every traced ray, up to where it is blocked."""
    segments = []
    for paths in trace_ray_bundles(state, rings):
        for points in ray_lines(paths):
            segments += [
                (start, end)
                for start, end in zip(points[:-1], points[1:])
                if np.linalg.norm(end - start) >= step_kernel.SHORTEST_ROD_MM
            ]
    return segments


def exported_rods(model, tmp_path, rings):
    """The solids that exporting the rays adds to the file: those that are not the lenses'."""
    lenses = solids_of(read_back(model.save_step(tmp_path / "lenses.step").file_path))
    both = solids_of(read_back(model.save_step(tmp_path / "rays.step", rings).file_path))
    lens_centres = [centre_of(solid) for solid in lenses]
    return [
        solid
        for solid in both
        if not any(np.allclose(centre_of(solid), centre, atol=1e-6) for centre in lens_centres)
    ]


def test_each_stretch_of_each_ray_is_a_solid_rod_in_its_place(tmp_path):
    """Solids, because viewers drew nothing for the bare lines first exported (#116)."""
    model = act508_model()
    model.add_field()
    model.state.fields[1].angle_deg = 2.0

    rods = exported_rods(model, tmp_path, rings=2)

    expected = ray_segments(model.state, 2)
    assert len(rods) == len(expected)
    # A cylinder's centre is the middle of its stretch, and its volume gives its length.
    found = sorted((*np.round(centre_of(rod), 4), round(volume_mm3(rod), 6)) for rod in rods)
    area = math.pi * (step_export.RAY_DIAMETER_MM / 2.0) ** 2
    wanted = sorted(
        (*np.round((start + end) / 2.0, 4), round(area * np.linalg.norm(end - start), 6))
        for start, end in expected
    )
    assert np.array(found) == pytest.approx(np.array(wanted), abs=2e-4)

    text = (tmp_path / "rays.step").read_text()
    assert "'Field 0 rays'" in text and "'Field 1 rays'" in text
    assert "GEOMETRIC_CURVE_SET" not in text  # no bare lines
    assert text.count("STYLED_ITEM(") >= len(rods)  # every rod carries a colour


def test_no_rays_are_exported_unless_asked_for(tmp_path):
    model = act508_model()
    export = model.save_step(tmp_path / "lenses.step")
    assert export.ray_count == 0 and " rays'" not in export.file_path.read_text()
    export = model.save_step(tmp_path / "rays.step", ray_rings=2)
    assert export.ray_count == step_export.rays_per_field(2) == 19


def test_a_blocked_ray_stops_where_it_is_blocked(empty_model, tmp_path):
    empty_model.add_lens("AC020-004-A")  # 2 mm across, in a 10 mm beam
    state = empty_model.state

    rods = exported_rods(empty_model, tmp_path, rings=3)

    boxes = [bounding_box(rod) for rod in rods]
    reaches_image = [high[2] for _low, high in boxes]
    outer = [high for low, high in boxes if math.hypot(*(low[:2] + high[:2]) / 2.0) > 4.0]
    assert max(reaches_image) == pytest.approx(state.image_z, abs=0.2)  # the inner rays
    assert outer and max(high[2] for high in outer) < state.image_z - 1.0


@pytest.mark.parametrize("rings", [-1, 7])
def test_the_number_of_ray_rings_is_limited(tmp_path, rings):
    with pytest.raises(step_export.StepExportError, match="ray rings"):
        act508_model().save_step(tmp_path / "design.step", ray_rings=rings)


# ------------------------------------------------------------------ fold mirrors (#155)
# Each solid is read back and compared with numbers worked out here: its volume, which a move
# must not change, and its bounding box.

LENS_Z = 100.0


def solid_boxes(shape):
    """(volume, lowest corner, highest corner) of each solid of a shape, in the file's mm."""
    solids = []
    explorer = TopExp_Explorer(shape, TopAbs_SOLID)
    while explorer.More():
        solid = explorer.Current()
        low, high = bounding_box(solid)
        solids.append((volume_mm3(solid), low, high))
        explorer.Next()
    return solids


def mirror_normal(incidence_deg, turn_deg):
    incidence, turn = math.radians(incidence_deg), math.radians(turn_deg)
    return np.array(
        [
            math.sin(incidence) * math.cos(turn),
            math.sin(incidence) * math.sin(turn),
            -math.cos(incidence),
        ]
    )


def reflect(vector, normal):
    return vector - 2.0 * np.dot(vector, normal) * normal


def light_path(mirrors):
    """Where the axis goes, worked out by reflecting the leg's axes in each mirror in turn.

    ``mirrors`` are (z, incidence, turn). Returns the legs, each as (axis point at ``anchor``, unit
    direction, anchor z), and the mirrors' normals in space."""
    axes = list(np.eye(3))
    point, anchor = np.zeros(3), 0.0
    legs, normals = [(point, axes[2], anchor)], []
    for z, incidence, turn in mirrors:
        point = point + (z - anchor) * axes[2]
        normal = sum(c * axis for c, axis in zip(mirror_normal(incidence, turn), axes))
        normals.append(normal)
        axes = [reflect(axis, normal) for axis in axes]
        anchor = z
        legs.append((point, axes[2], anchor))
    return legs, normals


def lens_boxes(lens, vertex, direction):
    """The bounding box of a lens whose front vertex is at ``vertex`` and axis along the unit
    ``direction``: along coordinate k a point at axial distance a and radius r reaches
    a d_k +- r sqrt(1 - d_k^2). The profile is sampled finely from the lens's own surfaces.
    Returns (volume, low, high) for each glass element."""
    radii = np.linspace(0.0, lens.semi_aperture, 4001)
    assert np.linalg.norm(direction) == pytest.approx(1.0, abs=1e-12)
    # Rounding leaves a component along an axis at up to 1 + 4e-16: no square root of -9e-16.
    reach = np.sqrt(np.maximum(1.0 - direction**2, 0.0))
    boxes = []
    for element in glass_elements(lens.surfaces_in_use(), lens.semi_aperture):
        axial = [
            z + np.array([sag_mm(surface.radius, r) for r in radii])
            for surface, z in ((element.front, element.front_z), (element.back, element.back_z))
        ]
        low = [min((a * d - radii * q).min() for a in axial) for d, q in zip(direction, reach)]
        high = [max((a * d + radii * q).max() for a in axial) for d, q in zip(direction, reach)]
        boxes.append(
            (
                exact_volume_mm3(element, lens.semi_aperture),
                vertex + np.array(low),
                vertex + np.array(high),
            )
        )
    return boxes


def plate_box(normal, incoming, point, thickness=3.0):
    """Volume and bounding box of the default mirror's elliptical plate in space.

    ``normal`` is the face's unit normal, ``incoming`` the light's direction towards it and
    ``point`` the axis point on the face. Across the tilt (perpendicular to both) the face
    reaches 12.7 mm each side, along it 12.7 sqrt(2) mm; the plate stands back from the face
    by ``thickness``, away from the light, along -normal."""
    across = np.cross(normal, incoming)
    across /= np.linalg.norm(across)
    along = np.cross(normal, across)
    half_across, half_along = 12.7, 12.7 * math.sqrt(2.0)
    spread = np.sqrt((half_across * across) ** 2 + (half_along * along) ** 2)
    back = -thickness * normal
    return (
        math.pi * half_across * half_along * thickness,
        point - spread + np.minimum(back, 0.0),
        point + spread + np.maximum(back, 0.0),
    )


def export_and_read(state_model, tmp_path, rings=0):
    export = state_model.save_step(tmp_path / "folded.step", ray_rings=rings)
    return export, read_back(export.file_path)


def folded_model(mirrors, last_lens_z, rays=False):
    """Lens A at LENS_Z, the mirrors (z, incidence, turn) behind it, then a LA1509 at
    ``last_lens_z`` (the origin of the path's distances: along the last leg)."""
    model = act508_model()
    model.state.elements = [model.make_lens("ACT508-200-A", LENS_Z)]
    model.state.elements += [
        fold_mirrors.make_mirror(z, incidence_deg=i, turn_deg=t) for z, i, t in mirrors
    ]
    model.state.elements.append(model.make_lens("LA1509-A", last_lens_z))
    model.state.source_z = LENS_Z
    model.state.image_z = last_lens_z + 60.0
    model.state.fields = [BeamField(diameter_mm=8.0)]
    return model


@pytest.mark.parametrize(
    "mirrors",
    [
        [(200.0, 45.0, 0.0)],  # one fold, turning towards +x
        [(200.0, 45.0, 90.0)],  # towards +y
        [(200.0, 45.0, 180.0)],
        [(200.0, 45.0, 270.0)],
        [(200.0, 45.0, 90.0), (260.0, 45.0, 0.0)],  # two folds: right-handed again
        [(200.0, 30.0, 45.0)],  # out of plane, at 30 degrees: the light turns by 120 degrees
        [(190.0, 40.0, 30.0), (250.0, 30.0, 120.0)],  # two folds out of plane
    ],
)
def test_lenses_and_mirror_plates_stand_where_the_fold_puts_them(tmp_path, mirrors):
    last_lens_z = mirrors[-1][0] + 50.0
    model = folded_model(mirrors, last_lens_z)
    export, shape = export_and_read(model, tmp_path)

    legs, normals = light_path(mirrors)
    lens_a, lens_b = model.state.lenses
    expected = lens_boxes(lens_a, np.array([0.0, 0.0, LENS_Z]), np.array([0.0, 0.0, 1.0]))
    last_point, last_direction, anchor = legs[-1]
    vertex = last_point + (last_lens_z - anchor) * last_direction
    expected += lens_boxes(lens_b, vertex, last_direction)
    for number, (z, incidence, turn) in enumerate(mirrors):
        point, direction, anchor = legs[number]
        # The mirror's own normal, in space, is that of the leg in front of it.
        expected.append(plate_box(normals[number], direction, point + (z - anchor) * direction))

    found = solid_boxes(shape)
    assert export.solid_count == 3 and export.mirror_count == len(mirrors)
    assert len(found) == len(expected)
    for volume, low, high in expected:
        # Each expected solid has exactly one found counterpart, with the same volume and box.
        matches = [
            item
            for item in found
            if item[0] == pytest.approx(volume, rel=1e-6)
            and item[1] == pytest.approx(low, abs=2e-3)
            and item[2] == pytest.approx(high, abs=2e-3)
        ]
        assert matches, (volume, low, high, found)


def test_two_folds_put_the_last_lens_where_arithmetic_says(tmp_path):
    """By hand: a 45 degree fold up (+y) at z = 200, one towards +x at 60 mm along y, then a
    lens 50 mm on: its front vertex is at (50, 60, 200) and its axis along +x."""
    model = folded_model([(200.0, 45.0, 90.0), (260.0, 45.0, 0.0)], 310.0)
    _, shape = export_and_read(model, tmp_path)
    lens_b = model.state.lenses[1]
    thickness = lens_b.thickness
    box = [item for item in solid_boxes(shape) if item[1][0] > 40.0]
    assert len(box) == 1  # the LA1509-A, the only solid out at x > 40 mm
    _, low, high = box[0]
    assert low[0] == pytest.approx(50.0, abs=1e-3)  # the convex front vertex
    assert high[0] == pytest.approx(50.0 + thickness, abs=1e-3)
    assert (low[1], high[1]) == pytest.approx((60.0 - 12.7, 60.0 + 12.7), abs=1e-3)
    assert (low[2], high[2]) == pytest.approx((200.0 - 12.7, 200.0 + 12.7), abs=1e-3)


def test_mirrors_are_named_plates_and_rays_bend_at_them(tmp_path):
    mirrors = [(200.0, 45.0, 90.0), (260.0, 45.0, 0.0)]
    model = folded_model(mirrors, 310.0)
    model.state.fields = [BeamField(diameter_mm=8.0)]
    model.state.elements[1].label = "Steering mirror"
    export, shape = export_and_read(model, tmp_path, rings=1)

    text = export.file_path.read_text()
    assert "'Steering mirror'" in text and "'Fold mirror'" in text
    assert export.ray_count == 7 and export.mirror_count == 2
    # The rays go on past the second mirror: along +x, to the image plane 60 mm on from it,
    # at x = 60 (the central ray) and past the plates and lenses of the first leg.
    low, high = bounding_box(shape)
    assert high[0] >= 60.0 - 1e-6
    assert high[1] >= 60.0 - 1e-6  # the first fold took them up to y = 60
    # The scene's polylines, which the rods follow, bend on the faces: a rod goes up the y leg.
    rods = [item for item in solid_boxes(shape) if item[0] < 1.0]  # thin rods, not glass
    assert rods
    assert max(high_corner[1] for _, _, high_corner in rods) == pytest.approx(
        60.0, abs=1.0
    )  # beam is narrow


@pytest.mark.parametrize("tilt_x_deg, tilt_y_deg", [(30.0, 0.0), (0.0, -30.0)])
def test_a_tilted_plate_is_turned_about_its_centre(empty_model, tmp_path, tilt_x_deg, tilt_y_deg):
    radius_mm, thickness_mm, front_z = 12.5, 2.0, 40.0
    empty_model.insert_element(
        empty_model.make_window(diameter_mm=2 * radius_mm, thickness_mm=thickness_mm, z=front_z)
    )
    empty_model.state.image_z = 100.0
    empty_model.set_plate_tilt(0, tilt_x_deg, tilt_y_deg)
    exported = step_export.export_step(empty_model.state, tmp_path / "plate.step")
    shape = read_back(exported.file_path)
    low, high = bounding_box(shape)
    angle = math.radians(30.0)
    half_depth = radius_mm * math.sin(angle) + thickness_mm / 2 * math.cos(angle)
    centre_z = front_z + thickness_mm / 2
    assert (low[2] + high[2]) / 2 == pytest.approx(centre_z, abs=1e-3)
    assert high[2] - low[2] == pytest.approx(2 * half_depth, abs=1e-3)
    narrowed = 0 if tilt_y_deg else 1  # tilted about y, the plate narrows along x
    half_width = radius_mm * math.cos(angle) + thickness_mm / 2 * math.sin(angle)
    assert high[narrowed] - low[narrowed] == pytest.approx(2 * half_width, abs=1e-3)
    assert high[1 - narrowed] - low[1 - narrowed] == pytest.approx(2 * radius_mm, abs=1e-3)
    assert volume_mm3(shape) == pytest.approx(math.pi * radius_mm**2 * thickness_mm, rel=1e-6)


@pytest.mark.parametrize("rotation_deg", [30.0, 90.0])
@pytest.mark.parametrize("tilt", [(30.0, 0.0), (0.0, -30.0)])
@pytest.mark.parametrize("mirrors", [[], [40.0], [30.0, 50.0]])
def test_a_tilted_rectangular_plate_stands_as_the_3d_view_draws_it(
    empty_model, tmp_path, rotation_deg, tilt, mirrors
):
    """#438: after no, one (a left-handed leg) and two fold mirrors, every point of the 3D
    view's mesh lies on the STEP solid: the turn about the axis is made once."""
    state = empty_model.state
    for z in mirrors:
        empty_model.insert_element(fold_mirrors.make_mirror(z, incidence_deg=45.0))
    empty_model.insert_element(empty_model.make_window(diameter_mm=25.0, thickness_mm=2.0, z=80.0))
    plate = state.elements[-1]
    plate.rectangle_mm, plate.semi_aperture = (16.0, 6.0), 3.0
    plate.rotation_deg = rotation_deg
    state.image_z = 150.0
    empty_model.set_plate_tilt(len(mirrors), *tilt)
    shape = read_back(empty_model.save_step(tmp_path / "plate.step").file_path)
    (drawn,) = [item for item in build_scene(state).objects if item.name == plate.part_number]
    points = np.concatenate([mesh.vertices for mesh in drawn.meshes])
    for point in points[:: max(1, len(points) // 60)]:
        vertex = BRepBuilderAPI_MakeVertex(gp_Pnt(*(float(value) for value in point))).Vertex()
        assert BRepExtrema_DistShapeShape(vertex, shape).Value() < 1e-3
    explorer, volumes = TopExp_Explorer(shape, TopAbs_SOLID), []
    while explorer.More():
        volumes.append(volume_mm3(TopoDS.Solid(explorer.Current())))
        explorer.Next()
    assert min(abs(volume - 16.0 * 6.0 * 2.0) for volume in volumes) < 1e-3


# ------------------------------------------------------------------ curved mirrors (#385)
# A curved mirror is a solid with its real face: its volume is worked out here from the face's
# formula, and the real rays' hit points in space, traced apart from the CAD kernel, lie on it.

CURVED_MIRROR_Z = 100.0
FACE_STEP_MM = 0.05  # either side of a hit along the ray: out of the mirror before, in after


def curved_mirror_state(kind, folded_first):
    """A 10 mm beam onto a curved mirror, alone or after a fold mirror at 45 degrees (whose
    leg behind it is left-handed). ``kind``: a concave sphere, a convex ellipsoid, or an
    off-axis parabola (RFL 50.8 mm) focusing or collimating at 90 degrees, or at 5 degrees,
    when its cut-out holds its parent's vertex."""
    model = OpticalModel(empty=True)
    state = model.state
    if kind == "concave sphere":
        mirror = fold_mirrors.make_mirror(CURVED_MIRROR_Z, radius_mm=200.0, diameter_mm=25.4)
    elif kind == "convex ellipsoid":
        mirror = fold_mirrors.make_mirror(
            CURVED_MIRROR_Z, radius_mm=-80.0, conic=0.6, diameter_mm=25.4
        )
    else:
        angle_deg = 5.0 if kind == "OAP holding its parent's vertex" else 90.0
        settings = fold_mirrors.off_axis_settings(50.8, angle_deg, kind == "collimating OAP")
        mirror = fold_mirrors.make_mirror(
            CURVED_MIRROR_Z, **settings, diameter_mm=25.4, turn_deg=0.0
        )
    if folded_first:
        state.elements.append(fold_mirrors.make_mirror(60.0, incidence_deg=45.0, turn_deg=90.0))
    state.elements.append(mirror)
    state.source_z = 30.0
    state.image_z = CURVED_MIRROR_Z + 50.0
    state.fields = [BeamField(diameter_mm=10.0, wavelength_nm=550.0)]
    return model


def curved_mirror_volume_mm3(mirror):
    """The volume of the curved mirror solid the 3D view draws: its face, a flat back
    MIRROR_THICKNESS_MM (3 mm) behind the face's furthest point, and the walls between.

    Centred: the integral of (back - face) over the round face. Off axis: in the parent's
    axes the face is z = -r^2 / (4 f) over the disc about the axis point at h = 2 f tan(theta
    / 2), f = RFL (1 + cos theta) / 2, so the volume is pi R^2 back + pi R^2 (h^2 + R^2 / 2)
    / (4 f), the back 3 mm behind the face's point nearest the parent's axis."""
    radius = 0.5 * mirror.diameter_mm
    if mirror.is_off_axis:
        theta = math.radians(mirror.off_axis_deg)
        focal = 0.5 * 50.8 * (1.0 + math.cos(theta))  # the parent's
        h = 2.0 * focal * math.tan(0.5 * theta)
        back = -(max(h - radius, 0.0) ** 2) / (4.0 * focal) + 3.0
        return math.pi * radius**2 * back + math.pi * radius**2 * (h**2 + radius**2 / 2) / (
            4.0 * focal
        )
    curvature = 1.0 / mirror.radius_mm
    heights = np.linspace(0.0, radius, 20001)
    sag = (
        curvature
        * heights**2
        / (1.0 + np.sqrt(1.0 - (1.0 + mirror.conic) * curvature**2 * heights**2))
    )
    face = -sag  # the real face: a concave one curves back towards the light
    back = max(face[-1], 0.0) + 3.0
    return float(np.trapezoid(2.0 * math.pi * heights * (back - face), heights))


def _point(point):
    return gp_Pnt(*(float(value) for value in point))


def distance_to_surface_mm(point, solid):
    """How far a point is from the solid's surface (its shell): to the solid itself, a point
    inside would be 0 away."""
    shell = TopExp_Explorer(solid, TopAbs_SHELL).Current()
    vertex = BRepBuilderAPI_MakeVertex(_point(point)).Vertex()
    return BRepExtrema_DistShapeShape(vertex, shell).Value()


def is_inside(point, solid):
    state = BRepClass3d_SolidClassifier(solid, _point(point), 1e-7).State()
    assert state in (TopAbs_IN, TopAbs_OUT)
    return state == TopAbs_IN


@pytest.mark.parametrize(
    "kind",
    [
        "concave sphere",
        "convex ellipsoid",
        "focusing OAP",
        "collimating OAP",
        "OAP holding its parent's vertex",
    ],
)
@pytest.mark.parametrize("folded_first", [False, True])
def test_a_curved_mirror_is_a_solid_with_its_real_face_where_the_rays_meet_it(
    tmp_path, kind, folded_first
):
    model = curved_mirror_state(kind, folded_first)
    state = model.state
    mirror = state.elements[-1]
    export, shape = export_and_read(model, tmp_path)

    assert export.solid_count == 0 and export.mirror_count == len(state.elements)
    assert export.left_out == []
    expected = curved_mirror_volume_mm3(mirror)
    solids = [
        solid
        for solid in solids_of(shape)
        if volume_mm3(solid) == pytest.approx(expected, rel=1e-5)
    ]
    assert len(solids) == 1

    # Every real ray meets the mirror on the solid's face, in space.
    paths = trace_ray_bundles(state, 3)[0]
    in_space = rays_in_space(state, fold_path.legs(state), paths)
    row = state.surface_range(len(state.elements) - 1)[0]
    hits, before = (
        np.column_stack([in_space.x[number], in_space.y[number], in_space.z[number]])
        for number in (row, row - 1)
    )
    arrived = np.all(np.isfinite(hits), axis=1)
    hits, before = hits[arrived], before[arrived]
    assert len(hits) == 37
    incoming = (hits - before) / np.linalg.norm(hits - before, axis=1, keepdims=True)
    for hit, direction in zip(hits, incoming):
        # On the face: on the surface, outside just before it along the ray, inside just after
        assert distance_to_surface_mm(hit, solids[0]) < 1e-4
        assert not is_inside(hit - FACE_STEP_MM * direction, solids[0])
        assert is_inside(hit + FACE_STEP_MM * direction, solids[0])


def test_a_design_of_mirrors_alone_is_exported(tmp_path):
    model = curved_mirror_state("concave sphere", folded_first=True)
    export = model.save_step(tmp_path / "mirrors.step")
    assert export.mirror_count == 2 and export.solid_count == 0


# ------------------------------------------------------- cylindrical and rectangular lenses


def cylinder_model(part_number, turn_deg=0.0, mirrors=()):
    """A catalogue cylinder (#365) at z = 100 mm, turned ``turn_deg`` about its axis, behind
    the fold mirrors (z, incidence, turn), if any."""
    model = act508_model()
    model.state.elements = [
        fold_mirrors.make_mirror(z, incidence_deg=i, turn_deg=t) for z, i, t in mirrors
    ]
    lens = model.make_lens(part_number, 100.0)
    lens.rotation_deg = turn_deg
    model.state.elements.append(lens)
    model.state.source_z = 0.0
    model.state.image_z = 200.0
    model.state.fields = [BeamField(diameter_mm=8.0)]
    return model


def pcx_cylinder_volume_mm3(radius, centre_mm, width, height):
    """A plano-convex cylinder's volume: its width times the area of its section in y-z,
    the rectangle of its centre thickness less the sag's integral across its height."""
    half = height / 2.0
    root = math.sqrt(radius**2 - half**2)
    # The integral of sqrt(R^2 - y^2) from -a to a is a sqrt(R^2 - a^2) + R^2 asin(a / R).
    sag_integral = 2.0 * half * radius - (half * root + radius**2 * math.asin(half / radius))
    return width * (height * centre_mm - sag_integral)


@pytest.mark.parametrize("turn_deg, extent_x, extent_y", [(0.0, 22.0, 20.0), (90.0, 20.0, 22.0)])
def test_a_rectangular_cylinder_has_its_volume_and_turns_with_the_lens(
    tmp_path, turn_deg, extent_x, extent_y
):
    """#475: LJ1075L1-A, 22 x 20 mm, power in y (R 12.86 mm): the textbook volume, and its
    rectangle turned with the lens."""
    model = cylinder_model("LJ1075L1-A", turn_deg)
    (lens,) = model.state.lenses
    front, back = lens.surfaces_in_use()
    convex = front if not math.isinf(front.radius) else back
    expected = pcx_cylinder_volume_mm3(abs(convex.radius), front.thickness_after, 22.0, 20.0)

    shape = read_back(model.save_step(tmp_path / "cylinder.step").file_path)
    assert volume_mm3(shape) == pytest.approx(expected, rel=1e-5)
    low, high = bounding_box(shape)
    assert high - low == pytest.approx([extent_x, extent_y, front.thickness_after], abs=1e-3)


def test_a_round_cylindrical_doublet_has_the_volume_its_sags_say(tmp_path):
    """#475: ACY254-100-A, a round cylindrical achromat of two glasses: each element's volume
    against its thickness summed over the disc (midpoints of a fine grid)."""
    model = cylinder_model("ACY254-100-A")
    (lens,) = model.state.lenses
    export = model.save_step(tmp_path / "achromat.step")
    assert export.solid_count == 2 and not any("ylindrical" in note for note in export.left_out)
    solids = list(solids_of(read_back(export.file_path)))
    count = 1600
    step = 2.0 * lens.semi_aperture / count
    middles = -lens.semi_aperture + step * (np.arange(count) + 0.5)
    x, y = np.meshgrid(middles, middles)
    inside = np.hypot(x, y) <= lens.semi_aperture
    expected = []
    for element in glass_elements(lens.surfaces_in_use(), lens.semi_aperture):
        thickness = (
            element.back_z
            + surface_sag_xy(element.back, x, y)
            - element.front_z
            - surface_sag_xy(element.front, x, y)
        )
        expected.append(float(thickness[inside].sum() * step**2))
    assert sorted(volume_mm3(solid) for solid in solids) == pytest.approx(
        sorted(expected), rel=5e-4
    )


@pytest.mark.parametrize("turn_deg", [0.0, 30.0, 90.0])
@pytest.mark.parametrize(
    "mirrors",
    [(), [(50.0, 45.0, 0.0)], [(40.0, 45.0, 90.0), (70.0, 30.0, 45.0)]],
)
def test_a_turned_cylinder_stands_as_the_3d_view_draws_it(tmp_path, turn_deg, mirrors):
    """#475: every point of the 3D view's mesh of a turned rectangular cylinder, after no, one
    (a left-handed leg) and two fold mirrors, lies on the STEP file's solid."""
    model = cylinder_model("LJ1075L1-A", turn_deg, mirrors)
    shape = read_back(model.save_step(tmp_path / "turned.step").file_path)
    (drawn,) = [item for item in build_scene(model.state).objects if item.name == "LJ1075L1-A"]
    points = np.concatenate([mesh.vertices for mesh in drawn.meshes])
    for point in points[:: max(1, len(points) // 60)]:
        vertex = BRepBuilderAPI_MakeVertex(gp_Pnt(*(float(value) for value in point))).Vertex()
        assert BRepExtrema_DistShapeShape(vertex, shape).Value() < 1e-3


def mesh_volume_mm3(shape, deflection_mm=1e-3):
    """A solid's volume from a fine triangle mesh of its surface (the divergence theorem):
    OCC's own integration wanders on a section pushed along x (``_section_pushed_along_x``)."""
    BRepMesh_IncrementalMesh(shape, deflection_mm, False, 0.05, True)
    total = 0.0
    explorer = TopExp_Explorer(shape, TopAbs_FACE)
    while explorer.More():
        face = TopoDS.Face(explorer.Current())
        location = TopLoc_Location()
        triangles = BRep_Tool.Triangulation_s(face, location)
        move = location.Transformation()
        nodes = [triangles.Node(n).Transformed(move) for n in range(1, triangles.NbNodes() + 1)]
        points = np.array([[node.X(), node.Y(), node.Z()] for node in nodes])
        for number in range(1, triangles.NbTriangles() + 1):
            first, second, third = triangles.Triangle(number).Get()
            if face.Orientation() == TopAbs_REVERSED:
                second, third = third, second
            corners = points[[first - 1, second - 1, third - 1]]
            total += np.dot(corners[0], np.cross(corners[1], corners[2])) / 6.0
        explorer.Next()
    return total


@pytest.mark.parametrize("part_number", ["47627", "54087"])
def test_a_rod_lens_is_a_round_rod(tmp_path, part_number):
    """#475 review: Edmund's rod lenses, two half-cylinders of radius half the height meeting
    at their rims: a rod of round section, as long as the lens is wide (a cut to the outline
    met their faces at a tangent)."""
    model = act508_model()
    lens = model.make_lens(part_number, 100.0, vendor="Edmund Optics")
    model.state.elements = [lens]
    model.state.fields = [BeamField(diameter_mm=0.5)]
    model.state.image_z = 150.0
    shape = read_back(model.save_step(tmp_path / "rod.step").file_path)
    width, height = lens.rectangle_mm
    assert mesh_volume_mm3(shape) == pytest.approx(math.pi * (height / 2) ** 2 * width, rel=1e-3)
    low, high = bounding_box(shape)
    assert high - low == pytest.approx([width, height, height], abs=1e-3)


def test_a_polygon_mirror_is_a_prism_of_its_corners(tmp_path):
    """#451: a scanner's plate (the GVS002's slow mirror, its corners off the axis point) is a
    prism whose volume is its area times 3 mm and whose box is that of its corners: from the
    axis point on the face, u along x and v along the way the light turns (up, +y and +z at
    45 degrees), the plate standing back from the face by 3 mm."""
    corners = ((1.9, -5.0), (3.4, -2.0), (3.4, 2.0), (1.9, 5.0), (-1.6, 5.0), (-4.6, 2.0))
    model = folded_model([(200.0, 45.0, 90.0)], 260.0)
    model.state.elements[1] = fold_mirrors.make_mirror(
        200.0, turn_deg=90.0, shape="polygon", outline_mm=corners
    )
    _, shape = export_and_read(model, tmp_path)

    along = np.array([0.0, 1.0, 1.0]) / math.sqrt(2.0)
    back = np.array([0.0, -1.0, 1.0]) / math.sqrt(2.0) * 3.0
    face = [
        np.array([0.0, 0.0, 200.0]) + u * np.array([1.0, 0.0, 0.0]) + v * along for u, v in corners
    ]
    both = np.array(face + [corner + back for corner in face])
    area = 0.5 * sum(
        u1 * v2 - u2 * v1
        for (u1, v1), (u2, v2) in zip(corners, corners[1:] + corners[:1], strict=True)
    )
    plates = [item for item in solid_boxes(shape) if item[0] == pytest.approx(area * 3.0, rel=1e-6)]
    assert len(plates) == 1
    _, low, high = plates[0]
    assert low == pytest.approx(both.min(axis=0), abs=2e-3)
    assert high == pytest.approx(both.max(axis=0), abs=2e-3)
