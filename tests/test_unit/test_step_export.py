"""STEP export of the lenses (#115), checked by reading the files back with the CAD kernel."""

import math
import subprocess
import sys

import numpy as np
import pytest
from OCP.Bnd import Bnd_Box
from OCP.BRepBndLib import BRepBndLib
from OCP.BRepGProp import BRepGProp
from OCP.GProp import GProp_GProps
from OCP.STEPControl import STEPControl_Reader
from OCP.TopAbs import TopAbs_SOLID
from OCP.TopExp import TopExp_Explorer

from raycrafter.core import step_export, step_kernel
from raycrafter.core.analysis import trace_ray_bundles
from raycrafter.core.model import OpticalModel
from raycrafter.core.prescription import LensSurface, glass_elements, surface_sag
from raycrafter.core.scene import ray_lines
from raycrafter.core.state import PlacedAperture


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
    model = OpticalModel()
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
        OpticalModel().save_step(tmp_path / "design.step")


def test_a_file_that_cannot_be_written_is_reported(tmp_path):
    with pytest.raises(step_export.StepExportError, match="Could not write"):
        OpticalModel().save_step(tmp_path / "no such folder" / "design.step")


def test_exporting_replaces_a_file_and_prints_nothing(tmp_path, capfd):
    """The MCP server talks on stdout, where OpenCascade prints statistics unless told not to."""
    target = tmp_path / "lentille été.step"  # a name that is not plain ASCII
    target.write_text("old")

    OpticalModel().save_step(target)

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
    (element,) = glass_elements(lens.surfaces_in_use(), lens.semi_aperture)

    export = empty_model.save_step(tmp_path / "asphere.step")

    # The volume between the two surfaces, summed over thin rings.
    edges = np.linspace(0.0, lens.semi_aperture, 200_001)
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
    model = OpticalModel()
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
    model = OpticalModel()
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
        OpticalModel().save_step(tmp_path / "design.step", ray_rings=rings)
