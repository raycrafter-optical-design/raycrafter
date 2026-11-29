"""Mounts as CAD shapes: exporting them, reading vendor STEP files and finding clashes.

There are no vendor files here: each "vendor" file is a simple mount written by RayCrafter and
then turned and shifted, so that it has the arbitrary origin and orientation a real one has.
"""

import math
import subprocess
import sys

import numpy as np
import pytest

from raycrafter.core import mount_files, step_export, step_kernel
from raycrafter.core.model import OpticalModel
from raycrafter.core.mount_state import (
    FRAME_AXES,
    Bore,
    MatingFrame,
    Mount,
    MountShape,
    frame_rotation,
)

TUBE = mount_files.GENERIC_MOUNTS["Tube for 25.4 mm optics"]
PLATE = mount_files.GENERIC_MOUNTS["Plate for 25.4 mm optics"]


def volume_mm3(shape):
    return step_kernel.common_volume(shape, shape)


def write_vendor_file(path, shape, rotation, shift):
    """Write a shape to a STEP file after turning it by ``rotation`` and shifting it."""
    turned = step_kernel.moved(shape, rotation, (0.0, 0.0, 0.0))
    inverse = np.array(rotation, dtype=float).T
    shifted = step_kernel.moved(turned, origin=tuple(-np.array(shift)))
    assert np.allclose(inverse @ np.array(rotation, dtype=float), np.eye(3))
    step_kernel.write_assembly(
        "part", [step_kernel.Part("part", "#888888", [("p", shifted)])], path
    )


def stepped_tube():
    """A 30 mm tube, 40 mm across: a 25.4 mm bore with a 20 mm ring over its last 4 mm."""
    return step_kernel.mount_solid(False, 40.0, 30.0, [(0.0, 26.0, 25.4), (26.0, 30.0, 20.0)])


@pytest.mark.parametrize("axis", FRAME_AXES)
def test_a_mating_frame_turns_its_axis_onto_the_optical_axis(axis):
    direction = np.zeros(3)
    direction["xyz".index(axis[1])] = 1.0 if axis[0] == "+" else -1.0
    for roll in [0.0, 30.0]:
        rotation = np.array(frame_rotation(MatingFrame((0, 0, 0), axis, roll)))
        assert rotation @ direction == pytest.approx([0.0, 0.0, 1.0])
        assert rotation.T @ rotation == pytest.approx(np.eye(3))
        assert np.linalg.det(rotation) == pytest.approx(1.0)


@pytest.mark.parametrize("mount", [TUBE, PLATE], ids=["tube", "plate"])
def test_a_simple_mount_is_exported_with_its_bore_cut_out(mount, tmp_path):
    model = OpticalModel()
    model.add_mount(mount, 40.0)

    export = model.save_step(tmp_path / "design.step")

    assert export.mount_count == 1 and export.solid_count == 2 and export.left_out == []
    outline = mount.outer_size_mm**2 * (1.0 if mount.shape == MountShape.SQUARE else math.pi / 4.0)
    expected = mount.length_mm * (outline - math.pi * mount.bores[0].diameter_mm ** 2 / 4.0)
    mount_only = OpticalModel()
    mount_only.state.elements.clear()
    mount_only.add_mount(mount, 40.0)
    shape = step_kernel.read_step(mount_only.save_step(tmp_path / "mount.step").file_path)
    assert volume_mm3(shape) == pytest.approx(expected, rel=1e-7)
    low, high = step_kernel.bounding_box(shape)
    assert (low[2], high[2]) == pytest.approx((40.0, 40.0 + mount.length_mm), abs=1e-5)
    assert f"'{mount.name}'" in export.file_path.read_text()


@pytest.mark.parametrize(
    "rotation, expected_axis",
    [
        (((1, 0, 0), (0, 1, 0), (0, 0, 1)), "+z"),
        (((0, 0, 1), (0, 1, 0), (-1, 0, 0)), "+x"),  # the tube's axis is along the file's x
        (((1, 0, 0), (0, 0, 1), (0, -1, 0)), "+y"),
    ],
)
def test_a_vendor_file_is_described_by_its_holes(tmp_path, rotation, expected_axis):
    path = tmp_path / "VENDOR1.step"
    write_vendor_file(path, stepped_tube(), rotation, (12.0, -7.0, 33.0))

    mount = OpticalModel().mount_from_step(path)

    assert (mount.name, mount.step_file) == ("VENDOR1", str(path.resolve()))
    assert mount.frame.axis == expected_axis and mount.shape == MountShape.ROUND
    assert (mount.length_mm, mount.outer_size_mm) == pytest.approx((30.0, 40.0), abs=1e-3)
    assert mount.bores == [Bore(0.0, 26.0, 25.4), Bore(26.0, 4.0, 20.0)]
    # Placed by its frame, the file's shape lies where the mount says it does.
    shape = step_kernel.moved(
        step_kernel.read_step(path), frame_rotation(mount.frame), mount.frame.origin_mm
    )
    low, high = step_kernel.bounding_box(shape)
    assert low == pytest.approx([-20.0, -20.0, 0.0], abs=1e-4)
    assert high == pytest.approx([20.0, 20.0, 30.0], abs=1e-4)


def test_the_axis_of_a_vendor_file_can_be_turned_round(tmp_path):
    path = tmp_path / "tube.step"
    write_vendor_file(path, stepped_tube(), ((1, 0, 0), (0, 1, 0), (0, 0, 1)), (0, 0, 0))

    mount = OpticalModel().mount_from_step(path, axis="-z", name="turned")

    assert mount.name == "turned"
    assert mount.bores == [Bore(0.0, 4.0, 20.0), Bore(4.0, 26.0, 25.4)]  # the ring is in front


def test_a_square_vendor_part_is_found_to_be_square(tmp_path):
    path = tmp_path / "plate.step"
    plate = step_kernel.mount_solid(True, 41.0, 9.0, [(0.0, 9.0, 25.4)])
    write_vendor_file(path, plate, ((1, 0, 0), (0, 1, 0), (0, 0, 1)), (5, 5, 5))

    mount = OpticalModel().mount_from_step(path)

    assert mount.shape == MountShape.SQUARE and mount.outer_size_mm == pytest.approx(41.0)
    assert mount.bores == [Bore(0.0, 9.0, 25.4)]


def test_a_vendor_mount_clips_and_exports_with_its_own_shape(tmp_path):
    path = tmp_path / "tube.step"
    write_vendor_file(path, stepped_tube(), ((0, 0, 1), (0, 1, 0), (-1, 0, 0)), (50, 0, 0))
    model = OpticalModel()
    model.state.elements.clear()
    model.add_mount(model.mount_from_step(path), 60.0)

    export = model.save_step(tmp_path / "design.step")

    shape = step_kernel.read_step(export.file_path)
    assert volume_mm3(shape) == pytest.approx(volume_mm3(stepped_tube()), rel=1e-7)
    low, high = step_kernel.bounding_box(shape)
    assert (low[2], high[2]) == pytest.approx((60.0, 90.0), abs=1e-4)
    assert [ring.diameter_mm for ring in model.state.bore_surfaces()] == [25.4, 25.4, 20.0, 20.0]

    path.unlink()  # without the file the simple shape stands in, and the export says so
    export = model.save_step(tmp_path / "again.step")
    assert "was not found" in export.left_out[-1]


@pytest.mark.parametrize(
    "contents, reason", [(None, "could not be read"), ("not STEP", "could not be read")]
)
def test_a_file_that_is_not_step_is_refused(tmp_path, capfd, contents, reason):
    path = tmp_path / "bad.step"
    if contents:
        path.write_text(contents)
    with pytest.raises(step_export.StepExportError, match=reason):
        OpticalModel().mount_from_step(path)
    assert capfd.readouterr().out == ""  # stdout is the MCP server's channel


def test_a_solid_block_has_no_bore_to_offer(tmp_path):
    path = tmp_path / "block.step"
    block = step_kernel.mount_solid(True, 20.0, 10.0, [])
    write_vendor_file(path, block, ((1, 0, 0), (0, 1, 0), (0, 0, 1)), (0, 0, 0))
    with pytest.raises(step_export.StepExportError, match="No round hole"):
        OpticalModel().mount_from_step(path)


# ------------------------------------------------------------------------- clashes


def lens_model():
    """A single 25.4 mm lens, LA1509 (3.59 mm thick), with its front at 100 mm."""
    model = OpticalModel()
    model.state.elements.clear()
    model.insert_element(model.make_lens("LA1509", 100.0))
    return model


def test_a_lens_seated_in_a_bore_of_its_diameter_is_not_a_clash():
    model = lens_model()
    model.add_mount(TUBE, 90.0)
    report = model.find_clashes()
    assert report.clashes == [] and report.summary() == "No parts overlap."


def test_a_lens_wider_than_the_bore_clashes_by_the_overlapping_volume():
    model = lens_model()
    model.add_mount(Mount("narrow", 30.0, 40.0, [Bore(0.0, 30.0, 20.0)]), 90.0)

    report = model.find_clashes()

    assert [(clash.first, clash.second) for clash in report.clashes] == [("LA1509", "narrow")]
    # The part of the lens further than 10 mm from the axis: its volume less its middle's.
    lens = model.state.elements[0]
    front, back = lens.surfaces
    heights = np.linspace(10.0, 12.7, 20001)
    radius = front.radius
    sag = radius - np.sqrt(radius**2 - heights**2)
    thickness = front.thickness_after - sag  # LA1509 has a flat back
    ring = float(np.trapezoid(2 * math.pi * heights * thickness, heights))
    assert report.clashes[0].volume_mm3 == pytest.approx(ring, rel=1e-5)


def test_mounts_clash_with_each_other_only_where_they_overlap():
    model = lens_model()
    model.state.elements.clear()
    model.add_mount(TUBE, 40.0)
    model.add_mount(TUBE, 65.0)  # end to end: touching
    assert model.find_clashes().clashes == []
    model.move_mount(1, 60.0)
    report = model.find_clashes()
    overlap = 5.0 * math.pi * (TUBE.outer_size_mm**2 - 25.4**2) / 4.0
    assert report.clashes[0].volume_mm3 == pytest.approx(overlap, rel=1e-6)
    assert report.clashes[0].first.endswith("(1)") and report.clashes[0].second.endswith("(2)")


def test_overlapping_lenses_clash():
    model = lens_model()
    model.state.elements.append(model.make_lens("LA1509", 101.0))
    assert len(model.find_clashes().clashes) == 1


def test_the_cad_library_never_writes_to_stdout(tmp_path):
    """stdout is the MCP server's channel. A separate process, so that text the library
    buffers and writes only as it exits is caught too."""
    (tmp_path / "half.step").write_text("ISO-10303-21;\nDATA;\n#1=NONSENSE(;\n")
    code = """if True:
        import sys
        from pathlib import Path
        from raycrafter.core.model import OpticalModel
        folder = Path(sys.argv[1])
        model = OpticalModel()
        model.add_mount(model.available_mounts()["Tube for 25.4 mm optics"], 40.0)
        model.save_step(folder / "ok.step", ray_rings=1)
        model.find_clashes()
        model.mount_from_step(folder / "ok.step")
        try:
            model.mount_from_step(folder / "half.step")
        except ValueError:
            pass
    """
    result = subprocess.run(
        [sys.executable, "-c", code, str(tmp_path)], check=True, capture_output=True
    )
    assert result.stdout == b""
