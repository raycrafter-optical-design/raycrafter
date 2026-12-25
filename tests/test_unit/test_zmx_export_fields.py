"""Which side of the axis the fields of a written ZMX file are on (#518)."""

import warnings
from dataclasses import replace

import numpy as np
import pytest
from optiland.fileio import load_zemax_file

from raycrafter.core.apertures import make_aperture
from raycrafter.core.fold_mirrors import make_mirror, off_axis_settings
from raycrafter.core.model import OpticalModel
from raycrafter.core.oap_parts import make_catalogue_mirror
from raycrafter.core.optic_builder import build_optic
from raycrafter.core.placement import make_lens
from raycrafter.core.ray_launch import launch_fields_reporting, trace_rays
from raycrafter.core.state import (
    BeamField,
    MirrorScan,
    ObjectPoint,
    ObstructionShape,
    OpticalState,
    PlacedLens,
    PlacedObstruction,
    VignettingFactors,
)
from raycrafter.core.windows import make_window
from raycrafter.core.zmx_export import save_zmx
from raycrafter.core.zmx_export_fields import (
    exported_heights,
    exported_tilts,
    is_round_about_axis,
    signs_matter,
)
from raycrafter.core.zmx_import import load_zmx
from raycrafter.core.zmx_left_out import left_out_of_zmx
from raycrafter.lenscatalog import vendors

CATALOG = vendors.load_catalog()


def bench(*extra, fields, lens: str = "AC254-050-A") -> OpticalState:
    """An achromat with the given elements behind it, and the image 60 mm behind it."""
    first = make_lens(CATALOG[lens], 50.0)
    for number, element in enumerate(extra):
        element.z = first.back_z + 8.0 + 12.0 * number
    return OpticalState(
        elements=[first, *extra], image_z=first.back_z + 60.0, fields=list(fields), source_z=40.0
    )


def beams(*angles: tuple[float, float]) -> list[BeamField]:
    return [BeamField(diameter_mm=5.0, angle_deg=y, angle_x_deg=x) for y, x in angles]


def plate(tilt_x_deg: float = 0.0, tilt_y_deg: float = 0.0) -> PlacedLens:
    window = make_window(diameter_mm=25.0, thickness_mm=6.0, material="N-BK7", z=0.0)
    window.tilt_x_deg, window.tilt_y_deg = tilt_x_deg, tilt_y_deg
    return window


def chief_rays_mm(state: OpticalState) -> list[tuple[float, float]]:
    """Where the ray through the centre of each field's beam meets the image (x, y)."""
    optic, centre = build_optic(state), np.zeros(1)
    launched, _ = launch_fields_reporting(state, list(state.fields), optic, centre, centre)
    for rays in launched:
        trace_rays(optic, rays)
    return [(float(np.ravel(rays.x)[0]), float(np.ravel(rays.y)[0])) for rays in launched]


def reloaded(state: OpticalState, tmp_path) -> OpticalState:
    path = tmp_path / "fields.zmx"
    save_zmx(state, str(path))
    return load_zmx(str(path), CATALOG).state


@pytest.mark.parametrize(
    "tilts, angles",
    [
        ({"tilt_x_deg": 45.0}, [(-1.0, 0.0), (1.0, 0.0), (0.0, 0.0)]),
        ({"tilt_y_deg": -30.0}, [(0.0, -2.0), (0.0, 1.0)]),
    ],
)
def test_a_beam_through_a_tilted_plate_comes_back_on_its_own_side(tilts, angles, tmp_path):
    """The plate shifts every beam the same way, so beams at -1 and +1 degrees do not land at
    mirrored places: the file must say which is which."""
    state = bench(plate(**tilts), fields=beams(*angles))
    back = reloaded(state, tmp_path)
    assert {(f.angle_deg, f.angle_x_deg) for f in back.fields} == set(angles)
    expected = dict(zip(angles, chief_rays_mm(state)))
    for field, chief in zip(back.fields, chief_rays_mm(back)):
        own = expected[(field.angle_deg, field.angle_x_deg)]
        assert chief == pytest.approx(own, abs=1e-6)
    # Not mirrored: the two sides differ by far more than that
    assert abs(sum(sum(place) for place in expected.values())) > 0.1
    assert left_out_of_zmx(state) == []


@pytest.mark.parametrize("angle_deg", [-1.0, 1.0])
def test_optiland_traces_the_written_beam_to_where_the_bench_does(angle_deg, tmp_path):
    """Not our own importer: Optiland's reader, its breaks round the plate and its own launch."""
    state = bench(plate(tilt_x_deg=45.0), fields=beams((angle_deg, 0.0)))
    path = tmp_path / "native.zmx"
    save_zmx(state, str(path))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        optic = load_zemax_file(str(path))
    field = optic.fields.fields[0].y / optic.fields.max_field
    optic.trace_generic(0.0, field, 0.0, 0.0, state.selected_field.wavelength_um)
    # The file's axis behind the plate is brought back to the bench's.
    (expected,) = chief_rays_mm(state)
    assert float(np.asarray(optic.surfaces.y)[-1][0]) == pytest.approx(expected[1], abs=1e-6)


ROUND = PlacedObstruction(z=0.0, vane_count=0)


@pytest.mark.parametrize(
    "element, in_x, in_y",
    [
        (plate(), False, False),
        (plate(tilt_x_deg=10.0), False, True),
        (plate(tilt_y_deg=10.0), True, False),
        (make_mirror(0.0, turn_deg=90.0), False, True),
        (make_mirror(0.0, turn_deg=180.0), True, False),
        (make_mirror(0.0, turn_deg=270.0, scan=MirrorScan()), False, True),
        (make_mirror(0.0, incidence_deg=0.0), False, False),
        (make_mirror(0.0, radius_mm=200.0), False, False),
        (make_mirror(0.0, **off_axis_settings(50.0, 90.0), turn_deg=0.0), True, False),
        (ROUND, False, False),
        (PlacedObstruction(z=0.0, vane_count=0, centre_x_mm=1.0), True, False),
        (PlacedObstruction(z=0.0, vane_count=0, centre_y_mm=1.0), False, True),
        (PlacedObstruction(z=0.0, vane_count=4, vane_angle_deg=45.0), False, False),
        (PlacedObstruction(z=0.0, vane_count=3, vane_angle_deg=90.0), False, True),
        (PlacedObstruction(z=0.0, vane_count=4, vane_angle_deg=10.0), True, True),
    ],
)
def test_the_sign_matters_across_what_differs_on_the_two_sides(element, in_x, in_y):
    state = bench(element, fields=beams((-1.0, -2.0), (1.0, 2.0)))
    assert signs_matter(state) == (in_x, in_y)
    written = exported_tilts(state)
    assert all((y < 0) <= in_y and (x < 0) <= in_x for y, x in written)
    assert len(written) == (2 if in_x or in_y else 1)


def test_a_symmetric_bench_writes_each_angle_once_without_its_sign_and_says_so(tmp_path):
    state = bench(fields=beams((-3.0, 0.0), (0.0, 0.0), (3.0, 0.0), (1.0, -1.0)))
    assert exported_tilts(state) == [(0.0, 0.0), (1.0, 1.0), (3.0, 0.0)]
    (item,) = left_out_of_zmx(state)
    assert "which side of the axis" in item
    assert len(reloaded(state, tmp_path).fields) == 3


def test_vignetting_factors_go_with_their_own_beam(tmp_path):
    """Two beams at equal and opposite angles, each with its own window of the pupil: they were
    written as one, with the first one's window."""
    up, down = VignettingFactors(decenter_y=0.2), VignettingFactors(decenter_y=-0.3)
    fields = beams((5.0, 0.0), (-5.0, 0.0))
    fields[0].vignetting, fields[1].vignetting = up, down
    back = reloaded(bench(fields=fields), tmp_path)
    assert {f.angle_deg: f.vignetting for f in back.fields} == {5.0: up, -5.0: down}


@pytest.mark.parametrize("y_mm, x_mm", [(-1.0, 0.0), (0.5, 0.0), (0.0, -1.0)])
def test_an_object_point_seen_through_a_tilted_plate_keeps_its_place(y_mm, x_mm, tmp_path):
    point = ObjectPoint(height_y_mm=y_mm, height_x_mm=x_mm, numerical_aperture=0.02)
    state = bench(plate(tilt_x_deg=45.0), fields=[point])
    state.source_z, state.source_gap_locked = -50.0, False
    assert exported_heights(state) == [(y_mm, abs(x_mm))]
    (back,) = reloaded(state, tmp_path).fields
    assert (back.height_y_mm, back.height_x_mm) == pytest.approx((y_mm, abs(x_mm)))


def test_object_points_are_distances_from_the_axis_only_on_a_round_bench():
    points = [ObjectPoint(height_x_mm=3.0), ObjectPoint(height_y_mm=-3.0)]
    lens = bench(fields=points)
    assert is_round_about_axis(lens) and exported_heights(lens) == [(3.0, 0.0)]
    # A cylinder focuses in y only: a point off the axis in x is not one off it in y.
    cylinder = bench(fields=points, lens="LJ1014L1-A")
    assert not any(signs_matter(cylinder)) and not is_round_about_axis(cylinder)
    assert exported_heights(cylinder) == [(0.0, 3.0), (3.0, 0.0)]
    slab = PlacedObstruction(z=0.0, shape=ObstructionShape.RECTANGLE, vane_count=0)
    assert not is_round_about_axis(bench(slab, fields=points))
    # Nor is a rectangular aperture the same to both (#23).
    slit = make_aperture(0.0, rectangle_mm=(12.0, 3.0))
    assert not is_round_about_axis(bench(slit, fields=points))
    assert exported_heights(bench(slit, fields=points)) == [(0.0, 3.0), (3.0, 0.0)]
    assert np.isclose(exported_heights(lens)[0][0], 3.0)


def test_an_object_point_keeps_its_light_through_a_rectangular_aperture(tmp_path):
    """Written at its distance from the axis in y, a point at x = 3 mm met the short side of a
    rectangular aperture (#23) where it had met the long one."""
    point = ObjectPoint(height_x_mm=3.0, numerical_aperture=0.05)
    state = bench(make_aperture(0.0, rectangle_mm=(12.0, 3.0)), fields=[point])
    state.source_z, state.source_gap_locked = -50.0, False
    back = reloaded(state, tmp_path)
    assert spot_mm(back) == pytest.approx(spot_mm(state), abs=1e-9)
    in_y = replace(state, fields=[replace(point, height_x_mm=0.0, height_y_mm=3.0)])
    assert spot_mm(in_y)[0] != pytest.approx(spot_mm(state)[0], rel=0.01)


def spot_mm(state: OpticalState) -> tuple[float, float, float]:
    """The first field's spot: its RMS radius and its centre (x, y; mm)."""
    model = OpticalModel(empty=True)
    model.state = state
    spot = model.trace_fast().spots[0]
    return (
        float(np.hypot(spot.x.std(), spot.y.std())),
        float(spot.x.mean()),
        float(spot.y.mean()),
    )


@pytest.mark.parametrize("x_mm, y_mm", [(3.0, 0.0), (0.0, 3.0), (2.0, 1.5)])
@pytest.mark.parametrize("parts", [("LJ1703RM-A", "AC254-050-A"), ("AC254-050-A", "MPD129-P01")])
def test_an_object_point_keeps_its_spot_where_the_bench_is_not_round(parts, x_mm, y_mm, tmp_path):
    """#526: with a cylinder or an off-axis parabola, a point at x = 3 mm written at its
    distance from the axis in y has another spot."""
    elements, z = [], 100.0
    for part in parts:
        entry = CATALOG[part]
        placed = make_catalogue_mirror(entry, z) if entry.is_mirror else make_lens(entry, z)
        elements.append(placed)
        z = placed.back_z + 30.0
    point = ObjectPoint(height_x_mm=x_mm, height_y_mm=y_mm, numerical_aperture=0.05)
    state = OpticalState(elements=elements, image_z=z + 20.0, source_z=50.0, fields=[point])
    back = reloaded(state, tmp_path)
    assert spot_mm(back) == pytest.approx(spot_mm(state), abs=1e-9)
    in_y = replace(point, height_x_mm=0.0, height_y_mm=float(np.hypot(x_mm, y_mm)))
    if x_mm:  # what the file held before
        written_before = spot_mm(replace(state, fields=[in_y]))
        assert abs(written_before[0] - spot_mm(state)[0]) > 1e-3
