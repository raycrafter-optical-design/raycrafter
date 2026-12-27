"""The x-z side view of benches with mirrors, against rays traced in space (#576).

The rays drawn in the x-z view are compared with those of a separate Optiland system, built here
as the hardware stands: every lens and mirror at its own place and angle in three dimensions, each
scanner's mirror turned as it is on the bench, and real reflections. Nothing of RayCrafter's
unfolded trace, mirror models or drawing code is used for it; from RayCrafter come only the
prescriptions, the glass's refractive index and where each ray starts.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from optiland.materials import IdealMaterial
from optiland.optic import Optic
from optiland.rays import RealRays

from raycrafter.api import Bench
from raycrafter.core.model import OpticalModel
from raycrafter.core.optic_builder import glass
from raycrafter.core.plot_geometry import ray_polylines
from raycrafter.core.section_view import X_SECTION
from raycrafter.core.state import OpticalState, PlacedLens, PlacedMirror

TOLERANCE_MM = 1e-9


def model_of(bench: Bench) -> OpticalModel:
    assert bench._tools is not None
    return bench._tools.model


def galvo_pair_bench() -> OpticalModel:
    """A galvo pair and a scan lens: the first mirror scans in x, the second in y."""
    bench = Bench(empty=True)
    bench.set_field(0, diameter_mm=4.0)
    bench.add_scanner("GVS002", z_mm=40.0, light_to="+x")
    bench.add_lens("AC254-050-A", front_z_mm=80.0)
    bench.set_image_z(133.0)
    return model_of(bench)


def resonant_relay_galvo_bench() -> OpticalModel:
    """A resonant scanner (y), relayed by two achromats onto a galvo (x), and a scan lens."""
    bench = Bench(empty=True)
    bench.set_field(0, diameter_mm=4.0)
    bench.add_scanner("CRS 8 kHz", z_mm=30.0, light_to="+y")
    bench.add_lens("AC254-050-A", front_z_mm=75.0)
    bench.add_lens("AC254-050-A", front_z_mm=170.0)
    bench.add_scanner("GVS011/M", z_mm=220.0, light_to="+x")
    bench.add_lens("AC254-050-A", front_z_mm=260.0)
    bench.set_image_z(312.0)
    return model_of(bench)


def fold_bench() -> OpticalModel:
    """A lens, a fold out of both sections' planes, and another lens, for a beam that leans both
    ways."""
    bench = Bench(empty=True)
    bench.set_field(0, diameter_mm=10.0, angle_deg=1.0, angle_x_deg=2.0)
    bench.add_lens("AC254-100-A", front_z_mm=30.0)
    bench.add_mirror(80.0, incidence_deg=40.0, turn_deg=30.0, diameter_mm=40.0)
    bench.add_lens("AC254-100-A", front_z_mm=110.0)
    bench.set_image_z(150.0)
    return model_of(bench)


def focusing_parabola_bench() -> OpticalModel:
    """A catalogue off-axis parabola that turns the light to -x, between lenses. The beam leans, as
    Optiland cannot trace light that meets a parabola exactly along its axis."""
    bench = Bench(empty=True)
    bench.set_field(0, diameter_mm=12.0, angle_deg=0.3, angle_x_deg=0.7)
    bench.add_lens("AC254-200-A", front_z_mm=30.0)
    bench.add_mirror(100.0, turn_deg=180.0, part_number="MPD249-P01")
    bench.add_lens("AC254-050-A", front_z_mm=140.0)
    bench.set_image_z(165.0)
    return model_of(bench)


def collimating_parabola_bench() -> OpticalModel:
    """The same parabola turned round, one reflected focal length behind a lens's focus."""
    bench = Bench(empty=True)
    bench.set_field(0, diameter_mm=8.0, angle_deg=0.3, angle_x_deg=0.7)
    bench.add_lens("AC254-100-A", front_z_mm=30.0)
    bench.add_mirror(231.0, turn_deg=0.0, part_number="MPD249-P01", collimates=True)
    bench.add_lens("AC254-050-A", front_z_mm=260.0)
    bench.set_image_z(280.0)
    return model_of(bench)


def curved_mirror_bench() -> OpticalModel:
    """A beam that leans both ways, folded to a side onto a concave mirror and a lens behind."""
    bench = Bench(empty=True)
    bench.set_field(0, diameter_mm=10.0, angle_deg=0.4, angle_x_deg=-0.8)
    bench.add_lens("AC254-200-A", front_z_mm=30.0)
    bench.add_mirror(60.0, incidence_deg=35.0, turn_deg=180.0, diameter_mm=40.0)
    bench.add_mirror(150.0, radius_mm=180.0, conic=-0.5, diameter_mm=50.0)
    bench.add_lens("AC254-050-A", front_z_mm=170.0)
    bench.set_image_z(190.0)
    return model_of(bench)


def return_pass_bench() -> OpticalModel:
    """Light sent back through a lens (#588) by a mirror tilted towards neither x nor y."""
    bench = Bench(empty=True)
    bench.set_field(0, diameter_mm=5.0, angle_deg=0.2, angle_x_deg=0.3)
    bench.add_lens("AC254-100-A", front_z_mm=80.0)
    mirror = bench.add_mirror(130.0, incidence_deg=0.0)
    bench.set_mirror(mirror.index, tilt_deg=2.0, turn_deg=-20.0)
    bench.send_light_back(mirror.index)
    return model_of(bench)


# ------------------------------------------------------------------ the bench in space


def _euler_angles(rotation: np.ndarray) -> dict[str, float]:
    """Optiland's rx, ry, rz of a rotation matrix Rz Ry Rx."""
    return {
        "rx": math.atan2(rotation[2, 1], rotation[2, 2]),
        "ry": math.asin(max(-1.0, min(1.0, -rotation[2, 0]))),
        "rz": math.atan2(rotation[1, 0], rotation[0, 0]),
    }


def _facing(axis: np.ndarray) -> dict[str, float]:
    """The angles of a surface whose own z runs along ``axis``."""
    across = np.cross(axis, [0.3, 0.5, 0.8])
    across /= np.linalg.norm(across)
    return _euler_angles(np.column_stack([across, np.cross(axis, across), axis]))


def _curved_face(mirror: PlacedMirror, vertex: np.ndarray, incoming: np.ndarray, onward) -> dict:
    """The surface of a curved mirror the axis meets at ``vertex``: on axis, or an off-axis
    parabola, whose own vertex is found from its focus. A concave one is written with a negative
    radius, its own z away from its focus."""
    assert mirror.radius_mm is not None
    behind = incoming
    if mirror.is_off_axis:
        parent_focal_mm = 0.5 * mirror.radius_mm
        to_focus_mm = mirror.radius_mm / (1.0 + math.cos(math.radians(mirror.off_axis_deg)))
        focus = vertex + to_focus_mm * onward
        if mirror.collimates:
            behind = -onward
            focus = vertex - to_focus_mm * incoming
        vertex = focus + parent_focal_mm * behind
    return {
        "radius": -mirror.radius_mm,
        "conic": mirror.conic,
        **dict(zip("xyz", vertex)),
        **_facing(behind),
    }


def trace_in_space(state: OpticalState, field_index: int, start, direction) -> list[np.ndarray]:
    """Rays traced through the bench as it stands. For each lens surface in turn and the image
    plane: where they cross it, as (x, y, z) along the folded path (n, 3), z from the path's
    start."""
    light = state.fields[field_index]
    wavelength_um = light.wavelength_um
    angles = list(getattr(light, "scan_angles_deg", ()))
    optic = Optic()
    optic.surfaces.add(index=0, radius=np.inf, x=0.0, y=0.0, z=-50.0)
    place = np.zeros(3)  # of the path at path_z
    path_z = 0.0
    frame = np.eye(3)  # columns: the path's own x, y and z here
    number = 1
    read = []  # surface number, frame, place and path z of each surface compared

    def along(z: float) -> np.ndarray:
        return place + (z - path_z) * frame[:, 2]

    for element in state.elements:
        if isinstance(element, PlacedMirror):
            incoming = frame[:, 2]
            incidence, turn = math.radians(element.incidence_deg), math.radians(element.turn_deg)
            sideways = math.cos(turn) * frame[:, 0] + math.sin(turn) * frame[:, 1]
            at_rest = math.sin(incidence) * sideways - math.cos(incidence) * incoming
            mirrored = (np.eye(3) - 2.0 * np.outer(at_rest, at_rest)) @ frame
            face_point = along(element.z)
            normal, point = at_rest, face_point
            if element.is_tilted:  # the axis goes straight back; the face leans (#588)
                tilt = math.radians(element.tilt_deg)
                normal = math.sin(tilt) * sideways - math.cos(tilt) * incoming
            if element.scan is not None:
                # A mirror sends the axis along the line it bisects: the wanted direction, the
                # scan's angle from the resting one towards the turn direction, gives its normal.
                angle = math.radians(angles.pop(0))
                towards = mirrored @ [math.cos(turn), math.sin(turn), 0.0]
                wanted = math.cos(angle) * mirrored[:, 2] + math.sin(angle) * towards
                normal = (wanted - incoming) / np.linalg.norm(wanted - incoming)
                depth = element.scan.pivot_depth_mm
                point = face_point - depth * at_rest + depth * normal
            face = {"radius": np.inf, **dict(zip("xyz", point)), **_facing(-normal)}
            if element.is_curved:
                face = _curved_face(element, face_point, incoming, mirrored[:, 2])
            optic.surfaces.add(index=number, material="mirror", **face)
            number += 1
            place, path_z, frame = face_point, element.z, mirrored
            continue
        assert isinstance(element, PlacedLens)
        z = element.z
        for surface in element.surfaces_in_use():
            index_after = 1.0  # relative to air, as catalogue indices are
            if surface.material_after != "air":
                index_after = np.asarray(glass(surface.material_after).n(wavelength_um)).item()
            optic.surfaces.add(
                index=number,
                radius=surface.radius,
                material=IdealMaterial(n=index_after),
                **dict(zip("xyz", along(z))),
                **_facing(frame[:, 2]),
            )
            read.append((number, frame, place, path_z))
            number += 1
            z += surface.thickness_after
    optic.surfaces.add(
        index=number,
        radius=np.inf,
        **dict(zip("xyz", along(state.image_z))),
        **_facing(frame[:, 2]),
    )
    read.append((number, frame, place, path_z))
    count = len(start)
    rays = RealRays(*start.T, *direction.T, np.ones(count), np.full(count, wavelength_um))
    optic.surfaces.trace(rays)
    crossings = []
    for number, frame, place, path_z in read:
        points = np.column_stack(
            [np.asarray(getattr(optic.surfaces, name)[number], dtype=float) for name in "xyz"]
        )
        crossings.append((points - place) @ frame + [0.0, 0.0, path_z])
    return crossings


def drawn_against_space(model: OpticalModel) -> tuple[float, float, int]:
    """The largest difference (mm) between the drawn rays' x and z at the lens surfaces and
    image and those in space; the largest x among them; and how many points were compared."""
    state = model.state
    fields = model.trace_fast(fan_along="x").paths
    compared_rows = []
    row = 1  # row 0 is where the rays start
    for element in state.elements:
        if not isinstance(element, PlacedMirror):
            compared_rows += range(row, row + element.surface_count)
        row += element.surface_count
    compared_rows.append(row)
    worst, reach, count = 0.0, 0.0, 0
    for field_index, paths in enumerate(fields):
        start = np.column_stack([paths.x[0], paths.y[0], paths.z[0]])
        if isinstance(state.elements[0], PlacedMirror):
            # A scanner's own row is not where the ray went on to: a beam for it runs along z.
            direction = np.tile([0.0, 0.0, 1.0], (len(start), 1))
        else:
            onward = np.column_stack([paths.x[1], paths.y[1], paths.z[1]]) - start
            direction = onward / np.linalg.norm(onward, axis=1)[:, None]
        crossings = trace_in_space(state, field_index, start, direction)
        drawn = ray_polylines(paths, X_SECTION)
        for ray, (drawn_z, drawn_x) in enumerate(drawn):
            for drawn_row, crossing in zip(compared_rows, crossings, strict=True):
                if not np.isfinite(drawn_x[drawn_row]):
                    continue  # blocked by a rim, which the system in space does not have
                difference = max(
                    abs(drawn_x[drawn_row] - crossing[ray, 0]),
                    abs(drawn_z[drawn_row] - crossing[ray, 2]),
                )
                assert math.isfinite(difference)
                worst = max(worst, float(difference))
                reach = max(reach, abs(float(crossing[ray, 0])))
                count += 1
    return worst, reach, count


BENCHES = [
    galvo_pair_bench,
    resonant_relay_galvo_bench,
    fold_bench,
    focusing_parabola_bench,
    collimating_parabola_bench,
    curved_mirror_bench,
    return_pass_bench,
]


@pytest.mark.parametrize("make", BENCHES)
def test_the_rays_drawn_from_above_are_those_in_space(make):
    worst, reach, count = drawn_against_space(make())
    assert count >= 20 and reach > 2.9  # the light does move in this view
    assert worst < TOLERANCE_MM


def test_a_scan_in_y_lies_on_the_axis_from_above():
    model = resonant_relay_galvo_bench()
    model.state.elements = model.state.elements[:1]  # the resonant scanner alone, in y
    trace = model.trace_fast(fan_along="x")
    for light, paths in zip(model.state.fields, trace.paths):
        middle = paths.x.shape[1] // 2
        assert abs(paths.x[-1, middle]) < 1e-9
        assert (abs(paths.y[-1, middle]) > 1.0) == (light.scan_angles_deg[0] != 0.0)
