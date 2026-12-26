"""Off-axis parabolas (#376): the physics, and the bench rules.

The physics checks are those of the issue's stage 0, kept: a perfect focus on the axis at the
reflected focal length RFL = 2 f_p / (1 + cos theta); real rays off the axis against an
independent trace (a plain 3D reflection off the parent paraboloid, placed by hand); the paraxial
focal length; and a Z of two OAPs against the same independent trace. Then the rules for
setting one, the project file, scripts and agents, and the drawings.
"""

from __future__ import annotations

import copy
import inspect
import math
from dataclasses import replace

import numpy as np
import pytest

from raycrafter.api import Bench
from raycrafter.control.tools import DesignTools
from raycrafter.core import fold_mirrors, fold_path, folded_drawing, off_axis_parabola, scene
from raycrafter.core.availability import has_afocal_output
from raycrafter.core.collimation import compute_collimation
from raycrafter.core.far_field import TOO_FAR_FROM_PARALLEL_REASON
from raycrafter.core.field_launch import (
    pupil_points,
)
from raycrafter.core.fields import swung_to_angle
from raycrafter.core.model import OpticalModel
from raycrafter.core.optic_builder import build_optic
from raycrafter.core.project_file import (
    load_project,
    project_from_dict,
    project_to_dict,
    save_project,
)
from raycrafter.core.ray_launch import (
    launch_rays,
    trace_rays,
)
from raycrafter.core.state import BeamField, ObjectPoint, OpticalState, PlacedMirror
from raycrafter.core.wavefront import SWEEP_PUPIL_SAMPLES, trace_wavefronts
from raycrafter.core.wavefront_map import compute_wavefront_map
from raycrafter.core.wavefront_results import compute_psf
from raycrafter.core.zmx_export import save_zmx
from raycrafter.report import build_report_html

PARENT_FOCAL_LENGTH_MM = 25.4  # Thorlabs MPD129: f_p 25.4 mm, 90 degrees, RFL 50.8 mm
BEAM_DIAMETER_MM = 10.0
SOURCE_Z_MM = 30.0
MIRROR_Z_MM = 50.8
RINGS = 12  # Zemax's hexapolar 12 rings: 469 rays


def oap(
    reflected_mm: float,
    theta_deg: float,
    turn_deg: float,
    z: float = MIRROR_Z_MM,
    collimates: bool = False,
    diameter_mm: float = 25.4,
) -> PlacedMirror:
    settings = fold_mirrors.off_axis_settings(reflected_mm, theta_deg, collimates)
    return fold_mirrors.make_mirror(z, **settings, diameter_mm=diameter_mm, turn_deg=turn_deg)


def oap_bench(*mirrors: PlacedMirror, image_z: float) -> OpticalState:
    """The mirrors on a bench, lit by a 10 mm beam from the source plane."""
    state = OpticalModel(empty=True).state
    state.elements.extend(mirrors)
    state.source_z = SOURCE_Z_MM
    state.image_z = image_z
    state.fields = [BeamField(diameter_mm=BEAM_DIAMETER_MM, angle_deg=0.0, wavelength_nm=550.0)]
    return state


def image_rays(state: OpticalState, angle_deg: float) -> dict[str, np.ndarray]:
    """The positions and directions at the image plane of the beam swung to ``angle_deg``."""
    optic = build_optic(state)
    pupil_x, pupil_y = pupil_points("hexapolar", RINGS)
    beam = swung_to_angle(state, state.fields[0], angle_deg)
    rays = trace_rays(optic, launch_rays(state, beam, optic, pupil_x, pupil_y))
    assert np.all(np.asarray(rays.i) > 0), "no ray may be lost"
    names = ("x", "y", "z", "L", "M", "N")
    return {name: np.asarray(getattr(rays, name), dtype=float) for name in names}


def rms_radius_um(points: np.ndarray) -> float:
    """RMS distance (um) of points (rows) from their centroid."""
    centred = points - points.mean(axis=0)
    return 1e3 * math.sqrt(float(np.mean(np.sum(centred**2, axis=1))))


# ----------------------------------------------------------- the independent trace (stage 0)


def reflect_off_paraboloid(
    points: np.ndarray,
    directions: np.ndarray,
    vertex: np.ndarray,
    towards_focus: np.ndarray,
    focal_mm: float,
    near: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Rays (rows) reflected off the paraboloid rho^2 = 4 f w (w along ``towards_focus`` from
    the vertex), meeting it at the crossing nearer ``near``: the hit points and new directions."""
    hits, reflected = [], []
    for point, direction in zip(points, directions):
        offset = point - vertex
        along, direction_along = offset @ towards_focus, direction @ towards_focus
        a = 1.0 - direction_along**2
        b = 2.0 * (offset @ direction - along * direction_along) - 4.0 * focal_mm * direction_along
        c = offset @ offset - along**2 - 4.0 * focal_mm * along
        if abs(a) < 1e-12:
            roots = [-c / b]
        else:
            root = math.sqrt(b * b - 4.0 * a * c)
            roots = [(-b - root) / (2.0 * a), (-b + root) / (2.0 * a)]
        hit = min((point + t * direction for t in roots), key=lambda h: np.linalg.norm(h - near))
        relative = hit - vertex
        across = relative - (relative @ towards_focus) * towards_focus
        normal = 2.0 * across - 4.0 * focal_mm * towards_focus
        normal /= np.linalg.norm(normal)
        hits.append(hit)
        reflected.append(direction - 2.0 * (direction @ normal) * normal)
    return np.array(hits), np.array(reflected)


def beam_rays(angle_deg: float) -> tuple[np.ndarray, np.ndarray]:
    """The beam of ``image_rays`` in the bench's first axes: through the source plane, about
    the axis, tilted in y."""
    pupil_x, pupil_y = pupil_points("hexapolar", RINGS)
    radius = 0.5 * BEAM_DIAMETER_MM
    count = len(pupil_x)
    points = np.column_stack(
        [radius * np.asarray(pupil_x), radius * np.asarray(pupil_y), np.full(count, SOURCE_Z_MM)]
    )
    angle = math.radians(angle_deg)
    directions = np.tile([0.0, math.sin(angle), math.cos(angle)], (count, 1))
    return points, directions


def to_plane(points, directions, origin, normal) -> np.ndarray:
    """Where the rays cross the plane through ``origin`` square to ``normal``."""
    distance = ((origin - points) @ normal) / (directions @ normal)
    return points + distance[:, None] * directions


# ------------------------------------------------------------------------------ physics


@pytest.mark.parametrize("theta_deg", [20.0, 45.0, 90.0, 135.0])
def test_on_axis_a_perfect_focus_at_the_reflected_focal_length(theta_deg):
    reflected_mm = off_axis_parabola.reflected_focal_length_mm(PARENT_FOCAL_LENGTH_MM, theta_deg)
    assert reflected_mm == pytest.approx(
        2.0 * PARENT_FOCAL_LENGTH_MM / (1.0 + math.cos(math.radians(theta_deg)))
    )
    state = oap_bench(oap(reflected_mm, theta_deg, 90.0), image_z=MIRROR_Z_MM + reflected_mm)
    rays = image_rays(state, 0.0)
    points = np.column_stack([rays["x"], rays["y"]])
    assert np.max(np.abs(points)) < 1e-9  # on the axis, at a point
    summary = DesignTools(_model(state)).get_summary()
    assert summary["effective_focal_length_mm"] == pytest.approx(reflected_mm, abs=1e-3)
    assert summary["back_focal_length_mm"] == pytest.approx(reflected_mm, abs=1e-3)


@pytest.mark.parametrize("turn_deg", [0.0, 270.0, 30.0])
@pytest.mark.parametrize("theta_deg", [45.0, 90.0])
def test_real_rays_off_axis_match_an_independent_trace(theta_deg, turn_deg):
    """At 0.5 degrees: the bench's unfolded OAP against a reflection off the parent paraboloid
    placed by hand (focusing: light along the parent axis; the focus RFL along the reflected
    axis from P). The image planes are square to the reflected axis, at the focus."""
    reflected_mm = off_axis_parabola.reflected_focal_length_mm(PARENT_FOCAL_LENGTH_MM, theta_deg)
    state = oap_bench(oap(reflected_mm, theta_deg, turn_deg), image_z=MIRROR_Z_MM + reflected_mm)
    rays = image_rays(state, 0.5)

    theta, turn = math.radians(theta_deg), math.radians(turn_deg)
    hit = np.array([0.0, 0.0, MIRROR_Z_MM])
    out = np.array(
        [math.sin(theta) * math.cos(turn), math.sin(theta) * math.sin(turn), -math.cos(theta)]
    )
    focus = hit + reflected_mm * out
    vertex = focus + PARENT_FOCAL_LENGTH_MM * np.array([0.0, 0.0, 1.0])
    points, directions = beam_rays(0.5)
    hits, reflected = reflect_off_paraboloid(
        points, directions, vertex, np.array([0.0, 0.0, -1.0]), PARENT_FOCAL_LENGTH_MM, hit
    )
    expected = to_plane(hits, reflected, focus, out)
    bench_points = np.column_stack([rays["x"], rays["y"], np.zeros_like(rays["x"])])
    assert rms_radius_um(bench_points) == pytest.approx(rms_radius_um(expected), rel=1e-9)
    # Ray by ray: the distances from the chief ray (the first) agree.
    np.testing.assert_allclose(
        np.linalg.norm(bench_points - bench_points[0], axis=1),
        np.linalg.norm(expected - expected[0], axis=1),
        atol=1e-9,
    )


def test_the_1_degree_spot_of_mpd129_with_zemax_pupil():
    """Thorlabs MPD129 (f_p 25.4 mm, 90 degrees) with a 22.86 mm beam pivoting where Zemax puts
    the pupil (the parent's vertex plane, 25.4 mm beyond P): Zemax's 144.804 um."""
    state = oap_bench(oap(50.8, 90.0, 270.0), image_z=MIRROR_Z_MM + 50.8)
    pivot_z = MIRROR_Z_MM + 25.4
    state.fields = [
        BeamField(
            diameter_mm=22.86,
            angle_deg=0.0,
            wavelength_nm=550.0,
            pivot_z_mm=pivot_z,
        )
    ]
    rays = image_rays(state, 1.0)
    spot = rms_radius_um(np.column_stack([rays["x"], rays["y"]]))
    assert spot == pytest.approx(144.804, rel=1e-3)


def test_a_z_of_two_oaps_matches_an_independent_trace():
    """A focusing OAP (RFL 50.8 mm) turning the light down, and a collimating one (RFL 101.6
    mm) at the shared focus turning it on again: a Z, afocal, magnification 2. On the axis
    the beam leaves collimated at twice the size; at 0.5 degrees, ray by ray as the trace by
    hand."""
    first = oap(50.8, 90.0, 270.0)
    second = oap(101.6, 90.0, 270.0, z=MIRROR_Z_MM + 50.8 + 101.6, collimates=True)
    image_z = second.z + 40.0
    state = oap_bench(first, second, image_z=image_z)

    on_axis = image_rays(state, 0.0)
    assert np.max(np.abs(on_axis["L"])) < 1e-9 and np.max(np.abs(on_axis["M"])) < 1e-9
    heights = np.hypot(on_axis["x"], on_axis["y"])
    assert heights.max() == pytest.approx(BEAM_DIAMETER_MM, rel=1e-9)  # twice the radius

    # By hand: the first mirror at P1 sends the light along -y to the focus F; the second, at
    # P2 = F + 101.6 (-y), takes light from its focus F and sends it on along +z (a Z).
    hit_1 = np.array([0.0, 0.0, MIRROR_Z_MM])
    focus = hit_1 + 50.8 * np.array([0.0, -1.0, 0.0])
    hit_2 = focus + 101.6 * np.array([0.0, -1.0, 0.0])
    vertex_1 = focus + 25.4 * np.array([0.0, 0.0, 1.0])
    vertex_2 = focus - 50.8 * np.array([0.0, 0.0, 1.0])  # its parent axis along the output
    points, directions = beam_rays(0.5)
    hits, directions = reflect_off_paraboloid(
        points, directions, vertex_1, np.array([0.0, 0.0, -1.0]), 25.4, hit_1
    )
    hits, directions = reflect_off_paraboloid(
        hits, directions, vertex_2, np.array([0.0, 0.0, 1.0]), 50.8, hit_2
    )
    expected = to_plane(hits, directions, hit_2 + 40.0 * np.array([0.0, 0.0, 1.0]), [0, 0, 1])

    rays = image_rays(state, 0.5)
    bench_points = np.column_stack([rays["x"], rays["y"], np.zeros_like(rays["x"])])
    np.testing.assert_allclose(
        np.linalg.norm(bench_points - bench_points[0], axis=1),
        np.linalg.norm(expected - expected[0], axis=1),
        atol=1e-9,
    )
    bench_directions = np.column_stack([rays["L"], rays["M"], rays["N"]])
    np.testing.assert_allclose(  # angles between the rays, as the trace by hand
        bench_directions @ bench_directions[0], directions @ directions[0], atol=1e-12
    )


# ------------------------------------------------------------------------------ the rules


def _model(state: OpticalState) -> OpticalModel:
    model = OpticalModel(empty=True)
    model.state = state
    return model


def test_an_oap_is_a_paraboloid_met_at_half_its_angle():
    mirror = oap(50.8, 90.0, 90.0)
    assert mirror.is_off_axis and mirror.is_curved
    assert (mirror.conic, mirror.incidence_deg, mirror.radius_mm) == (-1.0, 45.0, 50.8)
    assert mirror.focal_length_mm == pytest.approx(50.8)
    assert mirror.parent_focal_length_mm == pytest.approx(25.4)
    fold_mirrors.check_mirror(mirror)
    with pytest.raises(ValueError):
        fold_mirrors.check_mirror(PlacedMirror(**{**_fields(mirror), "incidence_deg": 30.0}))
    with pytest.raises(ValueError):
        fold_mirrors.check_mirror(PlacedMirror(**{**_fields(mirror), "conic": 0.0}))
    with pytest.raises(ValueError):
        fold_mirrors.check_mirror(PlacedMirror(**{**_fields(mirror), "off_axis_deg": 170.0}))


def _fields(mirror: PlacedMirror) -> dict:
    return {name: getattr(mirror, name) for name in PlacedMirror.__dataclass_fields__}


def test_an_oaps_geometry_is_fixed_but_its_turn_and_way_round_change():
    """Off-axis parabolas on the bench are catalogue parts or from files (#481): no edit changes
    their radius, angle, size or shape, and no other mirror becomes one. Nothing changes on
    a refusal; what an edit sends back unchanged is allowed (the window does)."""
    model = OpticalModel(empty=True)
    model.insert_elements([oap(50.8, 90.0, 90.0)])  # made by hand, as an old file holds one
    before = copy.deepcopy(model.state.elements[0])
    for settings in (
        {"reflected_focal_length_mm": 100.0},
        {"off_axis_deg": 60.0},
        {"off_axis_deg": 0.0},
        {"radius_mm": None},
        {"radius_mm": 300.0},
        {"conic": -0.5},
        {"diameter_mm": 10.0},
        {"shape": "rectangle"},
        {"incidence_deg": 20.0},
    ):
        with pytest.raises(ValueError, match="only its turn, which way round and name"):
            model.set_mirror(0, **settings)
        assert model.state.elements[0] == before, settings
    mirror = model.state.elements[0]
    model.set_mirror(
        0,
        turn_deg=180.0,
        collimates=True,
        label="relay",
        radius_mm=mirror.radius_mm,
        off_axis_deg=90.0,
    )
    assert (mirror.turn_deg, mirror.collimates, mirror.label) == (180.0, True, "relay")
    assert mirror.is_off_axis and mirror.focal_length_mm == pytest.approx(50.8)

    plain = OpticalModel(empty=True)
    plain.add_mirror(radius_mm=200.0)
    with pytest.raises(ValueError, match="cannot be made an off-axis parabola"):
        plain.set_mirror(0, off_axis_deg=90.0)
    assert not plain.state.elements[0].is_off_axis


def test_project_file_round_trip(tmp_path):
    state = oap_bench(
        oap(50.8, 90.0, 270.0), oap(101.6, 60.0, 0.0, z=200.0, collimates=True), image_z=300.0
    )
    path = tmp_path / "oaps.raycrafter"
    save_project(state, path)
    assert load_project(path).elements == state.elements


def test_a_file_without_the_off_axis_keys_has_an_on_axis_mirror():
    """Files written before #376 have no off_axis_deg or collimates."""
    state = oap_bench(fold_mirrors.make_mirror(100.0, radius_mm=200.0), image_z=200.0)
    data = project_to_dict(state)
    for key in ("off_axis_deg", "collimates"):
        del data["elements"][0][key]
    mirror = project_from_dict(data).elements[0]
    assert (mirror.off_axis_deg, mirror.collimates, mirror.radius_mm) == (0.0, False, 200.0)


def test_bench_and_tools_place_an_oap_only_from_the_catalogue():
    bench = Bench(empty=True)
    mirror = bench.add_mirror(z_mm=100.0, part_number="MPD129-P01")
    assert (mirror.kind, mirror.off_axis_deg, mirror.collimates) == ("curved_mirror", 90.0, False)
    assert (mirror.focal_length_mm, mirror.radius_mm) == (pytest.approx(50.8), pytest.approx(50.8))
    mirror = bench.set_mirror(mirror.index, collimates=True, turn_deg=180.0)
    assert (mirror.collimates, mirror.turn_deg) == (True, 180.0)
    with pytest.raises(ValueError, match="only its turn"):
        bench.set_mirror(mirror.index, diameter_mm=10.0)

    tools = DesignTools(OpticalModel(empty=True))
    tools.add_mirror(part_number="MPD139-P01")
    element = tools.get_design()["elements"][0]
    assert element["type"] == "curved_mirror"
    assert (element["off_axis_deg"], element["collimates"]) == (90.0, False)
    assert element["focal_length_mm"] == pytest.approx(76.2)
    assert element["parent_focal_length_mm"] == pytest.approx(38.1)
    with pytest.raises(ValueError):
        tools.set_mirror(0, incidence_deg=10.0)


@pytest.mark.parametrize("name", ["off_axis_deg", "reflected_focal_length_mm"])
def test_scripts_and_agents_cannot_make_an_oap_by_hand(name):
    """The parameters are gone from Bench and the agent tools (#481, Rob 261221)."""
    for method in (
        Bench.add_mirror,
        Bench.insert_mirror,
        Bench.set_mirror,
        DesignTools.add_mirror,
        DesignTools.insert_mirror,
        DesignTools.set_mirror,
    ):
        assert name not in inspect.signature(method).parameters, method
    with pytest.raises(TypeError):
        Bench(empty=True).add_mirror(**{name: 90.0})


# ------------------------------------------------------------------------------ drawings


def test_the_drawings_show_the_true_cut_out():
    """The rim is the parent paraboloid cut by a cylinder of the mirror's diameter about P,
    along the parent axis; the 3D scene's face lies on the paraboloid; the folded drawing and
    the report draw it."""
    mirror = oap(50.8, 90.0, 270.0)
    state = oap_bench(mirror, image_z=MIRROR_Z_MM + 50.8)
    frame = off_axis_parabola.parent_frame(mirror)
    rim = off_axis_parabola.rim_local(mirror, 64)
    parent = frame.to_parent(rim)
    np.testing.assert_allclose(  # on the cylinder about P's parent-axis line
        np.hypot(*(parent[:, :2] - frame.to_parent(np.zeros((1, 3)))[:, :2]).T), 12.7, atol=1e-9
    )
    np.testing.assert_allclose(  # and on the paraboloid
        parent[:, 2], -np.sum(parent[:, :2] ** 2, axis=1) / (4.0 * 25.4), atol=1e-9
    )

    mirror_object = next(each for each in scene.build_scene(state).objects if each.kind == "mirror")
    assert len(mirror_object.meshes[0].vertices) > 0
    paths = _model(state).trace_fast().paths[0]
    drawing = folded_drawing.folded_drawing(state, [paths])
    assert drawing.elements
    assert fold_path.legs(state)
    assert "off-axis parabola" in build_report_html(_model(state))


@pytest.mark.parametrize("collimates", [False, True])
@pytest.mark.parametrize(
    "theta_deg, parent_mm, diameter_mm",
    [(90.0, 25.4, 100.0), (120.0, 5.0, 25.4), (150.0, 5.0, 100.0)],
)
def test_a_ray_meets_the_first_crossing_ahead_inside_the_rim(
    theta_deg, parent_mm, diameter_mm, collimates
):
    """Wide cut-outs (several f_p across) at large angles, rays up to 30 degrees off the axis:
    the crossing taken is the first ahead of the ray inside the rim, not the one nearer P
    (which could be the second crossing, one behind the start, or one outside the rim). The
    reference finds both crossings with numpy's polynomial roots."""
    reflected_mm = off_axis_parabola.reflected_focal_length_mm(parent_mm, theta_deg)
    mirror = oap(
        reflected_mm, theta_deg, 90.0, z=0.0, collimates=collimates, diameter_mm=diameter_mm
    )
    frame = off_axis_parabola.parent_frame(mirror)
    rim_mm = 0.5 * diameter_mm
    generator = np.random.default_rng(0)
    count = 400
    starts = np.column_stack(
        [
            generator.uniform(-diameter_mm, diameter_mm, (count, 2)),
            np.full(count, -max(reflected_mm, 20.0)),
        ]
    )
    tilt = np.radians(generator.uniform(0.0, 30.0, count))
    azimuth = generator.uniform(0.0, 2.0 * np.pi, count)
    directions = np.column_stack(
        [np.sin(tilt) * np.cos(azimuth), np.sin(tilt) * np.sin(azimuth), np.cos(tilt)]
    )
    taken = off_axis_parabola.line_crossing(frame, starts, directions, rim_mm)

    hit = frame.hit_point
    checked = 0
    for start, direction, distance in zip(starts, directions, taken):
        point, heading = frame.to_parent(start[None])[0], direction @ frame.axes.T
        four_f = 4.0 * parent_mm
        coefficients = [
            heading[0] ** 2 + heading[1] ** 2,
            2.0 * (point[0] * heading[0] + point[1] * heading[1]) + four_f * heading[2],
            point[0] ** 2 + point[1] ** 2 + four_f * point[2],
        ]
        roots = [root.real for root in np.roots(coefficients) if abs(root.imag) < 1e-9]
        ahead_inside = [
            root
            for root in roots
            if root > 1e-9
            and np.hypot(*(frame.to_parent((start + root * direction)[None])[0][:2] - hit[:2]))
            <= rim_mm
        ]
        if ahead_inside:
            checked += 1
            assert distance == pytest.approx(min(ahead_inside), rel=1e-6, abs=1e-6)
    assert checked > 20


def test_an_aberrated_off_axis_field_of_a_collimator_is_compared_with_a_plane_wave():
    """A point 0.5 mm beside the focus of a collimating OAP leaves with coma that spreads the
    rays by more than the collimated limit. It was then compared with a sphere, as far out of
    focus: 427 waves. Zemax (evaluation ``oap_stop_filled_collimating``, 2026-12-17, #406)
    gives 11.359 waves against a plane over the rays that get through."""
    mirror = oap(50.8, 90.0, 90.0, z=150.0, collimates=True)
    state = oap_bench(replace(mirror, is_stop=True), image_z=250.0)
    state.source_z = 99.2
    state.fields = [ObjectPoint(0.0, height, 0.1, 550.0) for height in (0.0, 0.5)]
    state.fields_fill_stop = True
    state.selected_field_index = 1

    (wave,) = trace_wavefronts(state, [state.selected_field], SWEEP_PUPIL_SAMPLES)

    assert wave.is_collimated
    assert wave.against_plane_wave().rms_waves == pytest.approx(11.359, rel=0.005)
    assert compute_psf(state).unavailable_reason.startswith(TOO_FAR_FROM_PARALLEL_REASON)
    assert compute_wavefront_map(state).collimated


def collimator_with_off_axis_point() -> OpticalState:
    """The collimating OAP of the tests above, with the 0.5 mm point selected."""
    mirror = oap(50.8, 90.0, 90.0, z=150.0, collimates=True)
    state = oap_bench(replace(mirror, is_stop=True), image_z=250.0)
    state.source_z = 99.2
    state.fields = [ObjectPoint(0.0, height, 0.1, 550.0) for height in (0.0, 0.5)]
    state.fields_fill_stop = True
    state.selected_field_index = 1
    return state


def test_an_aberrated_off_axis_field_of_a_collimator_leaves_afocal_output(tmp_path):
    """#464: the 0.5 mm point's coma makes it diverge by more than the limit, so the output
    was judged not afocal and the saved ZMX left Afocal Image Space off. Same rule as #406."""
    state = collimator_with_off_axis_point()
    assert not compute_collimation(state).is_collimated  # by its own divergence

    assert has_afocal_output(state)

    path = tmp_path / "collimator.zmx"
    save_zmx(state, str(path))
    (ftyp,) = [line for line in path.read_text(encoding="ascii").split("\n") if line[:4] == "FTYP"]
    assert ftyp.split()[7] == "1"


def test_a_focusing_system_with_an_off_axis_point_is_not_afocal():
    model = OpticalModel(empty=True)
    model.add_lens("AC254-100-A")
    model.state.fields = [ObjectPoint(0.0, 0.5, 0.1, 550.0)]
    model.state.source_z = -90.0

    assert not has_afocal_output(model.state)
