"""Build errors of mirrors (#613), against a ray trace of its own.

RayCrafter traces a mirror unfolded, on a straight path. The trace here is of the real, folded system
in space, written from the definitions: a flat mirror is a plane, a sphere the points at one distance
from its centre, a paraboloid the points as far from its focus as from its directrix. Each mirror,
its place in space worked out from the design, is moved and turned there as one body, and the rays
that leave the last one must be RayCrafter's, put in space where the design folds them.
"""

import math
from dataclasses import replace

import numpy as np
import pytest
from optiland.rays import RealRays

from raycrafter.core import (
    fold_mirrors,
    fold_path,
    parabolic_scan_engine,
    return_pass,
    scanners,
)
from raycrafter.core.model import OpticalModel
from raycrafter.core.optic_builder import build_optic
from raycrafter.core.perturbation import ElementErrors, perturbed
from raycrafter.core.scanner_optiland import SCAN_ANGLES_ATTRIBUTE
from raycrafter.core.state import OpticalState, PlacedMirror
from raycrafter.core.tolerance_analyses import evaluate_errors
from raycrafter.core.tolerancing import evaluate_build, field_grid

START_Z = -20.0
# Every error at once, all different, larger than any holder leaves
ALL = ElementErrors(
    decentre_x_mm=0.31,
    decentre_y_mm=-0.42,
    decentre_z_mm=0.23,
    tilt_x_deg=0.4,
    tilt_y_deg=-0.7,
    turn_deg=0.9,
)


def rotation(axis: np.ndarray, angle_deg: float) -> np.ndarray:
    """The right-handed rotation about a unit vector (Rodrigues)."""
    x, y, z = axis
    cross = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    angle = math.radians(angle_deg)
    return np.eye(3) + math.sin(angle) * cross + (1 - math.cos(angle)) * cross @ cross


def moved_body(errors: ElementErrors) -> tuple[np.ndarray, np.ndarray]:
    """How a point fixed to the mirror moves, p -> shift + turn p, in the path's axes in front."""
    ex, ey, ez = np.eye(3)
    turn = (
        rotation(ey, errors.tilt_y_deg)
        @ rotation(ex, errors.tilt_x_deg)
        @ rotation(ez, errors.turn_deg)
    )
    return np.array([errors.decentre_x_mm, errors.decentre_y_mm, errors.decentre_z_mm]), turn


def reflected(direction: np.ndarray, normal: np.ndarray) -> np.ndarray:
    normal = normal / np.linalg.norm(normal, axis=1, keepdims=True)
    return direction - 2.0 * np.sum(direction * normal, axis=1, keepdims=True) * normal


def first_ahead(a, b, c) -> np.ndarray:
    """The root of a s^2 + 2 b s + c = 0 nearest the mirror's vertex (the smaller step), a >= 0."""
    root = np.sqrt(b * b - a * c)
    near, far = (-b - root) / np.where(a > 1e-14, a, 1.0), (-b + root) / np.where(a > 1e-14, a, 1.0)
    straight = -c / (2.0 * b)
    return np.where(a <= 1e-14, straight, np.where(near > 1e-6, near, far))


def meet(mirror: PlacedMirror, errors: ElementErrors, scan_deg, start, direction):
    """Rays (n x 3, the path's axes in front of the mirror, origin where the axis meets it) at the
    real mirror: where they meet it, and their directions once reflected."""
    shift, turn = moved_body(errors)
    towards = np.array(
        [math.cos(math.radians(mirror.turn_deg)), math.sin(math.radians(mirror.turn_deg)), 0.0]
    )
    along = np.array([0.0, 0.0, 1.0])
    if mirror.is_off_axis:
        theta = math.radians(mirror.off_axis_deg)
        out = math.sin(theta) * towards - math.cos(theta) * along  # where the light is sent
        rfl = mirror.radius_mm / (1.0 + math.cos(theta))
        focus = -rfl * along if mirror.collimates else rfl * out
        axis = out if mirror.collimates else -along  # from the vertex to the focus and beyond
        # Directrix: the plane square to the axis as far behind the mirror's point as the focus is
        level = -rfl
        focus, axis_now = shift + turn @ focus, turn @ axis
        directrix = level + axis_now @ shift
        # |p - focus| = axis . p - directrix
        from_focus = start - focus
        u, v = direction @ axis_now, start @ axis_now - directrix
        a = 1.0 - u * u
        b = np.sum(from_focus * direction, axis=1) - u * v
        c = np.sum(from_focus**2, axis=1) - v * v
        met = start + first_ahead(a, b, c)[:, None] * direction
        to_focus = focus - met
        normal = to_focus / np.linalg.norm(to_focus, axis=1, keepdims=True) + axis_now
        return met, reflected(direction, normal)
    if mirror.is_curved:
        centre = shift + turn @ np.array([0.0, 0.0, -mirror.radius_mm])
        from_centre = start - centre
        b = np.sum(from_centre * direction, axis=1)
        c = np.sum(from_centre**2, axis=1) - mirror.radius_mm**2
        met = start + (-b + np.sqrt(b * b - c))[:, None] * direction  # the far side of the sphere
        return met, reflected(direction, met - centre)
    half = math.radians(mirror.incidence_deg)
    normal = math.sin(half) * towards - math.cos(half) * along
    point = np.zeros(3)
    if mirror.scan is not None:
        hinge = np.cross(towards, along)
        pivot = -mirror.scan.pivot_depth_mm * normal
        # A positive angle turns the light, drawn on straight past the mirror, towards the turn
        trial = rotation(hinge, 0.5 * scan_deg)
        sent = reflected(along[None], (trial @ normal)[None])
        drawn_on = reflected(sent, normal[None])[0]
        swing = trial if (drawn_on @ towards) * scan_deg >= 0.0 else trial.T
        normal, point = swing @ normal, pivot - swing @ pivot
    normal, point = turn @ normal, shift + turn @ point
    step = ((point - start) @ normal) / (direction @ normal)
    met = start + step[:, None] * direction
    return met, reflected(direction, np.broadcast_to(normal, met.shape))


def some_rays() -> tuple[np.ndarray, np.ndarray]:
    """Skew rays about the axis (path coordinates)."""
    generator = np.random.default_rng(3)
    start = np.column_stack([generator.uniform(-2.0, 2.0, (40, 2)), np.full(40, START_Z)])
    slopes = np.column_stack([generator.uniform(-0.02, 0.02, (40, 2)), np.ones(40)])
    return start, slopes / np.linalg.norm(slopes, axis=1, keepdims=True)


def compare(state: OpticalState, errors: dict[int, ElementErrors], angles: dict[int, float]):
    """How far RayCrafter's rays, and the light's path to them, are from the folded trace's (mm)."""
    start, direction = some_rays()
    optic = build_optic(perturbed(state, errors))
    # The system's z starts elsewhere than the path's
    offset_z = float(optic.surfaces.surfaces[-1].geometry.cs.z) - state.image_z
    x, y, z = start.T
    rays = RealRays(x, y, z + offset_z, *direction.T, np.ones(40), np.full(40, 0.633))
    ids = {state.elements[i].element_id: np.full(40, angle) for i, angle in angles.items()}
    setattr(rays, SCAN_ANGLES_ATTRIBUTE, ids)
    optic.surfaces.trace(rays)
    legs = fold_path.legs(state)

    point, sent, path = start, direction, np.zeros(40)
    places = return_pass.layout(state)
    for index in range(len(state.elements)):  # the first leg's axes are those of space
        if places is not None:  # the way back meets the same mirror, where it stands
            index = places.first_pass_index(index)
        mirror, leg = state.elements[index], legs[index]
        at = leg.origin + leg.frame @ np.array([0.0, 0.0, mirror.z - leg.anchor_z])
        local, local_sent = (point - at) @ leg.frame, sent @ leg.frame
        met, out = meet(
            mirror, errors.get(index, ElementErrors()), angles.get(index, 0.0), local, local_sent
        )
        met, sent = at + met @ leg.frame.T, out @ leg.frame.T
        path = path + np.linalg.norm(met - point, axis=1)
        point = met

    last = legs[-1]
    unfolded = np.column_stack([rays.x, rays.y, np.asarray(rays.z) - offset_z - last.anchor_z])
    end = last.origin + unfolded @ last.frame.T
    their_sent = np.column_stack([rays.L, rays.M, rays.N]) @ last.frame.T
    to_end = end - point
    along = np.sum(to_end * sent, axis=1)
    beside = np.linalg.norm(to_end - along[:, None] * sent, axis=1)
    assert np.all(np.isfinite(beside)) and np.all(np.asarray(rays.i) > 0.0)
    assert np.allclose(their_sent, sent, atol=1e-11)
    return float(beside.max()), float(np.abs(np.asarray(rays.opd) - (path + along)).max())


def bench(*mirrors: PlacedMirror) -> OpticalState:
    model = OpticalModel(empty=True)
    state = model.state
    state.elements = list(mirrors)
    state.image_z = mirrors[-1].z + 60.0
    return state


def scanner(z: float, turn_deg: float, depth_mm: float) -> PlacedMirror:
    mirror = fold_mirrors.make_mirror(z, turn_deg=turn_deg, diameter_mm=60.0)
    mirror.scan = scanners.make_scan(
        {"max_angle_deg": 10.0, "angle_count": 3, "pivot_depth_mm": depth_mm}, None
    )
    return mirror


def benches() -> dict[str, tuple[OpticalState, dict[int, float]]]:
    fold = fold_mirrors.make_mirror(50.0, turn_deg=30.0, incidence_deg=35.0, diameter_mm=60.0)
    second = fold_mirrors.make_mirror(120.0, turn_deg=250.0, diameter_mm=60.0)
    curved = fold_mirrors.make_mirror(
        50.0, incidence_deg=0.0, radius_mm=300.0, shape="round", diameter_mm=60.0
    )
    flat = fold_mirrors.make_mirror(50.0, incidence_deg=0.0, shape="round", diameter_mm=60.0)
    oaps = parabolic_scan_engine.make_parabola
    return {
        "folds": (bench(fold, second), {}),
        "scanners at rest": (bench(scanner(50.0, 90.0, 0.0), scanner(120.0, 0.0, 2.0)), {}),
        "scanners": (
            bench(scanner(50.0, 90.0, 0.0), scanner(120.0, 0.0, 2.0)),
            {0: 6.0, 1: -4.0},
        ),
        "flat, square to the axis": (bench(flat), {}),
        "curved": (bench(curved), {}),
        "parabolas": (bench(oaps(81.6, True), oaps(284.8, False)), {}),
        "scan engine": (
            bench(*parabolic_scan_engine.make_mirrors(scanner_mm=60.0)),
            {0: 5.0, 3: -5.0},
        ),
    }


@pytest.mark.parametrize("name", list(benches()))
def test_mirrors_off_their_places_send_the_light_as_the_folded_system_does(name):
    state, angles = benches()[name]
    count = len(state.elements)
    turned_about = replace(ALL, tilt_x_deg=-0.5, decentre_z_mm=-0.35)
    perfect = compare(state, {}, angles)
    alone = compare(state, {count - 1: ALL}, angles)
    together = compare(state, {i: (ALL, turned_about)[i % 2] for i in range(count)}, angles)
    for beside_mm, path_mm in (perfect, alone, together):
        assert beside_mm < 1e-8 and path_mm < 1e-8


def test_a_fold_met_again_on_the_way_back_is_the_same_mirror():
    model = OpticalModel(empty=True)
    fold = fold_mirrors.make_mirror(50.0, turn_deg=30.0, incidence_deg=35.0, diameter_mm=80.0)
    flat = fold_mirrors.make_mirror(120.0, incidence_deg=0.0, shape="round", diameter_mm=80.0)
    model.state.elements = [fold, flat]
    model.state.image_z = 300.0
    model.send_light_back(1, 0)
    assert len(model.state.elements) == 3
    other = replace(ALL, tilt_x_deg=-0.5, decentre_z_mm=-0.35)
    for errors in ({}, {0: ALL}, {1: other}, {0: ALL, 1: other}):
        beside_mm, path_mm = compare(model.state, errors, {})
        assert beside_mm < 1e-8 and path_mm < 1e-8


def engine() -> OpticalState:
    model = OpticalModel(empty=True)
    model.add_instrument("parabolic_scan_engine", {})
    return model.state


def test_a_parabola_turned_about_its_parents_axis_changes_nothing():
    """A paraboloid is the same surface turned about its own axis, which is beside the mirror: a
    turn about z and the displacement that puts the axis back must leave the image as it was."""
    state = engine()
    state.ignore_field_curvature = False  # alone, the turn mostly tilts the focal plane
    mirror = state.elements[2]  # light arrives along the parent's axis (z), 101.6 mm beside it
    angle = math.radians(1.0)
    beside = mirror.focal_length_mm * np.array([0.0, -1.0])  # it turns the light to -y
    back = (
        beside
        - np.array([[math.cos(angle), -math.sin(angle)], [math.sin(angle), math.cos(angle)]])
        @ beside
    )
    together = ElementErrors(turn_deg=1.0, decentre_x_mm=back[0], decentre_y_mm=back[1])
    found = evaluate_errors(state, {2: together}, [])
    assert found["worst_strehl_change"] == pytest.approx(0.0, abs=1e-6)
    assert found["axis_image_shift_um"] == pytest.approx(0.0, abs=1e-3)
    alone = evaluate_errors(state, {2: ElementErrors(turn_deg=1.0)}, [])
    assert alone["worst_strehl_change"] < -0.2


def test_the_scan_engine_is_as_sensitive_to_its_parabolas_as_the_scratch_trace_found():
    """#613: 10 arcminutes of either parabola costs a great deal; 0.15 mm along it nothing. On one flat plane,
    as that trace was."""
    state = engine()
    state.ignore_field_curvature = False
    grid = field_grid(state)

    def worst(index, **errors):
        return evaluate_build(state, grid, {index: ElementErrors(**errors)}).worst_strehl

    assert worst(1) == pytest.approx(0.9973, abs=1e-4)
    assert worst(1, turn_deg=1 / 6) == pytest.approx(0.629, abs=2e-3)
    assert worst(1, tilt_x_deg=1 / 6) == pytest.approx(0.817, abs=2e-3)
    assert worst(2, tilt_y_deg=1 / 6) == pytest.approx(0.788, abs=2e-3)
    assert worst(1, decentre_z_mm=0.15) == pytest.approx(0.997, abs=1e-3)


def test_a_curved_mirrors_focal_length_error_moves_its_focus():
    mirror = fold_mirrors.make_mirror(
        50.0, incidence_deg=0.0, radius_mm=300.0, conic=-1.0, shape="round"
    )
    build = perturbed(bench(mirror), {0: ElementErrors(focal_length_percent=2.0)})
    assert build.elements[0].focal_length_mm == pytest.approx(153.0)
    oap = parabolic_scan_engine.make_parabola(50.0, False)
    build = perturbed(bench(oap), {0: ElementErrors(focal_length_percent=1.0)})
    assert build.elements[0].focal_length_mm == pytest.approx(1.01 * oap.focal_length_mm)
    assert build.elements[0].off_axis_deg == oap.off_axis_deg


@pytest.mark.parametrize(
    "errors, words",
    [
        (ElementErrors(wedge_x_deg=0.1), "no centre thickness or wedge"),
        (ElementErrors(centre_thickness_mm=0.1), "no centre thickness or wedge"),
        (ElementErrors(focal_length_percent=1.0), "no focal length"),
    ],
)
def test_an_error_a_mirror_cannot_have_is_refused_not_ignored(errors, words):
    state = bench(fold_mirrors.make_mirror(50.0))
    with pytest.raises(ValueError, match=words):
        perturbed(state, {0: errors})


def test_an_aperture_given_an_error_is_refused_not_ignored():
    model = OpticalModel(empty=True)
    model.add_aperture(30.0)
    index = 0
    with pytest.raises(ValueError, match="taken as perfectly made and placed"):
        perturbed(model.state, {index: ElementErrors(decentre_x_mm=0.1)})
