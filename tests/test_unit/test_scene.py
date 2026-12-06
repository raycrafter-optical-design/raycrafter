"""The bench as 3D geometry (raycrafter.core.scene), for the 3D views (issues #51, #52)."""

import copy
import json

import numpy as np
import pytest

from raycrafter import palette
from raycrafter.core import OpticalModel, fold_mirrors, scene
from raycrafter.core.analysis import trace_ray_bundles
from raycrafter.core.plot_geometry import detector_outline
from raycrafter.core.prescription import LensSurface, surface_sag
from raycrafter.core.state import BeamField, Detector, PlacedAperture, PlacedLens
from tests.act508 import act508_model


def objects_of(built: scene.Scene, kind: str) -> list[scene.SceneObject]:
    return [item for item in built.objects if item.kind == kind]


def signed_volume_mm3(mesh: scene.Mesh) -> float:
    """Volume inside a closed mesh; positive if the triangles' normals point outwards."""
    a, b, c = (mesh.vertices[mesh.faces[:, corner]] for corner in range(3))
    return float(np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6.0)


def test_the_scene_has_every_lens_field_and_plane():
    model = act508_model()
    model.add_lens("LA1509-A")
    model.add_field()
    built = model.build_scene()
    assert [item.name for item in objects_of(built, scene.LENS)] == ["ACT508-200-A", "LA1509-A"]
    assert [item.name for item in objects_of(built, scene.RAYS)] == ["Field 0", "Field 1"]
    assert [item.name for item in objects_of(built, scene.PLANE)] == ["image"]
    assert len(objects_of(built, scene.AXIS)) == 1


def test_the_source_plane_is_shown_only_away_from_the_first_lens():
    model = act508_model()
    model.set_source_gap_locked(False)
    model.set_source_z(50.0)
    source, image = objects_of(model.build_scene(), scene.PLANE)
    assert (source.name, image.name) == ("source", "image")
    assert source.meshes[0].vertices[:, 2] == pytest.approx(50.0)


def test_building_a_scene_does_not_change_the_bench():
    model = act508_model()
    state_before = copy.deepcopy(model.state)
    model.build_scene()
    assert model.state == state_before


@pytest.mark.parametrize(("part_number", "element_count"), [("ACT508-200-A", 2), ("LA1509-A", 1)])
@pytest.mark.parametrize("flipped", [False, True])
def test_each_glass_element_is_a_solid_with_outward_normals(part_number, element_count, flipped):
    lens = act508_model().make_lens(part_number, 100.0)
    lens.flipped = flipped
    meshes = scene.element_meshes(lens)
    assert len(meshes) == element_count
    assert all(signed_volume_mm3(mesh) > 0 for mesh in meshes)
    points = np.concatenate([mesh.vertices for mesh in meshes])
    assert np.hypot(points[:, 0], points[:, 1]).max() == pytest.approx(lens.semi_aperture)


def test_a_plano_convex_lens_has_the_volume_of_a_cap_on_a_disc():
    """LA1509-A: a spherical cap (R = 51.51 mm) in front of nothing but its centre thickness."""
    lens = act508_model().make_lens("LA1509-A", 100.0)
    radius, semi_aperture, thickness = 51.51, lens.semi_aperture, lens.thickness
    rim_sag = float(surface_sag(LensSurface(radius, 0.0, "air"), np.array(semi_aperture)))
    cap = np.pi * rim_sag**2 * (3 * radius - rim_sag) / 3
    # The glass is the cylinder to the flat back face, less what lies in front of the sphere.
    expected = np.pi * semi_aperture**2 * thickness - (np.pi * semi_aperture**2 * rim_sag - cap)
    (mesh,) = scene.element_meshes(lens)
    assert signed_volume_mm3(mesh) == pytest.approx(expected, rel=0.01)


def test_the_rays_of_a_collimated_beam_meet_at_the_focus(focused_model):
    """The 3D bundle of a 10 mm beam through the f = 200 mm doublet closes to a few um."""
    (rays,) = objects_of(focused_model.build_scene(), scene.RAYS)
    assert len(rays.lines) == 37  # the central ray and three rings
    starts = np.array([line[0] for line in rays.lines])
    ends = np.array([line[-1] for line in rays.lines])
    assert np.hypot(starts[:, 0], starts[:, 1]).max() == pytest.approx(5.0)
    assert np.hypot(ends[:, 0], ends[:, 1]).max() < 0.02
    assert ends[:, 2] == pytest.approx(focused_model.state.image_z)


def test_the_3d_rays_agree_with_the_side_view(focused_model):
    """The central ray of the 3D bundle is the side view's middle ray."""
    focused_model.state.selected_field.angle_deg = 3.0
    (rays,) = objects_of(focused_model.build_scene(), scene.RAYS)
    paths = focused_model.trace_fast().paths[0]
    central, middle = rays.lines[0], paths.y.shape[1] // 2
    assert central[:, 0] == pytest.approx(0.0, abs=1e-9)
    assert central[:, 1] == pytest.approx(paths.y[:, middle])
    assert central[:, 2] == pytest.approx(paths.z[:, middle])


def test_a_blocked_ray_ends_at_the_lens_that_blocks_it():
    model = act508_model()
    model.state.selected_field.diameter_mm = 80.0  # wider than the 50.8 mm lens
    (rays,) = objects_of(model.build_scene(), scene.RAYS)
    blocked = [line for line in rays.lines if line[-1, 2] < model.state.image_z - 1.0]
    assert blocked
    semi_aperture = model.state.elements[0].semi_aperture
    for line in blocked:
        assert np.isfinite(line).all()
        assert np.hypot(*line[-1, :2]) > semi_aperture


def test_paraxial_lenses_and_assemblies_are_shown():
    model = OpticalModel(empty=True)
    model.insert_element(model.make_lens("AC254-050-A", 100.0))
    model.make_plossl(0)
    model.insert_element(model.make_paraxial_lens(100.0, 200.0))
    first, second, thin = objects_of(model.build_scene(), scene.LENS)
    assert first.colour == second.colour != thin.colour
    assert thin.meshes[0].vertices[:, 2] == pytest.approx(200.0)


def test_an_empty_bench_and_a_finite_object_give_a_scene():
    empty = OpticalModel(empty=True).build_scene()
    assert objects_of(empty, scene.LENS) == []

    model = act508_model()
    model.set_finite_object(True)
    assert objects_of(model.build_scene(), scene.PLANE)[0].name == "object"


def test_the_data_format_is_plain_json(focused_model):
    focused_model.state.selected_field.diameter_mm = 80.0  # some rays are blocked
    data = scene.scene_to_dict(focused_model.build_scene())
    text = json.dumps(data, allow_nan=False)  # NaN is not JSON
    assert json.loads(text)["format"] == "raycrafter-scene"
    for item in data["objects"]:
        for mesh in item["meshes"]:
            vertex_count = len(mesh["vertices"]) / 3
            assert len(mesh["faces"]) % 3 == 0 and 0 <= max(mesh["faces"]) < vertex_count
        assert all(len(line) % 3 == 0 for line in item["lines"])


# ------------------------------------------------------------------ fold mirrors (#155)
# Expected positions are worked out here with plain vector reflection, not with fold_path.

LENS_Z = 100.0


def mirror_normal(incidence_deg: float, turn_deg: float) -> np.ndarray:
    """The unit normal of a mirror in the axes of the leg in front of it (PlacedMirror's rule)."""
    incidence, turn = np.radians(incidence_deg), np.radians(turn_deg)
    return np.array(
        [np.sin(incidence) * np.cos(turn), np.sin(incidence) * np.sin(turn), -np.cos(incidence)]
    )


def reflect(vector: np.ndarray, normal: np.ndarray) -> np.ndarray:
    """Plain vector reflection in a plane with a unit normal."""
    return vector - 2.0 * np.dot(vector, normal) * normal


class Leg:
    """Where a leg of the path is in space, worked out by reflecting its axes one mirror at a time."""

    def __init__(self, origin, axes, anchor_z):
        self.origin, self.axes, self.anchor_z = origin, axes, anchor_z  # axes: x, y, z in space

    def at(self, x: float, y: float, z: float) -> np.ndarray:
        """The point with path coordinates (x, y, z) on this leg."""
        return (
            self.origin + x * self.axes[0] + y * self.axes[1] + (z - self.anchor_z) * self.axes[2]
        )


def expected_legs(mirrors: list[tuple[float, float, float]]):
    """The legs for mirrors given as (z, incidence_deg, turn_deg), and each mirror's face point
    on the axis and normal in space."""
    legs = [Leg(np.zeros(3), list(np.eye(3)), 0.0)]
    faces = []
    for z, incidence, turn in mirrors:
        leg = legs[-1]
        normal_in_leg = mirror_normal(incidence, turn)
        normal = sum(c * axis for c, axis in zip(normal_in_leg, leg.axes))
        point = leg.at(0.0, 0.0, z)
        faces.append((point, normal))
        legs.append(Leg(point, [reflect(axis, normal) for axis in leg.axes], z))
    return legs, faces


def folded_state(elements, image_z=300.0, beam=None):
    """The bench with a beam through ``elements``, in that order."""
    model = act508_model()
    state = model.state
    state.elements = list(elements)
    state.source_z = LENS_Z
    state.image_z = image_z
    state.fields = [beam or BeamField(diameter_mm=10.0, angle_deg=1.5)]
    state.selected_field_index = 0
    return state


def lens_at(z: float, part_number: str = "ACT508-200-A") -> PlacedLens:
    return act508_model().make_lens(part_number, z)


def big_mirror(z: float, incidence_deg: float = 45.0, turn_deg: float = 90.0, **settings):
    return fold_mirrors.make_mirror(
        z, incidence_deg=incidence_deg, turn_deg=turn_deg, diameter_mm=200.0, **settings
    )


def vertices_of(item: scene.SceneObject) -> np.ndarray:
    return np.concatenate([mesh.vertices for mesh in item.meshes])


@pytest.mark.parametrize("turn_deg", [0.0, 90.0, 180.0, 270.0])
def test_after_one_fold_everything_stands_on_the_new_leg(turn_deg):
    """Hand-worked: a 45 degree fold at z = 200 sends the light along t = (cos, sin, 0)."""
    state = folded_state(
        [lens_at(LENS_Z), big_mirror(200.0, turn_deg=turn_deg), lens_at(250.0, "LA1509-A")]
        + [PlacedAperture(diameter_mm=40.0, z=270.0)]
    )
    state.detector = Detector(diameter_mm=6.0)
    built = scene.build_scene(state)
    t = np.array([np.cos(np.radians(turn_deg)), np.sin(np.radians(turn_deg)), 0.0])
    corner = np.array([0.0, 0.0, 200.0])
    normal = mirror_normal(45.0, turn_deg)
    ex, ey = reflect(np.array([1.0, 0, 0]), normal), reflect(np.array([0, 1.0, 0]), normal)
    assert reflect(np.array([0, 0, 1.0]), normal) == pytest.approx(t, abs=1e-12)

    first, second = objects_of(built, scene.LENS)
    # The first lens is where it was: on the way to the mirror.
    assert vertices_of(first)[:, 2].min() == pytest.approx(LENS_Z, abs=1e-6)
    # The second lens's front vertex is 50 mm along t from the mirror: the frontmost vertex.
    relative = vertices_of(second) - corner
    assert (relative @ t).min() == pytest.approx(50.0, abs=1e-6)
    around = relative - np.outer(relative @ t, t)
    assert np.linalg.norm(around, axis=1).max() == pytest.approx(second_semi_aperture(state))
    (aperture,) = objects_of(built, scene.APERTURE)
    assert (vertices_of(aperture) - corner) @ t == pytest.approx(70.0, abs=1e-9)
    (detector,) = objects_of(built, scene.DETECTOR)
    outline_x, outline_y = detector_outline(state.detector, scene.AROUND_STEPS + 1)
    expected = [corner + 100.0 * t + x * ex + y * ey for x, y in zip(outline_x, outline_y)]
    assert detector.lines[0] == pytest.approx(np.array(expected), abs=1e-9)
    image = objects_of(built, scene.PLANE)[-1]
    assert image.name == "image"
    assert (vertices_of(image) - corner) @ t == pytest.approx(100.0, abs=1e-9)
    (axis,) = objects_of(built, scene.AXIS)
    assert axis.lines[0] == pytest.approx(np.array([[0, 0, 0], corner, corner + 100.0 * t]))
    # Every ray that gets through ends on the image plane, 100 mm along t from the mirror.
    (rays,) = objects_of(built, scene.RAYS)
    ends = np.array([line[-1] for line in rays.lines])
    assert (ends - corner) @ t == pytest.approx(100.0, abs=1e-6)


def second_semi_aperture(state) -> float:
    return state.lenses[1].semi_aperture


@pytest.mark.parametrize(
    "mirrors",
    [
        [(200.0, 45.0, 90.0)],
        [(200.0, 30.0, 0.0)],  # at 30 degrees the light turns by 120 degrees
        [(200.0, 45.0, 90.0), (260.0, 45.0, 0.0)],  # two folds, the second turns it sideways
        [(170.0, 40.0, 30.0), (240.0, 30.0, 120.0)],  # out of plane, neither at 45 degrees
    ],
)
def test_each_ray_bends_on_each_mirror_face_as_a_vector_reflection(mirrors):
    legs, faces = expected_legs(mirrors)
    state = folded_state(
        [lens_at(LENS_Z)] + [big_mirror(*mirror) for mirror in mirrors],
        image_z=max(mirror[0] for mirror in mirrors) + 60.0,
    )
    (rays,) = objects_of(scene.build_scene(state), scene.RAYS)
    assert len(rays.lines) == 37
    # Rows: the object (0), the lens's three surfaces, then the mirrors, then the image.
    mirror_rows = [state.surface_range(index)[0] for index in range(1, len(mirrors) + 1)]
    for line in rays.lines:
        assert len(line) == 3 + len(mirrors) + 2
        for number, row in enumerate(mirror_rows):
            point, normal = faces[number]
            assert (line[row] - point) @ normal == pytest.approx(0.0, abs=1e-6)
            coming = line[row] - line[row - 1]
            going = line[row + 1] - line[row]
            expected = reflect(coming / np.linalg.norm(coming), normal)
            assert going / np.linalg.norm(going) == pytest.approx(expected, abs=1e-9)
        # The image plane is where the last leg is at the image's distance along the path.
        end = legs[-1].at(0.0, 0.0, state.image_z)
        direction = legs[-1].axes[2]
        assert (line[-1] - end) @ direction == pytest.approx(0.0, abs=1e-6)


def test_a_tilted_face_is_reached_off_the_mirrors_z_and_the_ray_still_bends_there():
    """At 30 degrees an off-axis ray meets the face before or after the axis point's z."""
    state = folded_state([lens_at(LENS_Z), big_mirror(200.0, 30.0, 0.0)])
    (rays,) = objects_of(scene.build_scene(state), scene.RAYS)
    row = state.surface_range(1)[0]
    offsets = np.array([line[row][2] - 200.0 for line in rays.lines])
    assert offsets.min() < -0.5 < 0.5 < offsets.max()  # on both sides of z = 200


def test_a_lens_is_on_the_leg_its_place_in_the_order_gives_not_its_z():
    # The second lens comes after the mirror in the order, but its z is just in front of it.
    state = folded_state([lens_at(LENS_Z), big_mirror(200.0), lens_at(199.5, "LA1509-A")])
    built = scene.build_scene(state)
    second = objects_of(built, scene.LENS)[1]
    # 0.5 mm back along the new leg's z (+y): the front vertex is at (0, -0.5, 200).
    assert vertices_of(second)[:, 1].min() == pytest.approx(-0.5, abs=1e-6)
    assert vertices_of(second)[:, 2].mean() == pytest.approx(200.0, abs=20.0)


def test_two_mirrors_at_the_same_z_send_the_next_lens_along_x():
    """Hand-worked: first fold sends the light along +y, the second (turn 0 in those axes)
    along +x, so a lens 50 mm on has its front vertex at (50, 0, 200)."""
    state = folded_state(
        [lens_at(LENS_Z), big_mirror(200.0, 45.0, 90.0), big_mirror(200.0, 45.0, 0.0)]
        + [lens_at(250.0, "LA1509-A")]
    )
    second = objects_of(scene.build_scene(state), scene.LENS)[1]
    assert vertices_of(second)[:, 0].min() == pytest.approx(50.0, abs=1e-6)
    assert vertices_of(second)[:, 2].mean() == pytest.approx(200.0, abs=20.0)


def test_a_source_behind_a_mirror_is_on_the_leg_after_it():
    mirror = big_mirror(50.0, 45.0, 90.0)
    state = folded_state([mirror, lens_at(150.0)])
    state.source_z = 100.0  # 50 mm past the mirror: at (0, 50, 50)
    built = scene.build_scene(state)
    source = next(item for item in built.objects if item.kind == scene.PLANE)
    assert source.name == "source"
    assert vertices_of(source) @ [0, 1, 0] == pytest.approx(50.0, abs=1e-9)


@pytest.mark.parametrize(
    "mirrors", [[(200.0, 45.0, 90.0)], [(200.0, 45.0, 90.0), (260.0, 30.0, 0.0)]]
)
def test_meshes_on_a_left_handed_leg_keep_outward_normals(mirrors):
    legs, faces = expected_legs(mirrors)
    elements = [lens_at(LENS_Z)]
    for mirror in mirrors:
        elements += [
            fold_mirrors.make_mirror(
                mirror[0],
                shape="rectangle",
                width_mm=20.0,
                length_mm=30.0,
                incidence_deg=mirror[1],
                turn_deg=mirror[2],
            )
        ]
    elements.append(lens_at(mirrors[-1][0] + 40.0, "LA1509-A"))
    built = scene.build_scene(folded_state(elements, image_z=mirrors[-1][0] + 100.0))
    for item in objects_of(built, scene.LENS) + objects_of(built, scene.MIRROR):
        assert all(signed_volume_mm3(mesh) > 0 for mesh in item.meshes), item.name
    plates = objects_of(built, scene.MIRROR)
    assert [plate.name for plate in plates] == ["Fold mirror"] * len(mirrors)
    for plate, (point, normal) in zip(plates, faces):
        (mesh,) = plate.meshes
        assert signed_volume_mm3(mesh) == pytest.approx(20.0 * 30.0 * scene.MIRROR_THICKNESS_MM)
        # Two layers of corners and middles: on the face, and behind it, away from the light.
        depths = (mesh.vertices - point) @ normal
        assert sorted(set(np.round(depths, 6))) == pytest.approx([-scene.MIRROR_THICKNESS_MM, 0.0])
        assert plate.colour == palette.MIRROR and plate.kind == "mirror"


def test_a_ray_that_misses_a_mirror_ends_at_it():
    state = folded_state([lens_at(LENS_Z), fold_mirrors.make_mirror(200.0, diameter_mm=3.0)])
    state.fields = [BeamField(diameter_mm=10.0)]
    (rays,) = objects_of(scene.build_scene(state), scene.RAYS)
    mirror_row = state.surface_range(1)[0]
    stopped = [line for line in rays.lines if len(line) == mirror_row + 1]
    passed = [line for line in rays.lines if len(line) > mirror_row + 1]
    assert stopped and passed
    normal = mirror_normal(45.0, 90.0)
    reach = 1.5  # along the path: a 3 mm ellipse at 45 degrees (3 x sqrt(2) / 2 x sin 45)
    for line in stopped:
        assert abs(line[-1][2] - 200.0) <= reach + 1e-6  # no further than the mirror
        if abs(line[-1][2] - 200.0) < reach - 1e-6:  # beside the mirror: on its plane
            assert (line[-1] - [0, 0, 200.0]) @ normal == pytest.approx(0.0, abs=1e-6)


def test_the_scan_mirror_starts_the_rays_on_the_first_leg():
    state = folded_state([lens_at(LENS_Z), big_mirror(200.0)])
    state.source_z = 50.0
    model = act508_model()
    model.state = state
    model.set_scan_mirror(enabled=True)
    rays = objects_of(model.build_scene(), scene.RAYS)[0]
    paths = trace_ray_bundles(state, scene.RAY_RINGS)[0]
    starts = np.array([line[0] for line in rays.lines])
    # Row 0 is the point on the scan mirror: in the first leg's axes, so as traced.
    expected = np.column_stack([paths.x[0], paths.y[0], paths.z[0]])
    assert starts == pytest.approx(expected[: len(starts)], abs=1e-9)


def test_a_folded_scene_survives_the_json_round_trip():
    state = folded_state([lens_at(LENS_Z), big_mirror(200.0, 30.0, 45.0), lens_at(250.0)])
    built = scene.build_scene(state)
    data = json.loads(json.dumps(scene.scene_to_dict(built), allow_nan=False))
    assert data["version"] == scene.SCENE_VERSION
    assert [item["kind"] for item in data["objects"]].count("mirror") == 1
    for item, original in zip(data["objects"], built.objects):
        assert item["kind"] == original.kind
        for mesh, original_mesh in zip(item["meshes"], original.meshes):
            assert np.reshape(mesh["vertices"], (-1, 3)) == pytest.approx(
                original_mesh.vertices, abs=1e-3
            )
            assert np.reshape(mesh["faces"], (-1, 3)) == pytest.approx(original_mesh.faces)
        for line, original_line in zip(item["lines"], original.lines):
            assert np.reshape(line, (-1, 3)) == pytest.approx(original_line, abs=1e-3)
    # The viewers frame what is there: the bounds cover the folded design.
    low, high = built.bounds()
    assert high[1] > 100.0  # the light went up in y after the fold


# Computed with the code before the fold mirrors (#155) on this design: for each object, its
# name, kind, line count, the sum of its mesh vertices, of its face numbers and of its points.
UNFOLDED_REFERENCE = [
    ("ACT508-200-A", "lens", 3, [-0.0, 0.0, 390566.8055], 16505856, [76.2, 0.0, 21184.8532]),
    ("LA1509-A", "lens", 2, [-0.0, 0.0, 230642.4663], 8252928, [25.4, 0.0, 16794.7106]),
    ("Aperture Ø8 mm", "aperture", 2, [-0.0, -0.0, 17944.32], 24384, [13.0, -0.0, 18224.7]),
    ("Aperture Ø6 mm", "aperture", 2, [-0.0, -0.0, 19224.32], 24384, [11.0, -0.0, 19524.7]),
    ("Field 0", "rays", 37, None, 0, [-0.0, -0.0, 43825.5579]),
    ("Field 1", "rays", 37, None, 0, [-0.0, -111.8089, 9141.3457]),
    ("source", "plane", 1, [-0.0, 0.0, 5120.0], 14240, [25.4, 0.0, 2600.0]),
    ("image", "plane", 1, [-0.0, 0.0, 39680.0], 14240, [25.4, 0.0, 20150.0]),
    ("detector", "detector", 1, [-0.0, -0.0, 20150.0], 4160, [5.0, -0.0, 20150.0]),
    ("optical axis", "axis", 1, None, 0, [0.0, 0.0, 310.0]),
]


def test_without_mirrors_the_scene_is_what_it_was_before_folds():
    model = act508_model()
    model.add_lens("LA1509-A")
    model.add_aperture(8.0)
    model.add_aperture(6.0)
    model.set_back_aperture(len(model.state.elements) - 1)
    model.set_source_gap_locked(False)
    model.set_source_z(40.0)
    model.set_detector()
    model.add_field()
    model.state.fields[1].angle_deg = 2.0
    model.state.selected_field.diameter_mm = 80.0
    rows = []
    for item in model.build_scene().objects:
        points = np.concatenate([mesh.vertices for mesh in item.meshes]) if item.meshes else None
        faces = sum(int(mesh.faces.sum()) for mesh in item.meshes)
        lines = np.concatenate(item.lines) if item.lines else None
        rows.append(
            (
                item.name,
                item.kind,
                len(item.lines),
                None if points is None else points.sum(axis=0),
                faces,
                None if lines is None else lines.sum(axis=0),
            )
        )
    assert len(rows) == len(UNFOLDED_REFERENCE)
    for row, reference in zip(rows, UNFOLDED_REFERENCE):
        assert row[:3] == reference[:3] and row[4] == reference[4]
        for found, wanted in ((row[3], reference[3]), (row[5], reference[5])):
            assert (found is None) == (wanted is None)
            if found is not None:
                assert found == pytest.approx(wanted, abs=1e-3)


def test_rays_fold_at_a_mirror_in_front_of_the_source_plane():
    """Beams are traced from the start of the axis, in front of every mirror, wherever the
    source plane is: with the mirror at z = 60 and the source at 150 the rays still fold."""
    state = folded_state([big_mirror(60.0, 45.0, 90.0), lens_at(200.0)])
    state.source_z = 150.0
    state.fields = [BeamField(diameter_mm=10.0), BeamField(diameter_mm=10.0, angle_deg=3.0)]
    straight, tilted = objects_of(scene.build_scene(state), scene.RAYS)
    normal = mirror_normal(45.0, 90.0)
    # The central ray: from (0, 0, 0) to the face at (0, 0, 60), then along +y.
    central = straight.lines[0]
    assert central[0] == pytest.approx([0.0, 0.0, 0.0], abs=1e-9)
    assert central[1] == pytest.approx([0.0, 0.0, 60.0], abs=1e-9)
    assert central[2][[0, 2]] == pytest.approx([0.0, 60.0], abs=1e-9) and central[2][1] > 0.0
    for line in straight.lines + tilted.lines:
        assert (line[1] - [0.0, 0.0, 60.0]) @ normal == pytest.approx(0.0, abs=1e-6)
        coming = line[1] - line[0]
        going = line[2] - line[1]
        expected = reflect(coming / np.linalg.norm(coming), normal)
        assert going / np.linalg.norm(going) == pytest.approx(expected, abs=1e-9)


def test_a_set_aperture_before_a_mirror_keeps_its_ray_points_on_the_first_leg():
    state = folded_state(
        [PlacedAperture(diameter_mm=40.0, z=50.0), big_mirror(60.0), lens_at(200.0)]
    )
    state.source_z = 50.0
    (rays,) = objects_of(scene.build_scene(state), scene.RAYS)
    paths = trace_ray_bundles(state, scene.RAY_RINGS)[0]
    mirror_row = state.surface_range(1)[0]
    assert mirror_row == 2  # the aperture has a surface, so the mirror's row is 2
    for number, line in enumerate(rays.lines):
        # Rows 0, 1 and the face point are as traced; the leg after the mirror goes up in y.
        expected = np.column_stack([paths.x[:2, number], paths.y[:2, number], paths.z[:2, number]])
        assert line[:2] == pytest.approx(expected, abs=1e-9)
        assert (line[mirror_row] - [0.0, 0.0, 60.0]) @ mirror_normal(45.0, 90.0) == pytest.approx(
            0.0, abs=1e-6
        )
        assert line[mirror_row + 1][1] > line[mirror_row][1]


def test_the_scan_mirror_is_drawn_at_true_size_where_the_rays_start():
    model = act508_model()
    model.set_scan_mirror(enabled=True, minor_diameter_mm=10.0, thickness_mm=2.0)
    built = model.build_scene()
    mirrors = objects_of(built, scene.MIRROR)
    assert [item.name for item in mirrors][0] == "scan mirror" and len(mirrors) == 3
    assert [item.name for item in objects_of(built, scene.PLANE)] == ["image"]  # no disc through it
    rest = mirrors[0]
    # An elliptical plate: the minor axis across, sqrt(2) times as long, 2 mm thick.
    volume_mm3 = np.pi * 5.0 * 5.0 * np.sqrt(2.0) * 2.0
    for item in mirrors:
        assert signed_volume_mm3(item.meshes[0]) == pytest.approx(volume_mm3, rel=2e-3)
    front = rest.lines[0]
    assert front[:, 0].max() == pytest.approx(5.0)
    assert front[:, 1].max() == pytest.approx(5.0, rel=1e-3)  # as seen along the axis
    # Every ray of the beam sent along the axis starts on the face at rest.
    normal = np.cross(front[1] - front[0], front[len(front) // 3] - front[0])
    normal /= np.linalg.norm(normal)
    middle_field = len(model.state.fields) // 2
    assert model.state.fields[middle_field].angle_deg == pytest.approx(0.0)
    starts = np.array([line[0] for line in objects_of(built, scene.RAYS)[middle_field].lines])
    assert (starts - front[0]) @ normal == pytest.approx(np.zeros(len(starts)), abs=1e-3)
