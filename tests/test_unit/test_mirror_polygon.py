"""Polygon and free-ellipse outlines of a flat mirror (#451, ``mirror_outline``).

Rays are aimed at chosen points of the face just inside and just outside its outline, at rest and
turned; whether each is stopped is compared with a plain edge-by-edge test written here, on the
point where an independent 3D reflection says the ray meets the (turned) face.
"""

from __future__ import annotations

import copy
import math

import numpy as np
import pytest

from raycrafter.core import OpticalModel, fold_mirrors, mirror_outline, scanners
from raycrafter.core.element_drawing import mirror_size_text
from raycrafter.core.field_launch import local_z
from raycrafter.core.optic_builder import build_optic
from raycrafter.core.project_file import project_from_dict, project_to_dict
from raycrafter.core.ray_launch import join_rays, launch_fields, trace_rays
from raycrafter.core.state import (
    BeamField,
    MirrorScan,
    MirrorShape,
    OpticalState,
    state_from_dict,
    state_to_dict,
)
from raycrafter.core.zmx_export import save_zmx
from raycrafter.core.zmx_left_out import left_out_of_zmx
from raycrafter.lenscatalog.scanners import load_scanners

MIRROR_Z = 60.0
IMAGE_Z = 200.0
BEAM_DIAMETER_MM = 40.0
MARGIN_MM = 1e-4  # how far inside or outside an edge the test rays are aimed

# The GVS002's second (slow) mirror: eight corners, and the beam axis well off the plate's middle.
GVS002_SLOW = load_scanners()["GVS002"].mirrors[1].outline.vertices_mm


def polygon_mirror(vertices, angles=None, depth_mm=0.0, **settings):
    """A mirror at 45 degrees turning the light up, with a polygon face; scanning if ``angles``
    (a maximum optical angle, degrees) is given."""
    mirror = fold_mirrors.make_mirror(
        MIRROR_Z, shape=MirrorShape.POLYGON, outline_mm=vertices, **settings
    )
    if angles is not None:
        mirror.scan = MirrorScan(angles, 3, depth_mm)
    return mirror


def bench(mirror) -> OpticalState:
    return OpticalState(elements=[mirror], image_z=IMAGE_Z, source_gap_locked=False)


def inside_by_edges(vertices, u, v) -> bool:
    """Whether (u, v) is inside the convex polygon: on the same side of every edge as the rest
    (a loop over the edges, the plainest test there is)."""
    sides = []
    for index, (u1, v1) in enumerate(vertices):
        u2, v2 = vertices[(index + 1) % len(vertices)]
        sides.append((u2 - u1) * (v - v1) - (v2 - v1) * (u - u1))
    return all(side >= 0.0 for side in sides) or all(side <= 0.0 for side in sides)


def distance_to_outline(vertices, u, v) -> float:
    """The distance (mm) from (u, v) to the nearest edge segment."""
    nearest = math.inf
    point = np.array([u, v])
    for index, start in enumerate(vertices):
        end = np.array(vertices[(index + 1) % len(vertices)])
        start = np.array(start)
        along = np.clip(np.dot(point - start, end - start) / np.dot(end - start, end - start), 0, 1)
        nearest = min(nearest, float(np.linalg.norm(point - (start + along * (end - start)))))
    return nearest


def turned_face_axes(mirror, angle_deg, origin_z):
    """The turned face's centre (where the axis met it at rest, turned), across axis, along axis
    and normal, in the optic's frame: a Rodrigues rotation about the line across the tilt through
    the pivot, written out here (as in ``test_scanning_mirror``)."""
    axes = fold_mirrors.face_axes(mirror)
    across, along, normal = axes[:, 0], axes[:, 1], axes[:, 2]
    phi = math.radians(0.5 * angle_deg)

    def turn(vector):
        return (
            vector * math.cos(phi)
            + np.cross(across, vector) * math.sin(phi)
            + across * np.dot(across, vector) * (1.0 - math.cos(phi))
        )

    depth_mm = mirror.scan.pivot_depth_mm if mirror.scan else 0.0
    centre = np.array([0.0, 0.0, origin_z])
    pivot = centre + depth_mm * normal
    return pivot + turn(centre - pivot), across, turn(along), turn(normal)


def trace_aimed(mirror, targets_uv, angle_deg):
    """Trace one thin collimated ray at each target (u, v) on the face turned by ``angle_deg``,
    aimed so that an independent reflection would meet the turned face there.

    Returns the rays' ``i`` (intensity: 0 for a stopped ray), and the (u, v) where each ray meets
    the turned face, found separately from its start and direction.
    """
    state = bench(mirror)
    optic = build_optic(state)
    origin_z = local_z(state, optic, MIRROR_Z)
    centre, across, along, normal = turned_face_axes(mirror, angle_deg, origin_z)
    targets = np.array(targets_uv, dtype=float)
    points = centre + targets[:, :1] * across + targets[:, 1:] * along
    # The beam is collimated along +z, so a ray meets the face at the point's x and y.
    beam = BeamField(diameter_mm=BEAM_DIAMETER_MM, scan_angles_deg=(angle_deg,))
    radius = 0.5 * BEAM_DIAMETER_MM
    # The launch reads the pupil through the scanners' window (``scanners.windowed_pupil``, a
    # linear map): undo it, so that each ray starts where it is aimed.
    columns = scanners.windowed_pupil(state, beam, np.array([1.0, 0.0]), np.array([0.0, 1.0]))
    window = np.array(columns)  # window @ pupil = where a pupil point starts, in beam radii
    pupil = np.linalg.solve(window, (points[:, :2] / radius).T)
    rays = join_rays(launch_fields(state, [beam], optic, pupil[0], pupil[1]))
    start = np.column_stack([np.array(getattr(rays, name), dtype=float) for name in "xyz"])
    heading = np.column_stack([np.array(getattr(rays, name), dtype=float) for name in "LMN"])
    trace_rays(optic, rays)
    step = ((centre - start) @ normal) / (heading @ normal)
    hit = start + step[:, None] * heading - centre
    found = np.column_stack([hit @ across, hit @ along])
    return np.array(rays.i, dtype=float), found


def aimed_points(vertices):
    """Points just inside and just outside each vertex (along its bisector) and each edge's
    middle (along its normal): [(u, v, should_pass), ...]."""
    points = np.asarray(vertices, dtype=float)
    centre = points.mean(axis=0)
    cases = []
    for index, vertex in enumerate(points):
        outward = (vertex - centre) / np.linalg.norm(vertex - centre)
        cases += [(*(vertex - MARGIN_MM * outward), True), (*(vertex + MARGIN_MM * outward), False)]
        following = points[(index + 1) % len(points)]
        middle, edge = 0.5 * (vertex + following), following - vertex
        normal = np.array([edge[1], -edge[0]]) / np.linalg.norm(edge)
        if np.dot(normal, middle - centre) < 0.0:
            normal = -normal
        cases += [(*(middle - MARGIN_MM * normal), True), (*(middle + MARGIN_MM * normal), False)]
    return cases


# ------------------------------------------------------------------------------- clipping


@pytest.mark.parametrize(
    ("angle_deg", "depth_mm"), [(0.0, 0.0), (8.0, 0.0), (-8.0, 3.0), (20.0, 1.5)]
)
def test_rays_just_inside_or_outside_a_vertex_or_edge_pass_or_stop(angle_deg, depth_mm):
    """At rest and turned (through a pivot behind the face), a ray that meets the face 0.1 um
    inside the outline passes and one 0.1 um outside is stopped, at every corner and every
    edge of the GVS002's slow mirror."""
    mirror = polygon_mirror(GVS002_SLOW, angles=10.0, depth_mm=depth_mm)
    cases = aimed_points(GVS002_SLOW)
    intensity, found = trace_aimed(mirror, [case[:2] for case in cases], angle_deg)
    expected = np.array([case[2] for case in cases])
    # The independent reflection puts each ray where it was aimed (so the cases mean what they say)
    np.testing.assert_allclose(found, [case[:2] for case in cases], atol=1e-9)
    assert [inside_by_edges(GVS002_SLOW, *uv) for uv in found] == list(expected)
    assert list(intensity > 0.0) == list(expected)


def test_a_polygon_equal_to_a_rectangle_stops_the_same_rays_as_the_rectangle():
    """A polygon with the corners of a 20 x 12 mm rectangle clips exactly as RECTANGLE does,
    at rest and turned: the same rays are stopped, and so are some."""
    rng = np.random.default_rng(3)
    uv = rng.uniform(-14.0, 14.0, size=(4000, 2))
    corners = [(-10.0, -6.0), (10.0, -6.0), (10.0, 6.0), (-10.0, 6.0)]
    for angle_deg in (0.0, 9.0):
        stopped = []
        for mirror in (
            polygon_mirror(corners, angles=10.0),
            fold_mirrors.make_mirror(
                MIRROR_Z, shape=MirrorShape.RECTANGLE, width_mm=20.0, length_mm=12.0
            ),
        ):
            mirror.scan = MirrorScan(10.0, 3, 0.0)
            intensity, _found = trace_aimed(mirror, uv, angle_deg)
            stopped.append(intensity == 0.0)
        assert np.array_equal(*stopped)
        assert 0 < stopped[0].sum() < len(uv)


@pytest.mark.parametrize("angle_deg", [0.0, -7.0])
def test_a_free_ellipse_clips_at_its_own_semi_axes(angle_deg):
    """A 24 x 9 mm ellipse (not the 45 degree ellipse's ratio) passes a ray 0.1 um inside its
    semi-axes and stops one 0.1 um outside, at the ends of both and at 30 degrees."""
    mirror = fold_mirrors.make_mirror(
        MIRROR_Z, shape=MirrorShape.ELLIPSE_FREE, width_mm=24.0, length_mm=9.0
    )
    mirror.scan = MirrorScan(10.0, 3, 0.0)
    semi_u, semi_v = 12.0, 4.5
    cases = []
    for angle in np.radians([0.0, 30.0, 90.0, 180.0, 250.0]):
        direction = np.array([math.cos(angle), math.sin(angle)])
        # The ellipse's radius along this direction, and the margin as a small share of it.
        radius = 1.0 / math.hypot(direction[0] / semi_u, direction[1] / semi_v)
        cases += [(*(direction * (radius - MARGIN_MM)), True)]
        cases += [(*(direction * (radius + MARGIN_MM)), False)]
    intensity, found = trace_aimed(mirror, [case[:2] for case in cases], angle_deg)
    np.testing.assert_allclose(found, [case[:2] for case in cases], atol=1e-9)
    assert list(intensity > 0.0) == [case[2] for case in cases]


def test_a_free_ellipse_of_the_45_degree_ratio_is_the_old_ellipse():
    """ELLIPSE_FREE of width w and length w sqrt(2) stops the rays ELLIPSE of diameter w does,
    and an ELLIPSE keeps its old sizes: its length is its diameter times sqrt 2."""
    old = fold_mirrors.make_mirror(MIRROR_Z, shape=MirrorShape.ELLIPSE, diameter_mm=10.0)
    free = fold_mirrors.make_mirror(
        MIRROR_Z, shape=MirrorShape.ELLIPSE_FREE, width_mm=10.0, length_mm=10.0 * math.sqrt(2.0)
    )
    assert (old.half_width_mm, old.half_length_mm) == pytest.approx(
        (free.half_width_mm, free.half_length_mm)
    )
    rng = np.random.default_rng(5)
    uv = rng.uniform(-8.0, 8.0, size=(2000, 2))
    stopped = [trace_aimed(mirror, uv, 0.0)[0] == 0.0 for mirror in (old, free)]
    assert np.array_equal(*stopped) and 0 < stopped[0].sum() < len(uv)


def test_the_clip_test_is_vectorised_and_inclusive_on_the_edge():
    outline = mirror_outline.ConvexOutline([(0, 0), (4, 0), (4, 3), (0, 3)], tolerance_mm=1e-9)
    uv = np.array([[2.0, 1.5], [4.0, 3.0], [4.0 + 1e-12, 1.0], [4.1, 1.0], [np.nan, 1.0]])
    assert list(outline.contains(uv[:, 0], uv[:, 1])) == [True, True, True, False, False]
    assert outline.contains(np.zeros((2, 3)), np.ones((2, 3))).shape == (2, 3)
    # Either way round gives the same outline
    reversed_outline = mirror_outline.ConvexOutline([(0, 3), (4, 3), (4, 0), (0, 0)], 1e-9)
    assert list(reversed_outline.contains(uv[:, 0], uv[:, 1])) == [True, True, True, False, False]


# ------------------------------------------------------------------------------- drawing


def test_the_drawn_outline_is_the_clip_outline():
    """Every point of ``rim_points`` is on the polygon's boundary in the face's own axes, and
    the corners are all there, in order; so is the rim turned for the swing drawings."""
    mirror = polygon_mirror(GVS002_SLOW, angles=10.0)
    axes = fold_mirrors.face_axes(mirror)
    centre = np.array([0.0, 0.0, MIRROR_Z])
    rim = fold_mirrors.rim_points(mirror)
    on_face = (rim - centre) @ axes
    np.testing.assert_allclose(on_face[:, 2], 0.0, atol=1e-12)
    np.testing.assert_allclose(on_face[:-1, :2], GVS002_SLOW, atol=1e-12)
    np.testing.assert_allclose(on_face[0], on_face[-1], atol=1e-12)  # closed
    assert all(distance_to_outline(GVS002_SLOW, *point[:2]) < 1e-9 for point in on_face)
    # The swing: the rim turned about the pivot is the same polygon in the turned face's axes
    for angle_deg, swung in zip((-10.0, 10.0), fold_mirrors.swing_rims(mirror), strict=True):
        rotation, pivot = fold_mirrors.turned_face(mirror, angle_deg)
        turned = (swung - pivot) @ rotation  # back to the face at rest
        np.testing.assert_allclose(turned + pivot, rim, atol=1e-9)


def test_the_text_and_extents_of_a_polygon():
    mirror = polygon_mirror(GVS002_SLOW)
    assert (mirror.half_width_mm, mirror.half_length_mm) == pytest.approx((7.7, 4.25))
    assert mirror_size_text(mirror) == "polygon 14.5 x 8.5 mm"
    free = fold_mirrors.make_mirror(
        MIRROR_Z, shape=MirrorShape.ELLIPSE_FREE, width_mm=24.0, length_mm=9.0
    )
    assert (free.half_width_mm, free.half_length_mm) == (12.0, 4.5)
    assert mirror_size_text(free) == "24 x 9 mm ellipse"


# ------------------------------------------------------------------------------ refusals


@pytest.mark.parametrize(
    ("vertices", "message"),
    [
        ([(0, 0), (1, 0)], "at least 3 vertices"),
        ([(0, 0), (1, 1), (2, 2)], "no area"),
        ([(0, 0), (1, 1), (2, 2), (3, 3)], "no area"),
        ([(0, 0), (4, 0), (4, 4), (2, 1), (0, 4)], "convex"),  # an arrow head
        ([(0, 0), (4, 0), (4, 1), (1, 1), (1, 4), (0, 4)], "convex"),  # an L
        (
            [  # a pentagram: every turn the same way, but it winds twice
                (math.cos(math.radians(90 + 144 * k)), math.sin(math.radians(90 + 144 * k)))
                for k in range(5)
            ],
            "convex",
        ),
        ([(0, 0), (1, 0), (1, float("nan"))], "finite"),
        ([(0, 0, 1), (1, 0, 1), (1, 1, 1)], "pairs"),
        (5, "pairs"),
    ],
)
def test_a_polygon_that_is_not_convex_or_has_no_area_is_refused(vertices, message):
    with pytest.raises(ValueError, match=message):
        fold_mirrors.make_mirror(MIRROR_Z, shape=MirrorShape.POLYGON, outline_mm=vertices)


def test_a_polygon_mirror_needs_its_outline_and_no_other_shape_has_one():
    with pytest.raises(ValueError, match="needs its outline"):
        fold_mirrors.make_mirror(MIRROR_Z, shape=MirrorShape.POLYGON)
    with pytest.raises(ValueError, match="shape must be polygon"):
        mirror = polygon_mirror(GVS002_SLOW)
        mirror.shape = MirrorShape.ROUND
        fold_mirrors.check_mirror(mirror)
    # A polygon mirror made another shape forgets its corners, and may be made again from them
    state = bench(polygon_mirror(GVS002_SLOW))
    fold_mirrors.set_mirror(state, 0, shape="round")
    assert state.elements[0].outline_mm is None
    with pytest.raises(ValueError, match="needs its outline"):
        fold_mirrors.set_mirror(state, 0, shape="polygon")


def test_a_polygon_is_flat_and_not_offset_and_a_clockwise_one_is_as_good():
    with pytest.raises(ValueError, match="no offset"):
        polygon_mirror(GVS002_SLOW, offset_mm=1.0)
    with pytest.raises(ValueError, match="round"):
        polygon_mirror(GVS002_SLOW, radius_mm=200.0)
    clockwise = polygon_mirror(GVS002_SLOW[::-1])
    assert clockwise.outline_mm == tuple(GVS002_SLOW[::-1])


# --------------------------------------------------------------------------- files and parts


def mirrors_for_files():
    return [
        polygon_mirror(GVS002_SLOW, angles=10.0, depth_mm=0.475, label="slow"),
        fold_mirrors.make_mirror(
            MIRROR_Z + 20.0, shape=MirrorShape.ELLIPSE_FREE, width_mm=24.0, length_mm=9.0
        ),
        fold_mirrors.make_mirror(MIRROR_Z + 40.0, shape=MirrorShape.ELLIPSE, diameter_mm=12.0),
    ]


def test_polygons_and_free_ellipses_survive_the_project_file_and_the_state_dictionary():
    state = OpticalState(elements=mirrors_for_files(), image_z=IMAGE_Z, source_gap_locked=False)
    scanners.sync_fields(state)  # a scanning mirror's fields are the ones it makes
    for rebuilt in (
        project_from_dict(copy.deepcopy(project_to_dict(state))),
        state_from_dict(copy.deepcopy(state_to_dict(state))),
    ):
        for new, old in zip(rebuilt.elements, state.elements, strict=True):
            assert new.shape == old.shape
            assert new.outline_mm == old.outline_mm
            assert (new.width_mm, new.length_mm, new.diameter_mm) == (
                old.width_mm,
                old.length_mm,
                old.diameter_mm,
            )
        assert rebuilt.elements[0].scan == state.elements[0].scan
    # It is JSON: the corners are lists in the file
    assert project_to_dict(state)["elements"][0]["outline_mm"][0] == list(GVS002_SLOW[0])


def test_a_file_from_before_has_its_ellipse_exactly_as_it_was():
    """The new keys are optional (no new format version): a file without ``outline_mm`` reads,
    and its ellipse is the 45 degree ellipse as before."""
    state = OpticalState(elements=mirrors_for_files()[2:], image_z=IMAGE_Z, source_gap_locked=False)
    data = project_to_dict(state)
    del data["elements"][0]["outline_mm"]
    old = project_from_dict(data).elements[0]
    assert old.shape == MirrorShape.ELLIPSE and old.outline_mm is None
    assert old.half_width_mm == 6.0 and old.half_length_mm == pytest.approx(6.0 * math.sqrt(2.0))


def test_a_bad_outline_in_a_file_is_refused_with_the_reason():
    from raycrafter.core.project_file import ProjectFileError

    state = OpticalState(elements=mirrors_for_files()[:1], image_z=IMAGE_Z, source_gap_locked=False)
    data = project_to_dict(state)
    data["elements"][0]["outline_mm"] = [[0, 0], [1, 1], [2, 2]]
    with pytest.raises(ProjectFileError, match="no area"):
        project_from_dict(data)
    data["elements"][0]["outline_mm"] = [[0, 0, 1], [1, 0, 1], [1, 1, 1]]
    with pytest.raises(ProjectFileError, match="pairs"):
        project_from_dict(data)


def test_a_part_keeps_a_polygon_mirror(tmp_path):
    model = OpticalModel(empty=True)
    model.parts_folder = tmp_path
    plate, ellipse = mirrors_for_files()[:2]
    ellipse.z = MIRROR_Z + 20.0
    model.state.elements += [plate, ellipse]
    scanners.sync_fields(model.state)
    model.make_assembly(0, 1, "plates")
    model.save_user_part(0, "scanner plates")
    part = model.user_part("scanner plates")
    assert part.elements[0].outline_mm == tuple(GVS002_SLOW)
    assert part.elements[0].shape == MirrorShape.POLYGON
    assert part.elements[0].scan == plate.scan
    assert part.elements[1].shape == MirrorShape.ELLIPSE_FREE
    # ... and a design that takes the part has them again
    other = OpticalModel(empty=True)
    other.parts_folder = tmp_path
    other.insert_elements(other.user_part("scanner plates").elements_at(30.0))
    assert other.state.elements[0].outline_mm == tuple(GVS002_SLOW)


def test_a_polygon_that_differs_from_the_import_counts_as_modified():
    state = OpticalState(elements=mirrors_for_files()[:1], image_z=IMAGE_Z, source_gap_locked=False)
    changed = copy.deepcopy(state)
    changed.elements[0].outline_mm = tuple((u * 1.01, v) for u, v in GVS002_SLOW)
    assert state.elements[0] != changed.elements[0]


# ------------------------------------------------------------------------------- ZMX export


def test_a_polygon_mirror_is_written_as_the_rectangle_that_holds_it(tmp_path):
    # Zemax takes a polygon only from a .uda file, which is not written (Rob, 261220).
    state = OpticalState(elements=mirrors_for_files()[:1], image_z=IMAGE_Z, source_gap_locked=False)
    state.fields = [BeamField(diameter_mm=8.0)]
    path = tmp_path / "polygon.zmx"
    save_zmx(state, str(path))
    across, along = mirror_outline.half_extents_mm(GVS002_SLOW)
    rectangles = [
        tuple(float(word) for word in line.split()[1:3])
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip().startswith("SQAP")
    ]
    assert len(rectangles) == 1
    assert sorted(rectangles[0]) == pytest.approx(sorted((across, along)))
    assert any("scanner mirrors' plates" in note for note in left_out_of_zmx(state))


def test_a_free_ellipse_is_written_as_zemaxs_elliptical_aperture(tmp_path):
    state = OpticalState(
        elements=mirrors_for_files()[1:2], image_z=IMAGE_Z, source_gap_locked=False
    )
    state.fields = [BeamField(diameter_mm=8.0)]
    path = tmp_path / "ellipse.zmx"
    save_zmx(state, str(path))
    line = next(line for line in path.read_text().splitlines() if line.strip().startswith("ELAP"))
    # The light is turned up (90 degrees): x across the tilt (the width), y along it (the length)
    assert [float(word) for word in line.split()[1:]] == pytest.approx([12.0, 4.5, 0.0])
