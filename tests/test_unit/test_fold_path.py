"""Tests for ``raycrafter.core.fold_path``: expected values worked out separately by hand."""

import numpy as np
import pytest

from raycrafter.core import fold_path
from raycrafter.core.state import OpticalState, PlacedMirror

SQRT_HALF = np.sqrt(0.5)


def make_state(*mirrors: PlacedMirror) -> OpticalState:
    state = OpticalState()
    state.elements = list(mirrors)
    return state


def make_legs(*mirrors: PlacedMirror) -> list[fold_path.Leg]:
    return fold_path.legs(make_state(*mirrors))


def reflect(vector: np.ndarray, normal: np.ndarray) -> np.ndarray:
    """Plain vector reflection in a plane through the origin with a unit normal."""
    return vector - 2.0 * np.dot(vector, normal) * normal


def test_no_mirrors_is_identity() -> None:
    legs = make_legs()
    assert len(legs) == 1
    assert legs[0].start_z == -np.inf and legs[0].end_z == np.inf
    assert fold_path.to_space(legs, 1.0, 2.0, 3.0) == (1.0, 2.0, 3.0)
    assert not fold_path.is_folded(make_state())
    assert fold_path.is_in_side_plane(make_state())
    assert not fold_path.image_is_turned_over(make_state())


def test_no_mirrors_broadcasting_and_nan() -> None:
    legs = make_legs()
    x = np.array([[1.0, np.nan], [3.0, 4.0]])
    X, Y, Z = fold_path.to_space(legs, x, 5.0, np.array([10.0, 20.0]))
    assert X.shape == Y.shape == Z.shape == (2, 2)
    np.testing.assert_array_equal(X, x)
    np.testing.assert_array_equal(Z, [[10.0, 20.0], [10.0, 20.0]])
    assert np.all(Y == 5.0)


def test_nan_passes_through_with_mirrors() -> None:
    legs = make_legs(PlacedMirror(z=50.0))
    X, Y, Z = fold_path.to_space(legs, np.array([np.nan, 1.0]), 0.0, np.array([60.0, np.nan]))
    assert np.isnan(X[0]) and np.isnan(Y[0]) and np.isnan(Z[0])
    assert np.isnan(Y[1]) and np.isnan(Z[1])


# Mirror at z=50, 45 degrees. Light then goes along the leg's z' and the transverse axes
# become x' and y'. The test point 10 mm after the mirror is (a, b, 60) in path coordinates,
# at 50 + origin offsets: origin (0, 0, 50) + a x' + b y' + 10 z'.
@pytest.mark.parametrize(
    ("turn_deg", "one_zero", "zero_one", "ahead"),
    [
        # turn 90: n = (0, .707, -.707); z' = +y, x' = +x, y' = +z
        (90.0, (1, 0, 50), (0, 0, 51), (0, 10, 50)),
        # turn 0: n = (.707, 0, -.707); z' = +x, x' = +z, y' = +y
        (0.0, (0, 0, 51), (0, 1, 50), (10, 0, 50)),
        # turn 180: z' = -x, x' = -z, y' = +y
        (180.0, (0, 0, 49), (0, 1, 50), (-10, 0, 50)),
        # turn 270: z' = -y, x' = +x, y' = -z
        (270.0, (1, 0, 50), (0, 0, 49), (0, -10, 50)),
    ],
)
def test_45_degree_fold(turn_deg: float, one_zero: tuple, zero_one: tuple, ahead: tuple) -> None:
    legs = make_legs(PlacedMirror(z=50.0, incidence_deg=45.0, turn_deg=turn_deg))
    np.testing.assert_allclose(fold_path.to_space(legs, 0.0, 0.0, 60.0), ahead, atol=1e-12)
    np.testing.assert_allclose(fold_path.to_space(legs, 1.0, 0.0, 50.0), one_zero, atol=1e-12)
    np.testing.assert_allclose(fold_path.to_space(legs, 0.0, 1.0, 50.0), zero_one, atol=1e-12)
    # Before the mirror nothing changes.
    np.testing.assert_allclose(fold_path.to_space(legs, 1.0, 2.0, 30.0), (1, 2, 30), atol=1e-12)


def test_point_at_mirror_z_on_axis_is_same_from_both_legs() -> None:
    legs = make_legs(PlacedMirror(z=50.0, incidence_deg=30.0, turn_deg=40.0))
    before = fold_path.to_space(legs, 0.0, 0.0, 50.0, leg=0)
    after = fold_path.to_space(legs, 0.0, 0.0, 50.0, leg=1)
    np.testing.assert_allclose(before, after, atol=1e-12)
    np.testing.assert_allclose(fold_path.to_space(legs, 0.0, 0.0, 50.0), after, atol=1e-12)


def test_30_degree_incidence_turns_by_120_degrees() -> None:
    legs = make_legs(PlacedMirror(z=50.0, incidence_deg=30.0, turn_deg=90.0))
    # n = (0, 0.5, -0.866); z' = (0, 0.866, -0.5); cos(angle to +z) = -0.5, so 120 degrees.
    direction = np.array(fold_path.directions_to_space(legs, 0.0, 0.0, 1.0, leg=1))
    np.testing.assert_allclose(direction, (0.0, np.sqrt(3) / 2, -0.5), atol=1e-12)
    assert np.degrees(np.arccos(direction[2])) == pytest.approx(120.0)


def test_periscope_two_folds_in_plane() -> None:
    mirrors = (PlacedMirror(z=50.0, turn_deg=90.0), PlacedMirror(z=100.0, turn_deg=90.0))
    legs = make_legs(*mirrors)
    # Leg 1: x=(1,0,0), y=(0,0,1), z=(0,1,0), origin (0,0,50).
    # Mirror 2 normal in space = .707 y1 - .707 z1 = (0, -.707, .707).
    # Leg 2: x=(1,0,0), y=(0,1,0), z=(0,0,1); origin (0,0,50) + 50 z1 = (0, 50, 50).
    # Path (1, 2, 130): (0,50,50) + 1 x + 2 y + 30 z = (1, 52, 80).
    np.testing.assert_allclose(fold_path.to_space(legs, 1.0, 2.0, 130.0), (1, 52, 80), atol=1e-12)
    assert fold_path.is_in_side_plane(make_state(*mirrors))
    assert not fold_path.image_is_turned_over(make_state(*mirrors))


def test_two_folds_out_of_plane() -> None:
    mirrors = (PlacedMirror(z=50.0, turn_deg=90.0), PlacedMirror(z=100.0, turn_deg=0.0))
    legs = make_legs(*mirrors)
    # Leg 1: x=(1,0,0), y=(0,0,1), z=(0,1,0). Mirror 2 turns towards x1 = +x:
    # normal = .707 x1 - .707 z1 = (.707, -.707, 0).
    # Leg 2: x=(0,1,0), y=(0,0,1), z=(1,0,0); origin (0, 50, 50).
    # Path (1, 2, 130): (0,50,50) + 1 (0,1,0) + 2 (0,0,1) + 30 (1,0,0) = (30, 51, 52).
    np.testing.assert_allclose(fold_path.to_space(legs, 1.0, 2.0, 130.0), (30, 51, 52), atol=1e-12)
    assert not fold_path.is_in_side_plane(make_state(*mirrors))


def test_side_plane_is_about_space_not_turn_deg() -> None:
    # A fold towards x leaves the side plane; one down does not.
    assert not fold_path.is_in_side_plane(make_state(PlacedMirror(z=50.0, turn_deg=0.0)))
    assert fold_path.is_in_side_plane(make_state(PlacedMirror(z=50.0, turn_deg=270.0)))
    # Turn 0 twice (opposite turn in space): stays in the x-z plane, not the side plane.
    assert not fold_path.is_in_side_plane(
        make_state(PlacedMirror(z=50.0, turn_deg=0.0), PlacedMirror(z=90.0, turn_deg=0.0))
    )


def test_two_mirrors_at_the_same_z_fold_twice() -> None:
    legs = make_legs(PlacedMirror(z=50.0, turn_deg=90.0), PlacedMirror(z=50.0, turn_deg=0.0))
    # Up, then towards the leg's x, which is still +x: 10 mm later the light is at x = 10.
    np.testing.assert_allclose(fold_path.to_space(legs, 0.0, 0.0, 60.0), (10, 0, 50), atol=1e-12)


def test_leg_limits() -> None:
    legs = make_legs(PlacedMirror(z=50.0), PlacedMirror(z=80.0))
    assert [(leg.start_z, leg.end_z) for leg in legs] == [
        (-np.inf, 50.0),
        (50.0, 80.0),
        (80.0, np.inf),
    ]


def test_face_points_same_from_both_legs() -> None:
    mirror = PlacedMirror(z=50.0, incidence_deg=30.0, turn_deg=40.0)
    legs = make_legs(mirror)
    rng = np.random.default_rng(1)
    x, y = rng.uniform(-10, 10, (2, 20))
    face_z = fold_path.mirror_face_point_z(mirror, x, y)
    assert np.all(face_z != 50.0)
    before = fold_path.to_space(legs, x, y, face_z, leg=0)
    after = fold_path.to_space(legs, x, y, face_z, leg=1)
    np.testing.assert_allclose(before, after, atol=1e-10)
    # And the points lie in the plane n.(p - p0) = 0 in space (leg 0 equals space).
    normal = np.array(
        [
            np.sin(np.radians(30)) * np.cos(np.radians(40)),
            np.sin(np.radians(30)) * np.sin(np.radians(40)),
            -np.cos(np.radians(30)),
        ]
    )
    offsets = np.stack(before, axis=-1) - np.array([0, 0, 50.0])
    np.testing.assert_allclose(offsets @ normal, 0.0, atol=1e-10)


def test_face_point_z_at_45_degrees() -> None:
    mirror = PlacedMirror(z=50.0, incidence_deg=45.0, turn_deg=90.0)
    # Plane y - (z - 50) = 0, so z = 50 + y.
    np.testing.assert_allclose(fold_path.mirror_face_point_z(mirror, 3.0, 4.0), 54.0)


MIRROR_SETS = [
    (PlacedMirror(z=50.0, incidence_deg=30.0, turn_deg=40.0),),
    (
        PlacedMirror(z=50.0, turn_deg=90.0),
        PlacedMirror(z=100.0, incidence_deg=35.0, turn_deg=200.0),
        PlacedMirror(z=170.0, incidence_deg=60.0, turn_deg=310.0),
    ),
]


@pytest.mark.parametrize("mirrors", MIRROR_SETS)
def test_round_trip_distances_and_determinant(mirrors: tuple) -> None:
    legs = make_legs(*mirrors)
    rng = np.random.default_rng(2)
    for number, leg in enumerate(legs):
        assert np.linalg.det(leg.frame) == pytest.approx(1.0 if number % 2 == 0 else -1.0)
        x, y = rng.uniform(-20, 20, (2, 30))
        z = rng.uniform(-30, 300, 30)
        space = fold_path.to_space(legs, x, y, z, leg=number)
        back = fold_path.to_path(legs, *space, leg=number)
        np.testing.assert_allclose(back, (x, y, z), atol=1e-9)
        # Distances from a fixed point of the leg are preserved.
        reference = fold_path.to_space(legs, 1.0, 2.0, 3.0, leg=number)
        distance_space = np.linalg.norm(np.array(space) - np.array(reference)[:, None], axis=0)
        distance_path = np.linalg.norm(np.stack([x - 1.0, y - 2.0, z - 3.0]), axis=0)
        np.testing.assert_allclose(distance_space, distance_path, atol=1e-9)


def test_array_of_legs_matches_single_legs() -> None:
    legs = make_legs(*MIRROR_SETS[1])
    numbers = np.array([0, 1, 2, 3])
    x, y, z = np.array([1.0, 2, 3, 4]), np.array([5.0, 6, 7, 8]), np.array([9.0, 90, 120, 200])
    together = fold_path.to_space(legs, x, y, z, leg=numbers)
    for index, number in enumerate(numbers):
        single = fold_path.to_space(legs, x[index], y[index], z[index], leg=int(number))
        np.testing.assert_allclose([c[index] for c in together], single, atol=1e-12)


def test_leg_from_z_when_not_given() -> None:
    legs = make_legs(*MIRROR_SETS[1])
    z = np.array([10.0, 70.0, 120.0, 250.0])
    inferred = fold_path.to_space(legs, 1.0, 2.0, z)
    for index, number in enumerate([0, 1, 2, 3]):
        stated = fold_path.to_space(legs, 1.0, 2.0, z[index], leg=number)
        np.testing.assert_allclose([c[index] for c in inferred], stated, atol=1e-12)


@pytest.mark.parametrize("mirror", [m[0] for m in MIRROR_SETS[:1]] + [PlacedMirror(z=50.0)])
def test_matches_vector_reflection_of_real_rays(mirror: PlacedMirror) -> None:
    legs = make_legs(mirror)
    incidence, turn = np.radians(mirror.incidence_deg), np.radians(mirror.turn_deg)
    normal = np.array(
        [np.sin(incidence) * np.cos(turn), np.sin(incidence) * np.sin(turn), -np.cos(incidence)]
    )
    mirror_point = np.array([0.0, 0.0, mirror.z])
    rng = np.random.default_rng(3)
    for _ in range(25):
        start = np.array([*rng.uniform(-5, 5, 2), 0.0])
        direction = np.array([*rng.uniform(-0.1, 0.1, 2), 1.0])
        direction /= np.linalg.norm(direction)
        # Real ray: hit the plane, reflect.
        hit_distance = np.dot(mirror_point - start, normal) / np.dot(direction, normal)
        hit = start + hit_distance * direction
        reflected = reflect(direction, normal)
        # Unfolded ray: straight on in the path axes of leg 1 with the same direction numbers.
        np.testing.assert_allclose(
            fold_path.directions_to_space(legs, *direction, leg=1), reflected, atol=1e-12
        )
        for distance in (0.0, 10.0, 77.0):
            expected = hit + distance * reflected
            path_point = hit + distance * direction
            actual = fold_path.to_space(legs, *path_point, leg=1)
            np.testing.assert_allclose(actual, expected, atol=1e-10)
