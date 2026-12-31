"""From where a 3D view looks at the scene, shared by the window's view and the HTML report's.

The viewers draw the bench's (x, y, z) at (z, x, y), whose third axis is up on screen
(``to_view``). The opening view (``DEFAULT_VIEW``) is chosen for the scene: a design folded
upwards is laid on its side (``is_tall``), so that its length runs across a wide window, and the
camera goes to the oblique angle that shows it largest (``best_oblique_angles``). It has no Qt code.
"""

from __future__ import annotations

import itertools

import numpy as np

from raycrafter.core.scene import STANDARD_VIEWS, Scene

DEFAULT_VIEW = "3D"
FIELD_OF_VIEW_DEG = 30.0  # horizontal; narrow, so that a long bench is not much distorted
FIT_MARGIN = 1.08  # room left round the scene when a view is chosen
OBLIQUE_MIN_TURN_DEG = 20.0  # least turn from the side view that still looks 3D
OBLIQUE_MIN_ELEVATION_DEG = 15.0
LONG_SIDE_MAX_TURN_DEG = 60.0  # how far the scene's long side may turn from across the window


def opening_view(scene: Scene, aspect: float) -> tuple[bool, float, float]:
    """The opening view of a scene in a window of this ``aspect`` (width over height): whether
    the bench lies on its side, and the camera's azimuth and elevation in degrees."""
    lying = is_tall(scene)
    low, high = (to_view(corner, lying) for corner in scene.bounds())
    corners = np.array(list(itertools.product(*zip(low, high)))) - 0.5 * (low + high)
    return lying, *best_oblique_angles(corners, aspect)


def to_view(points: np.ndarray, lying: bool = False) -> np.ndarray:
    """Bench coordinates (x, y, z) as OpenGL's (z, x, y): the axis across, y up.

    Lying, the bench is turned a quarter turn about its axis, to OpenGL's (z, y, -x): x up.
    """
    points = np.asarray(points)
    if lying:
        return np.stack([points[..., 2], points[..., 1], -points[..., 0]], axis=-1)
    return points[..., [2, 0, 1]]


def is_tall(scene: Scene) -> bool:
    """True if the scene reaches further up and down (bench y) than sideways (bench x): a
    design folded upwards, which the opening view lays on its side."""
    low, high = scene.bounds()
    return bool(high[1] - low[1] > high[0] - low[0])


def best_oblique_angles(corners: np.ndarray, aspect: float) -> tuple[float, float]:
    """The oblique (azimuth, elevation) in degrees that shows the scene largest in the window.

    The scene's longer horizontal side (the axis, or the way a folded bench runs) is kept
    within ``LONG_SIDE_MAX_TURN_DEG`` of lying across the window: seen end-on, a long bench
    would fit very small distances but hide its length. Within that, the angles that still
    look three-dimensional (some elevation, and some turn away from the side view) are
    searched for the smallest fitting distance, which depends on the window's aspect ratio.
    The camera is always upright, on the bench's -y side. Ties go to the standard view's
    angles.
    """
    standard_azimuth, standard_elevation = STANDARD_VIEWS[DEFAULT_VIEW]
    best = (standard_azimuth, standard_elevation)
    best_distance = fitting_distance(corners, *best, aspect)
    extent = corners.max(axis=0) - corners.min(axis=0)
    long_side = np.array([1.0, 0.0]) if extent[0] >= extent[1] else np.array([0.0, 1.0])
    for azimuth in np.arange(-175.0, -4.0, 5.0):  # -90 is the side view
        if abs(azimuth + 90.0) < OBLIQUE_MIN_TURN_DEG:
            continue
        right = np.array([-np.sin(np.radians(azimuth)), np.cos(np.radians(azimuth))])
        if abs(long_side @ right) < np.cos(np.radians(LONG_SIDE_MAX_TURN_DEG)):
            continue
        for elevation in np.arange(OBLIQUE_MIN_ELEVATION_DEG, 61.0, 5.0):
            distance = fitting_distance(corners, azimuth, elevation, aspect)
            if distance < best_distance * 0.98:  # a clear gain, not noise
                best, best_distance = (float(azimuth), float(elevation)), distance
    return best


def fitting_distance(
    corners: np.ndarray, azimuth_deg: float, elevation_deg: float, aspect: float
) -> float:
    """How far the camera must be from the centre to see every corner.

    ``corners`` are the corners of the scene's bounding box relative to the point looked at,
    in OpenGL coordinates; ``aspect`` is the window's width over its height.
    """
    azimuth, elevation = np.radians(azimuth_deg), np.radians(elevation_deg)
    to_camera = np.array(
        [
            np.cos(elevation) * np.cos(azimuth),
            np.cos(elevation) * np.sin(azimuth),
            np.sin(elevation),
        ]
    )
    right = np.array([-np.sin(azimuth), np.cos(azimuth), 0.0])
    up = np.cross(to_camera, right)
    tan_half_width = np.tan(np.radians(FIELD_OF_VIEW_DEG) / 2.0)
    tan_half_height = tan_half_width / aspect
    # A corner nearer the camera than the centre needs that much more distance.
    needed = np.maximum(
        np.abs(corners @ right) / tan_half_width, np.abs(corners @ up) / tan_half_height
    )
    return float(FIT_MARGIN * np.max(needed + corners @ to_camera))
