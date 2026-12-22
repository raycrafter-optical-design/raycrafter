"""The opening angles of the 3D view are chosen for the shape of the scene and the window."""

import itertools

import numpy as np
import pytest

pytest.importorskip("OpenGL")

from raycrafter.gui.view_3d import best_oblique_angles, fitting_distance  # noqa: E402


def corners_of(size: tuple[float, float, float]) -> np.ndarray:
    half = 0.5 * np.array(size)
    return np.array(list(itertools.product(*zip(-half, half))))


def test_a_scene_long_across_the_axis_is_seen_along_it_in_a_wide_window():
    # Long in GL y (a bench folded sideways), short along the axis (x) and up (z).
    corners = corners_of((100.0, 600.0, 60.0))
    azimuth, elevation = best_oblique_angles(corners, aspect=2.0)
    best = fitting_distance(corners, azimuth, elevation, 2.0)
    assert best < fitting_distance(corners, -115.0, 20.0, 2.0)  # beats the old fixed angle
    assert elevation >= 15.0


def test_a_scene_long_along_the_axis_keeps_the_axis_across_the_window():
    corners = corners_of((600.0, 100.0, 60.0))
    azimuth, _ = best_oblique_angles(corners, aspect=2.0)
    assert -150.0 <= azimuth <= -30.0
