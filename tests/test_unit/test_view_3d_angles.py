"""The opening angles of the 3D view are chosen for the shape of the scene and the window."""

import itertools
import json
import re

import numpy as np

from raycrafter.core.examples import parabolic_scan_engine
from raycrafter.core.scene import STANDARD_VIEWS, build_scene
from raycrafter.core.scene_camera import (
    best_oblique_angles,
    fitting_distance,
    is_tall,
    opening_view,
)
from raycrafter.report.viewer_3d import VIEWER_ASPECT, scripts_html, unpack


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


def test_the_report_opens_a_design_folded_upwards_lying_on_its_side():
    """The parabolic relay is taller than it is deep: the report's 3D view, as the window's, lays
    it down and shows it larger than the fixed angle did."""
    scene = build_scene(parabolic_scan_engine())
    low, high = scene.bounds()
    lies, azimuth, elevation = opening_view(scene, VIEWER_ASPECT)
    assert lies == is_tall(scene) == (high[1] - low[1] > high[0] - low[0])
    packed = re.search(r'data-packed="scene">([^<]+)<', scripts_html(scene))
    assert packed is not None
    data = json.loads(unpack(packed.group(1)))
    assert data["opening_view_lies"] == lies
    assert data["views"]["3D"] == [azimuth, elevation]
    assert data["views"]["Side"] == list(STANDARD_VIEWS["Side"])
