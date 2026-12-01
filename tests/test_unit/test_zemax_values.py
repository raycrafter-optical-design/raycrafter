"""RayCrafter's rays against numbers calculated by Zemax (see ``tests/data/zemax``)."""

from pathlib import Path

import numpy as np
import pytest

from raycrafter.core.optic_builder import build_optic
from raycrafter.core.ray_launch import launch_rays, trace_rays
from raycrafter.core.zmx_import import load_zmx
from raycrafter.lenscatalog import vendors

ZEMAX_FILES = Path(__file__).parent.parent / "data" / "zemax"
RIM_RAYS = 721  # around the pupil's edge; enough to find the ray furthest out


def zemax_image_semi_diameter_mm(path: Path) -> float:
    """The semi-diameter Zemax calculated for the image surface: the file's last ``DIAM``."""
    lines = path.read_text(encoding="utf-16").splitlines()
    return float([line.split()[1] for line in lines if line.startswith("  DIAM ")][-1])


@pytest.mark.parametrize("name", ["achromat", "keplerian_telescope", "scan_relay"])
def test_the_rays_reach_as_far_from_the_axis_as_in_zemax(name):
    path = ZEMAX_FILES / f"{name}.zmx"
    state = load_zmx(str(path), vendors.load_catalog()).state
    around = np.linspace(0.0, 2.0 * np.pi, RIM_RAYS)

    furthest_mm = 0.0
    for field in state.fields:
        optic = build_optic(state)
        rays = launch_rays(state, field, optic, np.sin(around), np.cos(around))
        trace_rays(optic, rays)
        radius_mm = np.hypot(optic.surfaces.x[-1], optic.surfaces.y[-1])
        furthest_mm = max(furthest_mm, float(radius_mm.max()))

    assert furthest_mm == pytest.approx(zemax_image_semi_diameter_mm(path), abs=1e-9)
