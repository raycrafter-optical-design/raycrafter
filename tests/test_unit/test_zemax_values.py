"""RayCrafter's rays against numbers calculated by Zemax (see ``tests/data/zemax``)."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from raycrafter.core.distortion import compute_distortion
from raycrafter.core.examples import EXAMPLES
from raycrafter.core.optic_builder import build_optic
from raycrafter.core.ray_launch import (
    launch_rays,
    trace_rays,
)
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


# Zemax's Grid Distortion of the 4f scan system with "Afocal Image Space" ticked, at three
# field radii (degrees) of its grid: the distortion (%) in the same row of its listing.
# OpticStudio 2024 R1.03, 2026-12-01, file ``r03_04_4f_scan.zmx`` (the example, exported).
ZEMAX_4F_GAP_MM = 287.4855663140584  # between its scan lens and its tube lens
ZEMAX_AFOCAL_DISTORTION = [(1.77170, -0.030371), (3.54002, -0.121190), (5.0, -0.241561)]


@pytest.mark.parametrize("angle_deg, zemax_percent", ZEMAX_AFOCAL_DISTORTION)
def test_the_distortion_of_a_collimated_output_agrees_with_zemaxs_afocal_image_space(
    angle_deg, zemax_percent
):
    state = EXAMPLES["4f scan system"]()
    # As the file Zemax measured: the gap the example finds may change by some micrometres.
    change_mm = ZEMAX_4F_GAP_MM - (state.elements[2].z - state.elements[1].back_z)
    for element in state.elements[2:]:
        element.z += change_mm
    state.image_z += change_mm
    state = replace(state, fields=[replace(state.fields[0], angle_deg=angle_deg)])
    result = compute_distortion(state)
    assert result.output_angles
    # The curve's last point is at the field radius.
    assert result.f_tan_percent[-1] == pytest.approx(zemax_percent, abs=3e-6)
