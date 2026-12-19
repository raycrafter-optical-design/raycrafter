"""Spider vanes across a lens's beam, and the dense traces that the checks of their RMS spot are
made against (#414, ``tests/test_unit/test_shadow_quadrature.py``).

Each case is an LA1050-A at z = 100 mm under a beam at 10 degrees (550 nm), focused, with an
obstruction 8 mm further on: an 8 mm disc (or none) on spider vanes 1 mm wide, its centre off
the axis. An off-centre hub's vanes cross the spokes of ``shadow_quadrature`` slantwise; a 30 mm
beam is also cut by the lens's rim, which its vanes cross.

The references are the RMS spot radius and the share of the pupil that gets through from an
n x n Cartesian grid of rays over the pupil (each the same area), turned by 0.3137 radians so
that no row of rays runs along a vane. Run this module to make them again:

    uv run python -m tests.vane_references 2000

which prints, for each case, the RMS spot (um) and the lit share, from n = 2000 (3.1 million
rays) and, for comparison, n = 1400; they agree to about 0.01 %.
"""

from __future__ import annotations

import sys

import numpy as np

from raycrafter import Bench
from raycrafter.core.beam_profile import ray_weights
from raycrafter.core.field_launch import (
    transmitted,
)
from raycrafter.core.optic_builder import build_optic
from raycrafter.core.ray_launch import (
    launch_rays,
    trace_rays,
)
from raycrafter.core.state import OpticalState

# name: (beam diameter mm, body diameter mm, body centre x and y mm, vane count, vane angle deg)
CASES = {
    "off-centre hub": (20.0, 8.0, 3.0, -5.0, 4, 45.0),
    "off-centre hub, rim": (30.0, 8.0, 3.0, -5.0, 4, 45.0),
    "centred hub": (20.0, 8.0, 0.0, 0.0, 4, 45.0),
    "three vanes turned, rim": (30.0, 8.0, -2.0, 4.0, 3, 17.0),
    "three vanes alone": (20.0, 0.0, 2.0, -3.0, 3, 17.0),
}


def vaned_bench(case: str) -> Bench:
    """The bench of ``CASES[case]`` (module docstring)."""
    beam_mm, body_mm, centre_x_mm, centre_y_mm, vane_count, vane_angle_deg = CASES[case]
    bench = Bench(empty=True)
    bench.add_lens("LA1050-A", front_z_mm=100.0)
    bench.set_field(0, diameter_mm=beam_mm, angle_deg=10.0, wavelength_nm=550.0)
    bench.autofocus()
    bench.add_obstruction(diameter_mm=8.0, vane_count=vane_count, vane_angle_deg=vane_angle_deg)
    bench.move_element(1, 108.0)
    bench.set_obstruction(1, diameter_mm=body_mm, centre_x_mm=centre_x_mm, centre_y_mm=centre_y_mm)
    return bench


def dense_trace(state: OpticalState, size: int) -> tuple[float, float]:
    """The RMS spot radius (mm) of the first field and the share of its pupil that gets
    through, from a ``size`` x ``size`` Cartesian grid of rays (module docstring)."""
    optic = build_optic(state)
    light = state.fields[0]
    steps = -1.0 + (np.arange(size) + 0.5) * 2.0 / size
    grid_x, grid_y = np.meshgrid(steps, steps)
    inside = grid_x**2 + grid_y**2 <= 1.0
    cos, sin = np.cos(0.3137), np.sin(0.3137)
    pupil_x = cos * grid_x[inside] - sin * grid_y[inside]
    pupil_y = sin * grid_x[inside] + cos * grid_y[inside]
    xs, ys, weights = [], [], []
    for start in range(0, pupil_x.size, 250_000):
        part_x, part_y = pupil_x[start : start + 250_000], pupil_y[start : start + 250_000]
        rays = trace_rays(optic, launch_rays(state, light, optic, part_x, part_y))
        through = transmitted(rays)
        xs.append(np.asarray(rays.x)[through])
        ys.append(np.asarray(rays.y)[through])
        weights.append(ray_weights(state, light, part_x, part_y)[through])
    x, y, weight = np.concatenate(xs), np.concatenate(ys), np.concatenate(weights)
    centre_x, centre_y = np.average(x, weights=weight), np.average(y, weights=weight)
    mean_square = np.average((x - centre_x) ** 2 + (y - centre_y) ** 2, weights=weight)
    return float(np.sqrt(mean_square)), x.size / pupil_x.size


if __name__ == "__main__":
    size = int(sys.argv[1]) if len(sys.argv) > 1 else 2000
    for name in CASES:
        state = vaned_bench(name)._evaluated()
        for grid_size in (1400, size):
            rms_mm, lit = dense_trace(state, grid_size)
            print(f"{name}: n = {grid_size}: RMS {rms_mm * 1e3:.4f} um, lit share {lit:.5f}")
