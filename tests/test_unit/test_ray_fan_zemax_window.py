"""Where a vignetted ray fan ends, against Zemax's (#258, twinkle_collection at +-8 and +-10 deg).

``tests/data/zemax/twinkle_collection.zmx`` is the TWINKLE collection optics from the
``evaluation`` repo (``designs/from_zemax/twinkle_collection/collection_optics.ZMX``): a fold
mirror, two achromats, a dichroic, an 11 mm filter, an aspheric condenser and a 2.5 mm detector.
Zemax's numbers are from that design's ``Zemax_reference_output/own_fields``: its hexapolar rays
(``rays_at_image.csv``, ``vignetteCode``) and its tangential ray fans (``ray_fan_curves.csv``,
101 pupil points, step 0.02).

Zemax's window ends 0.01 to 0.03 of the pupil from RayCrafter's at the low end only, because a
Zemax fan point is blank if the ray before it (0.02 lower in the pupil) is also stopped, so its
window loses its first open point. The rays themselves are the same: the same rays are stopped
(every hexapolar ray, 5044 of them) and the fan errors agree to 0.2 nm.
"""

import warnings
from pathlib import Path

import numpy as np
import pytest

from raycrafter.core import OpticalModel
from raycrafter.core.field_launch import (
    transmitted,
)
from raycrafter.core.image_surface import inside_image_aperture
from raycrafter.core.optic_builder import build_optic
from raycrafter.core.ray_launch import (
    launch_rays,
    trace_rays,
)
from raycrafter.core.zmx_import import load_zmx

COLLECTION = Path(__file__).parents[1] / "data" / "zemax" / "twinkle_collection.zmx"

ZEMAX_FAN_STEP = 0.02
ZEMAX_FAN_PUPIL = np.round(np.arange(-50, 51) * ZEMAX_FAN_STEP, 2)

# Zemax's tangential fans (field angle in degrees -> first and last pupil point it draws).
ZEMAX_FAN_WINDOW = {
    8.0: (-0.82, 0.88),
    -8.0: (-0.86, 0.84),
    10.0: (0.48, 0.78),
    -10.0: (-0.76, -0.46),
}

# Of Zemax's 1261 hexapolar rays (20 rings), those with a ``vignetteCode`` of 0. Not stopped by
# the image surface's 2.5 mm opening: Zemax's batch trace does not apply it (the fans do).
ZEMAX_HEXAPOLAR_OPEN = {
    0.0: 1261,
    4.0: 1261,
    6.0: 1261,
    8.0: 1207,
    -8.0: 1207,
    10.0: 252,
    -10.0: 252,
    12.0: 0,
}


@pytest.fixture(scope="module")
def collection():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        loaded = load_zmx(str(COLLECTION), OpticalModel().catalog)
    return loaded.state, build_optic(loaded.state)


def field_at(state, angle_deg: float):
    return min(state.fields, key=lambda beam: abs(beam.angle_deg - angle_deg))


def hexapolar_pupil(rings: int) -> tuple[np.ndarray, np.ndarray]:
    """Zemax's hexapolar grid: the centre, then ring r with 6 r points from angle 0."""
    x, y = [0.0], [0.0]
    for ring in range(1, rings + 1):
        angle = 2.0 * np.pi * np.arange(6 * ring) / (6 * ring)
        x.extend(ring / rings * np.cos(angle))
        y.extend(ring / rings * np.sin(angle))
    return np.array(x), np.array(y)


def open_along_y(state, optic, angle_deg: float, pupil_y: np.ndarray) -> np.ndarray:
    """Which rays of a tangential fan get through every surface and the image surface's opening
    (what RayCrafter's ``compute_ray_fan`` draws)."""
    beam = field_at(state, angle_deg)
    rays = trace_rays(optic, launch_rays(state, beam, optic, np.zeros_like(pupil_y), pupil_y))
    return transmitted(rays) & inside_image_aperture(state, rays.x, rays.y)


@pytest.mark.parametrize("angle_deg", sorted(ZEMAX_HEXAPOLAR_OPEN))
def test_the_same_hexapolar_rays_are_stopped_as_in_zemax(collection, angle_deg):
    state, optic = collection
    pupil_x, pupil_y = hexapolar_pupil(20)
    rays = trace_rays(
        optic, launch_rays(state, field_at(state, angle_deg), optic, pupil_x, pupil_y)
    )
    assert pupil_x.size == 1261
    assert transmitted(rays).sum() == ZEMAX_HEXAPOLAR_OPEN[angle_deg]


@pytest.mark.parametrize("angle_deg", sorted(ZEMAX_FAN_WINDOW))
def test_zemaxs_fan_is_ours_less_the_point_after_each_stopped_ray(collection, angle_deg):
    """A Zemax fan point is drawn if its ray and the one 0.02 lower in the pupil both get through."""
    state, optic = collection
    first, last = ZEMAX_FAN_WINDOW[angle_deg]
    zemax_draws = (ZEMAX_FAN_PUPIL >= first - 1e-9) & (ZEMAX_FAN_PUPIL <= last + 1e-9)

    ours = open_along_y(state, optic, angle_deg, ZEMAX_FAN_PUPIL)
    after_open_ray = ours.copy()
    after_open_ray[1:] &= ours[:-1]

    np.testing.assert_array_equal(after_open_ray, zemax_draws)
    assert not np.array_equal(ours, zemax_draws)  # it does lose a point: this is not vacuous


@pytest.mark.parametrize("angle_deg", sorted(ZEMAX_FAN_WINDOW))
def test_our_window_edges_are_between_zemaxs_samples(collection, angle_deg):
    """The window's true ends (found to 0.001) lie where Zemax's samples allow: the high end
    from its last drawn point to the next, the low end in the two steps before its first
    drawn point (one more is lost to the rule above)."""
    state, optic = collection
    fine = np.round(np.arange(-1000, 1001) * 0.001, 3)
    through = open_along_y(state, optic, angle_deg, fine)
    inside = fine[through]
    first, last = ZEMAX_FAN_WINDOW[angle_deg]

    assert last - 1e-9 <= inside.max() < last + ZEMAX_FAN_STEP
    assert first - 2 * ZEMAX_FAN_STEP < inside.min() <= first - ZEMAX_FAN_STEP + 1e-9
    assert through[(fine >= inside.min()) & (fine <= inside.max())].all()  # one window
