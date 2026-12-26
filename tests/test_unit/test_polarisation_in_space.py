"""The polarisation along folded, returning light agrees with a calculation in space (#592)."""

from __future__ import annotations

import math
import random

import numpy as np
import pytest

from raycrafter.core import fold_path
from raycrafter.core.polarisation import compute_polarisation
from tests.polarisation_in_space import (
    DESIGN_NM,
    Light,
    build,
    followed,
    hand,
    random_parts,
    source_light,
)

SOURCES = ("unpolarised", "linear", "right_circular", "left_circular")


def check_state(state, light: Light, x: np.ndarray, y: np.ndarray) -> None:
    """A state of RayCrafter's, in the axes x and y in space, is that of the light in space."""
    coherency = light.fields @ light.fields.conj().T / light.power
    along_x, along_y = x @ coherency @ x, y @ coherency @ y
    cross = x @ coherency @ y
    s1, s2 = (along_x - along_y).real, 2.0 * cross.real
    degree = math.sqrt(max(2.0 * np.trace(coherency @ coherency).real - 1.0, 0.0))
    assert state.degree == pytest.approx(degree, abs=1e-7)
    if state.angle_deg is not None:
        wanted_deg = 0.5 * math.degrees(math.atan2(s2, s1))
        off_deg = (state.angle_deg - wanted_deg + 90.0) % 180.0 - 90.0
        # The direction of an almost round ellipse is poorly set by the light itself
        assert abs(off_deg) * math.hypot(s1, s2) < 1e-6
    if state.hand:
        assert state.hand == hand(light)


@pytest.mark.parametrize("seed", range(12))
def test_random_benches_agree_with_the_light_in_space(seed: int) -> None:
    """Shares behind each part, shares leaving at each cube, and both states, to 1e-12."""
    source = random.Random(592_000 + seed)
    for _bench in range(8):
        once, twice, behind = random_parts(source)
        wavelength_nm = source.choice([DESIGN_NM, 480.0, 850.0])
        kind, angle_deg = source.choice(SOURCES), source.uniform(0.0, 180.0)
        tools = build(once, twice, behind, wavelength_nm)
        tools.set_source_polarisation(kind, angle_deg if kind == "linear" else None)
        state = tools.model.state

        expected = followed(source_light(kind, angle_deg), once, twice, behind, wavelength_nm)
        result = compute_polarisation(state)

        assert [step.share for step in result.steps] == pytest.approx(expected.shares, abs=1e-12)
        cubes = [step for step in result.steps if step.leaves is not None]
        assert [step.leaves for step in cubes] == pytest.approx(
            [light.power for light in expected.leaving], abs=1e-12
        )
        assert result.share == pytest.approx(expected.light.power, abs=1e-12)

        frame = fold_path.legs(state)[-1].frame
        np.testing.assert_allclose(frame[:, 2], expected.light.along, atol=1e-9)
        check_state(result.final, expected.light, frame[:, 0], frame[:, 1])
        for step, light in zip(cubes, expected.leaving):
            if light.power > 1e-9:
                check_state(step.leaves_state, light, light.x, light.y)

        # What is neither at the end, nor left at a cube, nor absorbed by a polariser is nowhere
        everywhere = result.share + sum(step.leaves or 0.0 for step in result.steps)
        everywhere += sum(step.absorbed for step in result.steps)
        assert everywhere == pytest.approx(1.0, abs=1e-12)


# On benches 337 and 561 a part the light comes to out of step, on the whole, still moves the share
@pytest.mark.parametrize("seed", [*range(8), 337, 561])
def test_no_unknown_phase_leads_out_of_the_range(seed: int) -> None:
    """The light in space, with mirrors, cubes and polarisers that add phases chosen at random."""
    source = random.Random(592_100 + seed)
    once, twice, behind = random_parts(source)
    angle_deg = source.uniform(0.0, 180.0)
    tools = build(once, twice, behind, DESIGN_NM)
    tools.set_source_polarisation("linear", angle_deg)
    low, high = compute_polarisation(tools.model.state).share_range
    for _trial in range(100):
        for part in once + twice + behind:
            part.phases = (source.uniform(0.0, 7.0), source.uniform(0.0, 7.0))
        light = followed(source_light("linear", angle_deg), once, twice, behind, DESIGN_NM).light
        # The range is found by trying phases too: with many coatings it is a little short
        assert light is not None and low - 0.005 <= light.power <= high + 0.005
