"""While the evaluation plane is the image plane, nothing changes (#245).

The analyses that follow the evaluation plane are run on several designs and compared with
their results from before the evaluation plane existed (``coupled_baseline``). On the machine
that wrote them they were equal bit for bit; the tolerance here only allows for another
platform's floating point.
"""

from pathlib import Path

import numpy as np
import pytest

from tests.test_unit import coupled_baseline

BASELINE = Path(__file__).parents[1] / "data" / "evaluation_plane_coupled.npz"


@pytest.fixture(scope="module")
def now() -> dict[str, np.ndarray]:
    return coupled_baseline.results()


@pytest.fixture(scope="module")
def before() -> dict[str, np.ndarray]:
    with np.load(BASELINE) as saved:
        return {name: saved[name] for name in saved.files}


def test_the_same_results_as_before(now, before):
    assert sorted(now) == sorted(before)
    for name, value in before.items():
        if value.dtype.kind in "US":
            assert str(now[name]) == str(value), name
        else:
            # The baseline was saved on macOS. Linux's maths library and BLAS differ in the last
            # few bits, which the traces amplify to about 1e-11 of a quantity's size, and which
            # leave the zeros (a peak at the centre, a centroid on the axis) at rounding noise
            # of 1e-16 or more. A real change in a result is many orders of magnitude larger,
            # so the tolerance is 1e-9 of the quantity's size plus 1e-9 (mm or um, far below
            # anything the designs resolve). The floor matters for quantities that are rounding
            # noise throughout (a flat field's curvature shift: Linux CI gave 7e-11 vs -3e-12).
            scale = float(np.nanmax(np.abs(value))) if np.isfinite(value).any() else 0.0
            np.testing.assert_allclose(
                now[name], value, rtol=1e-9, atol=1e-9 * scale + 1e-9, err_msg=name
            )


def test_a_plane_coupled_again_gives_the_same_results(now):
    """Separated, moved and coupled again: the design is as before, bit for bit."""

    def separated_and_coupled_again(make):
        model = make()
        if model.state.lenses:
            model.set_evaluation_plane(model.state.lenses[0].back_z)
            model.couple_evaluation_plane()
        return model

    again = coupled_baseline.results(separated_and_coupled_again)
    for name, value in now.items():
        if value.dtype.kind in "US":
            assert str(again[name]) == str(value), name
        else:
            np.testing.assert_array_equal(again[name], value, err_msg=name)
