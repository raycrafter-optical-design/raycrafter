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
            np.testing.assert_allclose(now[name], value, rtol=1e-12, atol=1e-15, err_msg=name)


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
