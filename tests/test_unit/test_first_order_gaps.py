"""Starting points that do the task to first order (#593), checked with the thin-lens equations."""

import numpy as np
import pytest

from raycrafter.core.design_request import COLLIMATE_SOURCE, EXPAND, RELAY, DesignRequest
from raycrafter.core.first_order_gaps import first_order_gaps
from raycrafter.core.gap_search import gap_ranges_mm
from raycrafter.core.gap_trials import GapTrials
from raycrafter.core.placement import make_paraxial_lens
from raycrafter.core.state import BeamField, ObjectPoint, OpticalState
from tests.return_pass_benches import double_pass_bench


def solved(state, request):
    trials = GapTrials(state, request, frozenset())
    shortest, longest = gap_ranges_mm(state, request)
    found = first_order_gaps(trials, shortest, longest, 40, np.random.default_rng(1))
    assert all((gaps_mm >= shortest).all() and (gaps_mm <= longest).all() for gaps_mm in found)
    return trials, found


def test_relays_of_three_lenses_have_the_magnification_and_are_in_focus():
    focal_lengths_mm = (50.0, 100.0, 80.0)
    state = OpticalState(
        elements=[
            make_paraxial_lens(focal_length_mm, z, 50.0)
            for focal_length_mm, z in zip(focal_lengths_mm, (60.0, 150.0, 300.0), strict=True)
        ],
        fields=[ObjectPoint(numerical_aperture=0.02)],
        image_z=500.0,
        source_z=0.0,
    )
    _trials, found = solved(state, DesignRequest(RELAY, (0, 1, 2), 2.0))
    assert len(found) >= 20
    for gaps_mm in found:
        height, slope = 0.0, 1.0  # of the ray from the axis; and the image of a point 1 mm up
        up, up_slope = 1.0, 0.0
        for focal_length_mm, gap_mm in zip(focal_lengths_mm, (60.0, *gaps_mm[:2]), strict=True):
            height, up = height + gap_mm * slope, up + gap_mm * up_slope
            slope, up_slope = slope - height / focal_length_mm, up_slope - up / focal_length_mm
        height, up = height + gaps_mm[2] * slope, up + gaps_mm[2] * up_slope
        assert height == pytest.approx(0.0, abs=0.05)
        assert abs(up) == pytest.approx(2.0, rel=1e-3)


def test_an_expander_of_three_lenses_is_collimated_and_has_the_magnification():
    focal_lengths_mm = (50.0, 100.0, 150.0)
    state = OpticalState(
        elements=[
            make_paraxial_lens(focal_length_mm, z, 50.0)
            for focal_length_mm, z in zip(focal_lengths_mm, (60.0, 150.0, 300.0), strict=True)
        ],
        fields=[BeamField(diameter_mm=5.0)],
        image_z=500.0,
    )
    _trials, found = solved(state, DesignRequest(EXPAND, (0, 1), 3.0))
    assert found
    for gaps_mm in found:
        height, slope = 1.0, 0.0
        for focal_length_mm, gap_mm in zip(focal_lengths_mm, (*gaps_mm, 0.0), strict=True):
            slope -= height / focal_length_mm
            height += gap_mm * slope
        assert abs(height) == pytest.approx(3.0, rel=1e-3)
        assert slope == pytest.approx(0.0, abs=1e-5)


def test_the_gaps_of_a_return_pass_count_twice():
    """Its light goes through each gap twice, so the polynomials are of the second degree."""
    state = double_pass_bench(behind=False).model.state
    state.fields = [BeamField(diameter_mm=2.0)]
    trials, found = solved(state, DesignRequest(COLLIMATE_SOURCE, (1, 2)))
    assert found
    qualities = [trials.evaluate(gaps_mm).quality for gaps_mm in found]
    assert np.median(qualities) < 100.0  # urad: what is left is aberration


def test_without_a_solution_with_the_magnification_the_task_is_still_done():
    state = OpticalState(
        elements=[make_paraxial_lens(50.0, 100.0, 50.0), make_paraxial_lens(150.0, 250.0, 50.0)],
        fields=[BeamField(diameter_mm=5.0)],
        image_z=500.0,
    )
    _trials, found = solved(state, DesignRequest(EXPAND, (0,), 4.0))
    assert [gaps_mm[0] for gaps_mm in found] == pytest.approx([200.0], abs=0.05)
