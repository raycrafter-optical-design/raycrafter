"""The summary's spot sizes and chief rays follow the evaluation plane (#282).

The design is the issue's: an objective-like lens, a thin window and water behind it. The image
plane has to be 1 mm behind the window (``MIN_IMAGE_GAP_MM``), but the light is wanted 0.35 mm
behind it, so the evaluation plane goes there.
"""

import dataclasses

import numpy as np
import pytest

from raycrafter.api import Bench
from raycrafter.core import analysis
from raycrafter.core.spots import airy_radius
from raycrafter.core.state import OpticalState

EVALUATION_GAP_MM = 0.35


@pytest.fixture
def water_design() -> Bench:
    """A tilted beam through a lens and a coverslip into water, image plane 1 mm behind it."""
    bench = Bench(empty=True)
    bench.set_field(0, wavelength_nm=920.0, diameter_mm=10.0, angle_deg=3.0)
    lens = bench.add_lens("LA1509-A", front_z_mm=30.0)
    window = bench.add_window(
        front_z_mm=lens.back_z_mm + 5.0, diameter_mm=6.6, thickness_mm=0.17, material="N-BK7"
    )
    bench.set_gap_medium(window.index, "water")
    bench.set_image_z(window.back_z_mm + 1.0)
    return bench


def with_image_plane_at(state: OpticalState, z_mm: float) -> OpticalState:
    """The design with its image plane put at ``z_mm`` directly (no 1 mm rule), evaluation
    plane coupled: the direct trace to compare the summary with."""
    return dataclasses.replace(state, image_z=z_mm, evaluation_plane_separate=False)


def test_the_chief_ray_is_that_of_the_evaluation_plane(water_design):
    bench = water_design
    back_z = bench.elements[-1].back_z_mm
    at_image = bench.summary().chief_ray_image_mm[0]
    bench.evaluation_plane = back_z + EVALUATION_GAP_MM
    summary = bench.summary()

    direct = analysis.trace_fast(
        with_image_plane_at(bench._state(), back_z + EVALUATION_GAP_MM)
    ).chief_ray_image_points[0]
    np.testing.assert_allclose(summary.chief_ray_image_mm[0], direct, rtol=1e-9, atol=1e-12)
    # The bug: the chief ray 0.65 mm further on is a different height (tan 3 deg * 0.65 mm).
    assert abs(at_image[1] - summary.chief_ray_image_mm[0][1]) > 0.02
    assert summary.evaluation_plane_z_mm == pytest.approx(back_z + EVALUATION_GAP_MM)
    assert summary.image_z_mm == pytest.approx(back_z + 1.0)


def test_the_spot_sizes_are_those_of_the_evaluation_plane(water_design):
    bench = water_design
    back_z = bench.elements[-1].back_z_mm
    bench.evaluation_plane = back_z + EVALUATION_GAP_MM
    summary = bench.summary()
    direct = analysis.trace_fast(
        with_image_plane_at(bench._state(), back_z + EVALUATION_GAP_MM)
    ).spots[0]
    assert summary.rms_spot_radius_um[0] == pytest.approx(direct.rms_radius * 1000.0, rel=1e-9)
    assert summary.rms_spot_radius_um[0] == pytest.approx(bench.spots()[0].rms_radius * 1000.0)
    assert summary.airy_radius_um[0] == pytest.approx(airy_radius(direct) * 1000.0)


def test_the_first_order_properties_stay_those_of_the_whole_design(water_design):
    bench = water_design
    before = bench.summary()
    bench.evaluation_plane = bench.elements[-1].back_z_mm + EVALUATION_GAP_MM
    after = bench.summary()
    for name in (
        "effective_focal_length_mm",
        "back_focal_length_mm",
        "magnification",
        "f_number",
        "transmitted_beam_diameter_mm",
        "beam_is_clipped",
        "image_z_mm",
    ):
        assert getattr(after, name) == getattr(before, name), name
    assert before.evaluation_plane_z_mm is None


def test_a_design_without_a_separate_plane_is_summarised_as_before(water_design):
    """Coupled, also after the plane was separate once: every value is the image plane's own."""
    bench = water_design
    state = bench._state()
    whole = analysis.trace_fast(state)
    summary = bench.summary()
    assert summary.rms_spot_radius_um == [float(s.rms_radius) * 1000.0 for s in whole.spots]
    assert summary.chief_ray_image_mm == [
        (float(x), float(y)) for x, y in whole.chief_ray_image_points
    ]

    bench.evaluation_plane = bench.elements[-1].back_z_mm + EVALUATION_GAP_MM
    bench.evaluation_plane = None
    assert bench.summary() == summary


def test_the_tool_summary_follows_the_evaluation_plane_too(water_design):
    bench = water_design
    back_z = bench.elements[-1].back_z_mm
    bench.evaluation_plane = back_z + EVALUATION_GAP_MM
    summary = bench._tools.get_summary()  # a headless bench drives the tools directly
    direct = analysis.trace_fast(
        with_image_plane_at(bench._state(), back_z + EVALUATION_GAP_MM)
    ).chief_ray_image_points[0]
    np.testing.assert_allclose(
        summary["spots"][0]["chief_ray_image_mm"], direct, atol=1e-4
    )  # as rounded
    assert summary["evaluation_plane_z_mm"] == pytest.approx(back_z + EVALUATION_GAP_MM)
