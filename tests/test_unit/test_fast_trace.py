"""The fast trace of combinations of catalogue lenses (#593), against RayCrafter's own
analyses of the same designs."""

import numpy as np
import pytest

from raycrafter.core import fast_trace
from raycrafter.core.fast_trace import Light
from raycrafter.core.lens_shapes import LensShapeTable
from raycrafter.core.oriented_lenses import lenses_for_search
from raycrafter.core.searched_design import PlacedPart, build_design, measure
from tests.small_lens_table import NEAR_INFRARED_NM, small_catalog

# Each wavelength with its own tilt taken out, as RayCrafter's wavefront of one beam has it
LIGHT = Light(10.0, 3.0, NEAR_INFRARED_NM, colours_together=False)
PUPIL_DISTANCE_MM = 150.0


@pytest.fixture(scope="module")
def lenses():
    table = LensShapeTable(small_catalog())
    return lenses_for_search(table, NEAR_INFRARED_NM, lambda part: None, 17.8)


def oriented_index(lenses, part_number: str, turned: bool) -> int:
    shape = [part.part_number for part in lenses.parts].index(part_number)
    oriented = lenses.oriented
    return int(np.flatnonzero((oriented.shape_index == shape) & (oriented.reversed == turned))[0])


DESIGNS = [
    ([("ACT508-200-B", True)], []),
    ([("ACT508-400-B", True), ("ACT508-400-B", False)], [1.0]),
    ([("47319", False), ("AC508-180-AB", True), ("49539", False)], [101.54, 14.9]),
]


@pytest.mark.parametrize("parts, gaps_mm", DESIGNS)
def test_the_fast_trace_agrees_with_raycrafters_analyses(lenses, parts, gaps_mm):
    catalog = small_catalog()
    combination = np.array([[oriented_index(lenses, name, turned) for name, turned in parts]])
    gaps = np.array([gaps_mm], dtype=float).reshape(1, len(parts) - 1)
    traced = fast_trace.trace(
        lenses.oriented, combination, gaps, np.array([PUPIL_DISTANCE_MM]), LIGHT
    )
    assert traced.rim_use[0] < 1.0

    placed = [PlacedPart(catalog.find(name).vendor, name, turned) for name, turned in parts]
    state = build_design(
        catalog, placed, gaps_mm, PUPIL_DISTANCE_MM, LIGHT, float(traced.focus_mm[0])
    )
    measures = measure(state, LIGHT, catalog)
    focal_mm, _ = fast_trace.focal_and_back_focal_length(
        lenses.oriented, combination, gaps, LIGHT.reference
    )
    assert measures.focal_length_mm == pytest.approx(float(focal_mm[0]), rel=1e-6)
    assert measures.light_through == pytest.approx(1.0)
    # The worst wavelength at the axis, half field and full field (fields 0, 1 and 3 of 4)
    fast = traced.rms_waves[0][[0, 1, 3]].max(axis=1)
    np.testing.assert_allclose(measures.rms_wavefront_waves, fast, rtol=0.1, atol=0.004)


def test_the_last_gap_gives_the_focal_length_and_the_sums_follow_the_trace(lenses):
    first = oriented_index(lenses, "ACT508-400-B", True)
    second = oriented_index(lenses, "ACT508-400-B", False)
    combination = np.array([[first, second]])
    front = fast_trace.front_matrix(
        lenses.oriented, combination, np.zeros((1, 0)), LIGHT.reference
    )
    gap = fast_trace.last_gap_for_focal_length(
        front, lenses.oriented.matrices[[second], LIGHT.reference], 205.0
    )
    focal_mm, _ = fast_trace.focal_and_back_focal_length(
        lenses.oriented, combination, gap[:, None], LIGHT.reference
    )
    assert focal_mm[0] == pytest.approx(205.0, rel=1e-9)

    pupil = np.array([PUPIL_DISTANCE_MM])
    sums = fast_trace.third_order(lenses.oriented, combination, gap[:, None], pupil, LIGHT)
    traced = fast_trace.trace(lenses.oriented, combination, gap[:, None], pupil, LIGHT)
    assert sums.merit[0] == pytest.approx(traced.merit[0], rel=0.5)
    assert sums.spherical_sizes_waves[0] > 0.0


def test_light_past_a_rim_is_told_by_the_rim_use(lenses):
    single = np.array([[oriented_index(lenses, "ACT508-200-B", True)]])
    wide = Light(26.0, 3.0, NEAR_INFRARED_NM)
    traced = fast_trace.trace(lenses.oriented, single, np.zeros((1, 0)), np.array([150.0]), wide)
    assert traced.rim_use[0] > 1.0
