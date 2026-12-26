"""The search over combinations of catalogue lenses (#593), on a small table of lenses."""

import numpy as np
import pytest

from raycrafter.core import fast_trace, lens_search
from raycrafter.core.fast_trace import Light
from raycrafter.core.lens_search import SearchTask, search
from raycrafter.core.lens_shapes import LensShapeTable
from raycrafter.core.oriented_lenses import lenses_for_search
from tests.small_lens_table import NEAR_INFRARED_NM, small_catalog

LIGHT = Light(10.0, 3.0, NEAR_INFRARED_NM)


@pytest.fixture(scope="module")
def lenses():
    table = LensShapeTable(small_catalog())
    return lenses_for_search(table, NEAR_INFRARED_NM, lambda part: None, 17.8)


@pytest.fixture(scope="module")
def task(lenses) -> SearchTask:
    return SearchTask(lenses.oriented, LIGHT, 200.0, 0.01, 150.0, 300.0, 20.0)


def names(lenses, found, row: int) -> list[str]:
    oriented = lenses.oriented
    return [
        lenses.parts[oriented.shape_index[index]].part_number
        + (" r" if oriented.reversed[index] else "")
        for index in found.combination[row]
    ]


def test_one_lens_is_the_achromat_of_that_focal_length(lenses, task):
    found, coverage = search(task, 1)
    assert coverage.finished and coverage.lenses == len(lenses.oriented)
    assert names(lenses, found, 0) == ["ACT508-200-B r"]  # the flatter side to the image
    assert found.merit[0] == pytest.approx(0.154, abs=0.005)


def test_two_and_three_lenses_beat_one_and_keep_every_limit(lenses, task):
    best, whole = {}, {}
    for lens_count in (1, 2, 3):
        found, coverage = search(task, lens_count)
        whole[lens_count] = found
        assert coverage.finished and len(found) > 0
        assert np.all(np.diff(found.merit) >= 0.0)  # best first
        best[lens_count] = found.merit[0]
        if lens_count == 1:
            continue
        focal_mm, back_focal_mm = fast_trace.focal_and_back_focal_length(
            lenses.oriented, found.combination, found.gaps_mm, LIGHT.reference
        )
        good = found.merit < lens_search.NOT_ALLOWED
        assert np.all(np.abs(focal_mm[good] / 200.0 - 1.0) <= 0.01 + 1e-9)
        assert np.all(found.gaps_mm[good] >= task.smallest_gaps(found.combination)[good] - 1e-9)
        assert np.all(back_focal_mm[good] >= 20.0 - 0.5)
        traced = fast_trace.trace(
            lenses.oriented,
            found.combination[good],
            found.gaps_mm[good],
            np.full(good.sum(), 150.0),
            LIGHT,
        )
        assert np.all(traced.rim_use <= 1.0)
        np.testing.assert_allclose(traced.merit, found.merit[good], rtol=1e-6)
    assert best[2] < 0.5 * best[1]
    assert best[3] < 0.5 * best[2]
    # The study's best triple (#593) is found again, behind one with a longer first gap
    found = whole[3]
    assert names(lenses, found, 0) == ["47319", "ACT508-250-B", "49539"]
    assert found.merit[0] == pytest.approx(0.0194, abs=0.001)
    assert names(lenses, found, 1) == ["47319", "AC508-180-AB r", "49539"]
    assert found.merit[1] == pytest.approx(0.0206, abs=0.001)
    np.testing.assert_allclose(found.gaps_mm[1], [101.54, 14.9], atol=0.3)


def test_a_repeat_gives_the_same_answer(task, monkeypatch):
    monkeypatch.setitem(lens_search.REFINED, 2, 30)
    first, _ = search(task, 2)
    again, _ = search(task, 2)
    np.testing.assert_array_equal(first.combination, again.combination)
    np.testing.assert_array_equal(first.gaps_mm, again.gaps_mm)
    np.testing.assert_array_equal(first.merit, again.merit)


def test_a_stopped_search_says_so_and_still_answers(task):
    asked = [0]

    def stop() -> bool:
        asked[0] += 1
        return asked[0] > 1

    found, coverage = search(task, 3, stop=stop)
    assert not coverage.finished
    assert 0 < coverage.looked_at < coverage.combinations
    assert len(found) > 0


def test_a_focal_length_no_combination_has_finds_nothing(lenses):
    task = SearchTask(lenses.oriented, LIGHT, 20.0, 0.01, 15.0, 30.0, 2.0)
    for lens_count in (1, 2, 3):
        found, coverage = search(task, lens_count)
        assert len(found) == 0 and coverage.allowed == 0


def test_four_lenses_are_refused(task):
    with pytest.raises(ValueError, match="one, two or three"):
        search(task, 4)
