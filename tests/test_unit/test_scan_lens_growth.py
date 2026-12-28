"""Four and five lenses in the search for a scan lens (#593): growth from fewer, and the two other
beginnings, among a few lenses."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from raycrafter.core import scan_lens_growth as growth
from raycrafter.core import scan_lens_search
from raycrafter.core.lens_shapes import LensShapeTable
from raycrafter.core.scan_lens_request import checked_scan
from raycrafter.core.scan_lens_search import find_scan_lenses
from tests.small_scan_lens_table import ASKED, small_scan_catalog


@pytest.fixture(scope="module")
def task():
    request = checked_scan(replace(ASKED, longest_mm=160.0))
    lenses = scan_lens_search._lenses_for(request, LensShapeTable(small_scan_catalog()))
    return scan_lens_search._task(request, lenses.oriented)


@pytest.fixture
def quick(monkeypatch):
    monkeypatch.setattr(growth, "DIVERGING_FIRST", 2_000)
    monkeypatch.setattr(growth, "EQUAL_PAIRS", 20_000)
    monkeypatch.setattr(growth, "TRACED_OF_DRAWN", 60)
    monkeypatch.setattr(growth, "POLISHED", 10)
    monkeypatch.setattr(growth, "POLISHED_OF_EACH_PATTERN", 2)
    monkeypatch.setattr(growth, "SWAP_BEAM", 6)
    monkeypatch.setattr(growth, "SWAP_OF_EACH_PATTERN", 1)
    monkeypatch.setattr(growth, "GROWN_FROM", 8)
    monkeypatch.setattr(growth, "GROWN_OF_EACH_PATTERN", 1)
    monkeypatch.setattr(growth, "SWAP_SWEEPS", 1)


def test_the_best_few_of_each_number_of_lenses_are_built():
    designs = [SimpleNamespace(parts=[None] * count) for count in (5, 5, 5, 5, 5, 4, 3, 2)]
    built = growth.with_enough_of_each(designs[:1], designs)
    assert [len(design.parts) for design in built] == [5, 5, 5, 5, 4, 3, 2]


def test_equal_pairs_are_one_achromat_twice_each_way_round(task):
    achromats = scan_lens_search._is_achromat(task.lenses)
    pairs = growth.equal_pairs(task, achromats)
    shapes = task.lenses.shape_index[pairs]
    assert len(pairs) and np.array_equal(shapes[:, 0], shapes[:, 1])
    assert np.all(achromats[pairs]) and np.all(np.bincount(shapes[:, 0])[shapes[:, 0]] == 4)


def test_the_best_of_each_order_of_lenses_is_kept(task):
    everyone = np.arange(len(task.lenses))
    designs = scan_lens_search._searched(task, 2, lambda *_: None, lambda: False)[0]
    kept = growth.varied(task, designs, 1, 2)
    known = growth.patterns_of(task, designs.combination)
    patterns = growth.patterns_of(task, kept.combination)
    assert set(patterns) == set(known) and len(kept) <= 1 + 2 * len(set(known))
    assert kept.merit[0] == designs.merit.min()
    assert np.isin(kept.combination, everyone).all()


def test_a_fourth_and_a_fifth_lens_are_added_and_compared(quick):
    said = []
    asked = replace(ASKED, most_lenses=5, longest_mm=160.0, designs=4)
    result = find_scan_lenses(asked, small_scan_catalog(), lambda _part, text: said.append(text))
    assert [row.lenses for row in result.by_lens_count] == [1, 2, 3, 4, 5]
    assert {len(design.parts) for design in result.designs} == {2, 3, 4, 5}
    best = {row.lenses: row.strehl_on_paper for row in result.by_lens_count}
    assert best[4] > 0.7  # not better than three, among so few and with so little looked at
    for design in result.designs:
        assert design.measures.length_mm <= 160.0
        assert design.measures.focal_length_mm == pytest.approx(50.0, rel=0.01)
    for words in ("a diverging lens first", "two equal achromats last", "exchanging"):
        assert any(text.startswith("Four lenses") and words in text for text in said)
    assert any(line.startswith("Five lenses: grown") for line in result.covered)
