"""The last steps that the three lens searches share (#593): what to make adjustable, the numbers of
lenses compared, left out and stopped, on the small catalogues."""

import json
from dataclasses import replace
from types import SimpleNamespace

import pytest

from raycrafter.core import adjustments, lens_search, tube_lens_search
from raycrafter.core.expander_request import ExpanderRequest
from raycrafter.core.expander_search import find_beam_expanders
from raycrafter.core.scan_lens_request import ScanLensRequest
from raycrafter.core.scan_lens_search import find_scan_lenses
from raycrafter.core.search_finish import other_coatings_sentence
from raycrafter.core.tube_lens_request import TubeLensRequest
from raycrafter.core.tube_lens_search import find_tube_lenses
from tests.small_expander_table import small_expander_catalog
from tests.small_lens_table import small_catalog
from tests.small_scan_lens_table import small_scan_catalog

TUBE = TubeLensRequest(
    200.0,
    20.0,
    3.0,
    (980.0,),
    pupil_distance_mm=150.0,
    designs=2,
    most_lenses=2,
    as_built_builds=10,
)


@pytest.fixture(autouse=True)
def quick(monkeypatch):
    monkeypatch.setattr(tube_lens_search, "EXTRA_AS_BUILT", 0)
    monkeypatch.setitem(lens_search.REFINED, 3, 200)


def test_a_tube_lens_says_what_to_adjust_and_how_many_lenses_to_take():
    told = []
    result = find_tube_lenses(TUBE, small_catalog(), lambda part, text: told.append((part, text)))
    for design in result.designs:
        advice = design.adjustments
        assert advice is not None and advice.advice
        gaps = {each.number for each in advice.needed if each.kind == adjustments.GAP}
        assert gaps | set(advice.fixed_gaps) <= set(range(1, len(design.parts)))
        assert not gaps & set(advice.fixed_gaps)
    shares = [part for part, _ in told]
    assert shares == sorted(shares) and any("What to adjust" in text for _, text in told)

    one, two, three = result.by_lens_count
    assert one.searched and two.searched and one.strehl is not None and two.strehl is not None
    assert not three.searched and three.note == "not searched"
    assert result.designs[two.position - 1].name == two.name
    assert "Three lenses: not searched." in result.lens_count_advice
    text = " ".join(result.covered)
    assert "same" in text and "as_built.adjusted_gap says which" in text

    plain = json.loads(json.dumps(result.to_plain()))
    assert plain["designs"][0]["adjustments"]["advice"] == result.designs[0].adjustments.advice
    assert [row["lenses"] for row in plain["by_lens_count"]] == [1, 2, 3]
    assert result.designs[0].name in result.adjustments_table()
    assert "not searched" in result.lens_count_table()


def test_it_can_be_left_out_and_needs_builds():
    without = find_tube_lenses(replace(TUBE, adjustments=False, designs=1), small_catalog())
    assert without.designs[0].adjustments is None and without.by_lens_count[1].as_built
    assert "adjustments=False" in " ".join(without.covered)
    assert "not worked out" in without.adjustments_table()
    on_paper = find_tube_lenses(replace(TUBE, as_built=False), small_catalog())
    assert on_paper.designs[0].adjustments is None
    assert "that needs the quality as built" in " ".join(on_paper.covered)
    assert "on paper" in on_paper.lens_count_advice


def test_stopped_while_it_is_worked_out_the_ranking_is_kept():
    told = []
    result = find_tube_lenses(
        TUBE,
        small_catalog(),
        lambda part, text: told.append(text),
        stop=lambda: any("design 2 of 2" in text and "What to adjust" in text for text in told),
    )
    first, second = result.designs
    assert result.stopped and first.adjustments is not None and second.adjustments is None
    assert second.measures.as_built is not None
    assert "1 of 2 designs have it" in " ".join(result.covered)


def judged(median: float, all_coated: bool, through: float) -> SimpleNamespace:
    measures = SimpleNamespace(transmission=[0.99, through])
    return SimpleNamespace(score=(1, median), all_coated=all_coated, measures=measures)


def test_it_says_what_lenses_with_another_coating_gain():
    coated, other = judged(0.88, True, 0.97), judged(0.92, False, 0.71)
    said = other_coatings_sentence([other, coated, judged(0.7, True, 0.5)])
    assert "gain at most 0.04 here: Strehl ratio 0.92 as built, 0.88 without them" in said
    assert "a search with coatings for the colours alone may find better" in said
    assert "71 % of the light through instead of 97 %" in said
    assert "nothing to speak of" in other_coatings_sentence([judged(0.88, False, 0.7), coated])
    assert other_coatings_sentence([coated]) == other_coatings_sentence([other]) == ""


def test_with_any_coating_the_best_coated_designs_are_judged_too():
    plain = small_catalog()
    result = find_tube_lenses(replace(TUBE, any_coating=True, wavelengths_nm=(633.0,)), plain)
    assert result.other_coatings and result.other_coatings in result.covered
    assert result.to_plain()["other_coatings"] == result.other_coatings
    assert not find_tube_lenses(replace(TUBE, designs=1), plain).other_coatings


def test_a_scan_lens_and_an_expander_say_it_too():
    scan = find_scan_lenses(
        ScanLensRequest(
            50.0, wavelengths_nm=(980.0,), designs=1, most_lenses=2, as_built_builds=10
        ),
        small_scan_catalog(),
    )
    assert scan.designs[0].adjustments.advice
    one, two = scan.by_lens_count
    assert not one.searched and one.note == "not searched: this is the best single achromat"
    assert two.strehl is not None

    asked = ExpanderRequest(4.0, (980.0,), ratio=3.0, designs=2, as_built_builds=10)
    expander = find_beam_expanders(asked, small_expander_catalog())
    advice = expander.designs[0].adjustments
    assert "for parallel light" in advice.focus_what
    one, two, three = expander.by_lens_count
    assert one.strehl is None and "cannot expand" in one.note
    assert two.strehl is not None and three.strehl is not None
    assert expander.lens_count_advice.startswith("Two lenses: ")
