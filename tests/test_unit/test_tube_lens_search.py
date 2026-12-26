"""The search for a tube lens among catalogue lenses (#593, recipe E), on a small table of
lenses: what it returns, what it says it covered, and what it refuses."""

import json
from dataclasses import replace

import pytest

from raycrafter import Bench
from raycrafter.core import lens_search, tube_lens_result, tube_lens_search
from raycrafter.core.model import OpticalModel
from raycrafter.core.tube_lens_request import TubeLensRequest
from raycrafter.core.tube_lens_search import are_alike, find_tube_lenses
from tests.small_lens_table import BOUGHT_TUBE_LENS, NEAR_INFRARED_NM, small_catalog

ASKED = TubeLensRequest(
    200.0, 20.0, 3.0, NEAR_INFRARED_NM, pupil_distance_mm=150.0, designs=2, as_built=False
)


@pytest.fixture(autouse=True)
def fewer_gaps_moved(monkeypatch):
    """Move the gaps of fewer combinations than a real search does, to save time."""
    monkeypatch.setitem(lens_search.REFINED, 3, 200)


@pytest.fixture(scope="module")
def result():
    with pytest.MonkeyPatch.context() as patch:
        patch.setitem(lens_search.REFINED, 3, 200)
        return find_tube_lenses(ASKED, small_catalog())


def test_designs_are_alike_if_most_of_their_glass_is_the_same_in_any_order():
    a, b, c, d = "a", "b", "c", "d"
    assert are_alike([a, b], [b, a])  # a design and its mirror image
    assert not are_alike([a, b], [a, c])
    assert are_alike([a, b, c], [c, a, d])  # two of three shared
    assert not are_alike([a, b, c], [a, d, d])
    assert not are_alike([a, b], [a, b, c])


def test_the_designs_are_better_than_one_achromat_and_truly_different(result):
    assert len(result.designs) == 2
    best = result.designs[0]
    assert len(best.parts) == 3 and {"47319", "49539"} < {p.part_number for p in best.parts}
    assert min(best.measures.strehl) > 0.9
    achromat = result.single_achromat
    assert achromat.name == "ACT508-200-B (turned round)"
    assert min(achromat.measures.strehl) < 0.6 < min(best.measures.strehl)
    scores = [design.score for design in result.designs]
    assert scores == sorted(scores, reverse=True)
    assert {len(design.parts) for design in result.designs} >= {2, 3}  # the best pair is kept
    for design in result.designs:
        measures = design.measures
        assert measures.focal_length_mm == pytest.approx(200.0, rel=0.0105)
        assert measures.light_through == pytest.approx(1.0) and not measures.warnings
        assert measures.length_mm <= 300.0 and measures.room_behind_mm >= 20.0 - 0.5
        if len(design.parts) > 1:
            assert measures.smallest_air_mm >= 0.9  # no glass touching, vertex or rim
        assert len(measures.strehl) == len(measures.rms_spot_um) == 3
        assert all(0.9 < passed <= 1.0 for passed in measures.transmission)


def test_the_bought_tube_lens_is_beside_them(result):
    bought = result.bought_lens
    assert bought.name == BOUGHT_TUBE_LENS and bought.kind == tube_lens_result.BOUGHT
    assert min(bought.measures.strehl) > 0.8
    assert bought.measures.transmission == [None, None, None]  # a black box does not say


def test_it_says_what_it_covered_and_left_out(result):
    text = " ".join(result.covered)
    assert "9 lens shapes" in text
    assert "All 324 pairs" in text and "All 34,992 triples" in text
    assert "no coating made for these wavelengths" in text  # the lens coated for the visible
    assert "STOPPED" not in text and not result.stopped
    assert [each.lens_count for each in result.coverage] == [1, 2, 3]


def test_the_result_is_plain_and_each_design_opens_as_an_ordinary_design(result, tmp_path):
    result.save_projects(tmp_path)
    plain = json.loads(json.dumps(result.to_plain()))
    assert plain["single_achromat"]["name"] == "ACT508-200-B (turned round)"
    first = plain["designs"][0]
    assert first["lenses"] == 3 and len(first["gaps_mm"]) == 2
    assert first["as_built"] is None  # not asked for
    model = OpticalModel(small_catalog(), empty=True)
    model.load_project(first["project_file"])
    assert [lens.part_number for lens in model.state.lenses] == [
        part["part_number"] for part in first["parts"]
    ]
    assert len(model.state.fields) == 9  # three field points, three wavelengths


def test_one_supplier_only_uses_no_other():
    asked = replace(ASKED, suppliers=("Thorlabs",), fewest_lenses=2, most_lenses=2, designs=1)
    thorlabs = find_tube_lenses(asked, small_catalog())
    (design,) = thorlabs.designs
    assert design.suppliers == ["Thorlabs"]
    assert all(part.vendor == "Thorlabs" for part in design.parts)
    assert "7 lens shapes of Thorlabs were searched" in thorlabs.covered[0]


def test_a_preferred_supplier_keeps_another_only_if_clearly_better(result):
    mixed, own = result.designs  # a triple with Edmund Optics lenses, and a Thorlabs pair
    assert mixed.suppliers == ["Edmund Optics", "Thorlabs"] and own.suppliers == ["Thorlabs"]
    assert min(mixed.measures.strehl) > 1.05 * min(own.measures.strehl)
    asked = replace(result.request, preferred_supplier="Thorlabs")
    kept, note = tube_lens_search._apply_preference([mixed, own], asked)
    assert kept == [mixed, own] and "beats the best of Thorlabs alone" in note
    much = replace(asked, preference_margin_percent=1000.0)
    kept, note = tube_lens_search._apply_preference([mixed, own], much)
    assert kept == [own]
    assert "Thorlabs is preferred: 1 design(s) with a lens of another supplier" in note


def test_a_request_nothing_can_meet_says_why():
    nothing = find_tube_lenses(replace(ASKED, focal_length_mm=20.0), small_catalog())
    assert nothing.designs == [] and nothing.single_achromat is None
    assert "No single achromat" in nothing.comparison_notes[0]
    assert "NO DESIGN: no combination of these lenses has a focal length of 20 mm" in " ".join(
        nothing.covered
    )
    with pytest.raises(ValueError, match="No lens of Thorlabs or Edmund Optics can be used"):
        find_tube_lenses(replace(ASKED, beam_diameter_mm=90.0), small_catalog())


def test_a_stopped_search_answers_with_what_it_has():
    asked = [0]

    def stop() -> bool:
        asked[0] += 1
        return asked[0] > 3

    stopped = find_tube_lenses(replace(ASKED, as_built=True), small_catalog(), stop=stop)
    assert stopped.stopped and "topped" in " ".join(stopped.covered)
    assert all(design.measures.as_built is None for design in stopped.designs)


def test_the_designs_are_ranked_as_built(monkeypatch):
    monkeypatch.setattr(tube_lens_search, "EXTRA_AS_BUILT", 0)
    asked = replace(
        ASKED, wavelengths_nm=(980.0,), most_lenses=1, designs=1, as_built=True, as_built_builds=10
    )
    told = []
    built = find_tube_lenses(asked, small_catalog(), lambda fraction, text: told.append(fraction))
    assert told == sorted(told) and told[-1] == 1.0
    medians = [design.measures.as_built.median_strehl for design in built.designs]
    assert medians == sorted(medians, reverse=True)
    for design in (*built.designs, built.single_achromat, built.bought_lens):
        as_built = design.measures.as_built
        assert as_built.builds == 10 and 0.0 <= as_built.share_good <= 1.0
        assert as_built.low_strehl <= as_built.median_strehl <= 1.0
    assert "Ranked by the median Strehl ratio of 10 builds" in " ".join(built.covered)


def test_bench_finds_and_opens_a_design():
    bench = Bench(empty=True)  # with the whole catalogue
    found = bench.find_tube_lens(
        200.0,
        20.0,
        3.0,
        NEAR_INFRARED_NM,
        most_lenses=1,
        suppliers=["Thorlabs"],
        designs=1,
        as_built=False,
    )
    assert found.designs[0].name == "ACT508-200-B (turned round)"
    opened = bench.open_found_design(found.designs[0])
    assert [element["part_number"] for element in opened["elements"]] == ["ACT508-200-B"]
