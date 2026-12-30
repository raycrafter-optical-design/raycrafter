"""The search for a tube lens among catalogue lenses (#593, recipe E), on a small table of
lenses: what it returns, what it says it covered, and what it refuses."""

import gc
import json
import tempfile
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from raycrafter import Bench
from raycrafter.core import lens_search, searched_design, tube_lens_result, tube_lens_search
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
    assert len(best.parts) == 3 and "49539" in {p.part_number for p in best.parts}
    assert min(best.measures.strehl) > 0.9
    achromat = result.single_achromat
    assert achromat.name == "ACT508-200-B (turned round)"
    assert min(achromat.measures.strehl) < 0.6 < min(best.measures.strehl)
    scores = [design.score for design in result.designs]
    assert scores == sorted(scores, reverse=True)
    assert {len(design.parts) for design in result.designs} >= {2, 3}  # the best pair is kept
    for design in result.designs:
        measures = design.measures
        # Held where a gap can give it: the tolerance is not used for a slower, easier beam
        assert measures.focal_length_mm == pytest.approx(200.0, rel=2e-4)
        assert not any("focal length" in note for note in design.notes)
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


def test_what_a_design_loses_as_built_is_told_by_the_builds_own_measure(result):
    """The Strehl ratios on paper are of another image plane: 0.02 was said to be 0.00."""

    def as_built(design, median, without_errors):
        built = searched_design.AsBuilt(
            median, 0.002, median, median, 1.0, without_errors, 30, [980.0], False
        )
        measures = replace(design.measures, strehl=[median] * 3, as_built=built)
        return replace(design, measures=measures)

    best = as_built(result.designs[0], 0.80, 0.86)
    verdict, _, loss = tube_lens_result.comparison(
        best, as_built(result.bought_lens, 0.84, 0.86), True
    )
    assert loss == pytest.approx(0.06) and verdict == "about as good as"


def test_it_says_what_it_covered_and_left_out(result):
    text = " ".join(result.covered)
    assert "9 lens shapes" in text
    assert "All 324 pairs" in text and "All 5,832 triples" in text  # 18 lenses, each way round
    assert "first gap at 6 lengths" in text
    assert f"the bought {result.bought_lens.name}" in text  # the first design against it, in words
    assert "focal length is held at 200 mm" in text
    assert "no coating made for these wavelengths" in text  # the lens coated for the visible
    assert "STOPPED" not in text and not result.stopped
    assert [each.lens_count for each in result.coverage] == [1, 2, 3]


def test_the_result_is_plain_and_each_design_opens_as_an_ordinary_design(result, tmp_path):
    result.save_projects(tmp_path)
    plain = json.loads(json.dumps(result.to_plain()))
    assert plain["single_achromat"]["name"] == "ACT508-200-B (turned round)"
    assert [design["rank"] for design in plain["designs"]] == [1, 2]  # clearly apart
    first = plain["designs"][0]
    assert first["lenses"] == 3 and len(first["gaps_mm"]) == 2
    assert first["as_built"] is None  # not asked for
    model = OpticalModel(small_catalog(), empty=True)
    model.load_project(first["project_file"])
    assert [lens.part_number for lens in model.state.lenses] == [
        part["part_number"] for part in first["parts"]
    ]
    assert len(model.state.fields) == 9  # three field points, three wavelengths


def test_the_table_has_a_line_for_each_design(result):
    header, first, second, achromat, bought = result.table().splitlines()
    assert header.split() == [
        "rank",
        "f",
        "mm",
        "paper",
        "built",
        "long",
        "mm",
        "room",
        "mm",
        "GDD",
        "fs2",
        "parts",
    ]
    assert first.startswith("1 ") and "200.0" in first and first.endswith(result.designs[0].name)
    assert second.startswith("2 ")
    assert achromat.startswith("single achromat") and bought.endswith(BOUGHT_TUBE_LENS)
    assert len(repr(result)) < 20_000  # the designs' own data are left out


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


def test_one_field_point_on_the_axis_and_the_pupil_at_the_lens():
    """No field at all is a fair question (a laser focused on the axis), and gave no design."""
    asked = replace(
        ASKED,
        field_deg=0.0,
        pupil_distance_mm=0.0,
        largest_diameter_mm=60.0,  # the light is only 20 mm wide
        fewest_lenses=2,
        most_lenses=2,
        as_built=True,
        as_built_builds=10,
        designs=1,
    )
    found = find_tube_lenses(asked, small_catalog())
    assert found.comparison_notes == []
    for design in (*found.designs, found.single_achromat, found.bought_lens):
        assert len(design.measures.strehl) == 1
        assert design.measures.tangential_focus_mm is None
        assert design.measures.as_built.builds == 10
    (best,) = found.designs
    assert best.measures.strehl[0] > 0.95


def test_no_tolerance_still_finds_the_designs_with_the_exact_focal_length():
    asked = replace(ASKED, focal_tolerance_percent=0.0, most_lenses=2, designs=1)
    found = find_tube_lenses(asked, small_catalog())
    assert len(found.designs[0].parts) == 2
    text = " ".join(found.covered)
    assert "No design with another focal length is taken." in text and "dropped" not in text


def test_what_raycrafter_refuses_is_said_with_its_reason(monkeypatch):
    def refuse(*arguments):
        raise ValueError("no room")

    monkeypatch.setattr(tube_lens_search, "build_design", refuse)
    found = find_tube_lenses(replace(ASKED, most_lenses=1), small_catalog())
    assert found.designs == [] and found.single_achromat is None
    assert "RayCrafter refused it (no room)" in " ".join(found.covered)
    assert "could not be set up for this light: no room" in found.comparison_notes[0]


def test_a_stopped_search_says_what_was_looked_at():
    def sentence(**done):
        found = lens_search.Coverage(3, 10, 1000, allowed=50, traced=50, **done)
        return tube_lens_result.coverage_sentence(found, 5)

    assert sentence(looked_at=1000, refined=9).startswith("All 1,000 triples among 5 lens shapes")
    early = sentence(looked_at=300, refined=0, finished=False)
    assert early.startswith("STOPPED EARLY: only 300 of the 1,000 triples among 5 lens shapes")
    assert "the search was stopped before any gap was moved" in early
    assert "the best 9 moved for the best image, until the search was stopped" in sentence(
        looked_at=1000, refined=9, finished=False
    )
    assert "stopped" not in sentence(looked_at=1000, refined=0)


def test_a_stopped_search_answers_with_what_it_has():
    asked = [0]

    def stop() -> bool:
        asked[0] += 1
        return asked[0] > 3

    stopped = find_tube_lenses(replace(ASKED, as_built=True), small_catalog(), stop=stop)
    assert stopped.stopped and "topped" in " ".join(stopped.covered)
    assert all(design.measures.as_built is None for design in stopped.designs)
    # Before any design was found it does not claim that there is none
    asked[0] = 3
    nothing = find_tube_lenses(replace(ASKED, fewest_lenses=2), small_catalog(), stop=stop)
    assert nothing.designs == [] and nothing.stopped
    assert nothing.covered[-1] == "NO DESIGN: the search was stopped before it had found one."


def test_a_search_can_be_stopped_while_a_design_is_built():
    """One design's builds take seconds: stopping does not wait for them."""
    asked = replace(ASKED, wavelengths_nm=(980.0,), most_lenses=1, designs=1, as_built=True)
    building = []

    def progress(fraction: float, text: str) -> None:
        if ": build " in text:
            building.append(text)

    stopped = find_tube_lenses(asked, small_catalog(), progress, stop=lambda: len(building) >= 2)
    assert stopped.stopped and len(building) == 2
    assert [design.measures.as_built for design in stopped.designs] == [None]
    assert "Stopped while the designs' quality as built" in " ".join(stopped.covered)


def test_builds_are_judged_at_every_wavelength_asked_for(result):
    """With fewer, a build could seem better than the design itself."""
    best = result.designs[0]
    design = replace(best, measures=replace(best.measures), notes=[])
    asked = replace(ASKED, as_built_builds=2)
    tube_lens_search._add_as_built(design, asked, lambda *_: None, lambda: False)
    assert design.measures.as_built.wavelengths_nm == list(NEAR_INFRARED_NM)
    assert design.notes == [] and design.measures.as_built.builds == 2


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
    text = " ".join(built.covered)
    assert "Ranked by the median Strehl ratio of 10 builds" in text
    assert (
        "lenses \u00b1 0.15 mm off centre, \u00b1 0.5 mm along the axis, tilted \u00b1 10\u2032"
        in text
    )
    # Nothing is left set aside for good (Python 3.12 itself sets some hundred objects aside)
    assert gc.get_freeze_count() < 10_000


def test_a_design_clearly_behind_gets_no_more_builds(result):
    pair, state = result.designs[1], result.designs[1].state
    asked = []

    def behind(so_far) -> bool:
        asked.append(so_far.builds)
        return True

    given_up = searched_design.as_built(state, [980.0], 30, is_behind=behind)
    assert asked == [searched_design.FEWEST_BUILDS] == [given_up.builds]
    assert 0.0 < given_up.median_error < 0.05
    better = replace(given_up, median_strehl=given_up.median_strehl + 0.1)
    assert tube_lens_search._is_behind(given_up, better)
    assert not tube_lens_search._is_behind(given_up, replace(better, median_error=0.05))
    assert not tube_lens_search._is_behind(better, given_up)
    assert not tube_lens_search._is_behind(given_up, None)
    assert pair.measures.as_built is None  # it is what was given to the search that is changed


def test_designs_too_close_to_call_share_a_rank(result):
    def built(median: float, error: float):
        as_built = searched_design.AsBuilt(median, error, 0.8, 0.95, 0.9, 0.95, 60, [980.0], False)
        measures = replace(result.designs[0].measures, as_built=as_built)
        return replace(result.designs[0], measures=measures)

    designs = [built(0.93, 0.001), built(0.922, 0.001), built(0.905, 0.02), built(0.90, 0.001)]
    tube_lens_result.give_ranks(designs)
    assert [design.rank for design in designs] == [1, 1, 1, 4]
    assert "The first 3 designs are a tie" in tube_lens_result.tie_sentence(designs)
    assert "a tie:" not in tube_lens_result.tie_sentence(designs[2:])


def test_the_error_of_the_median_is_what_repeats_show():
    generator = np.random.default_rng(0)
    draws = generator.normal(size=(2000, 60))
    spread = np.median(draws, axis=1).std()
    told = np.mean([searched_design.median_error(row) for row in draws])
    assert told == pytest.approx(spread, rel=0.1)


def test_the_notes_say_what_the_numbers_do_not(result):
    design = result.designs[0]
    shape = SimpleNamespace(outer_diameter_mm=50.8)
    narrow = SimpleNamespace(outer_diameter_mm=50.0)
    candidate = SimpleNamespace(parts=design.parts, shapes=[shape, narrow])
    measures = replace(design.measures, focal_length_mm=201.3, lateral_colour_um=20.0)
    focal, colour, mounts = tube_lens_search._notes_on(candidate, measures, result.request)
    assert focal.startswith("Its focal length is 201.3 mm, not 200 mm: no gaps between")
    assert colour.startswith("The wavelengths land 20.0 um apart")
    assert mounts.startswith("Its lenses are 50 to 50.8 mm wide")
    one_at_a_time = replace(result.request, colours_together=False)
    candidate.shapes = [shape, shape]
    assert tube_lens_search._notes_on(candidate, design.measures, one_at_a_time) == []


def test_the_preferred_suppliers_own_designs_are_all_built(result):
    mixed, own = result.designs
    asked = replace(result.request, preferred_supplier="Thorlabs", designs=1)
    others = [replace(mixed, name=f"{number}") for number in range(20)]
    chosen = tube_lens_search._designs_to_build([*others, own], asked)
    assert own in chosen and len(chosen) == 1 + tube_lens_search.OTHERS_AS_BUILT


def test_a_part_to_leave_out_that_does_not_exist_is_an_error():
    with pytest.raises(ValueError, match="Not in the catalogue.*AC508-200B"):
        find_tube_lenses(replace(ASKED, leave_out=("AC508-200B",)), small_catalog())


def test_a_second_search_keeps_the_files_of_the_first(result, tmp_path):
    first = result.save_projects(tmp_path)
    contents = [path.read_bytes() for path in first]
    second = result.save_projects(tmp_path)
    assert not set(first) & set(second)
    assert [path.read_bytes() for path in first] == contents
    assert result.designs[0].project_file == str(second[0])


def test_bench_finds_and_opens_a_design(monkeypatch, tmp_path):
    bench = Bench(empty=True)  # with the whole catalogue
    found = bench.find_tube_lens(
        200.0,
        20.0,
        3.0,
        NEAR_INFRARED_NM,
        most_lenses=1,
        suppliers="Thorlabs",  # one name, not letter by letter
        leave_out="ACT508-250-B",
        designs=1,
        as_built=False,
    )
    assert found.designs[0].name == "ACT508-200-B (turned round)"
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    opened = bench.open_found_design(found.designs[0])
    assert [element["part_number"] for element in opened["elements"]] == ["ACT508-200-B"]
    assert list(tmp_path.iterdir()) == []  # no temporary file is left behind ...
    assert bench.project_path is None and found.designs[0].project_file == ""  # ... or named
    bench.set_image_z(300.0)
    with pytest.raises(ValueError, match="unsaved"):
        bench.open_found_design(found.designs[0])
    assert list(tmp_path.iterdir()) == []
