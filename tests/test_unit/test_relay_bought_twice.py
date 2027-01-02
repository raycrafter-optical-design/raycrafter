"""What a relay search shows to compare with that needs no search (#608): two Plossl pairs, and at 1:1
one bought scan lens twice, the second turned round."""

import json
from dataclasses import replace

import numpy as np
import pytest

from raycrafter import Bench
from raycrafter.core import relay_plossl, relay_search, relay_to_buy, scan_relay_adapter
from raycrafter.core.lens_shapes import LensShapeTable
from raycrafter.core.relay_measures import beam_wander, build_relay, without_objective
from raycrafter.core.relay_request import RelayRequest, checked_relay, light_of
from raycrafter.core.relay_result import beats_the_best, twice_sentence
from raycrafter.core.scan_lens_search import _is_achromat
from raycrafter.core.scan_relay_form import LIST_ONLY_KEYS, PLOSSLS_KEY, TWICE_KEY
from raycrafter.core.search_report import BOUGHT, SIMPLE
from raycrafter.lenscatalog.catalog import LensCatalog
from tests.small_relay_table import small_relay_catalog

LENS = "Thorlabs LSM54-850"
ASKED = RelayRequest(
    flat_field=True,  # a focus for each angle: test_search_own_focus
    back_aperture_mm=4.0,
    next_mirror="plain",
    scan_focal_mm=(50.0, 50.0),
    most_lenses=4,
    wander_limit_percent=6.0,
    designs=1,
    as_built=False,
    beam_profile="uniform",  # the figures below are for even light
)
FIVE_TIMES = replace(ASKED, back_aperture_mm=20.0, next_mirror=None)


def only(*part_numbers: str) -> LensCatalog:
    return LensCatalog([small_relay_catalog().find(part_number) for part_number in part_numbers])


def plossls_of(asked: RelayRequest):
    request = checked_relay(asked)
    lenses = relay_search._lenses_for(request, LensShapeTable(small_relay_catalog()))
    task = relay_search._task(request, lenses)
    return task, lenses, relay_search._plossls(task, lenses, request, small_relay_catalog())


@pytest.fixture(scope="module")
def result():
    return relay_search.find_scan_relays(ASKED, small_relay_catalog())


@pytest.mark.parametrize(("asked", "ratio"), [(ASKED, 1.0), (FIVE_TIMES, 5.0)])
def test_the_plossls_face_crown_to_crown_and_have_the_ratio_asked_for(asked, ratio):
    task, _, (design, why_none) = plossls_of(asked)
    assert design is not None and why_none == ""
    lenses = without_objective(design.state).elements
    assert len(lenses) == 4
    for left, right in (lenses[:2], lenses[2:]):
        assert left.part_number == right.part_number and left.flipped != right.flipped
        assert left.flipped == left.positive_element_is_first()  # the crown is the inner one
        assert right.z - left.back_z == pytest.approx(_gap_of_make_plossl_mm(left.part_number))
    assert design.relay.tube_focal_length_mm / design.relay.scan_focal_length_mm == pytest.approx(
        ratio, rel=relay_plossl.RATIO_REACH[-1]
    )
    assert design.notes[0].startswith("Two Plossl pairs, each one achromat twice")
    least_mm, most_mm = task.scan_focal_mm
    kept = 0.98 * least_mm < design.relay.scan_focal_length_mm < 1.02 * most_mm
    assert kept != any("focal lengths asked for" in note for note in design.notes)


def _gap_of_make_plossl_mm(part_number: str) -> float:
    """Between the vertices of the pair that the bench's own Make Plossl gives."""
    bench = Bench()
    bench.add_lens(part_number)
    bench.make_plossl(0)
    left, right = bench.elements[:2]
    return right.front_z_mm - left.back_z_mm


def test_no_other_two_plossls_of_the_table_are_better():
    """Against every pair of pairs of about the ratio, each with its mirror at a hundred places."""
    task, lenses, _ = plossls_of(ASKED)
    relays, _ = relay_plossl.best_plossls(task, lenses)
    pairs, gaps_mm = relay_plossl.plossl_pairs(lenses)
    assert len(pairs) == len(np.unique(lenses.oriented.shape_index[_is_achromat(lenses.oriented)]))
    own_mm = task.focal_length(relays.combination[:, :2], relays.gaps_mm[:, :1])[0]
    loose = replace(
        task, scan_focal_mm=(0.99 * own_mm, 1.01 * own_mm), wander_limit=relay_plossl.APART_WANDER
    )
    for scan in range(len(pairs)):
        for tube in range(len(pairs)):
            both = np.concatenate([pairs[scan], pairs[tube]])[None, :]
            other = relay_plossl._with_mirror_moved(
                loose, both, gaps_mm[scan][None, :], gaps_mm[tube][None, :]
            )
            assert not len(other) or other.merit[0] >= relays.merit[0] - 1e-9


def test_without_an_achromat_it_is_said():
    request = checked_relay(ASKED)
    lenses = relay_search._lenses_for(request, LensShapeTable(only("LD1170-B", "LC1715-B")))
    relays, why = relay_plossl.best_plossls(relay_search._task(request, lenses), lenses)
    assert not len(relays) and "No achromat" in why


def test_two_scan_lenses_back_to_back_relay_the_mirror():
    """4 mm at 13 degrees, 920 to 1040 nm: the light all gets through and stays on the next mirror,
    which has the room asked for, as the first has."""
    (design,), said = relay_to_buy.scan_lenses_twice(
        checked_relay(ASKED), only(LENS), lambda: False
    )
    assert not said and [part.reversed for part in design.parts] == [False, True]
    assert min(design.measures.strehl) >= 0.9 and design.measures.light_through > 0.999
    assert design.relay.wander_share < 0.03
    assert design.relay.magnification == pytest.approx(1.0, abs=0.01)
    assert design.pupil_distance_mm == design.objective_distance_mm >= ASKED.least_mirror_room_mm
    assert not relay_to_buy.caveats_of_twice(design, checked_relay(ASKED))
    first, second = without_objective(design.state).elements
    assert (first.flipped, second.flipped) == (False, True) and second.is_black_box


def test_beyond_the_makers_angle_it_carries_its_doubt():
    request = checked_relay(ASKED)
    lens = only("Thorlabs SL50-2P2")
    (design,), _ = relay_to_buy.scan_lenses_twice(request, lens, lambda: False)
    assert "beyond the maker's data (11.5 deg)" in relay_to_buy.caveats_of_twice(design, request)
    assert sum("beyond the vendor file's" in note for note in design.notes) == 1
    assert design.measures.light_through < 0.999
    assert any("of the light at full scan" in note for note in design.notes)


def test_no_scan_lens_for_the_wavelengths_is_said():
    request = checked_relay(ASKED)
    found, (why,) = relay_to_buy.scan_lenses_twice(request, only("47318"), lambda: False)
    assert not found and "No scan lens of the catalogue covers 920 to 1040 nm" in why


def test_all_are_in_the_result(result, tmp_path):
    twice = result.scan_lens_twice
    assert LENS in f"{twice.name} {twice.same_optics}" and result.plossls is not None
    (other,) = result.other_scan_lenses_twice
    assert "SL50-2P2" in other.name
    plain = json.loads(json.dumps(result.to_plain()))
    assert plain["scan_lens_twice"]["parts"][1]["reversed"] and len(plain["plossls"]["parts"]) == 4
    assert plain["bought_twice"] == result.bought_twice == result.covered[0]
    assert "two Plossls" in result.table()
    result.save_projects(tmp_path)
    bench = Bench()
    bench.load_project(twice.project_file)
    assert [each.flipped for each in bench.elements if each.is_black_box] == [False, True]


def test_bought_lenses_onto_a_next_mirror_are_not_described_with_a_back_aperture(result):
    for design in (result.scan_lens_twice, result.other_scan_lenses_twice[0]):
        assert design.next_mirror == "plain" == design.to_plain()["next_mirror"]
        said = design.light_sentence()
        assert said.startswith("At the next mirror") and "aperture" not in said
        assert "which costs" not in said  # a mirror wider than the beam cuts nothing off
        fills = scan_relay_adapter._facts(design, checked_relay(ASKED))[0]
        assert fills.value.endswith("of the width asked for")


def test_two_bought_lenses_that_do_better_come_first(result):
    """On this small table every design is poorer: the first sentence says it, plainly."""
    best, twice = result.designs[0], result.scan_lens_twice
    assert beats_the_best(best, twice)
    said = result.bought_twice
    assert said.startswith("TWO BOUGHT SCAN LENSES DO BETTER THAN EVERY DESIGN FOUND: two LSM54")
    assert "is not known and not counted" in said
    words = scan_relay_adapter._twice_words(result)
    assert words.startswith(
        "Two pre-built scan lenses do better than every design found: two LSM54"
    )
    # The better one first: nothing in the window's summary, but a sentence for scripts
    good = replace(result, designs=[twice], scan_lens_twice=best)
    assert not beats_the_best(twice, best) and scan_relay_adapter._twice_words(good) == ""
    assert twice_sentence(twice, best).startswith("The first design is better than two bought")


def test_two_bought_lenses_that_break_a_limit_or_lose_light_are_not_called_better(result):
    """A limit on the glass that only the bought ones are over, and light lost at a rim."""
    twice, asked = result.scan_lens_twice, checked_relay(ASKED)
    gdd = twice.space_and_pulse.gdd_fs2
    tight = replace(asked, largest_gdd_fs2=0.5 * gdd)
    assert not relay_to_buy.not_kept_by_bought(twice, asked)
    assert "limits asked for" in relay_to_buy.caveats_of_twice(twice, tight)
    words = scan_relay_adapter._twice_words(replace(result, request=tight))
    assert "do better" in words and "not all that was asked is kept" in words
    none = replace(result, designs=[], by_lens_count=[], lens_count_advice="", request=tight)
    why = scan_relay_adapter._nothing("", none, reporter_of_the_window(tight)).report.why_nothing
    assert "Two pre-built scan lenses, to compare with" in why and "lenses do:" not in why

    cut = replace(twice, measures=replace(twice.measures, light_through=0.8))
    best = result.designs[0]
    assert beats_the_best(best, twice) and not beats_the_best(best, cut)
    assert scan_relay_adapter._twice_words(replace(result, scan_lens_twice=cut)) == ""
    said = twice_sentence(best, cut)
    assert "sharper but lose light" in said and "80 % of the light" in said
    assert "BETTER THAN EVERY" not in said and "can do it" not in twice_sentence(None, cut)


def test_the_makers_distance_on_both_sides_would_lose_the_beam():
    """Why both mirrors stand 2 mm further out than the maker says for one lens."""
    request, catalog = checked_relay(ASKED), only(LENS)
    (design,), _ = relay_to_buy.scan_lenses_twice(request, catalog, lambda: False)
    light, makers_mm = light_of(request), 17.8

    def wander(first_mm: float, second_mm: float) -> float:
        state = build_relay(
            catalog, design.parts, design.gaps_mm, first_mm, second_mm, light, 4.0, 1.0
        )
        return beam_wander(state, light)[1] / 4.0

    assert wander(makers_mm, makers_mm) == pytest.approx(0.23, abs=0.02)
    assert wander(makers_mm, 21.9) < 0.03
    ours_mm = design.pupil_distance_mm
    assert ours_mm == pytest.approx(19.86, abs=0.2) and wander(ours_mm, ours_mm) < 0.03


def reporter_of_the_window(request: RelayRequest | None = None):
    request = request or checked_relay(ASKED)
    return scan_relay_adapter.Reporter(
        request,
        lambda design: scan_relay_adapter._facts(design, request),
        "",
        shown_as=scan_relay_adapter._up_to_the_objective,
    )


def test_the_summary_is_short_and_what_it_leaves_out_is_said_elsewhere(result):
    report = scan_relay_adapter._report("", result, reporter_of_the_window()).report
    summary = report.summary
    assert len(summary) < 420  # three lines of a window 1040 pixels wide
    order = ["Two pre-built scan lenses do better", "Best design"]
    assert summary.startswith(order[0]) and order[1] in summary
    assert "errors in their own making not counted" in summary
    assert not any(each.part_number in summary for each in report.designs[0].parts)
    assert result.lens_count_advice.split(": ")[-1] in report.searched[0]  # the parts to take
    for design in report.everything:  # what the user must check, first
        assert design.notes[0].startswith("Check that the next mirror's housing fits")


def test_with_no_design_the_others_are_shown_all_the_same(result):
    none = replace(result, designs=[], by_lens_count=[], lens_count_advice="")
    found = scan_relay_adapter._nothing("", none, reporter_of_the_window())
    report = found.report
    assert not report.designs and report.try_instead
    assert "Two pre-built scan lenses do: two LSM54" in report.why_nothing
    assert {PLOSSLS_KEY, TWICE_KEY} <= {each.key for each in report.beside} == set(found.benches)
    # They were not judged alike when the search was ended
    ended = scan_relay_adapter._nothing(
        "", replace(none, stopped=True), reporter_of_the_window()
    ).report
    assert not ended.beside and ended.stopped and "ended the search" in ended.why_nothing


def test_the_window_has_a_row_for_each_and_no_tile(result):
    values = scan_relay_adapter.joined_form(True).starting_values()
    reporter = reporter_of_the_window()
    found = scan_relay_adapter._report(scan_relay_adapter.asked_in_words(values), result, reporter)
    beside = {each.key: each for each in found.report.beside}
    assert (beside[PLOSSLS_KEY].kind, beside[TWICE_KEY].kind) == (SIMPLE, BOUGHT)
    assert {PLOSSLS_KEY, TWICE_KEY} <= set(LIST_ONLY_KEYS)
    assert "Others bought twice: Thorlabs SL50-2P2" in beside[TWICE_KEY].notes[1]
    assert "beyond the maker's data (11.5\u00b0)" in beside[TWICE_KEY].notes[1]
    assert found.report.summary.startswith("Two pre-built scan lenses do better")
    assert {PLOSSLS_KEY, TWICE_KEY} <= set(found.benches)
    assert beside[PLOSSLS_KEY].title == "Two Plossl pairs"
    assert beside[TWICE_KEY].title == "Two pre-built scan lenses"


def test_at_another_magnification_no_scan_lens_is_bought_twice():
    found = relay_search.find_scan_relays(
        replace(FIVE_TIMES, designs=1), small_relay_catalog(), stop=None
    )
    assert found.scan_lens_twice is None and not found.other_scan_lenses_twice
    assert found.bought_twice == found.symmetry == "" and found.symmetric is None
    assert found.plossls is not None
