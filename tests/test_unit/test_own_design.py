"""Designs of the user's own beside those a search found (#609). The main check: a design that the search
found, added as one's own, gets the search's own figures; and what is said of one that differs."""

import copy
import functools
import math
from dataclasses import replace

import pytest

from raycrafter import Bench
from raycrafter.core import (
    collection_adapter,
    collection_results,
    collimator_adapter,
    expander_adapter,
    imaging_adapter,
    lens_search,
    lens_swap_adapter,
    scan_lens_adapter,
    scan_relay_adapter,
    tube_lens_adapter,
    tube_lens_search,
)
from raycrafter.core.collection_scene import FREE_PLACES, LensSlot
from raycrafter.core.design_fingerprint import design_fingerprint
from raycrafter.core.examples import EXAMPLES
from raycrafter.core.expander_request import checked_expander
from raycrafter.core.expander_search import find_beam_expanders
from raycrafter.core.found_on_bench import put_on_bench
from raycrafter.core.imaging_search import find_imaging_lenses
from raycrafter.core.lens_swap import find_better_lenses
from raycrafter.core.own_design import own_lenses
from raycrafter.core.own_design_adapter import judge
from raycrafter.core.own_design_collected import _in_light_of
from raycrafter.core.own_design_judged import expander_judged, scan_lens_judged
from raycrafter.core.relay_search import find_scan_relays
from raycrafter.core.scan_lens_request import checked_scan
from raycrafter.core.scan_lens_search import find_scan_lenses
from raycrafter.core.search_forms import (
    BETTER_LENS,
    EXPANDER,
    FREE_SPACE,
    MIRROR_RELAY,
    ONTO_DETECTOR,
    PULSE,
    SCAN_AND_TUBE,
    SCAN_LENS,
    TUBE_LENS,
)
from raycrafter.core.search_report import (
    OWN,
    SearchReport,
    drawing_of,
    report_from_plain,
    report_to_plain,
)
from raycrafter.core.source_forms import COLLIMATOR, IMAGING
from raycrafter.core.state import PlacedMirror
from raycrafter.core.tube_lens_search import find_tube_lenses
from tests.small_expander_table import small_expander_catalog
from tests.small_lens_table import small_catalog
from tests.small_relay_table import small_relay_catalog
from tests.small_scan_lens_table import small_scan_catalog
from tests.test_unit.test_lens_swap_adapter import expander, small_table

ONE_COLOUR = {"from_nm": 980.0, "to_nm": 980.0}
BUILDS = 10
SEARCHES = {
    TUBE_LENS: (tube_lens_adapter, "find_tube_lenses", find_tube_lenses, small_catalog),
    SCAN_LENS: (scan_lens_adapter, "find_scan_lenses", find_scan_lenses, small_scan_catalog),
    EXPANDER: (
        expander_adapter,
        "find_beam_expanders",
        find_beam_expanders,
        small_expander_catalog,
    ),
    SCAN_AND_TUBE: (scan_relay_adapter, "find_scan_relays", find_scan_relays, small_relay_catalog),
    MIRROR_RELAY: (scan_relay_adapter, "find_scan_relays", find_scan_relays, small_relay_catalog),
    COLLIMATOR: (collimator_adapter, "find_tube_lenses", find_tube_lenses, small_catalog),
    IMAGING: (imaging_adapter, "find_imaging_lenses", find_imaging_lenses, small_catalog),
}


def values_of(search: str) -> dict:
    adapter = SEARCHES[search][0]
    if search == MIRROR_RELAY:
        start = adapter.joined_form(to_mirror=True).starting_values()
    else:
        start = adapter.joined_form().starting_values()
    asked = {
        TUBE_LENS: {
            "focal_mm": 200.0,
            "beam_mm": 20.0,
            "angle_deg": 3.0,
            "to_lens_mm": 150.0,
            "to_lens_how": "exactly",
            "angle_how": "angle",
        },
        SCAN_LENS: {"to_lens_mm": 18.0},
        EXPANDER: {"in_mm": 4.0, "out_mm": 12.0, FREE_SPACE: True, "free_mm": 20.0, PULSE: True},
        SCAN_AND_TUBE: {"most_lenses": 4},
        MIRROR_RELAY: {"most_lenses": 4},
        COLLIMATOR: {"aperture": 0.05, "beam_mm": 20.0, "longest": 300.0},
        IMAGING: {"magnification": 1.0, "longest": 1100.0},
    }[search]
    return {**start, **ONE_COLOUR, **asked}


@pytest.fixture(scope="module", params=list(SEARCHES))
def searched(request):
    """A search with few lenses and builds: (its key, the values, the result)."""
    search = request.param
    adapter, name, find, catalog = SEARCHES[search]
    with pytest.MonkeyPatch.context() as patch:
        table = catalog()
        patch.setattr(adapter, name, lambda asked, _all, *others: find(asked, table, *others))
        if search == TUBE_LENS:
            patch.setitem(lens_search.REFINED, 3, 200)
        of_values = adapter.request_of
        patch.setattr(
            adapter,
            "request_of",
            lambda values: replace(of_values(values), designs=1, as_built_builds=BUILDS),
        )
        values = values_of(search)
        result = adapter.run(values, lambda _news: None, lambda: False)
        assert result.report.designs, result.report.why_nothing
        yield search, values, result


def as_shown(part) -> tuple:
    gap = None if part.gap_after_mm is None else round(part.gap_after_mm, 2)
    return part.part_number, part.maker, part.turned, part.what, part.coating, gap


def figures(design) -> tuple:
    """What the window shows of a design, but for what it is and what is said of it."""
    return (design.value, design.low, design.high, *(each for _where, each in design.places))


def test_a_design_found_gets_the_same_figures_as_ones_own(searched):
    search, values, result = searched
    found = result.report.designs[0]
    for bench in (
        result.benches[found.key],
        *(v.state for v in result.on_bench.get(found.key, [])),
    ):
        before = design_fingerprint(bench)
        own = judge(search, values, copy.deepcopy(bench))
        assert design_fingerprint(bench) == before
        assert own.design.kind == OWN
        # The bench with a mirror has the lenses up to a millimetre from where they were judged
        off = 2e-3 if bench is result.benches[found.key] else 8e-3
        if search == MIRROR_RELAY:
            # On the bench its halves are moved until the light is parallel over the whole scan: 1.7 mm
            # with this curved focal plane (#646), which makes it another relay, a little better
            off = 2e-2
        assert figures(own.design) == pytest.approx(figures(found), abs=off)
        if bench is result.benches[found.key]:
            assert list(map(as_shown, own.design.parts)) == list(map(as_shown, found.parts))
            shown = {fact.name: fact.value for fact in found.facts}
            assert {fact.name: fact.value for fact in own.design.facts} == shown
        assert not [note for note in own.design.notes if "asked for" in note]


def test_a_collecting_design_found_gets_the_same_light_as_ones_own():
    few = LensSlot(focal_length_range_mm=(15.0, 21.0), diameter_range_mm=(24.0, 25.6))
    asked = collection_adapter.scene_of

    def small_scene(values, source=None):
        scene = asked(values, source)
        parts = tuple(few if isinstance(part, LensSlot) else part for part in scene.parts)
        return replace(scene, parts=parts)

    start = collection_adapter.joined_form().starting_values()
    values = {**start, "edmund": False, "most_lenses": 2}
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(collection_adapter, "scene_of", small_scene)
        patch.setattr(collection_results, "TUNING_RAYS", 512)
        patch.setattr(collection_results, "LEADER_STARTS", 4)
        patch.setattr(collection_results, "LEADER_REFINED", 1)
        result = collection_adapter.run(values, lambda _news: None, lambda: False)
    found = result.report.designs[0]
    bench = result.benches[found.key]
    own = judge(ONTO_DETECTOR, values, bench)
    # Per cent. The bench is traced as it stands, a design found by the search's own fast code
    assert figures(own.design) == pytest.approx(figures(found), abs=0.05)
    assert own.design.in_builds == pytest.approx(found.in_builds, abs=0.1)
    assert {f.name for f in own.design.facts} == {f.name for f in found.facts}
    assert set(own.design.notes) <= set(found.notes)

    without = copy.deepcopy(bench)
    without.detector = None
    without.image_z += 30.0
    set_anew = judge(ONTO_DETECTOR, values, without)
    assert found.value - 0.1 <= set_anew.design.value <= found.value + 2.0  # a finer place
    assert "no detector on its bench" in set_anew.design.notes[0]

    for where in FREE_PLACES:
        too_much = {**values, FREE_SPACE: True, "free_mm": 90.0, "free_where": where}
        notes = judge(ONTO_DETECTOR, too_much, bench).design.notes
        assert [note for note in notes if "where 90 mm were to stay free" in note], where

    beam = Bench(empty=True)
    beam.add_lens("AC254-050-A")
    with pytest.raises(ValueError, match="Where its light starts"):
        judge(ONTO_DETECTOR, values, beam.state())


def test_a_design_with_another_lens_is_measured_as_those_of_the_better_lens_search():
    bench = expander()
    few = functools.partial(find_better_lenses, table=small_table())
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(lens_swap_adapter, "find_better_lenses", few)
        values = lens_swap_adapter.joined_form(bench, 1).starting_values()
        result = lens_swap_adapter.run(values, lambda _news: None, lambda: False, bench)
    found = result.report.designs[0]
    own = judge(BETTER_LENS, values, result.benches[found.key], bench)
    assert own.design.value <= found.value * 1.002
    assert own.design.value == pytest.approx(found.value, rel=0.02)
    assert own.design.swapped is None
    with pytest.raises(ValueError, match="not known"):
        judge(BETTER_LENS, values, bench)


# ------------------------------------------------------------------ what differs, and what cannot


def tube_bench(part: str = "ACT508-200-B", first_mm: float = 150.0) -> Bench:
    bench = Bench(empty=True)
    bench.add_lens(part, front_z_mm=first_mm)
    return bench


def judged_quickly(bench: Bench, **changes):
    """Without builds, which these checks do not need."""
    values = {**values_of(TUBE_LENS), **changes}
    return judge(TUBE_LENS, values, bench.state(), in_practice=False).design


def test_what_stands_around_the_lenses_changes_nothing():
    plain = judged_quickly(tube_bench())
    dressed = tube_bench()
    dressed.set_field(0, diameter_mm=5.0, wavelength_nm=633.0)
    dressed.add_aperture(10.0)
    dressed.set_detector(shape="round", diameter_mm=5.0)
    dressed.set_image_z(dressed.state().elements[-1].back_z + 20.0)
    assert figures(judged_quickly(dressed)) == pytest.approx(figures(plain), abs=1e-6)


def test_a_design_that_misses_what_was_asked_is_judged_and_says_so():
    notes = " ".join(judged_quickly(tube_bench("ACT508-250-B")).notes)
    assert "Its focal length is 25" in notes and "not the 200 mm asked for" in notes
    assert "The objective is not on its bench: it is taken to stand 150 mm" in notes
    notes = " ".join(judged_quickly(tube_bench(), longest=100.0).notes)
    assert "more than the 100 mm asked for" in notes
    small = " ".join(judged_quickly(tube_bench("AC254-200-B")).notes)
    assert "of the light gets through" in small


def test_what_cannot_be_judged_says_why():
    with pytest.raises(ValueError, match="no lens"):
        window = Bench(empty=True)
        window.add_paraxial_lens(100.0)
        judged_quickly(window)
    with pytest.raises(ValueError, match="does not come to a focus"):
        judged_quickly(tube_bench("LC1715-B"))
    with pytest.raises(ValueError, match="two lenses or more"):
        judge(EXPANDER, values_of(EXPANDER), tube_bench().state(), in_practice=False)


def test_the_stop_and_the_ends_of_a_bench():
    bench = tube_bench()
    assert own_lenses(bench.state()).mirror_mm is None  # a beam along the axis says nothing of it
    bench.add_field(angle_deg=2.0)
    assert own_lenses(bench.state()).mirror_mm is None  # nor do beams that start on the lens
    bench.lock_source_gap(False)
    bench.set_source_gap(150.0)
    assert own_lenses(bench.state()).mirror_mm == pytest.approx(150.0)
    assert own_lenses(bench.state()).onward_mm is None


def test_an_expander_that_is_far_from_parallel_is_set_and_says_so():
    bench = expander()
    values = {**values_of(EXPANDER), FREE_SPACE: False, PULSE: False, "longest": 300.0}
    good = judge(EXPANDER, values, bench, in_practice=False).design
    far = copy.deepcopy(bench)
    far.elements[1].z += 40.0
    far.image_z += 40.0
    again = judge(EXPANDER, values, far, in_practice=False).design
    assert again.value == pytest.approx(good.value, abs=1e-3)
    assert any("so the light leaves parallel" in note for note in again.notes)


def test_ones_own_designs_go_through_plain_data_and_old_reports_have_none():
    design = replace(judged_quickly(tube_bench()), key="own 1")
    report = SearchReport("", None, (), own=(design,))
    plain = report_to_plain(report)
    assert report_from_plain(plain).find("own 1").parts == design.parts
    del plain["own"]
    assert report_from_plain(plain).own == ()


# --------------------------------------------------------- what the review of #609 found


def new_bench() -> Bench:
    bench = Bench(empty=True)
    bench.lock_source_gap(False)
    return bench


def with_fold(bench: Bench) -> Bench:
    bench.add_mirror(bench.elements[-1].back_z_mm + 40.0)
    return bench


def test_a_fold_mirror_behind_the_lenses_is_not_the_objective():
    bench = Bench(empty=True)
    bench.add_lens("AC508-100-B")
    bench.add_lens("ACT508-200-B", front_z_mm=400.0)
    assert own_lenses(with_fold(bench).state()).onward_mm is None
    behind = bench.elements[-1].front_z_mm + 100.0
    bench.add_paraxial_lens(20.0, front_z_mm=behind)
    own = own_lenses(bench.state())
    assert own.onward_mm == pytest.approx(behind - bench.elements[1].back_z_mm)


def test_a_scan_mirror_has_room_wherever_the_lenses_stand_on_their_bench():
    bench = new_bench()
    bench.set_source_z(0.0)
    bench.add_lens("ACT508-200-B", front_z_mm=30.0)
    request = checked_scan(scan_lens_adapter.request_of(values_of(SCAN_LENS)))
    design = scan_lens_judged(own_lenses(bench.state()), request)
    put_on_bench(design, tube_lens_search._light(request), "CRS 8 kHz")
    assert not [note for note in design.notes if "not shown on the bench" in note]
    assert any(
        isinstance(each, PlacedMirror) and each.scan is not None
        for version in design.on_bench
        for each in version.state.elements
    )


def test_light_that_leaves_parallel_comes_to_no_focus():
    bench = Bench(empty=True)
    bench.add_lens("AC254-050-B")
    bench.add_lens("AC254-150-B", front_z_mm=100.0 + 195.0)
    bench.optimise_gap(0, goal="collimate")
    with pytest.raises(ValueError, match="does not come to a focus"):
        judged_quickly(bench)


def expander_of(*with_windows: str, apart_mm: float = 195.0, beam_nm: float = 980.0):
    """Two lenses that widen a beam 3 times, with windows at the places named, judged."""
    bench = Bench(empty=True)
    if "front" in with_windows:
        bench.add_window(front_z_mm=60.0)
    bench.add_lens("AC254-050-B", front_z_mm=100.0)
    bench.add_lens("AC254-150-B", front_z_mm=100.0 + apart_mm)
    if "behind" in with_windows:
        bench.add_window()
    values = {**values_of(EXPANDER), "ratio": 3.0, "from_nm": beam_nm, "to_nm": beam_nm}
    return expander_judged(
        own_lenses(bench.state()), checked_expander(expander_adapter.request_of(values))
    )


def test_windows_are_no_lenses_of_an_expander():
    plain, plain_spacing = expander_of()
    design, spacing = expander_of("front", "behind", apart_mm=250.0)
    assert spacing.gap == plain_spacing.gap + 1 == 1
    assert design.gaps_mm[1] == pytest.approx(plain.gaps_mm[0], abs=0.5)
    # Where the light starts sets where so aberrated a wavefront is looked at, which counts a little
    assert min(design.expander.strehl) == pytest.approx(min(plain.expander.strehl), abs=0.03)
    assert design.expander.inner_focus.behind_lens == 1
    assert math.isfinite(design.expander.inner_focus.airy_radius_um)
    assert len(design.expander.decentre_error_mm) == 2
    facts = expander_adapter._facts(design)
    assert any("the gap behind AC254-050-B alone" in fact.detail for fact in facts)

    one = Bench(empty=True)
    one.add_lens("AC254-050-B")
    one.add_window()
    request = checked_expander(expander_adapter.request_of(values_of(EXPANDER)))
    with pytest.raises(ValueError, match="two lenses or more"):
        expander_judged(own_lenses(one.state()), request)


def test_what_is_left_out_around_the_lenses_is_said():
    bench = tube_bench()
    bench.add_mirror(bench.elements[-1].back_z_mm + 50.0, radius_mm=-500.0)
    assert any("curved mirror" in note for note in own_lenses(bench.state()).notes)

    bench = tube_bench()
    bench.add_paraxial_lens(50.0)
    assert any("ideal lens behind" in note for note in judged_quickly(bench).notes)


def test_a_real_lens_marked_as_the_back_aperture_is_one_of_the_design():
    bench = tube_bench()
    bench.set_back_aperture(0)
    assert len(own_lenses(bench.state()).lenses) == 1


def test_light_that_goes_into_an_objective_has_its_design_in_front_of_it():
    bench = tube_bench()
    number = len(bench.elements)
    bench.add_paraxial_lens(20.0)
    bench.set_back_aperture(number)
    bench.add_lens("AC254-050-B")
    own = own_lenses(bench.state())
    assert own.name == "ACT508-200-B"
    assert any("other side of the objective" in note for note in own.notes)


def test_a_bench_folded_out_of_the_page_is_drawn_flat():
    state = EXAMPLES["4f relay between two galvos"]()
    drawing = drawing_of(state)
    assert drawing.in_side_plane and drawing.rays


def test_a_swapped_design_near_the_start_of_the_axis_keeps_its_source_on_it():
    bench, start = new_bench(), new_bench()
    bench.set_source_z(0.0)
    bench.add_lens("AC254-050-B", front_z_mm=30.0)
    start.set_source_z(0.0)
    start.add_lens("AC254-050-B", front_z_mm=70.0)
    own = _in_light_of(bench.state(), start.state())
    assert own.source_z == pytest.approx(0.0)
    assert own.elements[0].z == pytest.approx(70.0)


def test_an_expander_may_set_its_third_gap():
    bench = Bench(empty=True)
    bench.add_window(front_z_mm=60.0)
    bench.add_window(front_z_mm=80.0)
    bench.add_lens("AC254-050-B", front_z_mm=110.0)
    bench.add_lens("AC254-150-B", front_z_mm=305.0)
    design = judge(EXPANDER, {**values_of(EXPANDER), **ONE_COLOUR}, bench.state(), None, False)
    assert any("the gap behind AC254-050-B alone" in fact.detail for fact in design.design.facts)


def test_a_bought_expander_that_is_not_made_for_a_new_benchs_wavelength_is_judged():
    """The focus inside it is looked for on a bench of its own, which starts at 555 nm: a B part
    refused that."""
    bench = Bench(empty=True)
    bench.set_field(0, diameter_mm=2.0, wavelength_nm=780.0)
    bench.add_instrument("beam_expander", 30.0, part="GBE05-B")
    values = {**values_of(EXPANDER), FREE_SPACE: False, PULSE: False}
    values |= {"in_mm": 2.0, "out_mm": 10.0, "from_nm": 780.0, "to_nm": 780.0}
    design = judge(EXPANDER, values, bench.state(), None, False).design
    assert design.lens_count == 1  # one part (#639)
