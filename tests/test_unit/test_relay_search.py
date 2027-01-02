"""The search for a scan lens and a tube lens together (#593), on a small table of lenses: that
errors add, the fast numbers against RayCrafter's own, what it returns and what it refuses."""

import json
from collections import Counter
from dataclasses import replace

import numpy as np
import pytest

from raycrafter import Bench
from raycrafter.core import relay_search, relay_to_buy
from raycrafter.core.adjustments import relay_advice
from raycrafter.core.found_on_bench import LENS_BEHIND_MIRROR
from raycrafter.core.lens_shapes import LensShapeTable
from raycrafter.core.relay_combinations import (
    as_relays,
    joined_groups,
    judged,
    pairs,
)
from raycrafter.core.relay_lists import RelayCoverage, focal_grid
from raycrafter.core.relay_measures import (
    build_relay,
    measure_relay,
    share_inside,
    spacing_per_focus,
)
from raycrafter.core.relay_request import RelayRequest, checked_relay, light_of, objective_sentences
from raycrafter.core.relay_result import BETWEEN_PARTS, gain_sentence, no_relay
from raycrafter.core.relay_search import find_scan_relays, lens_counts_of
from raycrafter.core.searched_design import AsBuilt, PlacedPart
from raycrafter.lenscatalog import whitebox
from tests.small_relay_table import small_relay_catalog

ASKED = RelayRequest(
    flat_field=True,  # a focus for each angle: test_search_own_focus
    back_aperture_mm=20.0,
    scan_focal_mm=(50.0, 50.0),
    fewest_lenses=4,
    most_lenses=5,
    designs=2,
    as_built=False,
)


@pytest.fixture(scope="module")
def result():
    return find_scan_relays(ASKED, small_relay_catalog())


@pytest.fixture(scope="module")
def task_and_lenses():
    request = checked_relay(ASKED)
    lenses = relay_search._lenses_for(request, LensShapeTable(small_relay_catalog()))
    return relay_search._task(request, lenses), lenses


def test_what_is_asked_is_filled_in():
    request = checked_relay(RelayRequest(objective_focal_mm=12.5, objective_na=0.8))
    assert request.back_aperture_mm == pytest.approx(20.0)
    assert request.magnification == pytest.approx(5.0) and request.field_deg == pytest.approx(13.0)
    assert request.scan_focal_mm == pytest.approx((40.0, 50.0))
    assert request.tube_focal_mm == pytest.approx((200.0, 250.0))
    assert request.angle_at_objective_deg == pytest.approx(2.64, abs=0.01)
    # The magnification fixes the beam where that is not given, and the tube lens's range the scan's
    request = checked_relay(
        RelayRequest(back_aperture_mm=15.0, magnification=3.0, tube_focal_mm=(150.0, 180.0))
    )
    assert request.beam_diameter_mm == pytest.approx(5.0)
    assert request.scan_focal_mm == pytest.approx((50.0, 60.0))
    # Filled in again it stays the same
    assert checked_relay(request) == request


@pytest.mark.parametrize(
    ("changed", "why"),
    [
        ({"back_aperture_mm": None}, "back aperture"),
        ({"back_aperture_mm": 3.0}, "narrower"),
        ({"scanner": None}, "scan angle"),
        ({"scanner": "none such"}, "No scanner"),
        ({"objective_angle_deg": 2.0}, "scan by at most 9.9 deg"),
        ({"most_lenses": 7}, "from 3 to 6"),
        ({"scan_focal_mm": (60.0, 50.0)}, "more than the greatest"),
        ({"tube_focal_mm": (100.0, 120.0)}, "outside the range"),
        ({"leave_out": ("no-such-part",)}, "Not in the catalogue"),
    ],
)
def test_what_makes_no_sense_is_refused(changed, why):
    with pytest.raises(ValueError, match=why):
        find_scan_relays(replace(ASKED, **changed), small_relay_catalog())


def test_the_focal_lengths_gone_through():
    assert focal_grid(50.0, 50.0) == [50.0]
    grid = focal_grid(40.0, 50.0)
    assert grid[0] == pytest.approx(40.0) and grid[-1] == pytest.approx(50.0)
    assert len(focal_grid(20.0, 200.0)) == 4


def test_errors_of_scan_lens_and_tube_lens_add(task_and_lenses):
    """The merit of a relay from the two parts traced apart is that of the whole."""
    task, _ = task_and_lenses
    task = replace(task, mounting_loss_weight=0.0, wander_limit=1.0)
    pool = np.arange(len(task.lenses))
    focal_mm, shift_mm = 50.0, 0.0
    scan = judged(task, pairs(task, pool, False, focal_mm), False, shift_mm)
    tube = judged(task, pairs(task, pool, True, focal_mm), True, shift_mm)
    first, second, added = joined_groups(task, scan, tube, shift_mm, 60)
    assert len(added) > 20 and (np.diff(added) >= 0).all()
    whole = as_relays(task, scan, tube, (first, second), shift_mm, focal_mm)
    # The added merit is a mean over the field, the relay's leans to its worst point
    mean_square = np.square(
        task.trace_at(whole.combination, whole.gaps_mm, whole.mirror_mm)[0].rms_waves
    )
    traced = np.sqrt(mean_square.mean(axis=(1, 2)))
    known = whole.merit < 10.0
    assert np.median(np.abs(added[known] / traced[known] - 1.0)) < 0.15
    # Neither part alone says as much
    alone = np.sqrt(np.square(scan.waves[first]).sum(axis=1))
    assert (
        np.corrcoef(added[known], traced[known])[0, 1]
        > np.corrcoef(alone[known], traced[known])[0, 1]
    )


def test_designs_keep_what_is_asked(result):
    # Two were asked for, and up to two more are best with all wavelengths in one focus
    assert 1 <= len(result.designs) <= 2 + relay_search.TOGETHER_LISTED
    for design in result.designs:
        relay, measures = design.relay, design.measures
        assert relay.magnification == pytest.approx(5.0, rel=0.02)
        assert relay.fills == pytest.approx(1.0, abs=0.02)
        assert 50.0 * 0.99 <= relay.scan_focal_length_mm <= 50.0 * 1.01
        assert relay.tube_focal_length_mm / relay.scan_focal_length_mm == pytest.approx(
            5.0, rel=0.011
        )
        assert 100.0 * relay.wander_share <= 3.2
        assert design.space_and_pulse.free_behind_mm >= 50.0 - 0.01
        assert design.space_and_pulse.free_before_mm >= 18.0 - 0.01
        assert measures.light_through == pytest.approx(1.0) and not measures.warnings
        assert relay.relay_length_mm <= result.request.longest_mm + 0.1
        assert relay.objective_angle_deg == pytest.approx(2.64, abs=0.05)
        assert 4 <= design.lens_count <= 5 and design.name.count(BETWEEN_PARTS) == 1
    assert min(result.designs[0].measures.strehl) > 0.6


def _combination_of(design, task, lenses):
    """The search's numbers of a design's lenses."""
    index = {
        (lenses.parts[shape].part_number, bool(way)): number
        for number, (shape, way) in enumerate(
            zip(task.lenses.shape_index, task.lenses.reversed, strict=True)
        )
    }
    return np.array([[index[part.part_number, part.reversed] for part in design.parts]])


def test_the_fast_numbers_are_raycrafters_own(task_and_lenses, result):
    """RMS errors by the search's own rays against RayCrafter's PSF, for the first design."""
    task, lenses = task_and_lenses
    design = result.designs[0]
    combination = _combination_of(design, task, lenses)
    traced, objective_mm, wander, _ = task.trace_at(
        combination, np.array([design.gaps_mm]), np.array([design.pupil_distance_mm])
    )
    fast = traced.rms_waves[0].max()
    assert fast == pytest.approx(max(design.measures.rms_wavefront_waves), abs=0.012)
    assert objective_mm[0] == pytest.approx(design.objective_distance_mm, abs=1e-6)
    assert wander[0] == pytest.approx(design.relay.wander_share, abs=0.003)


def test_the_search_sees_the_bow_that_raycrafter_measures(task_and_lenses, result):
    """A limit just above the bow of a design costs it nothing, one of half costs it a wave (#646)."""
    task, lenses = task_and_lenses
    design = result.designs[0]
    combination = _combination_of(design, task, lenses)
    where = (combination, np.array([design.gaps_mm]), np.array([design.pupil_distance_mm]))
    bow = design.relay.bow_per_mm

    def merit(limit):
        return float(replace(task, largest_bow_per_mm=limit).trace_at(*where)[3][0])

    assert merit(1.05 * bow) == pytest.approx(merit(np.inf), abs=2e-3)
    assert merit(0.5 * bow) - merit(np.inf) == pytest.approx(1.0, rel=0.1)


@pytest.mark.parametrize(("beam_mm", "fills"), [(2.0, 0.5), (5.2, 1.3)])
def test_a_beam_that_does_not_fit_the_back_aperture(result, beam_mm, fills):
    """The limit on wander is a share of the back aperture and not of the beam, and a beam that
    overfills the aperture is not lost at the ideal lens that stands for the objective."""
    request = checked_relay(replace(ASKED, magnification=5.0, beam_diameter_mm=beam_mm))
    lenses = relay_search._lenses_for(request, LensShapeTable(small_relay_catalog()))
    task = relay_search._task(request, lenses)
    found = result.designs[0]
    _, _, wander, _ = task.trace_at(
        _combination_of(found, task, lenses),
        np.array([found.gaps_mm]),
        np.array([found.pupil_distance_mm]),
    )
    light = light_of(request)
    state = build_relay(
        small_relay_catalog(),
        found.parts,
        found.gaps_mm,
        found.pupil_distance_mm,
        found.objective_distance_mm,
        light,
        request.back_aperture_mm,
        request.magnification,
    )
    focal_lengths_mm = found.relay.scan_focal_length_mm, found.relay.tube_focal_length_mm
    measures, relay = measure_relay(
        state, light, small_relay_catalog(), request.back_aperture_mm, focal_lengths_mm
    )
    assert relay.fills == pytest.approx(fills, rel=0.02)
    assert wander[0] == pytest.approx(relay.wander_share, abs=0.003) and wander[0] > 0.01
    assert measures.light_through == pytest.approx(1.0)


def test_a_design_on_the_limit_of_wander_says_so(result):
    relay = result.designs[0].relay
    for share, said in ((0.029, True), (0.02, False), (0.05, False)):
        notes = relay_search.on_the_wander_limit(replace(relay, wander_share=share), ASKED)
        assert bool(notes) == said
        assert not said or "about as far as the limit of 3 %" in notes[0]


def test_together_is_no_worse_than_apart_and_says_what_it_gains(result):
    assert result.apart is not None and result.apart.kind == "found apart"
    assert min(result.designs[0].measures.strehl) >= min(result.apart.measures.strehl) - 0.02
    assert result.gain and result.gain in result.covered and result.gain in result.table()


def test_pairs_to_buy_are_set_up_for_parallel_light(result):
    pair = result.bought_lens
    assert pair.name == "Thorlabs SL50-2P2 / Thorlabs TL200-2P2"
    assert pair.relay.magnification == pytest.approx(4.0, rel=0.03)
    assert min(pair.measures.strehl) > 0.6
    assert any("fills" in note for note in pair.notes)
    # One whose mirror stands nearer than the scanner's room says so where it is compared
    (other,) = result.others_to_buy
    assert other.name.startswith("Thorlabs LSM54") and other.pupil_distance_mm < 18.0
    assert any("nearer than the 18 mm of room" in note for note in other.notes)
    (sentence,) = [each for each in result.covered if "the bought Thorlabs LSM54" in each]
    assert "nearer than the 18 mm of room" in sentence
    # The mirror is imaged on the back aperture, so the beam stays there
    for each in (pair, *result.others_to_buy):
        assert each.relay.wander_share < 0.05
        *_, tube, objective = each.state.elements
        assert objective.z - tube.back_z == pytest.approx(each.objective_distance_mm, abs=1e-6)


def test_a_pair_to_buy_says_that_its_beam_moves_more_than_asked():
    request, catalog = checked_relay(ASKED), small_relay_catalog()
    lenses = [catalog.find(name) for name in ("Thorlabs SL50-2P2", "Thorlabs TL200-2P2")]
    strict = replace(request, wander_limit_percent=0.02)
    for asked, times in ((request, 0), (strict, 1)):
        notes = relay_to_buy._pair_to_buy(*lenses, asked, catalog).notes
        assert sum("over the scan, more than the" in note for note in notes) == times


def test_a_pair_that_needs_no_new_distance_still_has_its_objective_moved():
    """The bench is built with the objective a focal length behind; it must not stay there."""
    request, catalog = checked_relay(ASKED), small_relay_catalog()
    parts = [
        PlacedPart(whitebox.VENDOR_NAME, name)
        for name in ("Thorlabs SL50-2P2", "Thorlabs TL200-2P2")
    ]
    _, gap_mm, first_mm = relay_to_buy._collimated(
        catalog, parts, 250.0, 38.0, request, 50.0, 200.0
    )
    state, again_mm, second_mm = relay_to_buy._collimated(
        catalog, parts, gap_mm, 38.0, request, 50.0, 200.0
    )
    assert again_mm == pytest.approx(gap_mm, abs=0.05)
    assert second_mm == pytest.approx(first_mm, abs=0.2) and abs(second_mm - 200.0) > 5.0
    assert state.elements[-1].z - state.elements[-2].back_z == pytest.approx(second_mm, abs=1e-6)


def test_what_to_adjust_counts_in_the_distance_between_the_two_lenses(result):
    """The focus of a relay is that distance: its errors ask for some mm of it, of which the image
    plane behind the ideal lens moves less."""
    design = result.designs[0]
    per_focus = spacing_per_focus(design.state, design.relay.tube_focal_length_mm)
    assert per_focus == pytest.approx((250.0 / 200.0) ** 2, rel=0.02)
    advice = relay_advice(design.state, [980.0], design.scan_count - 1, per_focus, builds=60)
    assert "between scan lens and tube lens" in advice.focus_what
    assert 0.3 < advice.focus_travel_mm <= 10.0  # rounded up: 5, then 10
    # The ideal lens stands for the objective: it has no errors and is no lens to centre
    assert all(needed.number <= design.lens_count for needed in advice.needed)


def test_a_design_opens_as_an_ordinary_one(result, tmp_path):
    bench = Bench(empty=True)
    best = result.designs[0]
    opened = bench.open_found_design(best)
    assert len(opened["elements"]) == best.lens_count + 2  # and the scanner and the objective
    assert len(opened["fields"]) == 5
    assert len(best.state.elements) == best.lens_count + 1  # as judged: with the slow ideal lens
    assert [round(field.angle_deg, 3) for field in best.on_bench[1].state.fields[::3]] == [
        0,
        6.5,
        13,
    ]
    json.dumps(result.to_plain(), allow_nan=False)
    saved = result.save_projects(tmp_path)
    assert len(saved) == len(result.designs) + len(list(result.compared()))


def test_a_search_can_be_stopped():
    asked = []

    def stop() -> bool:
        asked.append(1)
        return len(asked) > 40

    stopped = find_scan_relays(ASKED, small_relay_catalog(), stop=stop)
    assert stopped.stopped and any(
        "STOPPED" in text or "stopped" in text for text in stopped.covered
    )


def test_a_limit_on_pulse_stretching_is_kept():
    limited = find_scan_relays(
        replace(ASKED, largest_gdd_fs2=3000.0, most_lenses=4), small_relay_catalog()
    )
    assert limited.designs
    assert all(abs(each.space_and_pulse.gdd_fs2) <= 3000.0 for each in limited.designs)
    # Where it leaves nothing, it is named
    said = no_relay(limited.request, RelayCoverage(), Counter(), False)
    assert said.startswith("NO DESIGN") and "PULSE STRETCHING (3,000 fs^2)" in said


def test_the_gain_is_said_plainly(result):
    def as_built(design, median):
        built = AsBuilt(median, 0.01, median - 0.1, median + 0.1, 0.5, 0.9, 40, [980.0], False)
        return replace(design, measures=replace(design.measures, as_built=built))

    best = as_built(result.designs[0], 0.70)
    assert "GAINS NOTHING" in gain_sentence(best, as_built(result.apart, 0.69))
    assert "gains little (at most about 0.04)" in gain_sentence(best, as_built(result.apart, 0.66))
    assert "gains at most about 0.20" in gain_sentence(best, as_built(result.apart, 0.50))
    assert "NOTHING BETTER" in gain_sentence(best, as_built(result.apart, 0.80))
    assert "not known" in gain_sentence(best, None)
    # It promises no more than was compared, and says if the other is held to less
    assert "makes the gain smaller" in gain_sentence(best, as_built(result.apart, 0.50))
    wandering = replace(result.apart, relay=replace(result.apart.relay, wander_share=0.041))
    limits = relay_search._not_kept(wandering, result.request)
    assert "4.1 % of the back aperture over the scan, more than the 3 %" in limits
    assert limits in gain_sentence(best, as_built(wandering, 0.80), None, limits)


def test_light_inside_the_aperture():
    assert share_inside(20.0, 20.0, 0.0) == pytest.approx(1.0)
    assert share_inside(20.0, 10.0, 5.0) == pytest.approx(1.0)
    assert share_inside(20.0, 20.0, 20.0) == pytest.approx(0.0)
    assert share_inside(20.0, 20.0, 0.6) == pytest.approx(
        1.0 - 4.0 * 0.6 / (np.pi * 20.0), abs=1e-3
    )


def test_the_numbers_of_lenses():
    request = replace(ASKED, fewest_lenses=3, most_lenses=6)
    assert lens_counts_of(request) == [(2, 1), (2, 2), (2, 3), (3, 1), (3, 2), (3, 3)]


def test_a_next_mirror_is_asked_for_by_the_beam_on_it():
    filled = checked_relay(RelayRequest(back_aperture_mm=5.0, next_mirror="GVS001"))
    assert filled.magnification == 1.25 and filled.free_space_mm == 18.0
    # Longer focal lengths than in front of an objective, unless there is no room for them
    assert filled.scan_focal_mm == (60.0, 100.0)
    short = checked_relay(RelayRequest(back_aperture_mm=4.0, next_mirror="plain", longest_mm=200))
    assert short.scan_focal_mm == pytest.approx((33.0, 55.0))
    assert "objective" not in " ".join(objective_sentences(filled)).lower()
    for changed, why in (
        ({"objective_na": 0.8}, "not both"),
        ({"back_aperture_mm": None}, "width of the beam"),
        ({"next_mirror": "no such"}, "no such"),
    ):
        with pytest.raises(ValueError, match=why):
            checked_relay(
                replace(RelayRequest(back_aperture_mm=5.0, next_mirror="plain"), **changed)
            )


def test_a_relay_onto_a_next_mirror_has_no_objective(tmp_path):
    asked = replace(ASKED, next_mirror="plain", most_lenses=4, designs=1)
    found = find_scan_relays(asked, small_relay_catalog())
    best = found.designs[0]
    assert best.objective is None and "next mirror" in best.light_sentence()
    assert "of the light" not in best.light_sentence()  # the mirror is wider than the beam
    names = [each.name for each in best.on_bench[0].state.elements]
    assert names[-2:] == ["Next scan mirror", LENS_BEHIND_MIRROR]
    assert len(names) == best.lens_count + 3  # both mirrors, and the lens that shows the image
    said = " ".join([*found.covered, *best.notes, *best.measures.transmission_notes])
    assert "back aperture" not in said and "objective" not in said
    json.dumps(found.to_plain(), allow_nan=False)
    found.save_projects(tmp_path)
