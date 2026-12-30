"""The two limits of every search, a space kept free and a greatest pulse stretching, when a lens is
swapped (#593): the best lens within them is found, and what cannot be is refused with the reason."""

import copy
import functools
import math
import re
from dataclasses import replace

import numpy as np
import pytest

from raycrafter.api import Bench
from raycrafter.control.lens_swap_tools import swap_result_to_plain
from raycrafter.core import lens_swap_sifting
from raycrafter.core.design_request import EXPAND, FOCUS_TO_SPOT, RELAY
from raycrafter.core.dispersion import broadened_pulse_fs, compute_dispersion
from raycrafter.core.gaps import SOURCE_GAP_INDEX
from raycrafter.core.lens_swap import find_better_lenses
from raycrafter.core.lens_swap_bench import apply_lens_swap
from raycrafter.core.lens_swap_limits import measured
from raycrafter.core.lens_swap_request import LensSwapRequest, complete_request
from raycrafter.core.light_guide import LightGuide
from raycrafter.core.placement import make_lens, make_paraxial_lens
from raycrafter.core.search_limits import TOO_MUCH_GDD, free_lengths
from raycrafter.core.state import BeamField, OpticalState
from raycrafter.lenscatalog.vendors import load_catalog
from tests.test_unit.test_black_box_part import bench as black_box_bench
from tests.test_unit.test_lens_swap import ASKED, expander, lens, relay, small_table
from tests.test_unit.test_lens_swap_benches import (
    table_of,
    with_a_fold,
    with_a_medium_and_a_locked_gap,
)

RELAYED = LensSwapRequest(1, RELAY, (0, 1), 2.0, designs=20)


@functools.cache
def expander_without_limits():
    return find_better_lenses(expander(), replace(ASKED, designs=20), table=small_table())


@functools.cache
def relay_without_limits():
    return find_better_lenses(relay(), RELAYED, table=small_table())


def others(result):
    """The designs of a result with another lens."""
    return [each for each in result.designs if not each.is_present_lens]


def names(designs) -> list[tuple[str, bool]]:
    return [(each.part_number, each.flipped) for each in designs]


# ----------------------------------------------------------------- the best within them


def test_the_next_best_lens_within_the_pulse_stretching_is_found():
    listed = others(expander_without_limits())
    limit = listed[0].gdd_fs2 - 1.0
    expected = [each for each in listed if each.gdd_fs2 <= limit]
    assert 0 < len(expected) < len(listed)
    asked = replace(ASKED, designs=20, largest_gdd_fs2=limit)
    result = find_better_lenses(expander(), asked, table=small_table())
    assert names(others(result)) == names(expected)
    for found, before in zip(others(result), expected, strict=True):
        assert found.check.quality == pytest.approx(before.check.quality, rel=1e-6)
        assert found.gdd_fs2 <= limit and found.keeps_limits
    assert result.left_out[TOO_MUCH_GDD] >= 1


def test_a_limit_as_pulse_lengths_is_the_same_limit():
    limit = others(expander_without_limits())[0].gdd_fs2 - 1.0
    asked = replace(
        ASKED, designs=20, pulse_fs=50.0, longest_pulse_fs=broadened_pulse_fs(50.0, limit)
    )
    result = find_better_lenses(expander(), asked, table=small_table())
    for design in others(result):
        behind_fs = design.space_and_pulse.pulse_behind_fs
        assert behind_fs == pytest.approx(broadened_pulse_fs(50.0, design.gdd_fs2))
        assert behind_fs <= asked.longest_pulse_fs
        assert "a pulse of 50 fs leaves" in result.in_words(design)


def test_the_next_best_lens_with_the_space_is_found():
    """One gap, which the magnification and the light settle: a lens has the space or has not."""
    listed = others(expander_without_limits())
    free = [each.space_and_pulse.free_between_mm[0] for each in listed]
    limit = free[0] + 0.05
    expected = [each for each, has in zip(listed, free, strict=True) if has >= limit]
    assert 0 < len(expected) < len(listed)
    asked = replace(ASKED, designs=20, free_space_mm=limit)
    result = find_better_lenses(expander(), asked, table=small_table())
    # By simulated builds, which set the gap anew, one that was moved to make room may come first (#626)
    assert names(expected)[0] in names(others(result))[:2]
    assert set(names(others(result))) >= set(names(expected))
    for design in others(result):
        assert design.space_and_pulse.free_between_mm[0] >= limit - 1e-3
        assert f"mm free {asked.free_space_words}" in result.in_words(design)


@pytest.mark.parametrize(("place", "stretch"), [("behind", 2), ("before", 1), ("between", 1)])
def test_a_search_holds_the_space_where_the_gaps_can_make_room(place, stretch):
    """In a relay the gap behind the lens and the one in front of it can both be asked for."""
    best = others(relay_without_limits())[0].space_and_pulse
    now_mm = [best.free_before_mm, *best.free_between_mm, best.free_behind_mm][stretch]
    asked = replace(RELAYED, free_space_mm=now_mm + 2.0, free_space_at=place, designs=4)
    asked = replace(asked, magnification_tolerance_percent=5.0)
    state = relay()
    result = find_better_lenses(state, asked, table=small_table())
    assert others(result)
    for design in others(result):
        applied = copy.deepcopy(state)
        part = make_lens(load_catalog().find(design.part_number, design.supplier))
        request = result.request.design_request()
        apply_lens_swap(applied, request, 1, part, design.flipped, design.changes, result.design)
        before_mm, between_mm, behind_mm = free_lengths(applied)
        assert [before_mm, *between_mm, behind_mm][stretch] >= now_mm + 2.0 - 1e-3


def test_the_present_lens_is_listed_last_and_marked_with_each_limit_it_breaks():
    asked = replace(ASKED, largest_gdd_fs2=10.0, free_space_mm=1500.0)
    result = find_better_lenses(expander(), asked, table=small_table())
    assert [each.is_present_lens for each in result.designs] == [True]
    present = result.present
    assert not present.keeps_limits
    assert "less than 1500 mm is free between two lenses" in present.notes[-1]
    assert "stretches the pulse more than allowed" in present.notes[-1]
    assert "over the limits" in result.table()
    said = " ".join(result.notes())
    assert "NO DESIGN keeps all the limits" in said and "PULSE STRETCHING IS IN THE WAY" in said
    assert "THE FREE SPACE IS IN THE WAY" in said
    # Its gap is set again all the same.
    free = expander_without_limits().present.check.quality
    assert present.check.quality == pytest.approx(free, rel=1e-3)


def test_a_space_that_no_lens_leaves_says_how_much_there_can_be():
    asked = replace(ASKED, free_space_mm=1500.0)
    result = find_better_lenses(expander(), asked, table=small_table())
    assert [each.is_present_lens for each in result.designs] == [True]
    said = " ".join(result.notes())
    assert "THE FREE SPACE IS IN THE WAY" in said and "PULSE" not in said
    longest_mm = max(
        each.space_and_pulse.free_between_mm[0] for each in others(expander_without_limits())
    )
    told_mm = float(re.search(r"is about (\d+) mm, not 1500 mm", said).group(1))
    assert told_mm == pytest.approx(longest_mm, abs=5.0)  # to first order


def test_an_objective_whose_dispersion_is_not_counted_is_named():
    """It counts as 0 fs^2, which is no promise about the real one."""
    bench = Bench(empty=True)
    bench.add_objective(10.0, 0.3)
    state = bench._state()
    objective = state.elements[0]
    first = lens("AC254-100-A", 10.0)
    objective.z = first.back_z + 60.0
    state.elements = [first, objective]
    state.image_z = objective.back_z + 10.0
    state.fields = [BeamField(diameter_mm=4.0, angle_deg=0.0, wavelength_nm=550.0)]
    said = f"The objective's own pulse stretching is not known and not counted ({objective.name})"
    for limit in (None, 1e5):
        asked = LensSwapRequest(0, FOCUS_TO_SPOT, (1,), designs=2, largest_gdd_fs2=limit)
        result = find_better_lenses(state, asked, table=table_of("AC254-150-A"))
        (note,) = [each for each in result.notes() if said in each]
        assert note.endswith("the limit is for the rest alone") == (limit is not None)
        assert said in result.table()
        for plain in swap_result_to_plain(result)["designs"]:
            assert said in plain["in_words"] and said in plain["gdd_note"]
            assert plain["gdd_fs2"] > 0.0
    without = expander_without_limits()
    assert "not counted" not in without.table() + " ".join(without.notes())


def test_an_ideal_lens_that_is_swapped_is_not_said_to_stretch_nothing():
    state = expander()
    ideal = make_paraxial_lens(150.0, state.elements[1].z)
    ideal.element_id = state.elements[1].element_id
    state.elements[1] = ideal
    result = find_better_lenses(state, replace(ASKED, designs=3), table=small_table())
    assert any("The present lens is ideal" in each for each in result.notes())
    assert result.gdd_not_counted == "" and others(result)  # the other lenses are real
    for each in others(result):
        assert "present lens: ideal, so not known" in result.in_words(each)
        assert each.space_and_pulse.gdd_note == ""
    assert "is not known and not counted" in result.in_words(result.present)


def test_without_limits_every_design_lists_its_space_and_pulse():
    result = expander_without_limits()
    assert result.gdd_wavelength_nm == 555.0  # the middle one, as in the other searches
    for design in result.designs:
        assert design.keeps_limits and len(design.space_and_pulse.free_between_mm) == 1
        assert design.gdd_fs2 == design.space_and_pulse.gdd_fs2
    plain = swap_result_to_plain(result)["designs"][0]
    assert {"free_before_mm", "free_between_mm", "free_behind_mm", "pulse_behind_fs"} <= set(plain)
    assert plain["gdd_fs2"] == result.designs[0].gdd_fs2 and "space_and_pulse" not in plain


def test_the_dispersion_is_that_of_the_whole_bench():
    state = with_a_medium_and_a_locked_gap()
    asked = complete_request(state, LensSwapRequest(1, EXPAND, (0,), pulse_wavelength_nm=486.0))
    found = measured(state, asked)
    assert found.gdd_fs2 == pytest.approx(compute_dispersion(state).gdd_fs2)  # with its water


# ------------------------------------------------------------------- places on any bench


def space_gaps(state: OpticalState, asked: LensSwapRequest, place) -> tuple[int, ...]:
    asked = replace(asked, free_space_mm=5.0, free_space_at=place)
    return complete_request(state, asked).free_space_gaps


def test_places_are_named_as_in_the_other_searches():
    state = relay()
    assert space_gaps(state, RELAYED, "before") == (0,)
    assert space_gaps(state, RELAYED, "behind") == (1,)
    assert space_gaps(state, RELAYED, "between") == (0,)
    assert space_gaps(state, RELAYED, "gap 1") == space_gaps(state, RELAYED, "1") == (0,)
    assert space_gaps(state, RELAYED, state.elements[1].element_id) == (1,)
    first = LensSwapRequest(0, RELAY, (SOURCE_GAP_INDEX, 0, 1), 2.0)
    assert space_gaps(state, first, "before") == (SOURCE_GAP_INDEX,)


def test_a_mirror_between_two_lenses_leaves_two_stretches():
    state = with_a_fold()
    asked = LensSwapRequest(2, EXPAND, (1,), 3.0)
    assert space_gaps(state, asked, "gap 1") == (0, 1)
    assert space_gaps(state, asked, "before") == (1,)


def test_a_place_with_nothing_but_parallel_light_is_free_whatever_the_lens():
    state = expander()
    assert space_gaps(state, ASKED, "behind") == ()
    assert space_gaps(state, replace(ASKED, element_index=0), "before") == ()
    request = complete_request(state, replace(ASKED, free_space_mm=900.0, free_space_at="behind"))
    assert request.free_at_place_mm(measured(state, request)) == math.inf


def test_a_fixed_gap_beside_the_lens_leaves_out_those_whose_rims_reach_into_it():
    state = with_a_medium_and_a_locked_gap()  # the gap behind the lens keeps its length
    asked = LensSwapRequest(1, EXPAND, (0,), focal_lengths_mm=(90.0, 200.0), designs=20)
    table = table_of("AC508-150-A", "AC254-150-A", "LE1418-A")  # a meniscus is hollow on one side
    free = find_better_lenses(state, asked, table=table)
    lengths = [each.space_and_pulse.free_between_mm[1] for each in others(free)]
    assert max(lengths) - min(lengths) > 0.2
    limit = 0.5 * (max(lengths) + min(lengths))
    limited = replace(asked, free_space_mm=limit, free_space_at="behind")
    result = find_better_lenses(state, limited, table=table)
    assert names(others(result)) == [
        each for each, has in zip(names(others(free)), lengths, strict=True) if has >= limit
    ]


def test_without_a_quick_trace_the_limits_hold_too(monkeypatch):
    def unavailable(*_arguments):
        raise lens_swap_sifting.QuickTraceUnavailable("not here")

    monkeypatch.setattr(lens_swap_sifting, "QuickTrace", unavailable)
    listed = others(expander_without_limits())
    limit = listed[0].gdd_fs2 - 1.0
    result = find_better_lenses(
        expander(), replace(ASKED, largest_gdd_fs2=limit), table=small_table()
    )
    assert others(result) and all(each.gdd_fs2 <= limit for each in others(result))


def test_a_design_whose_ray_is_off_the_axis_keeps_the_limit_too():
    state = expander()
    state.fields = [replace(each, offset_mm=0.5) for each in state.fields]
    asked = replace(ASKED, designs=20)
    listed = others(find_better_lenses(state, asked, table=small_table()))
    limit = float(np.median([each.gdd_fs2 for each in listed]))
    limited = replace(asked, largest_gdd_fs2=limit)
    result = find_better_lenses(state, limited, table=small_table())
    assert names(others(result)) == names(each for each in listed if each.gdd_fs2 <= limit)


# ----------------------------------------------------------------------- what is refused


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"free_space_mm": -1.0}, "free space must be more than 0"),
        ({"free_space_mm": 10.0, "free_space_at": "inside"}, "not 'inside'"),
        ({"free_space_mm": 10.0, "free_space_at": "gap 2"}, "not 'gap 2'"),
        ({"free_space_mm": 300.0, "longest_mm": 250.0}, "less than the greatest length"),
        ({"largest_gdd_fs2": 0.0}, "more than 0"),
        ({"longest_pulse_fs": 120.0}, "pulse length in front"),
        ({"pulse_fs": 100.0, "longest_pulse_fs": 90.0}, "stretches a pulse"),
        ({"pulse_wavelength_nm": 0.8}, "in nm"),
    ],
)
def test_what_makes_no_sense_is_refused_with_the_reason(change, message):
    with pytest.raises(ValueError, match=message):
        complete_request(expander(), replace(ASKED, **change))


def test_a_gap_that_keeps_its_length_and_is_too_short_is_refused():
    state = with_a_medium_and_a_locked_gap()
    asked = LensSwapRequest(1, EXPAND, (0,), free_space_mm=100.0, free_space_at="gap 2")
    with pytest.raises(ValueError, match="between lens 2 and lens 3.*is locked: unlock it"):
        complete_request(state, asked)
    state.elements[1].locked_to_next = False
    with pytest.raises(ValueError, match="not one of the gaps that may change"):
        complete_request(state, asked)
    assert complete_request(state, replace(asked, gap_indices=(0, 1))).free_space_gaps == (1,)


def test_between_needs_two_lenses_but_only_if_a_space_is_asked_for():
    state = OpticalState(
        elements=[lens("AC254-100-A", 100.0)],
        fields=[BeamField(diameter_mm=10.0, wavelength_nm=555.0)],
        image_z=200.0,
    )
    asked = LensSwapRequest(0, FOCUS_TO_SPOT)
    complete_request(state, asked)
    with pytest.raises(ValueError, match="this design has one"):
        complete_request(state, replace(asked, free_space_mm=20.0))


def test_a_design_whose_dispersion_is_not_known_is_refused():
    state = relay()
    state.light_guide = LightGuide()
    asked = replace(RELAYED, largest_gdd_fs2=5000.0)
    with pytest.raises(ValueError, match="is not known, so it cannot be limited"):
        complete_request(state, asked)
    complete_request(state, replace(asked, largest_gdd_fs2=None, pulse_fs=100.0))  # only to list


def test_a_black_box_whose_dispersion_is_not_known_is_refused():
    state = black_box_bench(0.0)
    state.elements.append(lens("AC254-100-B", state.image_z + 100.0))
    state.image_z = state.last_back_z() + 100.0
    asked = LensSwapRequest(1, FOCUS_TO_SPOT, (1,), largest_gdd_fs2=1e6)
    complete_request(state, asked)  # this one's is known, from 750 to 1070 nm
    with pytest.raises(ValueError, match="known only from 750 to 1070 nm"):
        complete_request(state, replace(asked, pulse_wavelength_nm=1500.0))
    state.elements[0] = lens(
        "Thorlabs FTH100-1064", state.elements[0].z
    )  # fitted at one wavelength
    state.elements[1] = lens("AC254-100-C", state.elements[1].z)
    state.fields = [replace(each, wavelength_nm=1064.0) for each in state.fields]
    with pytest.raises(ValueError, match="cannot be limited: No GDD for black box"):
        complete_request(state, asked)
