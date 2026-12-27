"""The two limits of every search for lenses (#593): a space kept free, and a greatest pulse
stretching. Each must hold in the search, so that the best design within it is found."""

import math
from dataclasses import replace

import numpy as np
import pytest

from raycrafter import Bench
from raycrafter.core import lens_search
from raycrafter.core.dispersion import broadened_pulse_fs
from raycrafter.core.examples import galilean_beam_expander
from raycrafter.core.lens_shapes import LensShapeTable
from raycrafter.core.oriented_lenses import OrientedLenses
from raycrafter.core.scan_lens_request import ScanLensRequest, checked_scan
from raycrafter.core.scan_lens_search import find_scan_lenses
from raycrafter.core.search_limits import (
    SearchLimits,
    checked_limits,
    each_place,
    free_lengths,
    gdd_of_lenses,
    greatest_gdd_fs2,
    space_and_pulse,
    task_limits,
    why_over_limits,
)
from raycrafter.core.tube_lens_request import TubeLensRequest, checked
from raycrafter.core.tube_lens_search import find_tube_lenses
from tests.small_lens_table import NEAR_INFRARED_NM, small_catalog
from tests.small_scan_lens_table import ASKED as SCAN_ASKED
from tests.small_scan_lens_table import found_scan_lenses, small_scan_catalog

ASKED = TubeLensRequest(
    200.0,
    20.0,
    3.0,
    NEAR_INFRARED_NM,
    pupil_distance_mm=150.0,
    designs=2,
    as_built=False,
    leave_out=("ACT508-500-B", "LC1611-B"),
)


@pytest.fixture(autouse=True)
def fewer_gaps_moved(monkeypatch):
    """The gaps of fewer triples moved: enough among a dozen lenses."""
    monkeypatch.setitem(lens_search.REFINED, 3, 100)


@pytest.fixture(scope="module")
def without_limits():
    with pytest.MonkeyPatch.context() as patch:
        patch.setitem(lens_search.REFINED, 3, 100)
        return find_tube_lenses(ASKED, small_catalog())


def bench_with(state) -> Bench:
    bench = Bench(empty=True)
    bench._tools.model.state = state
    return bench


def traceable_lenses() -> OrientedLenses:
    shapes = [each for each in LensShapeTable(small_catalog()).shapes if each.is_traceable]
    return OrientedLenses(shapes, NEAR_INFRARED_NM)


def test_pulse_lengths_and_dispersion_are_the_same_limit():
    limit = greatest_gdd_fs2(100.0, 120.0)
    assert broadened_pulse_fs(100.0, limit) == pytest.approx(120.0)
    assert SearchLimits(pulse_fs=100.0, longest_pulse_fs=120.0).gdd_limit_fs2 == limit
    assert SearchLimits(pulse_fs=100.0).gdd_limit_fs2 is None  # only to list what comes behind


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"free_space_mm": -1.0}, "free space"),
        ({"free_space_mm": 10.0, "free_space_at": "inside"}, "inside"),
        ({"largest_gdd_fs2": 0.0}, "more than 0"),
        ({"longest_pulse_fs": 120.0}, "pulse"),
        ({"pulse_fs": 100.0, "longest_pulse_fs": 90.0}, "stretches a pulse"),
        ({"free_space_mm": 160.0, "free_space_at": "before"}, "150 mm from the pupil"),
        ({"free_space_mm": 400.0}, "greatest length"),
        ({"free_space_mm": 20.0, "free_space_at": "gap 3"}, "gap 3|lenses"),
        ({"free_space_mm": 20.0, "most_lenses": 1}, "lenses"),
    ],
)
def test_what_makes_no_sense_is_refused_with_the_reason(change, message):
    with pytest.raises(ValueError, match=message):
        checked(replace(ASKED, **change))


def test_defaults_give_way_to_the_space():
    request = checked(
        replace(ASKED, pupil_distance_mm=None, free_space_mm=170.0, free_space_at="before")
    )
    assert request.pupil_distance_mm >= 170.0
    assert request.pulse_wavelength_nm == 980.0  # the middle one
    behind = checked(replace(ASKED, free_space_mm=60.0, free_space_at="behind"))
    assert behind.least_room_behind_mm >= 60.0
    assert checked(replace(ASKED, free_space_mm=20.0)).fewest_lenses == 2
    scan = checked_scan(ScanLensRequest(50.0, free_space_mm=30.0, free_space_at="before"))
    assert scan.least_mirror_room_mm >= 30.0


def test_the_empty_length_is_counted_from_glass_and_rims():
    # LC1715's hollow face is in front, LA1708 is turned with its curved face behind: the two
    # flat faces look at each other. Turned round, the hollow rim reaches into the gap.
    bench = bench_with(galilean_beam_expander())
    state = bench.state()
    gap_mm = state.elements[1].z - state.elements[0].back_z
    assert free_lengths(state)[1] == [pytest.approx(gap_mm)]
    bench.flip_lens(0)
    state = bench.state()
    lens = state.elements[0]
    gap_mm = state.elements[1].z - lens.back_z
    radius_mm = min(abs(surface.radius) for surface in lens.surfaces)  # the other is flat
    half_mm = 25.4 / 2.0  # a 1 inch lens
    rim_mm = radius_mm - math.sqrt(radius_mm**2 - half_mm**2)
    assert free_lengths(state)[1][0] == pytest.approx(gap_mm - rim_mm, abs=0.02)
    assert free_lengths(state)[1][0] < gap_mm - 0.5


def test_the_dispersion_of_a_design_is_raycrafters_own():
    lenses = traceable_lenses()
    gdd = gdd_of_lenses(lenses, 980.0)
    assert np.isfinite(gdd).any()
    bench = bench_with(galilean_beam_expander())
    request = checked_limits(SearchLimits(pulse_fs=100.0), (632.8,))
    measured = space_and_pulse(bench.state(), request)
    assert measured.gdd_fs2 == pytest.approx(bench.dispersion().gdd_fs2)
    assert measured.pulse_behind_fs == pytest.approx(broadened_pulse_fs(100.0, measured.gdd_fs2))


def test_an_unknown_dispersion_is_not_taken_as_none():
    bench = Bench(empty=True)
    bench.add_paraxial_lens(100.0, 50.0)
    request = checked_limits(SearchLimits(largest_gdd_fs2=1000.0), (980.0,))
    measured = space_and_pulse(bench.state(), request)
    if measured.gdd_fs2 is None:  # an ideal lens has no glass
        assert measured.gdd_note and measured.gdd_text == "unknown"
        assert "not known" in why_over_limits(measured, request)
    unknown = replace(measured, gdd_fs2=None, gdd_note="a black box")
    assert why_over_limits(unknown, request) == "its pulse stretching is not known"


def test_a_space_in_any_gap_is_looked_for_in_each():
    request = checked(replace(ASKED, free_space_mm=40.0))
    lenses = traceable_lenses()

    class Task:
        limits = task_limits(request, lenses)

    assert each_place(Task, 1) == [Task]
    unlimited = checked(ASKED)
    assert task_limits(unlimited, lenses) is None


def test_the_best_design_with_the_space_is_found_not_filtered(without_limits):
    free = without_limits
    kept = find_tube_lenses(
        replace(ASKED, free_space_mm=40.0, free_space_at="gap 2"), small_catalog()
    )
    # None of the best designs without the limit has the space: filtering would leave nothing
    assert all(
        design.space_and_pulse.free_between_mm[1:] < [40.0]
        for design in free.designs
        if design.lens_count == 3
    )
    assert kept.designs
    for design in kept.designs:
        assert design.lens_count == 3
        assert design.space_and_pulse.free_between_mm[1] >= 40.0 - 1e-6
        assert free_lengths(design.state)[1][1] >= 40.0 - 1e-6
    assert min(kept.designs[0].measures.strehl) > 0.9
    assert any("40 mm stay free between the second lens and the third" in s for s in kept.covered)
    assert any("does not keep the limits" in note for note in kept.single_achromat.notes)


def test_the_best_design_within_the_pulse_stretching_is_found(without_limits):
    free = without_limits
    kept = find_tube_lenses(replace(ASKED, largest_gdd_fs2=2100.0), small_catalog())
    assert free.designs[0].space_and_pulse.gdd_fs2 > 2100.0
    for design in kept.designs:
        assert design.space_and_pulse.gdd_fs2 <= 2100.0
        middle = NEAR_INFRARED_NM.index(980.0)
        bench = bench_with(design.state)
        assert bench.dispersion(middle).gdd_fs2 == pytest.approx(design.space_and_pulse.gdd_fs2)
    assert kept.designs


def test_a_limit_nothing_can_keep_is_named_with_what_would_help():
    pulse = find_tube_lenses(replace(ASKED, largest_gdd_fs2=500.0), small_catalog())
    assert not pulse.designs
    said = " ".join(pulse.covered)
    assert "THE LIMIT ON PULSE STRETCHING IS IN THE WAY" in said and "1,173 fs^2" in said
    space = find_tube_lenses(replace(ASKED, free_space_mm=250.0), small_catalog())
    assert not space.designs
    assert "THE FREE SPACE IS IN THE WAY" in " ".join(space.covered)
    with pytest.raises(ValueError, match="PULSE STRETCHING IS IN THE WAY"):
        find_tube_lenses(replace(ASKED, largest_gdd_fs2=100.0), small_catalog())


def test_a_scan_lens_keeps_both_limits():
    asked, free = SCAN_ASKED, found_scan_lenses()
    gap_mm = max(free.designs[0].space_and_pulse.free_between_mm)
    spacious = find_scan_lenses(
        replace(asked, free_space_mm=gap_mm + 3.0, longest_mm=150.0), small_scan_catalog()
    )
    assert spacious.designs
    for design in spacious.designs:
        assert max(design.space_and_pulse.free_between_mm) >= gap_mm + 3.0 - 1e-6
    gdd_fs2 = free.designs[0].space_and_pulse.gdd_fs2
    thin = find_scan_lenses(replace(asked, largest_gdd_fs2=0.95 * gdd_fs2), small_scan_catalog())
    assert thin.designs
    assert all(d.space_and_pulse.gdd_fs2 <= 0.95 * gdd_fs2 for d in thin.designs)
    front = find_scan_lenses(
        replace(asked, free_space_mm=26.0, free_space_at="before", most_lenses=2),
        small_scan_catalog(),
    )
    assert front.designs
    assert all(d.space_and_pulse.free_before_mm >= 26.0 - 1e-6 for d in front.designs)


def test_a_bought_lens_that_does_not_keep_the_limits_is_compared_and_said_so():
    request = ScanLensRequest(
        50.0, designs=2, as_built=False, largest_gdd_fs2=1400.0, free_space_mm=1.0
    )
    result = find_scan_lenses(request, small_scan_catalog())
    assert result.designs and result.bought_lens is not None
    assert result.bought_lens.space_and_pulse.gdd_fs2 > 1400.0
    (said,) = [each for each in result.covered if "the bought Thorlabs SL50-2P2" in each]
    assert "It does not keep the limits asked for: less than 1 mm is free" in said
    assert "and it stretches the pulse more than allowed" in said
