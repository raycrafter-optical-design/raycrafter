"""How far from the objective a tube lens stands, where the search may choose (#593)."""

from __future__ import annotations

import math
from dataclasses import replace

import pytest

from raycrafter.core import tube_lens_distance as distance
from raycrafter.core.fast_trace import Light
from raycrafter.core.searched_design import PlacedPart, build_design, measure, refocus
from raycrafter.core.tube_lens_request import TubeLensRequest, checked
from raycrafter.lenscatalog.vendors import load_catalog

ASKED = TubeLensRequest(
    200.0, 10.0, 2.0, (550.0,), pupil_distance_mm=20.0, farthest_pupil_distance_mm=200.0
)


def test_it_takes_the_best_of_the_distances_it_tried():
    told = []
    merits = {20.0: 0.2, 80.0: 0.1, 140.0: 0.0995, 200.0: math.inf}  # the third is hardly better
    request, words = distance.best_distance(
        ASKED,
        lambda one: merits[one.pupil_distance_mm],
        lambda number, count: told.append((number, count)),
        lambda: False,
    )
    assert request.pupil_distance_mm == 80.0
    assert told == [(1, 4), (2, 4), (3, 4), (4, 4)]
    assert "20, 80, 140, 200 mm" in words and "80 mm was the best" in words
    # The widest lens follows from the light at that distance, not at the nearest
    assert request.largest_diameter_mm > checked(ASKED).largest_diameter_mm


def test_nothing_is_tried_where_the_distance_does_not_matter():
    on_axis = replace(ASKED, field_deg=0.0)
    assert distance.distances_to_try(checked(on_axis)) == [20.0]
    stopped, _words = distance.best_distance(ASKED, lambda one: 0.0, lambda *_: None, lambda: True)
    assert stopped.pupil_distance_mm == 20.0


def test_the_farthest_is_not_nearer_than_the_nearest():
    with pytest.raises(ValueError, match="farthest"):
        checked(replace(ASKED, farthest_pupil_distance_mm=10.0))


@pytest.mark.parametrize(("good_to", "found"), [(500.0, 200.0), (120.0, 110.0), (30.0, 20.0)])
def test_the_end_of_the_range_was_itself_good(good_to, found):
    end = distance.farthest_good(20.0, 200.0, lambda each: each <= good_to, lambda: False)
    assert end == pytest.approx(found)
    assert distance.farthest_good(20.0, 200.0, lambda each: True, lambda: True) is None


def test_the_quick_strehl_is_that_of_the_search_and_leaves_the_design_alone():
    catalog, light = load_catalog(), Light(5.0, 1.0, (550.0,))
    parts = [PlacedPart("Thorlabs", "AC508-200-A", False)]
    state = build_design(catalog, parts, [], 100.0, light, 195.0)
    for _again in range(4):  # it moves a few steps at a time, and 195 mm is a guess
        refocus(state, light)
    image_z = state.image_z
    worst = min(measure(state, light, catalog).strehl)
    assert distance.strehl_at(state, light, 100.0, catalog) == pytest.approx(worst, abs=0.01)
    assert state.image_z == image_z
    away = replace(state, image_z=image_z + 1.0)  # the camera is focused anew at each distance
    assert distance.strehl_at(away, light, 100.0, catalog) == pytest.approx(worst, abs=0.01)
    request = checked(
        TubeLensRequest(
            200.0, 10.0, 1.0, (550.0,), pupil_distance_mm=100.0, farthest_pupil_distance_mm=300.0
        )
    )
    nearest, farthest = distance.good_range_mm(state, light, request, 20.0, catalog, lambda: False)
    assert 20.0 <= nearest <= 100.0 <= farthest <= 300.0
