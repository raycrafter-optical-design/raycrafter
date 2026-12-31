"""Lenses for a swap are put in order by their simulated builds near the diffraction limit (#626)."""

from __future__ import annotations

from dataclasses import replace

import pytest

from raycrafter.core import lens_swap_adapter, lens_swap_builds
from raycrafter.core.design_request import FOCUS_TO_SPOT
from raycrafter.core.lens_shapes import LensShapeTable
from raycrafter.core.lens_swap import find_better_lenses
from raycrafter.core.lens_swap_builds import SAME_STREHL
from raycrafter.core.lens_swap_request import LensSwapRequest, complete_request
from raycrafter.core.model import OpticalModel
from raycrafter.core.own_design_collected import swap_judged, with_builds
from raycrafter.core.state import BeamField, OpticalState
from raycrafter.lenscatalog.catalog import LensCatalog
from raycrafter.lenscatalog.vendors import load_catalog

ASKED = LensSwapRequest(1, FOCUS_TO_SPOT, designs=3, builds=16)


def bench(diameter_mm: float = 14.0) -> OpticalState:
    """A fast relay lens pair near the diffraction limit, at 850 nm."""
    model = OpticalModel(load_catalog(), empty=True)
    model.add_lens("LC1582-B", "Thorlabs")
    model.add_lens("AC254-050-B", "Thorlabs")
    model.set_gap(0, 3.0)
    model.state.fields = [
        BeamField(diameter_mm=diameter_mm, angle_deg=angle, wavelength_nm=850.0)
        for angle in (0.0, 0.5, 1.0)
    ]
    model.state.selected_field_index = 0
    model.autofocus()
    return model.state


@pytest.fixture(scope="module")
def table() -> LensShapeTable:
    catalog = load_catalog()
    return LensShapeTable(
        LensCatalog([catalog.find(part) for part in ("AC254-050-B", "39495", "39532", "33946")])
    )


@pytest.fixture(scope="module")
def found(table):
    return find_better_lenses(bench(), ASKED, table=table)


def test_the_builds_decide_not_the_spot(found):
    assert found.is_by_builds
    middles = [design.builds.middle for design in found.designs]
    assert middles == sorted(middles, reverse=True)
    best = found.designs[0]
    smallest = min(found.designs, key=lambda design: design.check.quality)
    assert best is not smallest and best.builds.middle > smallest.builds.middle + 0.1
    assert len(best.builds.each) == 16 and best.builds.low <= best.builds.middle
    shared = [design for design in found.designs if design.rank == 1]
    assert all(best.builds.middle - each.builds.middle <= SAME_STREHL for each in shared)
    assert "simulated builds" in found.notes()[0] and "middle simulated" in found.in_words(best)


def test_the_window_shows_both_figures(found):
    report = lens_swap_adapter.report_of("asked", found, bench()).report
    first = report.designs[0]
    assert report.measure.in_practice and report.measure.name == "Strehl ratio"
    assert first.value == found.designs[0].builds.middle and len(first.builds) == 16
    assert first.places[0][1] == found.designs[0].builds.designed
    assert any(fact.name == "Spot radius" for fact in first.facts)


def test_an_own_design_is_built_too(found):
    start = bench()
    request = complete_request(start, ASKED)
    own = with_builds(swap_judged(start, start, request), request, lambda: False)
    shown = lens_swap_adapter.own_reported(own, request)
    assert shown.value == own.builds.middle and len(shown.builds) == 16


@pytest.mark.parametrize("changed", [{"builds": 0}, {}])
def test_without_builds_or_far_from_the_limit_the_spot_decides(table, changed):
    state = bench() if changed else bench(20.0)
    result = find_better_lenses(state, replace(ASKED, **changed), table=table)
    assert not result.is_by_builds
    spots = [design.check.quality for design in result.designs]
    assert spots == sorted(spots)


def test_one_lens_that_cannot_be_toleranced_leaves_the_others_their_builds(table, monkeypatch):
    builds_of, calls = lens_swap_builds._builds_of, []

    def fails_once(state, request, builds, stop):
        if builds > 1:
            calls.append(None)
            if len(calls) == 2:
                raise ValueError("no such error can be made")
        return builds_of(state, request, builds, stop)

    monkeypatch.setattr(lens_swap_builds, "_builds_of", fails_once)
    result = find_better_lenses(bench(), ASKED, table=table)
    assert result.is_by_builds and not result.stopped
    assert [design.builds is None for design in result.designs].count(True) == 1
    last = result.designs[-1]
    assert last.builds is None and "could not be simulated" in last.notes[-1]
    shown = lens_swap_adapter.report_of("asked", result, bench()).report
    values = [each.value for each in shown.everything]
    assert values.count(None) == 1  # not its spot on the scale of Strehl ratios


def test_stopped_during_the_builds_it_says_so(table, monkeypatch):
    builds_of, is_stopped = lens_swap_builds._builds_of, []

    def stopped_at_the_builds(state, request, builds, stop):
        if builds > 1:
            is_stopped.append(True)
        return builds_of(state, request, builds, stop)

    monkeypatch.setattr(lens_swap_builds, "_builds_of", stopped_at_the_builds)
    result = find_better_lenses(bench(), ASKED, table=table, stop=lambda: bool(is_stopped))
    assert result.stopped and not result.is_by_builds
    assert "stopped while the builds" in result.notes()[0]
