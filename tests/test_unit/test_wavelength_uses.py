"""Wavelengths used one at a time, two together or all at once, after one search (#636)."""

from dataclasses import replace

import numpy as np
import pytest

from raycrafter.core.relay_request import RelayRequest, checked_relay
from raycrafter.core.relay_search import find_scan_relays
from raycrafter.core.report_in_use import figures_of, report_in_use, use_warning, uses_known
from raycrafter.core.scan_relay_adapter import reporter_of
from raycrafter.core.search_report import (
    LensCount,
    Measure,
    Part,
    ReportedDesign,
    SearchReport,
    UseFigures,
    report_from_plain,
    report_to_plain,
)
from raycrafter.core.searched_design import as_built
from raycrafter.core.wavelength_uses import judged_wavelengths, use_words, uses_of
from tests.small_relay_table import small_relay_catalog

ASKED = RelayRequest(
    back_aperture_mm=20.0,
    scan_focal_mm=(50.0, 50.0),
    fewest_lenses=4,
    most_lenses=4,
    designs=1,
    adjustments=False,
    wavelengths_nm=(800.0, 860.0, 920.0),
)


@pytest.fixture(scope="module")
def result():
    return find_scan_relays(ASKED, small_relay_catalog())


def test_a_range_is_judged_at_the_usual_laser_lines():
    assert judged_wavelengths((780, 910, 1040)) == [780, 800, 840, 880, 920, 960, 1000, 1040]
    assert judged_wavelengths((920, 1040)) == [920, 1040]
    assert judged_wavelengths((800, 920, 1040)) == [800, 840, 880, 920, 960, 1000, 1040]
    assert judged_wavelengths((488, 561, 640)) == [488, 561, 640]  # lines, not a range


def test_the_uses_of_three_wavelengths():
    uses = uses_of((800, 920, 1040))
    assert uses == [(800,), (920,), (1040,), (800, 920), (800, 1040), (920, 1040), (800, 920, 1040)]
    assert [use_words(uses[at]) for at in (0, 4, 6)] == [
        "800 nm",
        "800 + 1040 nm",
        "800 to 1040 nm",
    ]


def test_one_search_knows_every_use(result):
    built = result.designs[0].measures.as_built
    wavelengths = judged_wavelengths(ASKED.wavelengths_nm)
    assert [tuple(each.wavelengths_nm) for each in built.in_one_focus] == uses_of(wavelengths)
    by_use = {tuple(each.wavelengths_nm): np.array(each.each) for each in built.in_one_focus}
    for one in wavelengths:
        for other in wavelengths:
            if one < other:  # sharing a focus never helps
                both = np.minimum(by_use[(one,)], by_use[(other,)])
                assert (by_use[(one, other)] <= both + 0.005).all()
    # What designs are ranked by is each build's worst wavelength in its own focus
    alone = np.min([by_use[(one,)] for one in wavelengths], axis=0)
    assert np.allclose(np.array(built.each), alone, atol=0.005)


def test_the_figures_of_a_use_are_those_of_a_run_with_its_wavelengths_alone(result):
    design = result.designs[0]
    wavelengths = judged_wavelengths(ASKED.wavelengths_nm)
    state = ASKED.build_limits.with_source_moved().put_on(design.state)
    uses = uses_of(wavelengths)
    together = as_built(state, wavelengths, 6, uses=uses)
    for use in ((800.0,), (800.0, 920.0)):
        alone = as_built(state, list(use), 6)
        here = together.in_one_focus[uses.index(use)]
        assert here.median_strehl == pytest.approx(alone.median_strehl, abs=0.01)


def test_the_bench_that_opens_has_one_wavelength_and_its_focus(result):
    design = result.designs[0]
    opens, fixed = design.on_bench
    assert {light.wavelength_nm for light in opens.state.fields} == {860.0}
    assert "Set up and focused for 860 nm" in opens.note
    assert {light.wavelength_nm for light in fixed.state.fields} == {800.0, 860.0, 920.0}
    assert design.measures.strehl_in_one_focus
    assert min(design.measures.strehl) >= min(design.measures.strehl_in_one_focus) - 0.005


def test_wavelengths_used_together_are_judged_as_before():
    asked = replace(ASKED, colours_together=True, as_built=False)
    found = find_scan_relays(asked, small_relay_catalog())
    assert not found.designs[0].measures.strehl_in_one_focus
    assert any("ONE focus" in each for each in found.covered)


def test_the_report_says_it_and_can_be_kept(result):
    design = reporter_of(checked_relay(ASKED)).design(result.designs[0], "1", "found", 1, True)
    assert [each.wavelengths_nm for each in design.uses] == uses_of(
        judged_wavelengths(ASKED.wavelengths_nm)
    )
    names = [fact.name for fact in design.facts]
    assert "Two colours at once" in names and "All colours at once" in names


def _design(key: str, alone: float, pair: float, lenses: int = 4) -> ReportedDesign:
    def figures(use, value):
        return UseFigures(use, value, value - 0.1, value + 0.02, builds=(value,) * 4)

    uses = (figures((800.0,), alone), figures((1040.0,), alone), figures((800.0, 1040.0), pair))
    parts = tuple(Part(f"{key}-{number}", "Maker") for number in range(lenses))
    return ReportedDesign(
        key, "found", parts, alone, alone - 0.1, alone + 0.02, None, tie_group=1, uses=uses
    )


@pytest.fixture
def report():
    return SearchReport(
        asked="",
        measure=Measure("Strehl ratio", "", 0.7, 1.0),
        designs=(_design("1", 0.95, 0.60), _design("2", 0.90, 0.88, 6)),
        beside=(_design("pair", 0.95, 0.70),),
        lens_counts=(LensCount(4, "1"), LensCount(6, "2")),
    )


def test_another_use_ranks_the_designs_anew(report):
    assert report_in_use(report, None) is report
    assert uses_known(report) == [(800.0,), (1040.0,), (800.0, 1040.0)]
    both = report_in_use(report, (800.0, 1040.0))
    assert [each.key for each in both.designs] == ["2", "1"]
    assert [each.value for each in both.everything] == [0.88, 0.60, 0.70]
    assert [each.tie_group for each in both.designs] == [1, 2]
    assert "800 + 1040 nm" in both.summary and "1-0" in both.summary
    assert [count.key for count in both.lens_counts] == ["1", "2"]
    assert both.measure.lowest == 0.5  # the scale has room for them
    assert report.designs[0].value == 0.95  # the search's own stays as it is


def test_a_design_that_two_colours_spoil_says_so(report):
    assert use_warning(report.designs[0]) == "800 + 1040 nm: 0.60"
    assert use_warning(report.designs[1]) == ""
    assert figures_of(report.designs[0], (800.0, 920.0)) is None


def test_a_saved_search_keeps_its_uses(report):
    drawn = replace(report, designs=(), beside=())
    assert report_from_plain(report_to_plain(drawn)) == drawn
