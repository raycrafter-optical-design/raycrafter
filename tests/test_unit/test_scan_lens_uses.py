"""The scan lens search says what each use of the wavelengths gives, after one run (#636)."""

from dataclasses import replace

import numpy as np
import pytest

from raycrafter.core.scan_lens_adapter import reporter_of
from raycrafter.core.scan_lens_request import checked_scan
from raycrafter.core.scan_lens_search import find_scan_lenses
from raycrafter.core.search_finish import TOGETHER_LISTED, in_turn
from raycrafter.core.wavelength_uses import judged_wavelengths, uses_of
from tests.small_scan_lens_table import ASKED, small_scan_catalog

WIDE = replace(
    ASKED,
    wavelengths_nm=(800.0, 920.0, 1040.0),
    designs=2,
    as_built=True,
    as_built_builds=10,
    adjustments=False,
)


@pytest.fixture(scope="module")
def result():
    return find_scan_lenses(WIDE, small_scan_catalog())


def test_every_design_and_bought_lens_knows_every_use(result):
    uses = uses_of(judged_wavelengths(WIDE.wavelengths_nm))
    assert 1 <= len(result.designs) <= WIDE.designs + TOGETHER_LISTED
    for design in (*result.designs, result.bought_lens):
        built = design.measures.as_built
        assert [tuple(each.wavelengths_nm) for each in built.in_one_focus] == uses
        alone = np.min(
            [each.each for each in built.in_one_focus if len(each.wavelengths_nm) == 1], 0
        )
        assert np.allclose(built.each, alone, atol=0.005)  # ranked by the worst, each in its focus
        assert built.in_one_focus[-1].median_strehl <= built.median_strehl + 0.005


def test_the_bench_that_opens_has_one_wavelength_and_its_focus(result):
    design = result.designs[0]
    opens, fixed = design.on_bench
    assert {light.wavelength_nm for light in opens.state.fields} == {920.0}
    assert "Set up and focused for 920 nm" in opens.note
    assert {light.wavelength_nm for light in fixed.state.fields} == set(WIDE.wavelengths_nm)
    assert min(design.measures.strehl) >= min(design.measures.strehl_in_one_focus) - 0.005


def test_the_report_has_the_uses_and_says_how_it_was_focused(result):
    reporter = reporter_of(checked_scan(WIDE))
    design = reporter.design(result.designs[0], "1", "found", 1, True)
    assert [each.wavelengths_nm for each in design.uses] == uses_of(
        judged_wavelengths(WIDE.wavelengths_nm)
    )
    assert "set for each colour by itself" in reporter.measure([design], True).explanation


def test_wavelengths_used_together_keep_one_focus():
    together = replace(WIDE, colours_together=True, as_built=False)
    found = find_scan_lenses(together, small_scan_catalog())
    assert not found.designs[0].measures.strehl_in_one_focus


def test_lists_are_taken_from_in_turn_without_repeats():
    assert in_turn([[1, 2, 3], [2, 4]], lambda one, other: one == other) == [1, 2, 4, 3]
    assert in_turn([[], []], lambda one, other: one == other) == []
