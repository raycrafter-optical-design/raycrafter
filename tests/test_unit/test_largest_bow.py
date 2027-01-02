"""The limit on how curved the focal plane may be, in the searches for scanning (#646)."""

from dataclasses import replace

import pytest

from raycrafter import Bench
from raycrafter.core import scan_lens_adapter, scan_relay_adapter, tube_lens_adapter
from raycrafter.core.focal_bow import (
    BOW_SLACK,
    OBJECTIVE_MM,
    SCAN_LENS_MM,
    at_sample_um,
    is_over,
    over_the_bow_limit,
    parallel_at_sample_um,
)
from raycrafter.core.scan_lens_request import ScanLensRequest, checked_scan
from raycrafter.core.search_forms import FLAT_FIELD, FOR_CAMERA, FOR_SCANNING, LARGEST_BOW, USED_FOR


def quick_search(**asked):
    """A scan lens of two lenses, on paper only."""
    return Bench(empty=True).find_scan_lens(
        50.0,
        field_deg=8.0,
        scanner=None,
        wavelengths_nm=[920.0],
        most_lenses=2,
        as_built=False,
        designs=3,
        **asked,
    )


@pytest.fixture(scope="module")
def free():
    return quick_search()


def test_a_limit_on_the_bow_finds_flatter_designs(free):
    """It steers the search, and every design that is listed keeps to it."""
    assert free.designs[0].bow_um is not None
    limit = 0.6 * free.designs[0].bow_um
    limited = quick_search(largest_bow_um=limit)
    assert limited.designs
    assert all(each.bow_um <= BOW_SLACK * limit for each in limited.designs)
    assert min(limited.designs[0].measures.strehl) <= min(free.designs[0].measures.strehl) + 0.01


def test_each_design_says_its_bow(free):
    design = free.designs[0]
    assert design.bow_um == pytest.approx(at_sample_um(design.measures.bow_mm))
    assert "focal plane bows by" in design.field_sentence()
    assert design.to_plain()["bow_at_sample_um"] == design.bow_um


def test_a_flat_field_is_judged_on_one_plane():
    flat = quick_search(flat_field=True)
    assert not flat.designs[0].measures.strehl_on_flat_plane


def test_the_bow_of_parallel_light_goes_by_the_objective():
    assert parallel_at_sample_um(1e-4) == pytest.approx(1e-4 * OBJECTIVE_MM**2 * 1330.0)
    assert parallel_at_sample_um(1e-4, 30.0) == pytest.approx(
        4.0 * parallel_at_sample_um(1e-4, 15.0)
    )
    behind_mirror = at_sample_um(1e-4 * SCAN_LENS_MM**2)
    assert parallel_at_sample_um(1e-4, to_mirror=True) == pytest.approx(behind_mirror)


def test_a_bow_that_is_not_known_breaks_a_limit_only_where_there_is_one():
    assert is_over(None, 10.0)
    assert not is_over(None, None)
    assert is_over(float("nan"), 10.0)


@pytest.mark.parametrize("value", [0.0, -1.0, float("inf"), float("nan")])
def test_a_limit_that_makes_no_sense_is_refused(value):
    with pytest.raises(ValueError, match="largest_bow_um"):
        checked_scan(replace(ScanLensRequest(50.0), largest_bow_um=value))


@pytest.mark.parametrize("adapter", [scan_lens_adapter, scan_relay_adapter])
def test_the_form_asks_for_the_limit_where_the_plane_may_be_curved(adapter):
    values = adapter.joined_form().starting_values()
    assert adapter.request_of(values).largest_bow_um is None
    values |= {LARGEST_BOW: True, "bow_um": 7.0}
    assert adapter.request_of(values).largest_bow_um == 7.0
    assert adapter.request_of({**values, FLAT_FIELD: True}).largest_bow_um is None
    del values[LARGEST_BOW], values["bow_um"]  # as in a search saved before
    assert adapter.request_of(values).largest_bow_um is None


def test_the_tube_lens_form_can_start_on_scanning():
    form = tube_lens_adapter.joined_form
    assert form().starting_values()[USED_FOR] == FOR_CAMERA
    values = form(for_scanning=True).starting_values()
    assert values[USED_FOR] == FOR_SCANNING
    assert not tube_lens_adapter.request_of(values).flat_field


def test_a_design_shown_anyway_says_that_it_breaks_the_limit():
    assert over_the_bow_limit(9.0, None) == [] and over_the_bow_limit(9.0, 10.0) == []
    (note,) = over_the_bow_limit(25.0, 10.0)
    assert "25.0 um" in note and "10 um" in note
    assert "not known" in over_the_bow_limit(None, 10.0)[0]
