"""The window keeps the pattern of a lightly cut spot (``light_cut_policy``, Rob 261216)."""

from __future__ import annotations

import dataclasses

import pytest

from raycrafter.core.analysis import trace_fast
from raycrafter.core.light_cut_policy import (
    QUICK_THROUGH_SHARE,
    exact_light_cuts,
    keeps_pattern,
    quick_light_cuts,
)
from raycrafter.core.placement import make_lens
from raycrafter.core.spot_pupil import spot_pupil
from raycrafter.core.spots import LIT_PUPIL, PATTERN, has_kept_patterns
from raycrafter.core.state import BeamField, OpticalState
from raycrafter.lenscatalog import vendors
from tests.whole_glass import open_to_the_rim


def lightly_cut_bench(diameter_mm: float = 22.0) -> OpticalState:
    """A wide beam, 1 degree off the axis, whose edge on one side an achromat's rim clips just
    before an aspheric condenser: a few of the spot's drawn rays are stopped (122 of 127)."""
    catalog = vendors.load_catalog()
    achromat = make_lens(catalog["AC254-030-A"], 100.0)
    condenser = make_lens(catalog["ACL25416U-A"], achromat.back_z + 8.0)
    beam = BeamField(diameter_mm=diameter_mm, angle_deg=1.0, wavelength_nm=550.0)
    state = OpticalState(
        elements=[achromat, condenser], image_z=condenser.back_z + 1.0, fields=[beam]
    )
    open_to_the_rim(state)
    return state


def test_only_the_window_keeps_the_pattern_of_a_light_cut():
    state = lightly_cut_bench()
    drawn = int(spot_pupil().drawn.sum())
    (exact,) = trace_fast(state).spots
    assert QUICK_THROUGH_SHARE * drawn <= exact.pattern_rays_through < drawn  # lightly cut
    assert exact.measured_by == LIT_PUPIL and not has_kept_patterns([exact])

    with quick_light_cuts():
        (quick,) = trace_fast(state).spots
    assert quick.measured_by == PATTERN and has_kept_patterns([quick])
    assert quick.rms_radius == pytest.approx(exact.rms_radius, rel=0.014)
    (after,) = trace_fast(state).spots  # outside the block, exact again
    assert after.measured_by == LIT_PUPIL


def test_a_heavier_cut_is_refitted_even_in_the_window():
    state = lightly_cut_bench(diameter_mm=25.0)  # 110 of 127 through
    with quick_light_cuts():
        (spot,) = trace_fast(state).spots
    drawn = int(spot_pupil().drawn.sum())
    assert spot.pattern_rays_through < QUICK_THROUGH_SHARE * drawn
    assert spot.measured_by != PATTERN


def test_the_rule_applies_only_within_the_block():
    assert not keeps_pattern(127, 127)
    with quick_light_cuts():
        assert keeps_pattern(115, 127) and not keeps_pattern(113, 127)
        with exact_light_cuts():  # a refocus inside the window's redraw (#435 review)
            assert not keeps_pattern(120, 127)
        assert keeps_pattern(120, 127)
    assert not keeps_pattern(120, 127)


def test_a_spot_kept_only_because_nothing_better_was_found_starts_no_exact_pass():
    """A spot cut heavily (or with no light) measured by its pattern: the exact pass would
    give nothing better, so none is started (#435 review)."""
    state = lightly_cut_bench(diameter_mm=25.0)
    (spot,) = trace_fast(state).spots
    heavily_cut = dataclasses.replace(spot, measured_by=PATTERN)
    assert not has_kept_patterns([heavily_cut])
    dark = dataclasses.replace(spot, measured_by=PATTERN, pattern_rays_through=0)
    assert not has_kept_patterns([dark])
