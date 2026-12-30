"""A scanner set in the simulated builds by what the user sees on the bench (#625)."""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pytest

from raycrafter.core.build_limits import (
    IN_XY,
    IN_XYZ,
    SCANNER_LIMITS,
    BuildLimits,
    limits_given,
    limits_of,
)
from raycrafter.core.fast_trace import Light
from raycrafter.core.perturbation import SOURCE_INDEX, ElementErrors
from raycrafter.core.relay_measures import build_relay
from raycrafter.core.scanner_figures import FIXED, NEEDS, ScannerFigures, setting_steps
from raycrafter.core.scanner_setting import ScannerSetter
from raycrafter.core.searched_design import PlacedPart, as_built
from raycrafter.core.tolerancing import field_grid
from raycrafter.lenscatalog.vendors import load_catalog

LIGHT = Light(semi_diameter_mm=1.5, field_deg=3.0, wavelengths_nm=(980.0,))


@pytest.fixture(scope="module")
def relay():
    """Two achromats, f = 50 and 200 mm: the beam gets 4 times wider."""
    parts = [
        PlacedPart("Thorlabs", "AC254-050-B", True),
        PlacedPart("Thorlabs", "AC254-200-B", False),
    ]
    return build_relay(load_catalog(), parts, [240.0], 45.0, 200.0, LIGHT, 12.0, 4.0)


def setter(relay, moves: str) -> ScannerSetter:
    made = ScannerSetter(relay, SCANNER_LIMITS, moves, True, 12.0, 12.0)
    made.prepare(field_grid(relay, [980.0]))
    return made


def test_a_scanner_off_centre_is_put_back_and_the_light_with_it(relay):
    sets = setter(relay, IN_XY)
    off = {SOURCE_INDEX: ElementErrors(decentre_x_mm=0.6, decentre_y_mm=-0.8, gap_mm=1.0)}
    left = sets(off)[SOURCE_INDEX]
    assert math.hypot(left.decentre_x_mm, left.decentre_y_mm) == pytest.approx(0.1, abs=0.02)
    assert left.gap_mm == 1.0  # it cannot be moved along the axis
    assert sets.travels_xy_mm[0] == pytest.approx(0.9, abs=0.05)
    assert sets.light_before[0] < 0.7 < 0.9 < sets.light_after[0]


def test_along_the_axis_it_goes_to_where_the_beam_stands_still(relay):
    left = setter(relay, IN_XYZ)({SOURCE_INDEX: ElementErrors(gap_mm=1.0)})[SOURCE_INDEX]
    assert left.gap_mm == pytest.approx(0.1, abs=0.05)


def test_it_makes_up_for_a_lens_off_centre(relay):
    errors = {0: ElementErrors(decentre_y_mm=0.3), SOURCE_INDEX: ElementErrors()}
    sets = setter(relay, IN_XY)
    assert abs(sets(errors)[SOURCE_INDEX].decentre_y_mm) > 0.1
    assert sets.light_after[0] > sets.light_before[0]


def test_behind_a_scan_lens_alone_it_goes_to_its_place(relay):
    sets = ScannerSetter(relay, SCANNER_LIMITS, IN_XYZ)
    left = sets({SOURCE_INDEX: ElementErrors(decentre_x_mm=1.0, gap_mm=-0.5)})[SOURCE_INDEX]
    assert (left.decentre_x_mm, left.gap_mm) == (pytest.approx(0.1), pytest.approx(-0.05))
    assert not sets.light_after


def test_the_builds_are_the_same_but_for_the_scanner(relay):
    state = SCANNER_LIMITS.put_on(relay)
    sets = ScannerSetter(state, SCANNER_LIMITS, IN_XY, True, 12.0, 12.0)
    unset = as_built(state, [980.0], 6).each
    as_set = as_built(state, [980.0], 6, setter=sets).each
    figures = sets.figures(IN_XY, unset, as_set)
    assert figures.gain == pytest.approx(np.median(as_set) - np.median(unset))
    assert figures.light > figures.light_unset
    fixed = replace(SCANNER_LIMITS, source_mm=0.0, source_along_mm=0.0)
    assert as_built(fixed.put_on(relay), [980.0], 6).each != unset


def test_the_steps_say_what_to_look_at():
    figures = ScannerFigures(
        IN_XYZ, 0.1, True, travel_xy_mm=0.96, travel_z_mm=1.2, distance_mm=40.72
    )
    (across, one), (along, other) = setting_steps(figures, "the back aperture")
    assert "until the beam is centred on the back aperture" in across and one == 1.0
    assert "until the beam stands still on the back aperture" in along and other == 1.5
    assert "40.7 mm from the first lens" in setting_steps(figures, "")[1][0]
    assert setting_steps(replace(figures, moves="none"), "the back aperture") == []
    assert (figures.label, replace(figures, needs_centring=False).label) == (NEEDS, FIXED)


def test_how_it_can_be_moved_comes_from_the_form_or_a_script():
    assert SCANNER_LIMITS.source_moves == IN_XY
    assert SCANNER_LIMITS.with_source_moved().source_mm == 0.1
    assert SCANNER_LIMITS.with_source_moved().source_along_mm == 1.0
    assert limits_of({"scanner_moves": IN_XYZ}, "Scanner").source_moves == IN_XYZ
    assert limits_of({}, "Scanner").source_moves == "none"  # a search saved before it was asked
    assert limits_given({"scanner_moves": "none"}, SCANNER_LIMITS).source_moves == "none"
    with pytest.raises(ValueError, match="must be one of none, xy, xyz"):
        limits_given({"scanner_moves": "z"}, SCANNER_LIMITS)
    with pytest.raises(ValueError, match="has no 'scanner_moves'"):
        limits_given({"scanner_moves": "xy"}, BuildLimits())
