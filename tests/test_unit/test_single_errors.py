"""One error at a time, judged as the simulated builds are (#622)."""

from __future__ import annotations

import numpy as np
import pytest

from raycrafter.core.build_limits import SCANNER_LIMITS, BuildLimits, limits_of
from raycrafter.core.model import OpticalModel
from raycrafter.core.single_errors import KIND, SingleErrors, room


@pytest.fixture(scope="module")
def errors() -> SingleErrors:
    model = OpticalModel(empty=True)
    model.add_lens("AC254-100-A", "Thorlabs")
    model.set_field_values(0, {"diameter_mm": 10.0, "angle_deg": 2.0, "wavelength_nm": 587.6})
    model.autofocus()
    return SingleErrors(BuildLimits(lens_mm=1.0).put_on(model.state), [587.6], parallel=False)


def test_the_costs_are_in_order_and_at_the_limits_asked_for(errors):
    costs = errors.costs()
    assert [cost.lost for cost in costs] == sorted((cost.lost for cost in costs), reverse=True)
    lens = next(cost for cost in costs if cost.kind == "lens")
    assert lens.limit == 1.0 and "AC254-100-A" in lens.part
    assert next(cost for cost in costs if cost.kind == "tilt").limit == pytest.approx(10.0)


def test_a_curve_begins_at_the_design_and_meets_the_cost_at_its_limit(errors):
    lost = next(cost.lost for cost in errors.costs() if cost.kind == "lens")
    at, strehls = errors.curve(KIND["lens"], 1.0)
    assert at[0] == 0.0 and strehls[0] == pytest.approx(errors.designed)
    assert errors.designed - strehls[-1] == pytest.approx(lost, abs=1e-6)


def test_the_room_is_where_the_curve_has_lost_that_much():
    at, strehls = np.array([0.0, 1.0, 2.0]), np.array([0.9, 0.86, 0.80])
    assert room(at, strehls, 0.05) == pytest.approx(1.0 + 0.01 / 0.06)
    assert room(at, strehls, 0.5) == np.inf


def test_a_scanner_is_set_to_its_place_and_an_old_result_keeps_its_limits():
    assert SCANNER_LIMITS.can_set_source and not BuildLimits().can_set_source
    closer = SCANNER_LIMITS.with_source_set()
    assert (closer.source_mm, closer.source_along_mm) == (0.1, 0.1)
    assert closer.lens_along_mm == SCANNER_LIMITS.lens_along_mm == 0.5
    assert limits_of({}, "Beam").lens_along_mm == 0.1
