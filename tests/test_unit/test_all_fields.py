"""Changing every field at once (``core.all_fields``)."""

import pytest

from raycrafter.core import all_fields
from raycrafter.core.state import BeamField
from tests.act508 import act508_model


def test_angles_scale_from_the_outermost_field_and_keep_their_spread_through_zero():
    spread = all_fields.field_spread([-4.0, 0.0, 2.0])
    assert spread.reference == 0 and spread.ratios == pytest.approx((1.0, 0.0, -0.5))
    assert all_fields.field_spread([0.0, 0.0, 0.0], spread) == spread
    assert all_fields.field_spread([0.0, 0.0, 0.0]).ratios == (1.0, 1.0, 1.0)


def test_a_refused_value_changes_no_field():
    model = act508_model()
    model.state.fields[:] = [BeamField(angle_deg=1.0), BeamField(angle_deg=2.0)]
    with pytest.raises(ValueError):
        model.set_all_fields("angle_deg", 95.0)  # a beam at 90 degrees or more
    assert [light.angle_deg for light in model.state.fields] == [1.0, 2.0]
