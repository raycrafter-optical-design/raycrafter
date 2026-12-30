"""A collimator is looked for as a lens that focuses; its builds are those of what will stand (#621)."""

from __future__ import annotations

import pytest

from raycrafter.core import mounting_loss
from raycrafter.core.build_limits import FROM_SOURCE, BuildLimits
from raycrafter.core.model import OpticalModel
from raycrafter.core.searched_design import as_built
from raycrafter.core.single_errors import SingleErrors
from raycrafter.core.tube_lens_request import TubeLensRequest
from raycrafter.core.turned_design import advice_for_collimator, collimating, to_judge


@pytest.fixture
def focusing():
    model = OpticalModel(empty=True)
    model.add_lens("AC254-050-A", "Thorlabs")
    model.set_field_values(0, {"diameter_mm": 10.0, "angle_deg": 0.0, "wavelength_nm": 587.6})
    model.autofocus()
    return model.state


REQUEST = TubeLensRequest(
    focal_length_mm=50.0, beam_diameter_mm=10.0, field_deg=0.0, wavelengths_nm=(587.6,)
)


def test_the_bench_turned_round_keeps_the_limits(focusing):
    limits = BuildLimits(lens_mm=0.05, source_mm=2.0, source_name=FROM_SOURCE)
    turned = collimating(limits.put_on(focusing), 0.0, 0.1, (587.6,))
    assert (turned.tolerances.decentre_mm, turned.tolerances.source_decentre_mm) == (0.05, 2.0)


def test_a_source_off_its_place_costs_what_the_page_says_it_does(focusing):
    limits = BuildLimits(0.0, 0.0, 0.0, 2.0, 0.0, FROM_SOURCE)
    judged = to_judge(limits.put_on(focusing), REQUEST)
    built = as_built(judged, (587.6,), 10)
    errors = SingleErrors(judged, (587.6,), False)
    (cost,) = [each for each in errors.costs() if each.kind == "source"]
    assert cost.lost > 0.2  # the lens is used far off its axis
    assert built.design_strehl == pytest.approx(errors.designed, abs=0.01)
    assert built.low_strehl < built.design_strehl - 0.1


def test_the_mount_of_the_form_is_the_one_that_ranks():
    mount = BuildLimits(lens_mm=0.05, tilt_arcmin=3.0).mount
    assert (mount.decentre_mm, mount.tilt_deg) == (0.05, pytest.approx(0.05))
    assert BuildLimits().mount == mounting_loss.DEFAULT_MOUNT


def test_the_advice_moves_the_source_as_far_as_its_errors_put_it(focusing):
    """#611: it was worked out with the parallel beam moved instead, and said +-0.3 mm for +-2 mm."""
    limits = BuildLimits(0.0, 0.0, 0.0, 0.0, 2.0, FROM_SOURCE)
    advice = advice_for_collimator(
        limits.put_on(focusing), REQUEST, lambda fraction, text: None, lambda: False
    )
    assert advice.focus_what == "moving the source"
    assert 1.5 <= advice.focus_travel_mm <= 3.0
