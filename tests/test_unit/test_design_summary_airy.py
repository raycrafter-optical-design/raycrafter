"""The design summary's Airy radius: none for collimated output that comes to no focus (#562)."""

import pytest

from raycrafter.core import examples
from raycrafter.core.design_summary import compute_design_summary
from raycrafter.core.examples import EXAMPLES


@pytest.mark.parametrize("example", ["galilean_beam_expander", "scan_relay"])
def test_collimated_output_has_no_airy_radius(example):
    # Their NA is about 0, which gave rings of up to 90 mm before #562.
    summary = compute_design_summary(getattr(examples, example)())

    assert summary.airy_radius_um
    assert all(radius is None for radius in summary.airy_radius_um)
    assert all(widths is None for widths in summary.airy_half_widths_um)


def test_a_telescope_that_comes_to_a_focus_keeps_its_airy_radius():
    summary = compute_design_summary(EXAMPLES["Galilean telescope"]())

    assert summary.airy_radius_um[0] == pytest.approx(2.37, abs=0.01)
