"""Readouts for collimated output (#39).

The physics checks are pairs of paraxial lenses at the sum of their focal lengths: the
output is collimated, its width scales by |f2 / f1| and its angle by -f1 / f2.
"""

import json
import math

import pytest

from raycrafter.control.tools import DesignTools
from raycrafter.core.collimation import compute_collimation
from raycrafter.core.model import OpticalModel
from raycrafter.core.plot_geometry import collimation_text
from raycrafter.core.state import BeamField, ObjectPoint
from raycrafter.report import build_report_html
from tests.act508 import act508_bench, act508_model


def telescope(second_focal_length_mm: float = 50.0) -> OpticalModel:
    """f = 100 mm then a second paraxial lens, at the sum of their focal lengths."""
    model = OpticalModel(empty=True)
    model.insert_element(model.make_paraxial_lens(100.0, 50.0, 25.4))
    second_z = 150.0 + second_focal_length_mm
    model.insert_element(model.make_paraxial_lens(second_focal_length_mm, second_z, 25.4))
    model.state.image_z = second_z + 100.0
    return model


@pytest.mark.parametrize("focal_length_mm", [50.0, -50.0, 200.0])
def test_a_paraxial_telescope(focal_length_mm):
    result = compute_collimation(telescope(focal_length_mm).state)
    ratio = abs(focal_length_mm) / 100.0
    assert result.divergence_urad == pytest.approx(0.0, abs=1e-3)
    assert result.is_collimated
    assert result.input_diameter_mm == pytest.approx(10.0)
    assert result.output_diameter_mm == pytest.approx(10.0 * ratio)
    assert result.diameter_ratio == pytest.approx(ratio)
    assert result.angular_magnification == pytest.approx(-100.0 / focal_length_mm, rel=1e-6)
    expected_urad = 1.22 * 555e-6 / (10.0 * ratio) * 1e6
    assert result.diffraction_angle_urad == pytest.approx(expected_urad)


def test_a_tilted_beam_is_not_counted_wider_than_it_is():
    model = telescope()
    model.state.fields[0].angle_deg = 3.0
    result = compute_collimation(model.state)
    assert result.is_collimated
    assert result.diameter_ratio == pytest.approx(0.5, rel=2e-3)


def test_a_focused_beam_is_not_collimated():
    result = compute_collimation(act508_model().state)  # one 200 mm lens, a 10 mm beam
    assert not result.is_collimated
    assert math.isnan(result.angular_magnification)
    # Rays of a uniform cone of half-angle 5 / 200: RMS angle about 1 / sqrt(2) of that.
    assert result.divergence_urad == pytest.approx(25000.0 / math.sqrt(2.0), rel=0.1)
    assert collimation_text(result).startswith("not collimated")


def test_it_agrees_with_the_gap_optimisation():
    model = OpticalModel(empty=True)
    model.add_lens("AC254-100-A")
    model.add_lens("AC254-050-A")
    found = model.optimise_gap(0, "collimate")
    model.apply_gap_optimisation(found)
    result = compute_collimation(model.state)
    assert result.divergence_urad == pytest.approx(found.merit_after, rel=1e-3)
    assert result.is_collimated


def test_an_object_at_the_focus_gives_collimated_light_with_no_input_width():
    model = OpticalModel(empty=True)
    model.insert_element(model.make_paraxial_lens(100.0, 200.0, 25.4))
    model.state.fields = [ObjectPoint(numerical_aperture=0.05)]
    model.state.source_gap_locked = False
    model.state.source_z = 100.0
    result = compute_collimation(model.state)
    assert result.is_collimated
    assert result.output_diameter_mm == pytest.approx(200.0 * math.tan(math.asin(0.05)))
    assert math.isnan(result.diameter_ratio) and math.isnan(result.angular_magnification)


def test_with_no_lens_or_no_light_it_says_so():
    empty = OpticalModel(empty=True)
    assert compute_collimation(empty.state).unavailable_reason == "No lens on the bench"
    model = telescope()
    model.insert_element(model.make_aperture(120.0, 0.0))
    result = compute_collimation(model.state)
    assert result.unavailable_reason == "No light gets through" and not result.is_collimated
    assert collimation_text(result) == "No light gets through"


def test_scripts_agents_and_the_report():
    assert not act508_bench().collimation().is_collimated
    tools = DesignTools(telescope())
    output = tools.get_collimation()
    assert output["diameter_ratio"] == 0.5 and output["angular_magnification"] == -2.0
    json.dumps(output, allow_nan=False)

    collimated = build_report_html(telescope())
    assert '<span class="label">Output</span>' in collimated
    assert "collimated" in collimated and "image-plane plots say little" in collimated
    focused = build_report_html(act508_model())
    assert '<span class="label">Output</span>' not in focused


def test_a_beam_with_vergence_is_measured_at_the_source_plane():
    model = telescope()
    model.state.fields = [BeamField(diameter_mm=8.0, vergence_dioptres=0.5)]
    assert compute_collimation(model.state).input_diameter_mm == pytest.approx(8.0, rel=1e-6)


def test_a_beam_the_scanners_cut_is_compared_with_the_light_that_gets_through(tmp_path):
    """The galvo pair's mirrors cut the beam: its cut output over the whole input read 2.56x, and
    2.48x once a ZMX file had made the mirrors' plates rectangles. The relay is 3x."""
    model = OpticalModel()
    model.new_design_from_example("Galvo pair, scan and tube lens")
    model.save_zmx(tmp_path / "pair.zmx")
    imported = OpticalModel()
    imported.load_zmx(tmp_path / "pair.zmx")
    for state in (model.state, imported.state):
        result = compute_collimation(state)
        assert result.diameter_ratio == pytest.approx(3.004, abs=0.001)
        assert result.diameter_ratio == pytest.approx(-1.0 / result.angular_magnification, rel=1e-3)
