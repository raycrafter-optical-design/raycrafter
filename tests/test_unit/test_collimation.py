"""Readouts for collimated output (#39).

The physics checks are pairs of paraxial lenses at the sum of their focal lengths: the
output is collimated, its width scales by |f2 / f1| and its angle by -f1 / f2.
"""

import json
import math

import pytest

from raycrafter.control.tools import DesignTools
from raycrafter.core.collimation import (
    CUT_EDGE,
    EDGE,
    GAUSSIAN_WIDTH,
    PARTLY_CUT,
    compute_collimation,
    launched_diameter_mm,
)
from raycrafter.core.model import OpticalModel
from raycrafter.core.plot_geometry import collimation_text, collimation_tooltip
from raycrafter.core.state import BeamField, BeamProfile, ObjectPoint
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


def measured(model: OpticalModel, *irises_mm: tuple[float, float], fill_factor=None, **beam):
    """What is measured of ``telescope()``'s one beam (``beam``) behind irises (z, diameter)."""
    for z_mm, diameter_mm in irises_mm:
        model.insert_element(model.make_aperture(z_mm, diameter_mm))
    model.state.fields = [BeamField(**beam)]
    if fill_factor is not None:
        model.state.beam_profile = BeamProfile.GAUSSIAN
        model.state.gaussian_fill_factor = fill_factor
    return compute_collimation(model.state)


@pytest.mark.parametrize(
    ("irises_mm", "width_mm"),
    [
        ([], 25.4),  # the first lens cuts it
        ([(20.0, 6.0)], 6.0),
        ([(220.0, 4.0)], 8.0),  # behind the second lens, where the beam is half as wide
        ([(20.0, 12.0), (220.0, 4.0)], 8.0),
        ([(20.0, 0.5)], 0.5),
    ],
)
def test_a_cut_beam_is_compared_with_the_light_that_gets_through(irises_mm, width_mm):
    """The cut output over the whole input read e.g. 1.25x for a 3x relay."""
    result = measured(telescope(), *irises_mm, diameter_mm=80.0)
    assert result.diameter_ratio == pytest.approx(0.5, rel=1e-6)
    assert result.input_diameter_mm == pytest.approx(width_mm, rel=0.02)
    assert result.width_is == EDGE


def test_a_beam_cut_on_one_side():
    """Two discs of 10 mm, 8 mm apart: what gets through is 6 mm by 2 mm."""
    result = measured(telescope(), (20.0, 10.0), diameter_mm=10.0, offset_mm=8.0)
    assert result.diameter_ratio == pytest.approx(0.5, rel=1e-6)
    assert 4.5 < result.input_diameter_mm <= 6.0


def test_a_sliver_of_light_has_no_width():
    result = measured(telescope(), (20.0, 10.0), diameter_mm=10.0, offset_mm=9.99999)
    assert math.isnan(result.output_diameter_mm) and math.isnan(result.diameter_ratio)
    assert result.unavailable_reason and result.width_is == ""


def test_each_field_is_compared_with_its_own_light():
    """A 6 degree beam is cut by the second lens on one side, the straight one is not."""
    model = telescope()
    model.state.fields = [BeamField(diameter_mm=20.0, angle_deg=angle) for angle in (0.0, 6.0)]
    inputs = []
    for number in (0, 1):
        model.state.selected_field_index = number
        result = compute_collimation(model.state)
        inputs.append(result.input_diameter_mm)
        assert result.diameter_ratio == pytest.approx(0.5, rel=0.02)
    assert inputs[0] == pytest.approx(20.0) and inputs[1] < 19.0


def test_a_cut_beam_that_does_not_leave_parallel():
    """One thin lens: as wide behind it as in front, whether it focuses or diverges the light."""
    for focal_length_mm in (100.0, -100.0):
        model = OpticalModel(empty=True)
        model.insert_element(model.make_paraxial_lens(focal_length_mm, 50.0, 25.4))
        result = measured(model, diameter_mm=40.0)
        assert not result.is_collimated and math.isnan(result.angular_magnification)
        assert result.output_diameter_mm == pytest.approx(25.4, rel=0.006)
        assert result.diameter_ratio == pytest.approx(1.0, rel=1e-6)


@pytest.mark.parametrize(
    ("fill_factor", "iris_mm", "width_mm", "width_is"),
    [
        (1.0, None, 10.0, GAUSSIAN_WIDTH),  # its edge is the 1/e^2 diameter
        (0.4, None, 4.0, GAUSSIAN_WIDTH),
        (2.0, None, 10.0, CUT_EDGE),  # overfilled: its own edge cuts it first
        (0.4, 5.0, 4.0, GAUSSIAN_WIDTH),  # the iris is wider than the 1/e^2 diameter
        (0.4, 3.0, 3.0, CUT_EDGE),  # a hard edge, not 3 mm times something
    ],
)
def test_the_width_of_a_gaussian_beam(fill_factor, iris_mm, width_mm, width_is):
    irises = [] if iris_mm is None else [(20.0, iris_mm)]
    result = measured(telescope(), *irises, fill_factor=fill_factor, diameter_mm=10.0)
    assert result.input_diameter_mm == pytest.approx(width_mm, rel=0.006)
    assert result.output_diameter_mm == pytest.approx(width_mm / 2.0, rel=0.006)
    assert result.width_is == width_is
    assert result.diameter_ratio == pytest.approx(0.5, rel=1e-6)


def test_a_gaussian_beam_cut_on_one_side_and_one_only_its_skirt_of_which_gets_through():
    beside = measured(
        telescope(), (20.0, 4.0), fill_factor=0.4, diameter_mm=10.0, offset_mm=2.0
    )  # discs of 4 mm, 2 mm apart: 2 sqrt(3) mm by 2 mm
    assert beside.width_is == PARTLY_CUT
    assert beside.input_diameter_mm == pytest.approx(2.0 * math.sqrt(3.0), rel=0.05)
    skirt = measured(telescope(), (20.0, 2.0), fill_factor=0.4, diameter_mm=10.0, offset_mm=3.5)
    assert skirt.width_is == CUT_EDGE
    assert skirt.input_diameter_mm == pytest.approx(2.0, rel=0.01)


def test_the_galvo_pair_shows_the_beam_as_wide_as_its_box():
    """Its rays go to 1.5 times the 1/e^2 radius; "Ø21.2 mm (3.00x)" stood beside 5.7 mm."""
    model = OpticalModel()
    model.new_design_from_example("Galvo pair, scan and tube lens")
    result = compute_collimation(model.state)
    typed_mm = model.state.selected_field.diameter_mm
    assert result.input_diameter_mm == pytest.approx(typed_mm, rel=1e-3)
    assert result.output_diameter_mm == pytest.approx(3.004 * typed_mm, rel=1e-3)
    assert "at 1/e²" in collimation_text(result) and "at 1/e²" in collimation_tooltip(result)
    assert DesignTools(model).get_collimation()["width_is"] == result.width_is


def test_the_whole_launched_beam_whatever_cuts_it():
    model = telescope()
    measured(model, (20.0, 6.0), diameter_mm=30.0)
    assert launched_diameter_mm(model.state) == pytest.approx(30.0)
