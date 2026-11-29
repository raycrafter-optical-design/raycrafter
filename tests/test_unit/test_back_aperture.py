"""The back aperture (#44): the role on an element, and the beams looked at there.

The physics check is a 4f scan relay of paraxial lenses (lesson #100): with f = 50 and
200 mm and a 3 mm beam, the chief rays of every scan angle cross the axis 200 mm behind the
second lens, where the beam is 12 mm wide.
"""

import json
import math

import numpy as np
import pytest

from raycrafter import Bench
from raycrafter.core.back_aperture import back_aperture_index
from raycrafter.core.field_sweep import compute_back_aperture
from raycrafter.core.model import OpticalModel
from raycrafter.core.plot_geometry import back_aperture_text
from raycrafter.core.project_file import load_project, project_to_dict, save_project
from raycrafter.core.state import BeamField, state_from_dict, state_to_dict
from raycrafter.mcp_server.tools import DesignTools

BACK_APERTURE_Z_MM = 550.0


def relay(back_aperture_z_mm: float = BACK_APERTURE_Z_MM, diameter_mm=None) -> OpticalModel:
    """A scanner, 50 and 200 mm paraxial lenses, and an aperture marked as back aperture."""
    model = OpticalModel(add_default_lens=False)
    model.insert_element(model.make_paraxial_lens(50.0, 100.0, 25.4))
    model.insert_element(model.make_paraxial_lens(200.0, 350.0, 25.4))
    model.insert_element(model.make_aperture(back_aperture_z_mm, diameter_mm))
    model.state.source_gap_locked = False
    model.state.source_z = 50.0
    model.state.image_z = 700.0
    model.state.fields = [BeamField(diameter_mm=3.0)]
    model.set_back_aperture(2)
    return model


def tan_deg(angle_deg: float) -> float:
    return math.tan(math.radians(angle_deg))


# ------------------------------------------------------------------------------- physics


def test_a_conjugate_plane_holds_the_magnified_beam_still():
    result = compute_back_aperture(relay().state, max_angle_deg=5.0)
    assert result.max_walk_mm == pytest.approx(0.0, abs=1e-9)
    for footprint in result.scan_footprints:
        assert footprint.chief_ray_point == pytest.approx((0.0, 0.0), abs=1e-9)
    (beam,) = result.field_footprints
    assert beam.rim_y.max() - beam.rim_y.min() == pytest.approx(12.0)
    assert np.hypot(beam.x, beam.y).max() == pytest.approx(6.0, abs=0.01)


@pytest.mark.parametrize("shift_mm", [-30.0, 20.0])
def test_away_from_the_conjugate_plane_the_beam_walks(shift_mm):
    # Behind the relay the chief ray's slope is the scanner's times 50 / 200, reversed.
    result = compute_back_aperture(relay(BACK_APERTURE_Z_MM + shift_mm).state, max_angle_deg=5.0)
    assert result.scan_centres[-1, 1] == pytest.approx(-shift_mm * tan_deg(5.0) / 4.0, abs=1e-6)
    assert result.max_walk_mm == pytest.approx(abs(shift_mm) * tan_deg(5.0) / 4.0, abs=1e-6)


@pytest.mark.parametrize("diameter_mm", [6.0, 9.0])
def test_the_share_inside_is_the_ratio_of_the_areas(diameter_mm):
    result = compute_back_aperture(relay(diameter_mm=diameter_mm).state)
    (beam,) = result.field_footprints
    assert beam.fraction_inside == pytest.approx((diameter_mm / 12.0) ** 2, abs=0.005)
    assert beam.rim_y.max() == pytest.approx(6.0)  # what the aperture cuts off is still shown


def test_an_open_aperture_changes_no_light_and_gives_what_a_lens_there_gets():
    open_plane = compute_back_aperture(relay(diameter_mm=None).state, max_angle_deg=3.0)
    assert open_plane.radius_mm is None
    assert open_plane.field_footprints[0].fraction_inside == 1.0
    wide = compute_back_aperture(relay(diameter_mm=40.0).state, max_angle_deg=3.0)
    np.testing.assert_allclose(open_plane.scan_centres, wide.scan_centres, atol=1e-9)


def test_a_lens_can_be_the_back_aperture():
    model = relay()
    model.delete_element(2)
    model.insert_element(model.make_paraxial_lens(16.0, BACK_APERTURE_Z_MM, 10.0))
    result = compute_back_aperture(model.state, 2, max_angle_deg=5.0)
    assert result.radius_mm == 5.0
    assert result.max_walk_mm == pytest.approx(0.0, abs=1e-9)
    assert result.field_footprints[0].fraction_inside == pytest.approx((5.0 / 6.0) ** 2, abs=0.005)


def test_light_lost_before_the_plane_is_not_shown():
    model = relay()
    model.insert_element(model.make_aperture(200.0, 0.0))  # closed, between the lenses
    result = compute_back_aperture(model.state)
    (beam,) = result.field_footprints
    assert beam.x.size == 0 and beam.fraction_inside == 0.0
    assert np.isnan(beam.rim_y).all() and math.isnan(beam.centre[0])
    assert math.isnan(result.max_walk_mm)
    assert "the beam is lost" in back_aperture_text(result)


def test_with_nothing_marked_the_result_says_so():
    result = compute_back_aperture(OpticalModel().state)
    assert result.unavailable_reason == "No element is marked as the back aperture"
    assert result.field_footprints == [] and math.isnan(result.max_walk_mm)
    assert result.scan_centres.shape == (0, 2)


@pytest.mark.parametrize("arguments", [{"points": 4}, {"points": 1}, {"max_angle_deg": 0.0}])
def test_a_range_that_makes_no_sense_is_refused(arguments):
    with pytest.raises(ValueError):
        compute_back_aperture(relay().state, **arguments)
    with pytest.raises(IndexError):
        compute_back_aperture(relay().state, 9)


# ------------------------------------------------------------------------------ the role


def test_only_one_element_is_the_back_aperture():
    model = relay()
    model.set_back_aperture(0)
    assert [element.is_back_aperture for element in model.state.elements] == [True, False, False]
    model.set_back_aperture(None)
    assert back_aperture_index(model.state) is None
    with pytest.raises(IndexError):
        model.set_back_aperture(3)


def test_the_role_follows_its_element_and_changes_no_light():
    model = relay()
    before = model.trace_fast().spot.position_y
    model.set_back_aperture(None)
    np.testing.assert_array_equal(model.trace_fast().spot.position_y, before)
    model.set_back_aperture(2)
    model.insert_element(model.make_aperture(200.0))
    assert back_aperture_index(model.state) == 3


def test_replacing_the_lens_passes_the_role_on():
    model = OpticalModel()
    model.set_back_aperture(0)
    model.replace_lens(0, model.make_lens("AC254-100-A"))
    assert back_aperture_index(model.state) == 0


def test_a_plossl_pair_gets_one_back_aperture():
    model = OpticalModel()
    model.set_back_aperture(0)
    model.make_plossl(0)
    assert [element.is_back_aperture for element in model.state.elements] == [True, False]


def test_it_is_saved_with_the_design_and_undone(tmp_path):
    model = relay()
    assert state_from_dict(state_to_dict(model.state)) == model.state
    path = tmp_path / "relay.raycrafter"
    save_project(model.state, path)
    assert back_aperture_index(load_project(path)) == 2

    model = OpticalModel()
    model.record_undo_step()
    model.set_back_aperture(0)
    model.record_undo_step()
    model.undo()
    assert back_aperture_index(model.state) is None


def test_a_version_7_project_opens_with_none(tmp_path):
    data = project_to_dict(OpticalModel().state)
    data["format_version"] = 7
    del data["elements"][0]["is_back_aperture"]
    path = tmp_path / "old.raycrafter"
    path.write_text(json.dumps(data), encoding="utf-8")
    assert back_aperture_index(load_project(path)) is None


# ------------------------------------------------------------------------ scripts and agents


def test_bench_and_agent_tools():
    bench = Bench()
    assert bench.back_aperture_footprint().unavailable_reason
    bench.set_back_aperture(0)
    assert bench.elements[0].is_back_aperture
    assert bench.back_aperture_footprint().element_index == 0

    tools = DesignTools(relay())
    assert tools.get_design()["elements"][2]["is_back_aperture"]
    result = tools.get_back_aperture(max_angle_deg=5.0, points=3)
    assert result["max_walk_mm"] == 0.0
    assert result["fields"][0]["rim_y_range_mm"] == pytest.approx([-6.0, 6.0])
    json.dumps(result, allow_nan=False)
    with pytest.raises(ValueError, match="no element 7"):
        tools.set_back_aperture(7)
    assert tools.set_back_aperture()["elements"][2]["is_back_aperture"] is False
