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
from raycrafter.control.tools import DesignTools
from raycrafter.core import fold_mirrors
from raycrafter.core.back_aperture import back_aperture_index
from raycrafter.core.field_sweep import compute_back_aperture
from raycrafter.core.footprint_diagram import compute_footprint_diagram
from raycrafter.core.model import OpticalModel
from raycrafter.core.plot_geometry import back_aperture_text
from raycrafter.core.project_file import (
    ProjectFileError,
    load_project,
    project_from_dict,
    project_to_dict,
    save_project,
)
from raycrafter.core.state import BeamField, state_from_dict, state_to_dict

BACK_APERTURE_Z_MM = 550.0


def relay(back_aperture_z_mm: float = BACK_APERTURE_Z_MM, diameter_mm=None) -> OpticalModel:
    """A scanner, 50 and 200 mm paraxial lenses, and an aperture marked as back aperture."""
    model = OpticalModel(empty=True)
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


# ------------------------------------------------------------------ a curved mirror (#385)

MIRROR_RADIUS_MM = 300.0  # concave, f = 150 mm
MIRROR_DISTANCE_MM = 100.0  # from the source plane, where the scanned beam pivots


def curved_mirror_model(**settings) -> OpticalModel:
    """A 4 mm beam from the source plane onto a curved mirror 100 mm on, at z = 150."""
    model = OpticalModel(empty=True)
    state = model.state
    settings = {"radius_mm": MIRROR_RADIUS_MM, "diameter_mm": 25.4, **settings}
    state.elements.append(fold_mirrors.make_mirror(50.0 + MIRROR_DISTANCE_MM, **settings))
    state.source_z = 50.0
    state.image_z = 300.0
    state.fields = [BeamField(diameter_mm=4.0, wavelength_nm=550.0)]
    return model


def test_a_centred_curved_mirror_can_be_the_back_aperture():
    """The beams are looked at where they meet the real face: a chief ray from the pivot at
    angle theta meets the concave face at height y = (d - s(y)) tan theta, the face s(y) =
    R - sqrt(R^2 - y^2) nearer the light than the vertex (solved here by iteration)."""
    model = curved_mirror_model()
    model.set_back_aperture(0)
    result = compute_back_aperture(model.state, max_angle_deg=4.0, points=3)
    assert (result.element_name, result.radius_mm) == ("Concave mirror f 150 mm", 12.7)
    for angle_deg, footprint in zip(result.angles_deg, result.scan_footprints):
        height = 0.0
        for _ in range(50):
            sag = MIRROR_RADIUS_MM - math.sqrt(MIRROR_RADIUS_MM**2 - height**2)
            height = (MIRROR_DISTANCE_MM - sag) * math.tan(math.radians(abs(angle_deg)))
        assert abs(footprint.chief_ray_point[1]) == pytest.approx(height, abs=1e-9)
        assert footprint.fraction_inside == 1.0
    # The walk is that of the beam's centre, which the curved face moves a little off the chief ray
    assert result.max_walk_mm == pytest.approx(height, abs=1e-3)


def test_a_curved_mirror_as_the_back_aperture_is_saved(tmp_path):
    model = curved_mirror_model()
    model.set_back_aperture(0)
    save_project(model.state, tmp_path / "mirror.raycrafter")
    assert back_aperture_index(load_project(tmp_path / "mirror.raycrafter")) == 0


def test_a_tilted_mirror_face_cannot_be_the_back_aperture():
    """A fold mirror's or an off-axis parabola's face is tilted to the path."""
    off_axis = curved_mirror_model(**fold_mirrors.off_axis_settings(100.0, 90.0))
    with pytest.raises(ValueError, match="off-axis parabola cannot be the back aperture"):
        off_axis.set_back_aperture(0)
    with pytest.raises(ValueError, match="off-axis parabola cannot be the back aperture"):
        compute_back_aperture(off_axis.state, 0)
    data = project_to_dict(off_axis.state)
    data["elements"][0]["is_back_aperture"] = True
    with pytest.raises(ProjectFileError, match="off-axis parabola cannot be"):
        project_from_dict(data)
    fold = curved_mirror_model(radius_mm=None, incidence_deg=45.0)
    with pytest.raises(ValueError, match="fold mirror cannot be the back aperture"):
        fold.set_back_aperture(0)


def test_a_mirror_made_flat_or_off_axis_gives_up_the_roles_it_cannot_have(tmp_path):
    """Made off axis, a curved mirror stays the stop but is no longer the back aperture; made
    flat, it is neither, and the fields no longer fill a stop. The design still saves."""
    model = curved_mirror_model()
    model.set_stop(0)
    model.state.fields_fill_stop = True
    model.set_back_aperture(0)
    model.set_mirror(0, **fold_mirrors.off_axis_settings(100.0, 90.0))
    mirror = model.state.elements[0]
    assert (mirror.is_stop, mirror.is_back_aperture) == (True, False)
    model.set_back_aperture(None)
    model.set_mirror(0, off_axis_deg=0.0)
    model.set_back_aperture(0)
    model.set_mirror(0, radius_mm=None)
    assert (mirror.is_stop, mirror.is_back_aperture, model.state.fields_fill_stop) == (
        False,
        False,
        False,
    )
    save_project(model.state, tmp_path / "flat.raycrafter")
    load_project(tmp_path / "flat.raycrafter")


def test_the_footprint_on_a_centred_curved_mirror_has_its_rim():
    """#385: ``clear_radius_mm`` gives a centred curved mirror its half diameter, so the
    footprint diagram (and the phantom footprint, and the scattered light's back aperture)
    draw its rim and count the share of an even beam inside it: (12.7 / 15)^2 of a 30 mm beam
    (the face is nearly flat: the hit heights are the beam's to 0.1%)."""
    model = curved_mirror_model()
    model.state.fields = [BeamField(diameter_mm=30.0, wavelength_nm=550.0)]
    result = compute_footprint_diagram(model.state, 0)
    assert result.radius_mm == 12.7
    assert result.fraction_inside == pytest.approx((12.7 / 15.0) ** 2, abs=0.01)
