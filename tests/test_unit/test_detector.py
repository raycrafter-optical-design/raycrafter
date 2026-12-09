"""The detector on the image plane: its settings, the light counted on it, files and undo."""

import json

import numpy as np
import pytest

from raycrafter.control.tools import DesignTools
from raycrafter.core import analysis, detector
from raycrafter.core.model import OpticalModel
from raycrafter.core.plot_geometry import axis_ranges, detector_fraction_text
from raycrafter.core.project_file import (
    FORMAT_VERSION,
    ProjectFileError,
    load_project,
    project_to_dict,
    save_project,
)
from raycrafter.core.scene import DETECTOR, build_scene
from raycrafter.core.state import (
    BeamField,
    Detector,
    DetectorShape,
    state_from_dict,
    state_to_dict,
)
from raycrafter.report import build_report_html
from tests.act508 import act508_bench, act508_model

FOCAL_LENGTH_MM = 100.0
LENS_Z_MM = 50.0
BEAM_DIAMETER_MM = 10.0
DEFOCUS_MM = 40.0  # the image plane this far in front of the focus
# A perfect lens then fills a uniform disc of this radius on the image plane.
SPOT_RADIUS_MM = 0.5 * BEAM_DIAMETER_MM * DEFOCUS_MM / FOCAL_LENGTH_MM


def defocused_model() -> OpticalModel:
    """A collimated beam through a paraxial lens, with a disc of light on the image plane."""
    model = act508_model()
    while model.state.elements:
        model.delete_element(0)
    model.insert_element(model.make_paraxial_lens(FOCAL_LENGTH_MM, LENS_Z_MM, 25.4))
    model.state.fields = [BeamField(diameter_mm=BEAM_DIAMETER_MM)]
    model.state.image_z = LENS_Z_MM + FOCAL_LENGTH_MM - DEFOCUS_MM
    return model


def fraction(model: OpticalModel) -> float:
    return model.compute_detector()[0].fraction


@pytest.mark.parametrize("diameter_mm", [0.8, 1.5, 3.0])
def test_a_round_detector_inside_the_spot_catches_the_ratio_of_the_areas(diameter_mm):
    model = defocused_model()
    model.set_detector(diameter_mm=diameter_mm)
    expected = (0.5 * diameter_mm / SPOT_RADIUS_MM) ** 2
    assert fraction(model) == pytest.approx(expected, abs=0.005)


def test_a_rectangular_detector_inside_the_spot_catches_its_area_of_the_disc():
    model = defocused_model()
    model.set_detector(width_mm=2.4, height_mm=1.6)  # its corners are inside the disc
    expected = 2.4 * 1.6 / (np.pi * SPOT_RADIUS_MM**2)
    assert fraction(model) == pytest.approx(expected, abs=0.005)


def test_a_detector_larger_than_the_spot_catches_all_the_light():
    model = defocused_model()
    model.set_detector(diameter_mm=2.1 * SPOT_RADIUS_MM)
    assert fraction(model) == 1.0


def test_light_cut_off_by_an_aperture_counts_as_lost():
    model = defocused_model()
    model.set_detector(diameter_mm=20.0)
    aperture = model.make_aperture(20.0, 0.5 * BEAM_DIAMETER_MM)  # passes a quarter
    model.insert_element(aperture)
    assert fraction(model) == pytest.approx(0.25, abs=0.005)


def test_a_closed_aperture_leaves_no_light_on_the_detector():
    model = defocused_model()
    model.set_detector(diameter_mm=20.0)
    model.insert_element(model.make_aperture(20.0, 0.0))
    (light,) = model.compute_detector()
    assert light.fraction == 0.0
    assert light.x.size == 0


def test_each_field_has_its_own_fraction():
    model = defocused_model()
    model.set_detector(diameter_mm=6.0)
    model.state.fields.append(BeamField(diameter_mm=BEAM_DIAMETER_MM, angle_deg=8.0))
    on_axis, off_axis = model.compute_detector()
    assert on_axis.fraction == 1.0
    assert off_axis.fraction < 0.5


def test_the_fast_trace_counts_the_same_light_and_leaves_the_rest_alone():
    model = defocused_model()
    plain = model.trace_fast(detector.DETECTOR_RAYS)
    assert plain.detector_light is None  # there is no detector

    model.set_detector(diameter_mm=1.5)
    assert model.trace_fast().detector_light is None  # not asked for
    with_detector = model.trace_fast(detector.DETECTOR_RAYS)
    assert with_detector.detector_light[0].fraction == fraction(model)
    np.testing.assert_allclose(with_detector.spot.x, plain.spot.x)
    np.testing.assert_allclose(with_detector.paths[0].y, plain.paths[0].y)
    assert with_detector.chief_ray_image_points == plain.chief_ray_image_points


def test_computing_the_light_needs_a_detector():
    with pytest.raises(ValueError, match="no detector"):
        analysis.compute_detector(defocused_model().state)


def test_the_shape_follows_from_the_sizes_given_and_others_are_kept():
    model = act508_model()
    assert model.set_detector().shape == DetectorShape.ROUND
    rectangle = model.set_detector(width_mm=13.3, height_mm=8.0)
    assert rectangle.shape == DetectorShape.RECTANGLE
    assert rectangle.size_text == "13.3 × 8 mm"
    assert (rectangle.half_width_mm, rectangle.half_height_mm) == (6.65, 4.0)
    round_again = model.set_detector(shape="round")
    assert round_again.diameter_mm == Detector().diameter_mm
    assert model.set_detector(shape="rectangle").width_mm == 13.3


@pytest.mark.parametrize(
    "settings",
    [
        {"diameter_mm": 0.0},
        {"width_mm": -1.0},
        {"height_mm": float("nan")},
        {"shape": "hexagon"},
        {"diameter_mm": 5.0, "width_mm": 5.0},
    ],
)
def test_impossible_settings_are_refused_and_change_nothing(settings):
    model = act508_model()
    with pytest.raises(ValueError):
        model.set_detector(**settings)
    assert model.state.detector is None


def test_removing_a_detector_that_is_not_there_is_refused():
    with pytest.raises(ValueError, match="no detector"):
        act508_model().remove_detector()


def test_placing_a_detector_moves_the_image_plane_but_not_into_the_bench():
    model = defocused_model()
    assert model.place_detector(200.0)
    assert model.state.image_z == 200.0 and model.state.detector == Detector()

    model.set_detector(diameter_mm=3.0)
    assert model.place_detector(0.0, max_z_mm=400.0)
    assert model.state.image_z > model.state.last_back_z()
    assert model.state.detector.diameter_mm == 3.0  # an existing detector is kept
    model.place_detector(900.0, max_z_mm=400.0)
    assert model.state.image_z == 400.0


def test_a_chosen_detector_can_be_placed():
    model = defocused_model()
    chosen = detector.changed_detector(Detector(), width_mm=4.0, height_mm=3.0)
    model.place_detector(200.0, new_detector=chosen)
    assert model.state.detector == chosen
    assert chosen.shape == DetectorShape.RECTANGLE


@pytest.mark.parametrize("locked, held", [(True, False), (False, True)])
def test_a_fixed_image_plane_takes_the_detector_where_it_is(locked, held):
    model = defocused_model()
    model.state.image_gap_locked = locked
    image_z = model.state.image_z
    assert not model.place_detector(300.0, image_fixed=held)
    assert model.state.image_z == image_z
    assert model.state.detector is not None


def test_adding_a_detector_can_be_undone():
    model = defocused_model()
    model.clear_undo_history()
    model.set_detector(diameter_mm=3.0)
    model.record_undo_step()
    model.set_detector(diameter_mm=4.0)
    model.record_undo_step()
    model.undo()
    assert model.state.detector.diameter_mm == 3.0
    model.undo()
    assert model.state.detector is None
    model.redo()
    assert model.state.detector.diameter_mm == 3.0


def test_a_detector_is_saved_in_the_project(tmp_path):
    model = defocused_model()
    model.set_detector(width_mm=13.3, height_mm=8.0)
    save_project(model.state, tmp_path / "design.raycrafter")
    assert load_project(tmp_path / "design.raycrafter").detector == model.state.detector

    model.remove_detector()
    save_project(model.state, tmp_path / "design.raycrafter")
    assert load_project(tmp_path / "design.raycrafter").detector is None


def test_an_older_project_opens_without_a_detector(tmp_path):
    data = project_to_dict(defocused_model().state)
    del data["detector"]
    data["format_version"] = 5
    path = tmp_path / "old.raycrafter"
    path.write_text(json.dumps(data))
    assert FORMAT_VERSION > 5
    assert load_project(path).detector is None


def test_a_project_with_an_impossible_detector_is_refused(tmp_path):
    model = defocused_model()
    model.set_detector()
    data = project_to_dict(model.state)
    data["detector"]["diameter_mm"] = -2.0
    path = tmp_path / "bad.raycrafter"
    path.write_text(json.dumps(data))
    with pytest.raises(ProjectFileError, match="detector"):
        load_project(path)


# ------------------------------------------------------- scripts, agents, report and 3D


def test_a_script_adds_reads_and_removes_the_detector():
    bench = act508_bench()
    assert bench.detector is None
    with pytest.raises(ValueError, match="no detector"):
        bench.detector_fractions()

    assert bench.set_detector(diameter_mm=40.0) == bench.detector
    assert bench.detector.diameter_mm == 40.0 and bench.detector.width_mm is None
    assert bench.detector_fractions() == [1.0]
    assert type(bench.detector_fractions()[0]) is float
    bench.set_detector(width_mm=0.001, height_mm=0.001)
    assert bench.detector.shape == "rectangle" and bench.detector.diameter_mm is None
    assert bench.detector_fractions()[0] < 0.5

    bench.remove_detector()
    assert bench.detector is None
    with pytest.raises(ValueError, match="no detector"):
        bench.remove_detector()


def test_agent_tools_report_the_detector():
    tools = DesignTools(act508_model())
    assert tools.get_design()["detector"] is None
    assert tools.get_detector()["fields"] == []
    design = tools.set_detector(width_mm=13.3, height_mm=8.0)
    assert design["detector"] == {
        "shape": "rectangle",
        "width_mm": 13.3,
        "height_mm": 8.0,
        "acceptance_na": None,  # light at any angle
    }
    result = tools.get_detector()
    assert result["fields"][0]["fraction_on_detector"] == 1.0
    json.dumps(result, allow_nan=False)
    with pytest.raises(ValueError, match="detector"):
        DesignTools(act508_model()).get_plot("detector")


def test_the_detector_survives_being_sent_to_another_process():
    model = defocused_model()
    model.set_detector(width_mm=3.0, height_mm=2.0)
    sent = json.loads(json.dumps(state_to_dict(model.state)))
    assert state_from_dict(sent).detector == model.state.detector


def test_the_report_and_the_3d_scene_show_the_detector():
    model = defocused_model()
    without = build_report_html(model)
    assert "On detector" not in without
    assert not [each for each in build_scene(model.state).objects if each.kind == DETECTOR]

    model.set_detector(diameter_mm=2.0)
    page = build_report_html(model)
    assert "On detector" in page and "light on it" in page
    (plate,) = [each for each in build_scene(model.state).objects if each.kind == DETECTOR]
    vertices = plate.meshes[0].vertices
    assert np.all(vertices[:, 2] == model.state.image_z)
    assert np.max(np.hypot(vertices[:, 0], vertices[:, 1])) == pytest.approx(1.0)


@pytest.mark.parametrize(
    "share, text", [(0.0, "0%"), (0.002, "<1%"), (0.424, "42%"), (0.996, ">99%"), (1.0, "100%")]
)
def test_the_share_of_light_is_written_in_whole_percent(share, text):
    assert detector_fraction_text(share) == text


def test_the_side_view_axes_grow_to_hold_a_tall_detector():
    model = defocused_model()
    model.set_detector(diameter_mm=100.0)
    _z_range, (_y_min, y_max) = axis_ranges(model.state)
    assert y_max > 50.0


def test_a_detector_does_not_count_as_a_change_to_an_imported_design(tmp_path):
    model = defocused_model()
    model.save_zmx(str(tmp_path / "design.zmx"))
    model.load_zmx(str(tmp_path / "design.zmx"))
    model.set_detector()
    assert model.state.modified_since_import() is False
