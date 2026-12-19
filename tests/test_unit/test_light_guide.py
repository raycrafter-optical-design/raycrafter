"""The end of a light guide as the design's light (#330): the points it makes, the rules that
keep them its own, its file, and the light it sends through an objective."""

import copy
import json
import math

import numpy as np
import pytest

from raycrafter.api import Bench
from raycrafter.core import examples, fields, scan_mirror, stop
from raycrafter.core.aberrated_lens_fit import fit_beams_to_lens
from raycrafter.core.beam_profile import is_gaussian, ray_weights, set_beam_profile
from raycrafter.core.collection import compute_collection
from raycrafter.core.field_launch import (
    launch_from_point,
)
from raycrafter.core.light_guide import emission_weights, fields_match_guide, set_light_guide
from raycrafter.core.media import SOURCE_GAP_INDEX
from raycrafter.core.model import OpticalModel
from raycrafter.core.optic_builder import build_optic
from raycrafter.core.placement import set_lens_aberrations
from raycrafter.core.project_file import ProjectFileError, project_from_dict, project_to_dict
from raycrafter.core.state import BeamProfile, LensAberrations, LightGuide, ObjectPoint
from raycrafter.core.stop import filled_stop
from raycrafter.core.zmx_export import writes_gaussian_apodization
from raycrafter.core.zmx_left_out import left_out_of_zmx
from tests.act508 import act508_model
from tests.test_unit.test_collection import BACK_APERTURE_RADIUS_MM, FOCAL_LENGTH_MM, relay


def core_and_na(guide: LightGuide | dict | None) -> tuple[float, float]:
    """A guide's core diameter and NA, whether a ``LightGuide`` or as a file or agent has it."""
    assert guide is not None
    if isinstance(guide, dict):
        return guide["diameter_mm"], guide["numerical_aperture"]
    return guide.diameter_mm, guide.numerical_aperture


def guide_model(diameter_mm: float = 0.4, numerical_aperture: float = 0.22) -> OpticalModel:
    model = act508_model()
    model.set_light_guide(diameter_mm, numerical_aperture)
    return model


def test_a_guide_makes_object_points_at_its_centre_and_rim_with_gaussian_light():
    model = act508_model()  # beams on the first lens
    model.set_light_guide(0.4, 0.22)
    state = model.state
    assert core_and_na(state.light_guide) == (0.4, 0.22)
    assert [light.height_y_mm for light in state.fields] == [0.0, 0.2, -0.2]
    assert all(isinstance(light, ObjectPoint) for light in state.fields)
    assert {light.numerical_aperture for light in state.fields} == {0.22}
    assert state.source_z < state.first_surface_z()  # an object in front of the lens
    assert state.beam_profile == BeamProfile.GAUSSIAN and is_gaussian(state)


def test_its_points_have_every_wavelength_and_change_wavelength_together():
    model = guide_model()
    model.set_field_wavelengths([500.0, 600.0])
    state = model.state
    assert [(light.height_y_mm, light.wavelength_nm) for light in state.fields] == [
        (0.0, 500.0),
        (0.0, 600.0),
        (0.2, 500.0),
        (0.2, 600.0),
        (-0.2, 500.0),
        (-0.2, 600.0),
    ]
    model.set_field_value(3, "wavelength_nm", 650.0)
    assert [light.wavelength_nm for light in state.fields] == [500.0, 650.0] * 3
    assert fields_match_guide(state)


def test_the_guide_sets_its_points_and_their_number():
    model = guide_model()
    for attribute in ("numerical_aperture", "height_y_mm", "height_x_mm"):
        with pytest.raises(ValueError, match="light guide sets"):
            model.set_field_value(0, attribute, 0.3)
    with pytest.raises(ValueError, match="light guide makes"):
        model.add_field()
    with pytest.raises(ValueError, match="light guide makes"):
        model.remove_fields([1])
    assert len(model.state.fields) == 3


def test_changing_it_moves_its_points_and_a_refused_change_changes_nothing():
    model = guide_model()
    model.set_light_guide(diameter_mm=2.0)
    assert [light.height_y_mm for light in model.state.fields] == [0.0, 1.0, -1.0]
    assert core_and_na(model.state.light_guide) == (2.0, 0.22)  # the NA is kept
    before = json.dumps(project_to_dict(model.state))
    for bad in ({"numerical_aperture": 1.2}, {"diameter_mm": 0.0}, {"numerical_aperture": 0.0}):
        with pytest.raises(ValueError):
            model.set_light_guide(**bad)
        assert json.dumps(project_to_dict(model.state)) == before


def test_switching_it_off_puts_back_the_users_own_light_as_it_was():
    """Rob, 261209: a guide is a source of its own. The default design's three beams became
    nine fields, left behind when he went back to beams; now his own beams come back."""
    model = act508_model()
    model.set_field_wavelengths([488.0, 546.0, 647.0])
    model.set_field_value(0, "diameter_mm", 7.0)
    model.select_field(2)
    before = copy.deepcopy(model.state)
    model.set_light_guide(0.4, 0.22)
    model.set_field_wavelengths([500.0])  # the guide's, not the beams'
    model.set_finite_object(False)  # beams: the guide goes, and the beams come back
    state = model.state
    assert state.light_guide is None
    assert state.fields == before.fields and state.selected_field_index == 2
    assert state.beam_profile == before.beam_profile  # not the guide's Gaussian
    assert state.source_z == before.source_z
    assert state.source_gap_locked == before.source_gap_locked


def test_object_points_come_back_as_object_points_and_beams_as_beams():
    model = act508_model()
    model.set_light_guide()
    model.clear_light_guide()  # as "Object points" does first, before making them points
    assert not model.state.has_finite_object
    model.set_finite_object(True)
    model.set_field_value(0, "height_y_mm", 1.5)
    points = copy.deepcopy(model.state.fields)
    model.set_light_guide()
    model.clear_light_guide()
    assert model.state.fields == points


def test_its_points_are_gaussian_across_the_pupil_other_object_points_uniform():
    model = guide_model()
    x, y = np.array([0.0, 1.0, 0.6]), np.array([0.0, 0.0, 0.8])
    point = model.state.fields[1]
    assert ray_weights(model.state, point, x, y) == pytest.approx([1.0, *[math.exp(-2.0)] * 2])
    model.set_gaussian_fill_factor(2.0)
    assert ray_weights(model.state, point, x, y)[1] == pytest.approx(math.exp(-0.5))
    model.set_beam_profile("uniform")
    assert ray_weights(model.state, point, x, y) == pytest.approx([1.0] * 3)
    model.set_beam_profile("gaussian")
    model.clear_light_guide()
    assert not is_gaussian(model.state)
    assert ray_weights(model.state, point, x, y) == pytest.approx([1.0] * 3)


def test_a_project_keeps_the_guide_and_refuses_points_that_are_not_its_own():
    model = guide_model(1.0, 0.39)
    data = json.loads(json.dumps(project_to_dict(model.state)))
    assert core_and_na(data["light_guide"]) == (1.0, 0.39)
    kept = data["light_guide"]["light_before"]
    assert kept["fields"][0]["kind"] == "beam" and kept["beam_profile"] == "uniform"
    loaded = project_from_dict(data)
    assert loaded.light_guide == model.state.light_guide and loaded.fields == model.state.fields
    data["light_guide"]["light_before"]["selected_field_index"] = 5
    with pytest.raises(ProjectFileError, match="selected_field_index"):
        project_from_dict(data)
    data["light_guide"]["light_before"]["selected_field_index"] = 0
    data["fields"][1]["height_y_mm"] = 0.3
    with pytest.raises(ProjectFileError, match="not the points it makes"):
        project_from_dict(data)


def test_the_emission_is_even_or_gaussian_in_the_direction_sine_and_cut_at_the_na():
    model = guide_model(0.4, 0.3)
    edge = math.asin(0.3)
    angles_deg = np.degrees([0.0, edge / 2, edge, edge * 1.01])
    gaussian = emission_weights(model.state, angles_deg, 555.0)
    sine = np.sin(np.radians(angles_deg)) / 0.3
    expected = np.cos(np.radians(angles_deg)) * np.exp(-2.0 * sine**2)
    assert gaussian[:3] == pytest.approx(expected[:3]) and gaussian[3] == 0.0
    model.set_beam_profile("uniform")
    uniform = emission_weights(model.state, angles_deg, 555.0)
    assert uniform[:3] == pytest.approx(np.cos(np.radians(angles_deg[:3])))


@pytest.mark.parametrize("profile", ["uniform", "gaussian"])
def test_the_light_an_objective_collects_from_a_guide(profile):
    """The 4f relay's objective takes in tan(theta) up to 10 / 50 from every point of the core
    (its back aperture is on its back focal plane), about the axis, as the guide sends its
    light. Of the guide's light, even in the direction sine, it collects (sin a / NA)^2;
    Gaussian, (1 - exp(-2 q)) / (1 - exp(-2)) with q that ratio."""
    state = relay()
    set_light_guide(state, diameter_mm=1.0, numerical_aperture=0.3)
    set_beam_profile(state, profile)
    result = compute_collection(state)
    accepted = math.atan(BACK_APERTURE_RADIUS_MM / FOCAL_LENGTH_MM)
    ratio = (math.sin(accepted) / 0.3) ** 2
    expected = ratio if profile == "uniform" else (1 - math.exp(-2 * ratio)) / (1 - math.exp(-2))
    assert result.collected_of_all == pytest.approx(expected, abs=0.01)
    assert result.delivered == pytest.approx(1.0, abs=1e-6)  # the tube lens is wide enough
    assert result.object_radius_mm == pytest.approx(0.5)
    assert "light guide's core" in result.notes[0]


def test_a_guide_that_fits_in_the_objective_is_collected_whole():
    state = relay()
    set_light_guide(state, diameter_mm=1.0, numerical_aperture=0.1)  # inside tan = 0.2
    assert compute_collection(state).collected_of_all == pytest.approx(1.0)


def test_set_light_guide_in_a_state_with_no_lens():
    state = act508_model().state
    state.elements = []
    set_light_guide(state, 0.2, 0.22)
    assert len(state.fields) == 3 * len({light.wavelength_nm for light in state.fields})


def test_a_script_and_an_agent_set_the_guide():
    bench = Bench()
    bench.add_lens("ACT508-200-A")
    bench.set_light_guide(diameter_mm=0.4, numerical_aperture=0.39)
    assert core_and_na(bench.light_guide) == (0.4, 0.39)
    assert bench._call("get_design")["light_guide"] == {
        "diameter_mm": 0.4,
        "numerical_aperture": 0.39,
        "rays": "points",
    }
    assert fields.source_to_lens_mm(bench._state()) > 0.0
    bench.set_light_guide(False)
    assert bench.light_guide is None and bench._call("get_design")["light_guide"] is None


def test_a_zmx_file_says_it_leaves_the_guide_out_but_keeps_its_gaussian():
    model = guide_model()
    said = " ".join(left_out_of_zmx(model.state))
    assert "the light guide (its points are written as object fields" in said
    assert "telecentric" in said  # their cones, about the axis in RayCrafter
    assert writes_gaussian_apodization(model.state)  # the pupil is the cone's edge


def test_each_point_sends_its_cone_along_the_axis_not_towards_the_lens():
    """Rob, 261209: the rim's beams leaned towards the lens's centre, as an object point's
    are aimed in Zemax; a fibre's face sends every point's light about its normal."""
    model = guide_model(4.0, 0.2)
    state = model.state
    optic = build_optic(state)
    rim = state.fields[1]  # 2 mm above the axis
    pupil = np.array([0.0, 1.0, -1.0])
    rays = launch_from_point(state, rim, optic, np.zeros(3), pupil)
    assert rays.M[0] == pytest.approx(0.0, abs=1e-12)  # the chief ray: along the axis
    assert rays.M[1] == pytest.approx(-rays.M[2]) == pytest.approx(0.2)  # a round cone
    model.clear_light_guide()
    model.set_finite_object(True)
    model.set_field_value(0, "height_y_mm", 2.0)
    point = model.state.fields[0]
    plain = launch_from_point(
        model.state, point, build_optic(model.state), np.zeros(1), np.zeros(1)
    )
    assert plain.M[0] < 0.0  # an ordinary object point is still aimed at the lens


# ---- the light put back fits the design as it is now, and the guide's NA stands (log 261209)


def reopens(model: OpticalModel) -> bool:
    """Whether the design saves and opens again."""
    project_from_dict(json.loads(json.dumps(project_to_dict(model.state))))
    return True


def mirror_model() -> OpticalModel:
    model = OpticalModel()
    model.set_scan_mirror(True)
    return model


def test_a_scan_mirror_comes_back_without_filling_a_stop_marked_under_the_guide():
    model = mirror_model()
    model.set_light_guide(0.2, 0.22)
    model.set_stop(0)
    with pytest.raises(ValueError, match="light guide"):
        model.set_fields_fill_stop(True)
    model.state.fields_fill_stop = True  # as an older file may have it
    model.clear_light_guide()
    assert model.state.scan_mirror.enabled and not model.state.fields_fill_stop
    assert reopens(model)


def test_a_scan_mirror_changed_under_the_guide_comes_back_with_its_new_beams():
    model = mirror_model()
    model.set_light_guide(0.2, 0.22)
    model.set_scan_mirror(angle_count=7)
    model.clear_light_guide()
    assert scan_mirror.fields_match_mirror(model.state)
    assert len(model.state.fields) % 7 == 0
    assert reopens(model)


def test_object_points_too_wide_for_the_medium_now_leave_the_guides_centre_points():
    model = act508_model()
    model.set_finite_object(True)
    model.set_gap_medium(SOURCE_GAP_INDEX, "WATER")
    for index in range(len(model.state.fields)):
        model.set_field_value(index, "numerical_aperture", 1.2)
    model.set_light_guide(0.2, 0.22)
    model.set_gap_medium(SOURCE_GAP_INDEX, "air")
    model.clear_light_guide()
    state = model.state
    assert {(light.height_y_mm, light.numerical_aperture) for light in state.fields} == {
        (0.0, 0.22)
    }
    assert reopens(model)


def test_the_guides_na_stands_and_the_users_fill_the_stop_comes_back():
    model = act508_model()
    model.set_finite_object(True)
    model.set_stop(0)
    model.set_fields_fill_stop(True)
    model.set_light_guide(0.2, 0.1)
    assert not model.state.fields_fill_stop
    model.state.fields_fill_stop = True  # as an older file may have it
    assert filled_stop(model.state) is None
    assert stop.with_stop_filled(model.state).fields_fill_stop  # for the analyses that need it
    model.clear_light_guide()
    assert model.state.fields_fill_stop and reopens(model)


def test_nothing_switches_fill_the_stop_on_under_a_guide():
    model = OpticalModel(empty=True)
    model.set_light_guide(0.2, 0.1)
    model.insert_element(model.make_lens("Note60-Fig1", 100.0))  # with a stop of its own
    assert model.state.elements[0].is_stop and not model.state.fields_fill_stop
    relay = examples.light_guide_relay()
    set_lens_aberrations(relay, 0, LensAberrations(w040_um=0.5))
    assert not fit_beams_to_lens(relay, 0) and not relay.fields_fill_stop


# ------------------------------------------------------- the beams-across-the-core view (#96)


def kohler_trace(rays: str):
    """The Köhler example with the guide drawing ``rays``, and its trace."""
    model = OpticalModel()
    model.state = examples.paraxial_kohler_illumination()
    model.set_light_guide(rays=rays)
    return model, model.trace_fast(ray_count=7)


def y_at(paths, ray: int, z_mm: float) -> float:
    """Where one drawn ray crosses the plane at z (mm): the paths have a point at each lens, and
    the rays run straight between them."""
    return float(np.interp(z_mm, paths.z[:, ray], paths.y[:, ray]))


def test_each_beam_is_focused_to_a_point_on_the_field_diaphragm_and_the_sample_plane():
    model, trace = kohler_trace("directions")
    edge = math.asin(0.5)
    for field_number, expected_lean in enumerate([0.0, 1.0, -1.0]):
        paths = trace.paths[field_number]
        for z_mm, height_mm in ((40.0, 20.0 * math.tan(edge)), (180.0, None)):
            heights = np.array([y_at(paths, ray, z_mm) for ray in range(paths.y.shape[1])])
            assert heights.max() - heights.min() < 1e-6  # all rays of the beam meet
            if height_mm is not None:  # the collector's back focal plane
                assert heights[0] == pytest.approx(expected_lean * height_mm)


def test_the_cones_view_does_not_focus_each_direction_to_a_point():
    _, trace = kohler_trace("points")
    paths = trace.paths[1]
    heights = [y_at(paths, ray, 40.0) for ray in range(paths.y.shape[1])]
    assert max(heights) - min(heights) > 1.0


def test_the_beams_start_across_the_whole_core_and_the_lean_follows_the_cones_edge():
    model, trace = kohler_trace("directions")
    paths = trace.paths[2]  # downward
    guide = model.state.light_guide
    source_heights = [y_at(paths, ray, model.state.source_z) for ray in range(paths.y.shape[1])]
    assert max(abs(h - source_heights[3]) for h in source_heights) <= guide.diameter_mm / 2 + 1e-9


def test_what_the_guide_draws_does_not_change_the_light_it_delivers_or_its_points():
    model = guide_model()
    points = copy.deepcopy(model.state.fields)
    model.set_light_guide(rays="directions")
    assert model.state.fields == points and fields_match_guide(model.state)
    model.set_light_guide(0.8)  # changing the core keeps the choice
    assert model.state.light_guide.rays == "directions"


def test_beams_change_only_the_rays_drawn_not_any_analysis():
    """#96: spots, detector, core image and light delivered are those of ``points``."""
    from raycrafter.core.analysis import trace_fast, trace_ray_bundles
    from raycrafter.core.light_guide_image import compute_core_image

    results = {}
    for rays in ("points", "directions"):
        bench = Bench()
        bench.add_lens("ACT508-200-A")
        bench.set_light_guide(diameter_mm=2.0, numerical_aperture=0.3, rays=rays)
        bench.set_detector(diameter_mm=1.0)
        state = bench._state()
        fast = trace_fast(state)
        results[rays] = dict(
            detector=bench.detector_fractions(),
            spots=[spot.rms_radius for spot in fast.spots],
            summary_spots=bench.summary().rms_spot_radius_um,
            image=compute_core_image(state).rms_radius_um,
            delivered=bench.light_delivered().delivered,
            paths=fast.paths[0].y,
            bundle=trace_ray_bundles(state, 2)[0].y,
        )
    points, beams = results["points"], results["directions"]
    for name in ("detector", "spots", "summary_spots", "image", "delivered"):
        assert beams[name] == points[name], name
    for name in ("paths", "bundle"):  # what is drawn does differ
        assert not np.allclose(beams[name], points[name], equal_nan=True), name


def test_the_choice_is_kept_in_a_project_and_an_older_file_without_it_draws_points():
    model = guide_model()
    model.set_light_guide(rays="directions")
    data = json.loads(json.dumps(project_to_dict(model.state)))
    assert data["light_guide"]["rays"] == "directions"
    assert project_from_dict(data).light_guide == model.state.light_guide
    del data["light_guide"]["rays"]
    assert project_from_dict(data).light_guide.rays == "points"
    data["light_guide"]["rays"] = "cubes"
    with pytest.raises(ProjectFileError, match="rays"):
        project_from_dict(data)


def test_the_choice_is_refused_if_unknown_and_changes_nothing():
    model = guide_model()
    with pytest.raises(ValueError):
        model.set_light_guide(rays="cubes")
    assert model.state.light_guide.rays == "points"


def test_the_bench_and_the_agent_tool_choose_it():
    bench = Bench()
    bench.add_lens("ACT508-200-A")
    bench.set_light_guide(rays="directions")
    assert bench.light_guide.rays == "directions"
