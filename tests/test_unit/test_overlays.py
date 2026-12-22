"""Teaching overlays (#85): the stop and pupils, cardinal points and lengths.

The physics checks are paraxial lenses with values worked by hand:

- an f = 100 mm lens with the stop (4 mm across) 50 mm in front: the entrance pupil is the
  stop; the exit pupil is its virtual image, 1/v = 1/100 - 1/50, so 100 mm in front of the
  lens and twice as large;
- the same with the stop 50 mm behind: the exit pupil is the stop, and the entrance pupil a
  virtual image 100 mm behind the lens, twice as large;
- two f = 100 mm lenses 50 mm apart: EFL = 100 x 100 / 150 = 66.67 mm, and the back focal
  length (1 - 50/100) EFL = 33.33 mm.
"""

import json

import numpy as np
import pytest

from raycrafter import Bench
from raycrafter.control.tools import DesignTools
from raycrafter.core.model import OpticalModel
from raycrafter.core.objective import AplanaticObjective
from raycrafter.core.overlays import compute_annotations
from raycrafter.core.plot_geometry import overlay_plane_labels
from raycrafter.core.state import ObjectPoint
from raycrafter.report import build_report_html, figures

LENS_Z_MM = 100.0


def bench(stop_z_mm: float | None = None, second_lens_gap_mm: float | None = None) -> OpticalModel:
    """f = 100 mm at z = 100 mm, maybe a second one behind, maybe an aperture stop; a 3 degree
    beam."""
    model = OpticalModel(empty=True)
    model.insert_element(model.make_paraxial_lens(100.0, LENS_Z_MM, 50.0))
    if second_lens_gap_mm is not None:
        model.insert_element(model.make_paraxial_lens(100.0, LENS_Z_MM + second_lens_gap_mm, 50.0))
    if stop_z_mm is not None:
        model.insert_element(model.make_aperture(stop_z_mm, 4.0))
        model.set_stop(next(n for n, e in enumerate(model.state.elements) if e.z == stop_z_mm))
    model.state.fields[0].angle_deg = 3.0
    model.state.image_z = 300.0
    return model


def plane(annotations, kind):
    found = annotations.plane(kind)
    return found.z_mm, found.radius_mm, found.virtual


def test_a_stop_in_front_of_a_lens():
    result = compute_annotations(bench(stop_z_mm=50.0).state)
    assert plane(result, "stop") == (50.0, 2.0, False)
    assert plane(result, "entrance_pupil") == pytest.approx((50.0, 2.0, False), abs=1e-3)
    assert plane(result, "exit_pupil") == pytest.approx((0.0, 4.0, True), abs=1e-3)
    assert result.stop_chosen and result.notes == []


def test_a_stop_behind_a_lens():
    result = compute_annotations(bench(stop_z_mm=150.0).state)
    assert plane(result, "entrance_pupil") == pytest.approx((200.0, 4.0, True), abs=1e-3)
    assert plane(result, "exit_pupil") == pytest.approx((150.0, 2.0, False), abs=1e-3)


def test_the_cardinal_points_and_lengths_of_a_pair_of_thin_lenses():
    result = compute_annotations(bench(second_lens_gap_mm=50.0).state)
    focal_length = 100.0 * 100.0 / 150.0
    rear_focus = 150.0 + 0.5 * focal_length
    assert result.point("focal_rear").z_mm == pytest.approx(rear_focus)
    assert result.point("focal_front").z_mm == pytest.approx(LENS_Z_MM - 0.5 * focal_length)
    assert result.plane("principal_rear").z_mm == pytest.approx(rear_focus - focal_length)
    assert result.point("nodal_rear").z_mm == pytest.approx(rear_focus - focal_length)
    efl = result.length("efl")
    assert efl.end_z_mm - efl.start_z_mm == pytest.approx(focal_length)
    assert efl.label == "EFL 66.7 mm" and result.length("bfl").label == "BFL 33.3 mm"
    working = result.length("working_distance")
    assert (working.start_z_mm, working.end_z_mm) == (150.0, 300.0)


def test_the_chief_ray_crosses_the_stop_centre_and_the_marginal_rays_its_edges():
    result = compute_annotations(bench(stop_z_mm=150.0).state)
    stop_row = 2  # the start, the lens, then the aperture
    chief, *marginal = result.rays
    assert chief.kind == "chief" and chief.y[stop_row] == pytest.approx(0.0, abs=1e-4)
    heights = sorted(ray.y[stop_row] for ray in marginal)
    assert heights == pytest.approx([-2.0, 2.0], abs=1e-3)
    # The entrance pupil is virtual: each ray is carried on to it, dashed.
    assert all(len(ray.virtual_z) == 1 for ray in result.rays)
    assert chief.virtual_y[0][-1] == pytest.approx(0.0, abs=1e-3)  # through its centre


def test_with_no_stop_chosen_the_first_lens_stands_in():
    result = compute_annotations(bench().state)
    assert not result.stop_chosen and "first lens" in result.notes[0]
    assert plane(result, "stop") == (LENS_Z_MM, 25.0, False)
    assert overlay_plane_labels(result)["stop"] == "stop (first lens) · entrance pupil · exit pupil"


def test_an_afocal_pair_has_no_focal_points():
    result = compute_annotations(bench(second_lens_gap_mm=200.0).state)
    assert result.points == [] and result.lengths == []
    assert any("afocal" in note for note in result.notes)


def test_a_finite_object_works_too():
    model = bench(stop_z_mm=150.0)
    model.state.fields = [ObjectPoint(height_y_mm=-5.0, numerical_aperture=0.01)]
    model.state.source_gap_locked = False
    model.state.source_z = 0.0
    result = compute_annotations(model.state)
    assert plane(result, "entrance_pupil") == pytest.approx((200.0, 4.0, True), abs=1e-3)


def test_with_no_lens_there_is_nothing():
    result = compute_annotations(OpticalModel(empty=True).state)
    assert result.rays == [] and result.planes == [] and result.notes == ["No lens on the bench"]


def test_the_design_is_not_changed():
    model = bench()
    before = json.dumps(model.trace_fast().spot.position_y.tolist())
    compute_annotations(model.state)
    assert model.state.fields_fill_stop is False and all(
        not e.is_stop for e in model.state.elements
    )
    assert json.dumps(model.trace_fast().spot.position_y.tolist()) == before


def test_report_scripts_and_agents():
    model = bench(stop_z_mm=150.0)
    page = build_report_html(model)
    assert "tutorial" not in page.lower() and "teach_" not in page  # no Tutorial card or switch
    assert figures.draw_named_plot(model.state, "teaching").axes

    output = DesignTools(model).get_teaching_overlays()
    pupils = {each["kind"]: each for each in output["planes"]}
    assert pupils["entrance_pupil"]["z_mm"] == pytest.approx(200.0, abs=1e-3)
    assert pupils["entrance_pupil"]["virtual"] is True
    json.dumps(output, allow_nan=False)
    assert np.isfinite(Bench().teaching_overlays().point("focal_rear").z_mm)


def test_a_bench_with_only_an_objective_has_overlays():
    """Its back aperture stands in for the stop (#361). Parallel light into the sample side comes
    to a point there and cannot fill it, which the notes say."""
    model = OpticalModel(empty=True)
    model.append_element(model.make_objective(AplanaticObjective(20.0, 0.3, 1.0, None), 0.0))
    objective_z = model.state.elements[0].z
    result = model.compute_annotations()
    assert result.unavailable_reason == ""
    assert result.stop_stand_in == "objective's back aperture"
    assert result.plane("stop").radius_mm == pytest.approx(20.0 * 0.3)
    assert result.point("focal_front").z_mm == pytest.approx(objective_z - 20.0)
    assert result.point("focal_rear").z_mm == pytest.approx(objective_z + 20.0)
    assert any("cannot be aimed through the stop" in note for note in result.notes)
    assert not any(plane.kind.endswith("pupil") for plane in result.planes)  # they mean nothing
