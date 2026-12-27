"""The aperture stop: choosing it, and fields that fill it (real ray aiming)."""

import json

import numpy as np
import pytest

from raycrafter.control.tools import DesignTools
from raycrafter.core import analysis
from raycrafter.core.aim_memory import (
    ChiefMemory,
)
from raycrafter.core.field_launch import (
    pupil_points,
)
from raycrafter.core.model import OpticalModel
from raycrafter.core.optic_builder import build_optic
from raycrafter.core.project_file import (
    ProjectFileError,
    load_project,
    project_to_dict,
    save_project,
)
from raycrafter.core.ray_launch import (
    launch_rays,
    trace_rays,
    unaimable_fields,
)
from raycrafter.core.state import AXIS_START_Z, BeamField, ObjectPoint
from raycrafter.core.stop import filled_stop, stop_index
from raycrafter.core.stop_aiming import Aim
from raycrafter.report import build_report_html
from tests.act508 import act508_bench, act508_model


def bench(*elements, fields=None) -> OpticalModel:
    """A bench holding the given elements: ("lens", z, f, diameter), ("iris", z, diameter) or
    (part number, z)."""
    model = act508_model()
    while model.state.elements:
        model.delete_element(0)
    for kind, z, *values in elements:
        if kind == "lens":
            element = model.make_paraxial_lens(values[0], z, values[1])
        elif kind == "iris":
            element = model.make_aperture(z, values[0])
        else:
            element = model.make_lens(kind, z)
        model.insert_element(element)
    model.state.fields = fields or [BeamField(diameter_mm=10.0)]
    model.state.image_z = model.state.elements[-1].back_z + 100.0
    return model


def fill(model: OpticalModel, element_index: int) -> None:
    model.set_stop(element_index)
    model.set_fields_fill_stop(True)


def at_stop(model: OpticalModel, field_number: int = 0, rings: int = 4):
    """Where a field's rays cross the stop (x, y in mm), the chief ray's first; also the
    rays as launched, and the pupil points."""
    stop = filled_stop(model.state)
    optic = build_optic(model.state)
    pupil_x, pupil_y = pupil_points("hexapolar", rings)
    rays = launch_rays(model.state, model.state.fields[field_number], optic, pupil_x, pupil_y)
    launched = {name: np.array(getattr(rays, name)) for name in "xyzLMNi"}
    trace_rays(optic, rays)
    x = np.asarray(optic.surfaces.x[stop.surface_index])
    y = np.asarray(optic.surfaces.y[stop.surface_index])
    return x, y, launched, (pupil_x, pupil_y)


def at_source(model: OpticalModel, launched: dict) -> tuple[np.ndarray, np.ndarray]:
    """Where launched beam rays cross the source plane."""
    distance = model.state.source_z - AXIS_START_Z
    return (
        launched["x"] + distance * launched["L"] / launched["N"],
        launched["y"] + distance * launched["M"] / launched["N"],
    )


def assert_fills_the_stop(model: OpticalModel, field_number: int = 0) -> None:
    """The chief ray crosses the stop's centre, every ray crosses it at its pupil point times
    the radius (so the marginal rays reach the edge)."""
    radius = filled_stop(model.state).radius_mm
    x, y, _launched, (pupil_x, pupil_y) = at_stop(model, field_number)
    chief = np.flatnonzero((pupil_x == 0) & (pupil_y == 0))[0]
    assert np.hypot(x[chief], y[chief]) < 1e-5
    np.testing.assert_allclose(x, radius * pupil_x, atol=3e-5 * radius)
    np.testing.assert_allclose(y, radius * pupil_y, atol=3e-5 * radius)
    assert np.hypot(x, y).max() == pytest.approx(radius, rel=1e-4)


# ------------------------------------------------------------------ physics


@pytest.mark.parametrize("angle_deg", [0.0, 3.0])
def test_a_stop_behind_a_paraxial_lens_sets_the_beam_as_paraxial_optics_says(angle_deg):
    # A lens of f = 100 mm at the source plane, a 5 mm stop 50 mm behind it.
    model = bench(("lens", 100.0, 100.0, 40.0), ("iris", 150.0, 5.0))
    model.state.fields[0].angle_deg = angle_deg
    fill(model, 1)
    assert_fills_the_stop(model)

    _x, _y, launched, (pupil_x, pupil_y) = at_stop(model)
    source_x, source_y = at_source(model, launched)
    chief = np.flatnonzero((pupil_x == 0) & (pupil_y == 0))[0]
    # A ray at height h on the lens is at h (1 - d/f) + d tan(a) at the stop.
    assert source_y[chief] == pytest.approx(-100.0 * np.tan(np.radians(angle_deg)), rel=1e-4)
    assert np.ptp(source_y) == pytest.approx(10.0, rel=1e-4)
    assert np.ptp(source_x) == pytest.approx(10.0, rel=1e-4)
    # The beam keeps its angle.
    np.testing.assert_allclose(
        launched["M"] / launched["N"], np.tan(np.radians(angle_deg)), atol=1e-12
    )


def test_a_stop_in_front_of_the_lenses_swings_the_beam_about_its_centre():
    model = bench(("iris", 60.0, 4.0), ("AC254-100-A", 100.0))
    model.state.fields[0].angle_deg = 5.0
    fill(model, 0)
    assert_fills_the_stop(model)
    _x, _y, launched, (pupil_x, pupil_y) = at_stop(model)
    _source_x, source_y = at_source(model, launched)
    chief = np.flatnonzero((pupil_x == 0) & (pupil_y == 0))[0]
    assert source_y[chief] == pytest.approx(40.0 * np.tan(np.radians(5.0)), rel=1e-6)


@pytest.mark.parametrize("stop_element", [0, 1])
def test_a_real_lens_or_an_iris_behind_it_is_filled_at_every_field(stop_element):
    model = bench(("AC254-100-A", 100.0), ("iris", 150.0, 6.0), ("AC254-050-A", 200.0))
    model.state.fields = [BeamField(angle_deg=angle) for angle in (0.0, 2.0)]
    model.state.fields[1].wavelength_nm = 800.0
    if stop_element == 0:
        model.state.elements[1].diameter_mm = None  # the iris out of the way
    fill(model, stop_element)
    for field_number in (0, 1):
        assert_fills_the_stop(model, field_number)
    assert unaimable_fields(model.state, build_optic(model.state)) == []
    assert analysis.stop_clipped_by(model.state) is None


def test_a_stop_far_wider_than_the_lenses_in_front_can_pass_is_reported_as_clipped():
    # The last lens stands near the first one's focus, so filling it needs a huge beam.
    model = bench(("AC254-100-A", 100.0), ("AC254-050-A", 200.0))
    fill(model, 1)
    assert analysis.stop_clipped_by(model.state) == 0
    model.trace_fast()


def test_a_converging_beam_keeps_its_vergence_about_the_chief_ray():
    model = bench(("lens", 100.0, 100.0, 40.0), ("iris", 150.0, 5.0))
    model.state.fields[0] = BeamField(vergence_dioptres=4.0, angle_deg=2.0)
    fill(model, 1)
    assert_fills_the_stop(model)
    _x, _y, launched, (pupil_x, pupil_y) = at_stop(model)
    source_x, source_y = at_source(model, launched)
    chief = np.flatnonzero((pupil_x == 0) & (pupil_y == 0))[0]
    slope_x, slope_y = launched["L"] / launched["N"], launched["M"] / launched["N"]
    assert slope_y[chief] == pytest.approx(np.tan(np.radians(2.0)))
    # Every ray heads for the point 250 mm along the chief ray: slope changes by -V x height.
    np.testing.assert_allclose(slope_x, -0.004 * (source_x - source_x[chief]), atol=1e-9)
    np.testing.assert_allclose(
        slope_y - slope_y[chief], -0.004 * (source_y - source_y[chief]), atol=1e-9
    )


def test_an_object_points_cone_is_set_by_the_stop():
    model = bench(("lens", 200.0, 100.0, 20.0), fields=[ObjectPoint(height_y_mm=3.0)])
    model.state.source_gap_locked = False
    model.state.source_z = 0.0
    fill(model, 0)
    assert_fills_the_stop(model)
    _x, _y, launched, (pupil_x, pupil_y) = at_stop(model)
    assert np.all(launched["y"] == 3.0)  # the point stays where it is
    slope_y = launched["M"] / launched["N"]
    chief = np.flatnonzero((pupil_x == 0) & (pupil_y == 0))[0]
    assert slope_y[chief] == pytest.approx(-3.0 / 200.0, rel=1e-5)
    top = np.flatnonzero((np.abs(pupil_x) < 1e-12) & np.isclose(pupil_y, 1.0))
    if top.size:
        assert slope_y[top[0]] == pytest.approx(7.0 / 200.0, rel=1e-4)


def test_a_stop_the_source_is_imaged_onto_cannot_be_filled_and_changes_nothing():
    # A collimated beam focuses on the stop: every ray crosses it at the same point.
    model = bench(("lens", 100.0, 100.0, 40.0), ("iris", 200.0, 5.0))
    unfilled = model.trace_fast().spot
    fill(model, 1)
    assert unaimable_fields(model.state, build_optic(model.state)) == [0]
    filled = model.trace_fast().spot
    np.testing.assert_allclose(filled.position_y, unfilled.position_y)


def test_without_a_stop_or_with_the_setting_off_nothing_changes():
    model = bench(("AC254-100-A", 100.0), ("iris", 150.0, 20.0))
    model.state.fields[0].angle_deg = 2.0
    plain = model.trace_fast()
    plain_mtf = model.compute_mtf()
    model.set_stop(1)
    assert filled_stop(model.state) is None
    with_stop = model.trace_fast()
    np.testing.assert_array_equal(with_stop.spot.position_y, plain.spot.position_y)
    np.testing.assert_array_equal(with_stop.paths[0].y, plain.paths[0].y)
    np.testing.assert_array_equal(model.compute_mtf().tangential, plain_mtf.tangential)

    model.set_stop(None)
    with pytest.raises(ValueError, match="stop first"):
        model.set_fields_fill_stop(True)


def test_the_f_number_and_mtf_are_those_of_the_stop():
    # An aperture just in front of the lens against a beam of the same width.
    typed = bench(("AC254-100-A", 100.0))
    typed.autofocus()
    model = bench(("iris", 99.9, 10.0), ("AC254-100-A", 100.0), fields=[BeamField(diameter_mm=2.0)])
    model.state.image_z = typed.state.image_z
    fill(model, 0)
    f_number = model.compute_f_number()
    assert f_number.transmitted_beam_diameter == pytest.approx(10.0, rel=1e-4)
    assert not f_number.beam_is_clipped
    assert f_number.f_number == pytest.approx(typed.compute_f_number().f_number, rel=1e-3)
    expected, result = typed.compute_mtf(), model.compute_mtf()
    np.testing.assert_allclose(result.frequency, expected.frequency, rtol=1e-2)
    np.testing.assert_allclose(result.tangential, expected.tangential, atol=0.02)


def test_clipping_in_front_of_the_stop_is_reported():
    model = bench(("lens", 100.0, 100.0, 4.0), ("iris", 150.0, 5.0))
    assert analysis.stop_clipped_by(model.state) is None  # the setting is off
    fill(model, 1)
    assert analysis.stop_clipped_by(model.state) == 0  # 10 mm needed through a 4 mm lens
    model.state.elements[1].diameter_mm = 1.5
    assert analysis.stop_clipped_by(model.state) is None


def test_rays_that_cannot_get_through_are_blocked_not_lost():
    model = bench(("lens", 100.0, 100.0, 4.0), ("iris", 150.0, 5.0))
    fill(model, 1)
    spot = model.trace_fast().spot
    assert 0 < spot.pattern_rays_through < 127


def test_a_cut_beam_is_probed_with_its_chief_ray_solved_once(monkeypatch):
    # #293: probing a cut beam's pupil (``pupil_fit``) launches it several times; each launch
    # used to solve its chief ray again, most of the time of a redraw.
    model = bench(("lens", 100.0, 100.0, 4.0), ("iris", 150.0, 5.0))
    fill(model, 1)
    solved = []
    find_chiefs = Aim.find_chiefs
    monkeypatch.setattr(Aim, "find_chiefs", lambda aim: solved.append(1) or find_chiefs(aim))

    spot = model.trace_fast().spot

    assert 0 < spot.pattern_rays_through < spot.x.size  # the fitted pattern was taken
    # Once, for the redraw's launch: the probes and the grid of rays the spot is measured by
    # (``shadow_quadrature``, #412) launch on the same system, and take its chief rays.
    assert len(solved) == 1


def test_chief_rays_kept_between_launches_give_the_same_rays():
    model = bench(("lens", 100.0, 100.0, 4.0), ("iris", 150.0, 5.0))
    model.state.fields[0].angle_deg = 1.0
    fill(model, 1)
    optic = build_optic(model.state)
    light = model.state.fields[0]
    chiefs = ChiefMemory()
    launch_rays(model.state, light, optic, *pupil_points("line_y", 5), chiefs)
    pupil_x, pupil_y = pupil_points("hexapolar", 4)

    kept = launch_rays(model.state, light, optic, pupil_x, pupil_y, chiefs)
    afresh = launch_rays(model.state, light, optic, pupil_x, pupil_y)

    for name in "xyzLMNi":
        np.testing.assert_array_equal(getattr(kept, name), getattr(afresh, name))


def test_a_closed_stop_passes_no_light_and_nothing_fails():
    model = bench(("AC254-100-A", 100.0), ("iris", 150.0, 0.0))
    fill(model, 1)
    assert not model.trace_fast().spot.has_light
    model.autofocus()
    model.compute_mtf()
    model.compute_ray_fan()
    assert np.isnan(model.compute_f_number().f_number)


def test_every_analysis_runs_with_filled_fields():
    model = bench(("AC254-100-A", 100.0), ("iris", 150.0, 6.0))
    model.state.fields[0].angle_deg = 1.0
    model.set_detector(diameter_mm=20.0)
    fill(model, 1)
    model.autofocus()
    fast = model.trace_fast(100)
    assert fast.detector_light[0].fraction == 1.0
    model.compute_through_focus(fast)
    assert model.compute_mtf().tangential.size
    assert np.isfinite(model.compute_ray_fan().tangential_error).all()
    # Far off axis the chief ray is cut off by the lens, and there is then no number.
    assert np.isfinite(model.compute_field_curvature().tangential_shift[:5]).all()
    model.build_scene()

    model.set_finite_object(True)
    model.state.fields.append(ObjectPoint(height_y_mm=1.0))
    assert model.compute_distortion().has_grid
    # The object is put at the lens's front focal point, so the output is collimated.
    assert "collimated" in model.compute_mtf().unavailable_reason
    # Inside the focal length the image is virtual: no diffraction image on the image plane.
    model.set_source_z(50.0)
    assert model.compute_mtf().unavailable_reason.startswith("No diffraction image")


def test_gap_optimisation_works_with_filled_fields():
    model = bench(("iris", 60.0, 4.0), ("AC254-100-A", 100.0), ("AC254-050-A", 260.0))
    fill(model, 0)
    result = model.optimise_gap(1, "collimate")
    assert result.merit_after < result.merit_before


# ------------------------------------------------------------------ rules, files and undo


def test_an_open_aperture_is_set_as_it_becomes_the_stop_and_stays_set():
    model = bench(("AC254-100-A", 100.0), ("iris", 150.0, None))
    open_mm = model.trace_fast().aperture_open_diameters_mm[1]
    model.set_stop(1)
    assert model.state.elements[1].diameter_mm == pytest.approx(open_mm, abs=0.01)
    with pytest.raises(ValueError, match="stop"):
        model.set_aperture_diameter(1, None)
    model.set_aperture_diameter(1, 3.0)  # another size is fine
    model.set_stop(0)  # another element takes over
    model.set_aperture_diameter(1, None)
    assert stop_index(model.state) == 0
    assert [element.is_stop for element in model.state.elements] == [True, False]
    with pytest.raises(IndexError):
        model.set_stop(7)


def test_the_stop_stays_with_its_element_and_passes_to_a_replacement():
    model = bench(("iris", 60.0, 4.0), ("AC254-050-A", 100.0))
    model.set_stop(1)
    model.set_fields_fill_stop(True)
    model.make_plossl(1)
    assert [element.is_stop for element in model.state.elements] == [False, True, False]
    model.replace_plossl_pair(1, "AC254-075-A")
    assert [element.is_stop for element in model.state.elements] == [False, True, False]
    model.delete_element(1)
    assert stop_index(model.state) is None
    assert filled_stop(model.state) is None  # no stop: launched as described
    model.trace_fast()


def test_the_stop_is_saved_undone_and_not_part_of_a_user_part(tmp_path):
    model = bench(("AC254-100-A", 100.0), ("iris", 150.0, 5.0))
    model.clear_undo_history()
    fill(model, 1)
    model.record_undo_step()
    save_project(model.state, tmp_path / "design.raycrafter")
    loaded = load_project(tmp_path / "design.raycrafter")
    assert stop_index(loaded) == 1 and loaded.fields_fill_stop
    model.undo()
    assert stop_index(model.state) is None and not model.state.fields_fill_stop


def test_two_stops_are_refused(tmp_path):
    model = bench(("AC254-100-A", 100.0), ("iris", 150.0, 5.0))
    path = tmp_path / "bad.raycrafter"
    data = project_to_dict(model.state)
    for element in data["elements"]:
        element["is_stop"] = True
    path.write_text(json.dumps(data))
    with pytest.raises(ProjectFileError, match="stops"):
        load_project(path)
    data["elements"][0]["is_stop"] = False
    data["elements"][1]["diameter_mm"] = None
    path.write_text(json.dumps(data))
    with pytest.raises(ProjectFileError, match="open"):
        load_project(path)


# ------------------------------------------------------------------ starting from the last


def dragged_bench(vergence_dioptres: float, finite: bool) -> OpticalModel:
    model = bench(("AC254-100-A", 100.0), ("AC254-075-A", 160.0), ("iris", 230.0, 3.0))
    model.state.fields = [
        BeamField(angle_deg=angle, vergence_dioptres=vergence_dioptres) for angle in (0.0, 1.0)
    ]
    if finite:
        model.set_finite_object(True)
    fill(model, 2)
    return model


@pytest.mark.parametrize("vergence_dioptres, finite", [(0.0, False), (1.5, False), (0.0, True)])
def test_aiming_from_the_last_solution_gives_the_same_rays(vergence_dioptres, finite):
    model = dragged_bench(vergence_dioptres, finite)
    model.trace_fast()  # something to start from
    for step in range(6):
        model.state.elements[1].z += 0.8
        model.state.fields[1].wavelength_nm += 5.0
        if step == 3:
            model.set_aperture_diameter(2, 4.0)
        warm = model.trace_fast(from_memory=True)
        cold = analysis.trace_fast(model.state)
        for warm_spot, cold_spot in zip(warm.spots, cold.spots):
            # No edge ray is lost to the looser tolerance (some are clipped by the lenses).
            assert warm_spot.x.size == cold_spot.x.size > 0
            np.testing.assert_allclose(warm_spot.position_x, cold_spot.position_x, atol=1e-3)
            np.testing.assert_allclose(warm_spot.position_y, cold_spot.position_y, atol=1e-3)
    assert model.aim_memory.solutions


def test_what_is_remembered_does_not_mislead_after_a_large_change():
    model = dragged_bench(0.0, False)
    model.trace_fast()
    model.set_stop(0)  # another stop altogether
    model.state.fields[1].angle_deg = 6.0
    np.testing.assert_allclose(
        model.trace_fast(from_memory=True).spot.position_y,
        analysis.trace_fast(model.state).spot.position_y,
        atol=1e-3,
    )
    model.set_stop(2)
    model.state.fields = model.state.fields[:1]
    assert model.trace_fast().spot.x.size == 127


# ------------------------------------------------------------------ telecentric and awkward


def test_a_telecentric_stop_aims_and_every_analysis_copes(tmp_path):
    # The stop at the lens's back focal plane: the entrance pupil is at infinity.
    model = bench(("lens", 150.0, 100.0, 40.0), ("iris", 250.0, 6.0))
    model.set_finite_object(True)
    model.state.source_gap_locked = False
    model.state.source_z = 0.0
    model.state.fields = [ObjectPoint(height_y_mm=0.0), ObjectPoint(height_y_mm=3.0)]
    model.state.image_z = 450.0
    fill(model, 1)
    assert unaimable_fields(model.state, build_optic(model.state)) == []
    assert_fills_the_stop(model, 1)
    for field_number in (0, 1):
        model.select_field(field_number)
        model.autofocus()
        model.compute_through_focus(model.trace_fast())
        model.compute_mtf()
        model.compute_ray_fan()
        model.compute_field_curvature()
        model.compute_distortion()
        assert model.stop_clipped_by() is None
    model.build_scene()
    model.save_zmx(str(tmp_path / "telecentric.zmx"))


def test_the_mtf_of_a_field_that_cannot_fill_the_stop_is_that_of_the_typed_field():
    model = bench(("lens", 100.0, 100.0, 40.0), ("iris", 200.0, 5.0))
    model.state.image_z = 205.0
    typed = model.compute_mtf()
    fill(model, 1)
    np.testing.assert_allclose(model.compute_mtf().tangential, typed.tangential)


@pytest.mark.parametrize("finite", [False, True])
def test_a_design_with_a_filled_stop_exports_to_zmx(tmp_path, finite):
    model = bench(("AC254-100-A", 100.0), ("iris", 150.0, 6.0))
    if finite:
        model.set_finite_object(True)
    fill(model, 1)
    model.save_zmx(str(tmp_path / "stop.zmx"))
    text = (tmp_path / "stop.zmx").read_text(errors="ignore")
    assert "STOP" in text and "FLOA" in text
    model.load_zmx(str(tmp_path / "stop.zmx"))  # opens again
    model.trace_fast()


# ------------------------------------------------------- scripts, agents, report


def test_a_script_chooses_the_stop_and_reads_what_filling_it_sets():
    script = act508_bench()
    iris = script.add_aperture(diameter_mm=6.0)
    with pytest.raises(ValueError, match="stop first"):
        script.set_fields_fill_stop(True)
    with pytest.raises(ValueError, match="no element"):
        script.set_stop(9)
    script.set_stop(iris.index)
    assert script.stop_index == 1 and script.elements[1].is_stop
    assert script.stop_info().fields == []  # nothing is filled yet

    script.set_fields_fill_stop()
    info = script.stop_info()
    assert info.element_index == 1 and info.fields_fill_stop and info.warnings == []
    (field,) = info.fields
    assert field["fills_stop"] and field["diameter_mm"] > 6.0
    assert field["offset_mm"] == pytest.approx(0.0, abs=1e-6)
    script.set_stop(None)
    assert script.stop_index is None


def test_agent_tools_report_the_stop_and_what_is_wrong():
    model = bench(("lens", 100.0, 100.0, 4.0), ("iris", 150.0, 5.0))
    tools = DesignTools(model)
    assert tools.get_design()["stop"] == {
        "element_index": None,
        "fields_fill_stop": False,
        "stop_fill_fraction": 1.0,
    }
    tools.set_stop(1)
    design = tools.set_fields_fill_stop(True)
    assert design["elements"][1]["is_stop"]
    result = tools.get_stop()
    assert result["clipped_by_element"] == 0
    assert "clips" in result["warnings"][0]
    json.dumps(result, allow_nan=False)


def test_the_report_names_the_stop_and_the_values_it_sets():
    model = bench(("AC254-100-A", 100.0), ("iris", 150.0, 6.0))
    assert '<span class="label">Aperture stop</span>' not in build_report_html(model)
    model.set_stop(1)
    assert "not filled" in build_report_html(model)
    model.set_fields_fill_stop(True)
    page = build_report_html(model)
    assert "filled by the fields" in page and "set by the stop" in page and "(stop)" in page

    model.set_aperture_diameter(1, 60.0)
    assert "clips the light before the stop" in build_report_html(model)


# ------------------------------------------------------------------ release review fixes


def test_removing_the_stop_also_stops_the_fields_filling_it():
    model = bench(("AC254-100-A", 100.0), ("iris", 150.0, 6.0))
    fill(model, 1)
    model.set_stop(None)
    assert not model.state.fields_fill_stop
    fill(model, 1)
    model.delete_element(1)
    assert not model.state.fields_fill_stop


def test_dragging_the_stop_aperture_keeps_it_the_filled_stop():
    model = bench(("AC254-100-A", 100.0), ("iris", 150.0, 6.0))
    fill(model, 1)
    order = model.move_element(1, 40.0)
    assert order is not None and model.state.elements[0].is_stop
    assert model.state.fields_fill_stop


def test_a_warm_start_does_not_fill_a_stop_that_a_fresh_aiming_refuses():
    # The stop is moved towards the lens's focal plane, where filling it needs a vast beam.
    model = bench(("lens", 100.0, 100.0, 4000.0), ("iris", 150.0, 5.0))
    fill(model, 1)
    model.trace_fast()
    for z in (180.0, 195.0, 199.0, 199.9, 199.999, 200.0):
        model.state.elements[1].z = z
        warm = model.trace_fast(from_memory=True)
        cold = analysis.trace_fast(model.state)
        assert (warm.stop_values[0] is None) == (cold.stop_values[0] is None), z


def test_a_field_whose_first_guess_is_blocked_still_fills_the_stop():
    # Aimed at the middle of the first iris from 60 mm away, a beam offset of 0 at 30 degrees
    # is blocked by it (as a wide-angle lens's pupil aberration blocks one): the search for
    # the chief ray must find a start that gets through.
    model = bench(("iris", 100.0, 6.0), ("AC254-100-A", 110.0), ("iris", 190.0, 6.0))
    model.state.source_z -= 60.0
    model.state.fields = [BeamField(angle_deg=30.0)]
    fill(model, 2)
    assert unaimable_fields(model.state, build_optic(model.state)) == []
    assert_fills_the_stop(model)


def test_a_chief_ray_search_that_starts_where_the_slopes_mislead_restarts_from_a_reaching_ray():
    # US005899585 at 21 degrees: the beam's own offset gets through, but the surfaces bend
    # rays so steeply there that the slopes measured at the start have the wrong sign. The
    # search walked off the way that is blocked and stopped short, though a chief ray exists
    # (the field was "unable to fill the stop"). Here the place on the stop rises with the
    # offset y, crossing the stop's centre at y = -10.04, except in a steep fall just beyond
    # the start (y = 0) that ends in a blocked (NaN) region: below -19 is blocked too.
    model = bench(("iris", 100.0, 6.0), ("AC254-100-A", 110.0), ("iris", 190.0, 6.0))
    model.state.fields = [BeamField(angle_deg=20.0)]
    fill(model, 2)
    aim = Aim(model.state, model.state.fields, build_optic(model.state), filled_stop(model.state))

    def place_on_stop(unknowns: np.ndarray, rows: np.ndarray) -> np.ndarray:
        y = unknowns[:, 1]
        height = 2.0 * (y + 10.04) - 25.0 * np.maximum(y, 0.0)
        height = np.where((y > 0.3) | (y < -19.0), np.nan, height)
        return np.column_stack([2.0 * unknowns[:, 0], height])

    aim._positions = place_on_stop
    aim.find_chiefs()

    assert aim.aimable.all()
    assert place_on_stop(aim.chiefs, np.array([0]))[0, 1] == pytest.approx(0.0, abs=1e-5)
    assert aim.chiefs[0, 1] == pytest.approx(-10.04, abs=0.01)


def _chief_search_with_a_blocked_sliver(through_range: tuple[float, float] | None) -> Aim:
    # US005899585 at 36.4 degrees (486 nm): the beam's own offset (y = 0) is blocked before
    # the stop. The offsets that reach the stop are a wide range, crossing its centre at
    # y = -19.2, and a one-mm sliver crossing it at y = -43.5; a surface behind the stop blocks
    # every ray of the sliver, so only the wide range has a chief ray. ``through_range`` is
    # the offsets that get through the whole system (None: none do).
    model = bench(("iris", 100.0, 6.0), ("AC254-100-A", 110.0), ("iris", 190.0, 6.0))
    model.state.fields = [BeamField(angle_deg=20.0)]
    fill(model, 2)
    aim = Aim(model.state, model.state.fields, build_optic(model.state), filled_stop(model.state))

    def place_on_stop(unknowns: np.ndarray, rows: np.ndarray) -> np.ndarray:
        y = unknowns[:, 1]
        wide = 2.0 * (y + 19.2)
        sliver = 3.0 * (y + 43.5)
        height = np.where((y > -28.0) & (y < -12.0), wide, np.nan)
        height = np.where((y > -44.0) & (y < -43.0), sliver, height)
        return np.column_stack([2.0 * unknowns[:, 0], height])

    def gets_through(unknowns: np.ndarray, rows: np.ndarray) -> np.ndarray:
        y = unknowns[:, 1]
        if through_range is None:
            return np.zeros(y.size, dtype=bool)
        return (
            (y > through_range[0])
            & (y < through_range[1])
            & np.isfinite(place_on_stop(unknowns, rows)[:, 1])
        )

    aim._positions = place_on_stop
    aim._gets_through = gets_through
    aim.find_chiefs()
    return aim


def test_a_chief_ray_blocked_behind_the_stop_is_searched_for_where_rays_get_through():
    aim = _chief_search_with_a_blocked_sliver((-28.0, -12.0))
    assert aim.aimable.all()
    assert aim.chiefs[0, 1] == pytest.approx(-19.2, abs=0.01)


def test_a_chief_ray_blocked_behind_the_stop_everywhere_keeps_the_first_result():
    # No offset gets through: the field is aimed as before, at the sliver nearest the centre.
    aim = _chief_search_with_a_blocked_sliver(None)
    assert aim.aimable.all()
    assert aim.chiefs[0, 1] == pytest.approx(-43.5, abs=0.01)


@pytest.mark.parametrize("angle_deg", [-0.38, 0.38])
def test_a_chief_ray_solved_in_a_sliver_blocked_behind_the_stop_is_found_again(angle_deg):
    # The case of #242 in real rays. A fast plano-convex singlet focuses the beam 13 mm in
    # front of the stop. Its spherical aberration bends rays about 9.6 mm off its axis so
    # steeply that they cross the stop's centre too, and the iris behind the stop blocks them.
    # The beam's own offset misses the lens, so the search starts from the scan, whose sample
    # nearest the stop's centre is among those steep rays: the chief ray was solved there and
    # the spot was empty. The chief ray that gets through is near the axis.
    back_z = bench(("LA1951-A", 50.0)).state.elements[0].back_z
    model = bench(("LA1951-A", 50.0), ("iris", back_z + 13.0, 2.0), ("iris", back_z + 33.0, 10.0))
    model.state.fields = [BeamField(angle_deg=angle_deg, offset_mm=60.0, diameter_mm=2.0)]
    fill(model, 1)
    x, y, launched, _pupil = at_stop(model)
    assert np.hypot(x[0], y[0]) < 0.01  # the chief ray crosses the stop's centre
    assert abs(launched["y"][0]) < 2.0  # near the axis, not one of the steep rays
    assert np.isfinite(analysis.trace_spot(model.state).rms_radius)
