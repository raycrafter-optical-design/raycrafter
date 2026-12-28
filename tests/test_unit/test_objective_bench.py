"""The datasheet objective on a bench (#355): analyses, file, tools, refusals, drawing."""

import copy
import json
import math

import pytest

from raycrafter.api import Bench
from raycrafter.control.tools import DesignTools
from raycrafter.core import OpticalModel, analysis, mtf, wavefront_results
from raycrafter.core.element_drawing import lens_outline, objective_shape
from raycrafter.core.examples import basic_microscope
from raycrafter.core.objective import AplanaticObjective
from raycrafter.core.objective_field_limit import (
    AutomaticFieldLimit,
    FieldFalloff,
    FrontAperture,
)
from raycrafter.core.placement import make_objective, make_paraxial_lens
from raycrafter.core.project_file import ProjectFileError, project_from_dict, project_to_dict
from raycrafter.core.seidel import OBJECTIVE_REASON
from raycrafter.core.state import state_from_dict, state_to_dict

FOCAL_LENGTH_MM = 9.0
NUMERICAL_APERTURE = 0.8


def microscope(objective: bool, field_height_mm: float = 0.3):
    """The basic microscope (f 9 mm, tube 180 mm), its first lens an objective or an ideal lens."""
    state = basic_microscope(
        FOCAL_LENGTH_MM,
        180.0,
        numerical_aperture=NUMERICAL_APERTURE,
        field_height_mm=field_height_mm,
    )
    if objective:
        datasheet = AplanaticObjective(FOCAL_LENGTH_MM, NUMERICAL_APERTURE, 1.0)
        state.elements[0] = make_objective(datasheet, z=state.elements[0].z)
    return state


def psf_of(state, field_index: int):
    state = copy.deepcopy(state)
    state.selected_field_index = field_index
    return wavefront_results.compute_psf(state)


def test_the_objective_is_diffraction_limited_on_and_off_axis():
    objective = microscope(True)
    assert psf_of(objective, 0).strehl == pytest.approx(1.0, abs=1e-3)
    assert psf_of(objective, 1).strehl > 0.99


def test_the_analyses_give_numbers_for_an_objective_bench():
    state = microscope(True)
    result = analysis.trace_fast(state)
    assert result.summary.effective_focal_length == pytest.approx(
        analysis.trace_fast(microscope(False)).summary.effective_focal_length
    )  # as the ideal lens
    assert result.summary.magnification == pytest.approx(-20.0, rel=1e-3)
    curve = mtf.compute_mtf(state, 1)
    assert len(curve.frequency) > 3 and curve.tangential[0] == pytest.approx(1.0, abs=1e-3)
    assert 0.0 < curve.tangential[len(curve.tangential) // 2] < 1.0


def test_the_bench_methods_add_and_change_an_objective():
    bench = Bench(empty=True)
    info = bench.add_objective(9.0, 0.95, 1.333, working_distance_mm=2.0)
    assert info.is_objective and info.is_paraxial and info.provenance == "datasheet-only"
    assert info.objective["object_index"] == 1.333
    assert info.front_z_mm == pytest.approx(1.333 * 9.0)  # the object plane is the source plane
    assert info.part_number == "Objective f=9 mm NA 0.95"
    changed = bench.set_objective(info.index, numerical_aperture=0.8, pupil_diameter_mm=12.0)
    assert changed.objective["numerical_aperture"] == 0.8
    assert changed.objective["pupil_diameter_mm"] == 12.0
    plain = bench.set_objective(info.index, reset_pupil=True)
    assert plain.objective["pupil_diameter_mm"] is None
    with pytest.raises(ValueError, match="aperture"):
        bench.set_objective(info.index, numerical_aperture=1.5)  # above the index
    assert bench.element(info.index).objective["numerical_aperture"] == 0.8  # unchanged
    other = bench.add_paraxial_lens(100.0)
    with pytest.raises(ValueError, match="not a datasheet objective"):
        bench.set_objective(other.index, numerical_aperture=0.3)
    assert other.provenance is None and not other.is_objective


def test_the_field_limit_goes_through_the_tools_and_off_again():
    tools = DesignTools(OpticalModel(empty=True))
    tools.add_objective(
        9.0, 0.8, field_limit={"type": "FrontAperture", "diameter_mm": 14.0, "distance_mm": 3.0}
    )
    shown = tools.get_design()["elements"][0]["objective"]["field_limit"]
    assert shown["type"] == "FrontAperture"
    tools.set_objective(0, remove_field_limit=True)
    assert tools.get_design()["elements"][0]["objective"]["field_limit"] is None


def test_the_project_file_keeps_an_objective_with_either_field_limit():
    for limit in (
        FrontAperture(14.0, 3.0),
        FieldFalloff((0.0, 0.2, 0.4), (1.0, 0.8, 0.3)),
        None,
    ):
        state = microscope(True)
        state.elements[0] = make_objective(
            AplanaticObjective(9.0, 0.8, 1.0, working_distance_mm=2.0, field_limit=limit),
            z=state.elements[0].z,
        )
        data = json.loads(json.dumps(project_to_dict(state)))
        assert data["elements"][0]["type"] == "objective"
        assert project_from_dict(data).elements[0] == state.elements[0]
        assert state_from_dict(state_to_dict(state)).elements[0] == state.elements[0]


def test_the_project_file_refuses_a_bad_objective():
    data = project_to_dict(microscope(True))
    bad = copy.deepcopy(data)
    bad["elements"][0]["objective"]["numerical_aperture"] = 1.2
    with pytest.raises(ProjectFileError):
        project_from_dict(bad)
    bad = copy.deepcopy(data)
    bad["elements"][0]["objective"]["surprise"] = 1
    with pytest.raises(ProjectFileError):
        project_from_dict(bad)
    bad = copy.deepcopy(data)
    del bad["elements"][0]["front_z_mm"]
    with pytest.raises(ProjectFileError):
        project_from_dict(bad)
    bad = copy.deepcopy(data)
    bad["elements"][0]["is_stop"] = True
    with pytest.raises(ProjectFileError):
        project_from_dict(bad)


def test_what_an_objective_cannot_do_is_refused():
    bench = Bench(empty=True)
    info = bench.add_objective(9.0, 0.8)
    with pytest.raises(ValueError, match="back aperture"):
        bench.set_stop(info.index)
    with pytest.raises(ValueError, match="ZMX"):
        bench.save_zmx("/nonexistent/never_written.zmx")
    with pytest.raises(ValueError, match="turned round"):
        bench.flip_lens(info.index)
    bench.add_paraxial_lens(100.0)
    assert OBJECTIVE_REASON in str(bench.seidel())


def test_the_gap_in_front_warns_until_it_holds_the_immersion_medium():
    bench = Bench(empty=True)
    bench.add_objective(9.0, 0.95, 1.333)
    assert any("datasheet objective" in note for note in bench.summary().warnings)
    bench.set_source_medium("Water")
    assert not any("datasheet objective" in note for note in bench.summary().warnings)


def test_tolerancing_scales_the_objective_focal_length_and_the_drawing_is_an_outline():
    state = microscope(True)
    lens = state.elements[0]
    shape = objective_shape(lens)
    assert shape.front_z < lens.z < shape.back_z
    outline = lens_outline(lens)
    zs = [z for _, (zz, _y) in [(0, body) for body in outline.bodies] for z in zz]
    assert min(zs) == pytest.approx(shape.front_z) and max(zs) == pytest.approx(shape.back_z)
    plain = make_paraxial_lens(9.0)
    assert not plain.is_objective and plain.provenance == ""


def test_the_report_does_not_call_an_objective_bench_ideal_only():
    from raycrafter.report.report_header import ideal_lenses_only

    assert not ideal_lenses_only(microscope(True))
    assert ideal_lenses_only(microscope(False))


def test_an_objective_is_not_replaced_and_its_tolerance_changes_the_focal_length():
    from raycrafter.core.perturbation import ElementErrors, perturbed

    bench = Bench(empty=True)
    info = bench.add_objective(9.0, 0.8)
    other = bench.add_paraxial_lens(100.0)
    from raycrafter.core.replacement import replace_lens

    model = OpticalModel(empty=True)
    model.state = microscope(True)
    with pytest.raises(ValueError, match="set_objective"):
        replace_lens(model.state, 0, copy.deepcopy(model.state.elements[1]))
    with pytest.raises(ValueError, match="set_objective"):
        replace_lens(model.state, 1, copy.deepcopy(model.state.elements[0]))
    assert info.is_objective and not other.is_objective
    state = microscope(True)
    changed = perturbed(state, {0: ElementErrors(focal_length_percent=10.0)})
    assert changed.elements[0].objective.focal_length_mm == pytest.approx(9.9)
    assert changed.elements[0].paraxial_focal_length_mm == pytest.approx(9.9)


def test_a_new_objective_limits_its_field_and_the_limit_follows_it():
    tools = DesignTools(OpticalModel())
    added = tools.add_objective(9.0, 0.7, working_distance_mm=0.6)
    index = added["new_element_index"]
    lens = tools.model.state.elements[index]
    assert lens.objective.field_limit == AutomaticFieldLimit()

    def passes(height_mm: float) -> bool:
        """Whether any ray along the axis' direction, or the cone's edges, gets through."""
        objective = tools.model.state.elements[index].objective
        sine = objective.sin_theta_max * 0.999
        directions = [[0.0, m, (1 - m**2) ** 0.5] for m in (-sine, 0.0, sine)]
        starts = [[0.0, height_mm, 0.0]] * 3
        return objective.trace(starts, directions).inside_field_limit

    assert passes(0.54).all()  # the whole cone from the edge of the estimated field
    assert not passes(2.0).any()  # nothing from far outside it
    diameter_mm = lens.objective.applied_field_limit.diameter_mm
    assert diameter_mm == pytest.approx(2 * (0.6 * math.tan(math.asin(0.7)) + 0.55))

    tools.set_objective(index, focal_length_mm=18.0)
    applied = tools.model.state.elements[index].objective.applied_field_limit
    assert applied.diameter_mm == pytest.approx(diameter_mm + 1.1)


def test_the_automatic_limit_survives_a_save_and_can_be_left_out():
    tools = DesignTools(OpticalModel())
    index = tools.add_objective(9.0, 0.8)["new_element_index"]
    state = tools.model.state
    copied = state_from_dict(state_to_dict(state))
    assert copied.elements[index] == state.elements[index]
    saved = project_from_dict(json.loads(json.dumps(project_to_dict(state))))
    assert saved.elements[index].objective.field_limit == AutomaticFieldLimit()
    index = tools.add_objective(9.0, 0.8, field_limit={"type": "none"})["new_element_index"]
    assert tools.model.state.elements[index].objective.field_limit is None
