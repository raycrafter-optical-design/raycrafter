"""An assembly off as one body, and the light lost in builds, in the tolerance analysis (#611)."""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pytest

from raycrafter import Bench
from raycrafter.core.assemblies import make_assembly
from raycrafter.core.assembly_errors import bodies, body_index, spread
from raycrafter.core.model import OpticalModel
from raycrafter.core.perturbation import ElementErrors, perturbed
from raycrafter.core.placement import make_paraxial_lens
from raycrafter.core.state import BeamField
from raycrafter.core.tolerance_advice import advise
from raycrafter.core.tolerance_analyses import run_tolerance_analysis
from raycrafter.core.tolerance_set import ToleranceSet, tolerances_from_file, tolerances_to_file
from raycrafter.core.tolerance_terms import error_terms
from raycrafter.core.tolerances import lens_tolerances, set_tolerances
from raycrafter.core.wavefront import trace_wavefronts
from raycrafter.report.tolerance_report import build_tolerance_report


def pair(apart_mm: float = 10.0, beam_mm: float = 10.0):
    """Two achromats as one assembly, for a beam swung by 3 degrees."""
    model = OpticalModel(empty=True)
    model.add_lens("AC254-100-A", "Thorlabs")
    model.add_lens("AC254-100-A", "Thorlabs")
    model.set_gap(0, apart_mm)
    model.state.fields = [BeamField(diameter_mm=beam_mm, angle_deg=3.0, wavelength_nm=550.0)]
    model.state.selected_field_index = 0
    model.autofocus()
    make_assembly(model.state, 0, 1, "Scan lens")
    return model.state


def landing(state, errors) -> np.ndarray:
    """Where the chief ray along the axis lands (mm)."""
    beam = replace(state.fields[0], angle_deg=0.0)
    (wave,) = trace_wavefronts(perturbed(state, errors), [beam], 16)
    return np.array(wave.chief_point_mm)


def test_a_tilt_turns_the_body_about_its_middle():
    state = pair()
    first, last = state.elements
    errors = spread(state, {body_index(0): ElementErrors(tilt_x_deg=1.0, decentre_x_mm=0.2)})
    middle = 0.5 * (first.z + last.back_z)
    arm = 0.5 * (last.z + last.back_z) - middle
    assert arm > 0.0 and errors[1].decentre_y_mm == pytest.approx(-arm * math.sin(math.radians(1)))
    assert errors[0].decentre_y_mm > 0.0  # the front goes up as the back goes down
    assert errors[0].decentre_x_mm == errors[1].decentre_x_mm == 0.2
    assert errors[0].tilt_x_deg == errors[1].tilt_x_deg == 1.0


def test_a_body_that_leans_acts_as_one_lens():
    """A thin body turned about its middle hardly moves the light, as a thin lens does not; its
    lenses turned the other way, and moved as if it had leaned the other way, do."""
    state = pair(0.5)
    whole = landing(state, {body_index(0): ElementErrors(tilt_x_deg=2.0)})
    given = spread(state, {body_index(0): ElementErrors(tilt_x_deg=2.0)})
    wrong = {
        index: replace(each, decentre_y_mm=-each.decentre_y_mm) for index, each in given.items()
    }
    assert abs(whole[1]) < abs(landing(state, wrong)[1])
    moved = landing(state, {body_index(0): ElementErrors(decentre_y_mm=0.3)})
    each = {0: ElementErrors(decentre_y_mm=0.3), 1: ElementErrors(decentre_y_mm=0.3)}
    assert moved == pytest.approx(landing(state, each))


def test_errors_an_assembly_cannot_have_are_refused():
    state = pair()
    with pytest.raises(ValueError, match="as one body"):
        perturbed(state, {body_index(0): ElementErrors(gap_mm=0.1)})
    with pytest.raises(ValueError, match="No assembly"):
        perturbed(state, {body_index(1): ElementErrors(decentre_x_mm=0.1)})


def test_the_lenses_inside_are_off_by_less():
    state = pair()
    apart = error_terms(state, [])
    assert all(term.element_index > -1000 for term in apart)  # as before, unless asked for
    set_tolerances(state, assemblies_as_one=True)
    assert list(bodies(state)) == [body_index(0)]
    terms = error_terms(state, [])
    own = [term for term in terms if term.element_index == body_index(0)]
    assert [term.error for term in own] == [
        "decentre_x_mm", "decentre_y_mm", "tilt_x_deg", "tilt_y_deg",
    ]  # fmt: skip
    assert own[0].tolerance == 0.15 and own[0].name.startswith("Scan lens as one body")
    assert lens_tolerances(state, 0).decentre_mm == 0.05
    assert lens_tolerances(state, 0).gap_mm == 0.1


def test_the_choice_is_saved_only_when_made():
    assert "assemblies_as_one" not in tolerances_to_file(ToleranceSet(), [])
    saved = tolerances_to_file(ToleranceSet(assemblies_as_one=True), [])
    assert tolerances_from_file(saved, [], "here").assemblies_as_one


def test_the_report_has_the_assembly_and_the_light():
    state = pair(beam_mm=24.5)  # nearly fills the lenses: a decentre cuts the light
    set_tolerances(
        state,
        assemblies_as_one=True,
        decentre_mm=1.0,
        monte_carlo_builds=8,
        auto_pick_gap=False,
        included_tolerances=["decentre_mm"],
    )
    result = run_tolerance_analysis(state)
    advice = advise(result)
    assert result.name_of(body_index(0)) == "Scan lens"
    assert advice.nine_in_ten_through <= advice.median_through <= 1.0
    assert advice.loses_light and advice.nine_in_ten_through < advice.design_through
    assert min(row.light_change for row in result.sensitivity) < -0.01
    page = build_tolerance_report(result, "Pair", state)
    assert "Light lost in real builds" in page and "Scan lens, as one body" in page


def test_an_ideal_lens_in_a_body_is_shifted_and_not_tilted():
    state = pair()
    for index in (0, 1):
        state.elements[index] = replace(
            make_paraxial_lens(100.0, state.elements[index].z, 25.4),
            assembly_id=state.elements[index].assembly_id,
        )
    errors = spread(state, {body_index(0): ElementErrors(tilt_x_deg=1.0)})
    assert errors[1].tilt_x_deg == 0.0 and errors[1].decentre_y_mm < 0.0


def test_an_objective_is_one_as_a_black_box_and_beside_its_cover_glass():
    model = OpticalModel(empty=True)
    model.add_lens("Pacific Optica Cousa", "Whitebox")
    assert lens_tolerances(model.state, 0).decentre_mm == 1.0
    bench = Bench(empty=True)
    bench.add_lens("AC254-100-A")
    bench.add_window(diameter_mm=25.0, thickness_mm=1.0)
    state = bench._state()
    make_assembly(state, 0, 1, "Lens and window")
    assert not bodies(state)
