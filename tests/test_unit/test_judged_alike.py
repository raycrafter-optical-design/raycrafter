"""The same question asked in two places has one answer: what the review of all the work since 0.1.11
found to differ (the bow at the sample, the focus that wavelengths share, the brightest focus, the
user's objective, what can be adjusted), and names in the web report that are no HTML."""

import copy
from dataclasses import replace

import numpy as np
import pytest

from raycrafter.core import examples
from raycrafter.core.assembly_errors import is_body
from raycrafter.core.build_model import imaging_model
from raycrafter.core.focal_bow import sample_scale
from raycrafter.core.fold_mirrors import make_mirror
from raycrafter.core.found_on_bench import SHORTEST, objective_for
from raycrafter.core.lens_swap_builds import builds_of_designs
from raycrafter.core.lens_swap_request import LensSwapRequest
from raycrafter.core.model import OpticalModel
from raycrafter.core.own_focus import sharing_focus
from raycrafter.core.placement import make_paraxial_lens
from raycrafter.core.scanners import DEFAULT_SCAN, set_scan
from raycrafter.core.tolerance_adjustments import CENTRING, _choices
from raycrafter.core.tolerance_terms import error_terms
from raycrafter.core.tolerancing import field_grid
from raycrafter.core.wavefront_results import compute_psf, compute_wavefront_vs_field
from raycrafter.report.comparison_metrics import design_metrics
from raycrafter.report.html_report import build_report_html

IMAGE_TAG = "<img src=x onerror=alert(1)>"


@pytest.mark.parametrize(
    ("kind", "inputs"),
    [("diesel2p", {}), ("remote_focusing", {"system": "rupprecht_1"}), ("twinkle", {})],
)
def test_an_objective_of_real_lenses_needs_no_mark(kind, inputs):
    """The image plane is in the sample: a shift of the focus there is one in the sample."""
    model = OpticalModel(empty=True)
    model.add_instrument(kind, inputs)
    scale = sample_scale(model.state)
    assert scale is not None
    assert scale.um_per_mm == pytest.approx(1000.0, rel=0.01)
    assert scale.assumed == ""


def test_a_scan_and_tube_lens_alone_are_still_followed_by_an_assumed_objective():
    scale = sample_scale(examples.galvo_pair_scan_tube_catalogue())
    assert scale is not None and "assumed objective of 15 mm" in scale.assumed


def test_a_scan_lens_behind_an_element_of_no_power_is_no_objective():
    """It gets parallel light too, as an objective does."""
    model = OpticalModel(empty=True)
    model.state = examples.galvo_pair_scan_tube_catalogue()
    del model.state.elements[3:]
    lens = model.state.elements[2]
    model.state.elements.insert(2, make_paraxial_lens(1e6, lens.z - 20.0))
    scale = sample_scale(model.state)
    assert scale is not None and "assumed objective of 15 mm" in scale.assumed


def test_the_curve_finds_the_brightest_focus_that_the_psf_finds():
    """Strong astigmatism: too few rays there are no reason to keep the other focus's ratio."""
    state = examples.parabolic_scan_engine_catalogue()
    index = next(
        number
        for number, light in enumerate(state.fields)
        if sorted(np.abs(light.scan_angles_deg)) == [0.0, max(np.abs(light.scan_angles_deg))]
        and np.abs(light.scan_angles_deg).max() > 9.0
    )
    state.selected_field_index = index
    largest = compute_wavefront_vs_field(state)
    assert compute_psf(state).strehl_refocused == pytest.approx(
        float(largest.strehl[0][-1]), rel=0.03
    )


def two_colours() -> OpticalModel:
    model = OpticalModel(empty=True)
    model.add_lens("LA1509-B", "Thorlabs")
    model.set_field_values(0, {"diameter_mm": 10.0, "wavelength_nm": 800.0})
    model.state.fields.append(replace(model.state.fields[0], wavelength_nm=1000.0))
    model.autofocus()
    model.state.ignore_field_curvature = True
    return model


def test_colours_used_together_share_a_focus_everywhere():
    model = two_colours()
    state = model.state
    assert sharing_focus(state.fields, 0) == [0, 1]
    curve = compute_wavefront_vs_field(state)
    strehl = np.array(curve.strehl)[:, 0]
    for index in (0, 1):
        state.selected_field_index = index
        assert compute_psf(state).strehl_refocused == pytest.approx(strehl[index], abs=0.01)
    values = design_metrics(model.state)
    spot_um = values["RMS spot radius (worst field)"]
    assert spot_um == pytest.approx(11.5, abs=0.2)  # not the 2.3 um of each in its own focus


def test_the_bow_goes_by_the_objective_the_user_gave():
    """A 25x/1.05 water objective needs a longer one in air on the bench; the bow is for theirs."""
    objective = objective_for(15.1, 7.2, 3.0)
    assert objective.chosen == SHORTEST and objective.focal_length_mm > 7.2
    assert objective.given_mm == 7.2
    assert objective_for(15.1, None, 3.0).given_mm is None


def scanned_lens() -> OpticalModel:
    model = OpticalModel(empty=True)
    model.add_lens("AC254-100-A", "Thorlabs")
    model.set_field_values(0, {"diameter_mm": 6.0})
    model.state.source_gap_locked = False
    model.set_source_gap(80.0)
    model.insert_element(make_mirror(model.state.elements[0].z - 40.0, diameter_mm=20.0))
    set_scan(model.state, 0, replace(DEFAULT_SCAN, max_angle_deg=6.0))
    model.state.selected_field_index = 1
    model.autofocus()
    return model


def test_a_lens_swap_simulates_its_builds_as_it_judges_its_spots():
    """On one flat plane, whatever the bench says of field curvature."""
    request = LensSwapRequest(1, task="focus", gap_indices=(), builds=4)
    found = []
    for ignore in (None, False):
        state = copy.deepcopy(scanned_lens().state)
        state.ignore_field_curvature = ignore
        found.append(builds_of_designs([state], request, lambda number: None, None, True))
    assert found[0] is not None and found[0] == found[1]


def test_a_bought_beam_expander_can_be_centred():
    model = OpticalModel(empty=True)
    model.add_instrument("beam_expander", {"part": "GBE05-A", "focus_mm": 0.3})
    model.add_lens("AC254-050-A", "Thorlabs")
    model.set_field_values(0, {"diameter_mm": 2.0, "wavelength_nm": 587.6})
    model.autofocus()
    state = model.state
    grid = field_grid(state, state.tolerances.wavelengths_nm)
    terms = error_terms(state, [])
    build_model = imaging_model(state, grid, terms, [])
    centred = [each for each in _choices(state, build_model) if each.kind == CENTRING]
    assert len(centred) == 2
    moved = {build_model.coordinates[column][0] for column in centred[0].columns}
    assert len(moved) == 1 and is_body(moved.pop())
    assert "GBE05-A" in centred[0].part


def test_names_are_text_in_the_report():
    model = OpticalModel(empty=True)
    model.state = examples.galvo_pair_scan_tube_catalogue()
    for element in model.state.elements:
        element.label = IMAGE_TAG
        if hasattr(element, "part_number"):
            element.part_number = IMAGE_TAG
    report = build_report_html(model)
    assert "&lt;img src=x" in report
    assert IMAGE_TAG not in report.replace(f'"{IMAGE_TAG}', "")
