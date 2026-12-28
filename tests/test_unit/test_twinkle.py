"""The Twinkle instrument (``core.twinkle``): its light, its path in space, and its field, beam and
two-photon spot against the paper's."""

import copy

import numpy as np
import pytest

from raycrafter.core import (
    dispersion,
    focusing,
    fold_mirrors,
    fold_path,
    footprint_diagram,
    instruments,
    twinkle,
    two_photon,
    vignetting,
    wavefront,
    wavefront_results,
)
from raycrafter.core.clear_aperture import light_outside
from raycrafter.core.diesel2p_design import gap_matrix, paraxial_matrix
from raycrafter.core.model import OpticalModel
from raycrafter.core.state import BeamProfile, OpticalState, PlacedLens


def placed(**inputs) -> OpticalModel:
    model = OpticalModel()
    model.new_design()
    model.add_instrument("twinkle", inputs)
    return model


@pytest.fixture(scope="module")
def as_opened() -> OpticalState:
    return placed().state


def part(state: OpticalState, label: str) -> PlacedLens:
    return next(element for element in state.elements if element.label == label)


def look_at(state: OpticalState, x_deg: float, y_deg: float) -> None:
    """Select the scan point nearest these angles."""
    away = [
        np.hypot(a - x_deg, b - y_deg) for a, b in (light.scan_angles_deg for light in state.fields)
    ]
    state.selected_field_index = int(np.argmin(away))


def landing_mm(state: OpticalState, x_deg: float, y_deg: float) -> np.ndarray:
    """Where the central ray of a scan point meets the image plane."""
    look_at(state, x_deg, y_deg)
    (wave,) = wavefront.trace_wavefronts(state, [state.selected_field], 9)
    return np.array(wave.chief_point_mm)


def matrix_of(state: OpticalState, *labels: str) -> np.ndarray:
    """The paraxial matrix from the first of these parts to the last, as if in line."""
    matrix, end_z = np.eye(2), None
    for label in labels:
        lens = part(state, label)
        if end_z is not None:
            matrix = gap_matrix(lens.z - end_z) @ matrix
        matrix = paraxial_matrix([lens], twinkle.WAVELENGTH_NM) @ matrix
        end_z = lens.back_z
    return matrix


def scan_and_tube_lens(state: OpticalState) -> np.ndarray:
    return matrix_of(state, *(f"Scan lens {n}" for n in range(1, 5)), "Tube lens 1", "Tube lens 2")


def test_it_is_placed_with_its_light_and_water():
    state = placed().state
    assert len(state.elements) == 13
    light = state.selected_field
    assert light.scan_angles_deg == (0.0, 0.0)
    assert (light.diameter_mm, light.wavelength_nm) == (2.4, 920.0)
    assert state.beam_profile == BeamProfile.GAUSSIAN and state.gaussian_fill_factor == 1.0
    assert len(state.fields) == 25
    assert not any(element.is_stop for element in state.elements)  # the beam is as wide as it says
    assert part(state, "Objective").is_back_aperture
    assert state.elements[-1].medium_after == "WATER"


def test_the_light_goes_up_twice_level_and_down_into_the_sample(as_opened):
    """As in the paper's Fig. 1D and in the Zemax file, up to a turn of the whole."""
    ways = [tuple(np.round(leg.frame[:, 2]).astype(int)) for leg in fold_path.legs(as_opened)]
    assert ways == [
        (0, 0, 1),
        (1, 0, 0),
        (0, 1, 0),
        (-1, 0, 0),
        (0, 0, 1),
        (0, -1, 0),
    ]


def test_the_focus_is_sharp_on_the_axis_at_the_objectives_working_distance():
    state = placed().state
    look_at(state, 0.0, 0.0)
    behind_mm = focusing.focus_z(state, focusing.FOCUS_ON_WAVEFRONT) - state.elements[-1].back_z
    assert behind_mm == pytest.approx(twinkle.FOCUS_BEHIND_OBJECTIVE_MM, abs=0.001)
    assert behind_mm == pytest.approx(3.0, abs=0.05)
    assert wavefront_results.compute_psf(state, with_picture=False).strehl > 0.9


def test_the_scan_and_tube_lens_are_the_papers_100_and_375_mm(as_opened):
    scan = matrix_of(as_opened, *(f"Scan lens {n}" for n in range(1, 5)))
    tube = matrix_of(as_opened, "Tube lens 1", "Tube lens 2")
    assert -1.0 / scan[1, 0] == pytest.approx(100.0, rel=0.01)
    assert -1.0 / tube[1, 0] == pytest.approx(375.0, rel=0.015)
    both = scan_and_tube_lens(as_opened)
    objective_mm = part(as_opened, "Objective").z - part(as_opened, "Tube lens 2").back_z
    beam = (gap_matrix(objective_mm) @ both)[0, 0]
    assert abs(beam) == pytest.approx(twinkle.MAGNIFICATION, abs=0.005)
    objective = matrix_of(as_opened, "Objective")
    # Air to water: the focal length in air is that of a ray's height over its angle times n
    assert abs(1.0 / objective[1, 0]) == pytest.approx(12.5, rel=0.01)


def test_the_conjugate_distance_images_the_scanners_on_the_back_aperture(as_opened):
    objective_mm = part(as_opened, "Objective").z - part(as_opened, "Tube lens 2").back_z
    # The plate brings what is behind it nearer by t (1 - 1 / n)
    air_mm = objective_mm - twinkle.DICHROIC_THICKNESS_MM * (1.0 - 1.0 / 1.508)
    whole = gap_matrix(air_mm) @ scan_and_tube_lens(as_opened)
    assert -whole[0, 1] / whole[0, 0] == pytest.approx(twinkle.CONJUGATE_SCANNER_GAP_MM, abs=0.1)
    assert part(as_opened, "Scan lens 1").z - np.mean(
        [part(as_opened, name).z for name in ("Resonant scanner", "Galvo scanner")]
    ) == pytest.approx(twinkle.SCANNER_GAP_MM)


def test_the_field_is_the_papers_and_the_result_shown_is_the_traced_one():
    """d of about 1.3 mm along the diagonal; barrel distortion of at most 5 %."""
    state = placed().state
    side_mm = 2.0 * abs(landing_mm(state, 8.0, 0.0)[0])
    corner_mm = float(np.hypot(*landing_mm(state, 8.0, 8.0)))
    assert 2.0 * corner_mm == pytest.approx(1.3, abs=0.05)
    shown = {each.name: each.value for each in twinkle.results(twinkle.KIND.default_inputs())}
    assert shown["field_mm"] == pytest.approx(side_mm, rel=0.005)
    assert shown["back_aperture_beam_mm"] == pytest.approx(9.18, abs=0.05)
    assert shown["numerical_aperture"] == pytest.approx(0.366, abs=0.005)
    inputs = twinkle.KIND.default_inputs() | {"beam_mm": twinkle.PAPER_NA_BEAM_DIAMETER_MM}
    shown = {each.name: each.value for each in twinkle.results(inputs)}
    assert shown["numerical_aperture"] == pytest.approx(0.67, abs=0.01)
    scale_change = 1.0 - corner_mm / (2**0.5 * 2.0 * abs(landing_mm(state, 4.0, 0.0)[0]))
    assert 0.0 < scale_change < 0.05


@pytest.mark.parametrize(
    ("beam_mm", "across_um", "along_um"), [(4.39, 0.495, 2.37), (2.4, 0.774, 5.65)]
)
def test_the_two_photon_spot_turns_on_the_width_of_the_beam(beam_mm, across_um, along_um):
    """The paper measured 0.76 +- 0.03 by 5.4 +- 0.9 um: what a beam of about 2.4 mm gives."""
    state = placed(beam_mm=beam_mm).state
    look_at(state, 0.0, 0.0)
    x_um, y_um, z_um = two_photon.compute_two_photon_spot(state).width_um
    assert (x_um, y_um) == pytest.approx((across_um, across_um), rel=0.02)
    assert z_um == pytest.approx(along_um, rel=0.02)


def test_the_tube_lens_is_what_cuts_the_beam_at_the_edge_of_the_field():
    """The paper: the field is "limited by vignetting of the two inch diameter optics"."""
    state = placed(beam_mm=twinkle.PAPER_NA_BEAM_DIAMETER_MM).state
    look_at(state, 8.0, 8.0)
    result = vignetting.compute_vignetting(state, None, 3)
    most = max(result.blockers, key=lambda blocker: blocker.fraction[-1])
    assert most.name.startswith("Tube lens 1")
    assert most.fraction[-1] > 0.1


def test_its_glass_stretches_pulses_less_than_the_whole_path_was_measured_to():
    state = placed(beam_mm=twinkle.PAPER_NA_BEAM_DIAMETER_MM).state
    look_at(state, 0.0, 0.0)
    gdd_fs2 = dispersion.compute_dispersion(state).gdd_fs2
    assert gdd_fs2 == pytest.approx(7700.0, rel=0.02)  # of the 20 200 the paper measured


def test_every_scan_point_is_drawn_though_the_objective_cuts_the_beams_rim():
    state = placed(beam_mm=twinkle.PAPER_NA_BEAM_DIAMETER_MM).state
    result = footprint_diagram.compute_footprint_diagram(state, footprint_diagram.IMAGE_PLANE)
    assert len(result.footprints) == 25
    assert (
        min(int(each.on_rim.sum()) for each in result.footprints) == 0
    )  # the rims alone miss some
    assert result.has_beam_without_rim  # so that the plots fill the beams


def test_a_rebuild_changes_the_beam_only_if_its_input_changes():
    model = placed()
    model.set_instrument_inputs(3, {"beam_mm": 2.0})
    assert {light.diameter_mm for light in model.state.fields} == {2.0}
    for light in model.state.fields:
        light.diameter_mm = 3.0  # the user's own
    model.set_instrument_inputs(3, {"scan_deg": 5.0, "scanner_gap_mm": 72.8})
    assert {light.diameter_mm for light in model.state.fields} == {3.0}
    assert max(light.scan_angles_deg[0] for light in model.state.fields) == 5.0
    assert not any(element.is_stop for element in model.state.elements)


def test_its_beam_input_still_sets_the_beam_behind_a_fold_mirror():
    model = placed()
    model.insert_element(fold_mirrors.make_mirror(70.0, incidence_deg=45.0))
    assert model.state.elements[1].label == "Resonant scanner"
    model.set_instrument_inputs(1, {"beam_mm": 4.0})
    assert {light.diameter_mm for light in model.state.fields} == {4.0}


@pytest.mark.parametrize("name", [spec.name for spec in twinkle.KIND.inputs])
@pytest.mark.parametrize("end", ["minimum", "maximum"])
def test_it_can_be_built_and_traced_at_the_ends_of_each_input(name, end):
    spec = next(each for each in twinkle.KIND.inputs if each.name == name)
    state = placed(**{name: getattr(spec, end)}).state
    assert np.hypot(*landing_mm(state, 0.0, 0.0)) < 0.005


def test_saved_and_opened_again_it_is_the_same_and_live(tmp_path):
    model = placed(scan_deg=6.0, beam_mm=2.0)
    path = tmp_path / "twinkle.raycrafter"
    model.save_project(path)
    opened = OpticalModel()
    opened.load_project(path)
    assert opened.state.instruments == model.state.instruments
    assert opened.state.elements == model.state.elements
    opened.set_instrument_inputs(0, {"scan_deg": 8.0})


def test_behind_something_else_it_leaves_the_light_alone():
    model = OpticalModel()  # with its first lens
    before = copy.deepcopy(model.state.fields[0])
    model.add_instrument("twinkle")
    assert model.state.fields[0].wavelength_nm == before.wavelength_nm


def test_its_validation_page_is_named_in_one_place():
    publication = instruments.KINDS["twinkle"].publication
    assert publication.validation == twinkle.VALIDATION
    assert publication.licence == "CC BY 4.0"


def test_its_text_explains_the_light_outside_the_tube_lens_that_it_warns_of():
    model = OpticalModel(empty=True)
    model.add_instrument("twinkle", {})
    outside = light_outside(model.state)
    assert [each.name for each in outside] == ["Tube lens 1", "Tube lens 2"]
    assert 0.25 < max(outside[0].fraction) < 0.45  # "about a third", at a corner
    assert "outside the clear aperture of the tube lens" in " ".join(
        twinkle.KIND.publication.introduction
    )
