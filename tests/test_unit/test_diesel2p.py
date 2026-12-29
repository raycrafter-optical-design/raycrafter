"""The Diesel2p instrument (``core.diesel2p``): placed with its light, traced to the sample, rebuilt,
saved and opened again."""

import copy

import numpy as np
import pytest

from raycrafter.core import (
    arm_clashes,
    diesel2p,
    focusing,
    fold_mirrors,
    instruments,
    scanners,
    transmission,
    wavefront,
    wavefront_results,
)
from raycrafter.core import diesel2p_design as design
from raycrafter.core.model import OpticalModel
from raycrafter.core.state import BeamProfile, PlacedMirror


def placed(**inputs) -> OpticalModel:
    model = OpticalModel()
    model.new_design()
    model.add_instrument("diesel2p", inputs)
    return model


def field_at(state, x_deg: float, y_deg: float) -> int:
    """The scan point nearest these galvo angles."""
    return int(
        np.argmin(
            [np.hypot(a - x_deg, b - y_deg) for a, b in (f.scan_angles_deg for f in state.fields)]
        )
    )


def landings_mm(state) -> list[tuple[float, float]]:
    """Where the central ray of each field meets the image plane."""
    return [wave.chief_point_mm for wave in wavefront.trace_wavefronts(state, state.fields, 9)]


def test_it_is_placed_with_its_light_and_its_sample():
    state = placed().state

    names = [element.name for element in state.elements]
    assert len(names) == len(set(names)) == 22
    assert (names[0], names[7], names[-1]) == ("X galvo", "Y galvo", "Coverslip")
    assert state.elements[-1].medium_after == "SEAWATER"
    assert state.image_z - state.elements[-1].back_z == pytest.approx(0.5)
    assert {light.wavelength_nm for light in state.fields} == {910.0}
    assert [light.diameter_mm for light in state.fields] == pytest.approx([8.0 / 1.5] * 9)
    assert len(state.fields) == 9 and state.beam_profile == BeamProfile.GAUSSIAN
    assert state.selected_field.scan_angles_deg == (0.0, 0.0)


def test_behind_something_else_it_leaves_the_light_alone():
    model = OpticalModel()  # with its first lens
    model.add_instrument("diesel2p")
    assert {light.wavelength_nm for light in model.state.fields} != {910.0}


def test_on_the_axis_the_focus_is_half_a_millimetre_behind_the_coverslip():
    state = placed().state
    focus_z = focusing.focus_z(state, focusing.FOCUS_ON_WAVEFRONT)
    assert focus_z - state.elements[-1].back_z == pytest.approx(design.TISSUE_MM, abs=0.01)


@pytest.mark.parametrize("field_mm", [0.5, 1.5, 2.5, 2.9])
def test_the_galvos_take_the_focus_as_far_as_the_input_says(field_mm):
    state = placed(field_mm=field_mm).state
    angle_deg = diesel2p.galvo_angle_deg(field_mm)
    landings = landings_mm(state)
    for sign in (-1.0, 1.0):
        x_mm, y_mm = landings[field_at(state, sign * angle_deg, 0.0)]
        assert (abs(x_mm), abs(y_mm)) == pytest.approx((field_mm, 0.0), abs=0.005)
        x_mm, y_mm = landings[field_at(state, 0.0, sign * angle_deg)]
        assert (abs(x_mm), abs(y_mm)) == pytest.approx((0.0, field_mm), abs=0.005)


def test_the_image_is_as_sharp_as_the_paper_says_along_both_axes():
    """Fig. 1e: a Strehl ratio above 0.8 over nearly 5 x 5 mm. No light is lost there; some
    is in the corners of the square."""
    state = placed().state
    angle_deg = diesel2p.galvo_angle_deg(2.5)
    for x_deg, y_deg, strehl in ((0.0, 0.0, 0.93), (angle_deg, 0.0, 0.93), (0.0, angle_deg, 0.95)):
        state.selected_field_index = field_at(state, x_deg, y_deg)
        psf = wavefront_results.compute_psf(state, with_picture=False)
        assert psf.strehl == pytest.approx(strehl, abs=0.02)
        assert psf.fraction_through == pytest.approx(1.0)
    state.selected_field_index = field_at(state, angle_deg, angle_deg)
    assert wavefront_results.compute_psf(state, with_picture=False).fraction_through < 0.95


def test_the_two_photon_spot_is_near_the_measured_one():
    """The paper measured about 1 x 8 um (FWHM) with 0.2 um beads; an evenly lit beam gives 0.64 x
    5.4 um."""
    model = placed()
    model.state.selected_field_index = field_at(model.state, 0.0, 0.0)
    across_x, across_y, along = model.compute_two_photon_spot().width_um
    assert (across_x, across_y) == pytest.approx((0.80, 0.82), abs=0.02)
    assert along == pytest.approx(6.25, abs=0.1)


def test_the_light_goes_straight_through_the_polarising_cube():
    state = placed().state
    result = transmission.compute_transmission(state)
    assert result.polarisation is not None
    assert result.polarisation.share == pytest.approx(0.95)


def test_a_changed_scan_makes_the_fields_again_and_moves_nothing():
    model = placed()
    before = copy.deepcopy(model.state)
    for light in model.state.fields:
        light.diameter_mm = 7.0  # the user's own beam

    model.set_instrument_inputs(3, {"field_mm": 1.0})

    state = model.state
    assert [e.z for e in state.elements] == pytest.approx([e.z for e in before.elements])
    assert state.image_z == pytest.approx(before.image_z)  # 0.5 mm: no pushing out to 1 mm
    assert state.elements[-1].medium_after == "SEAWATER"
    widest_deg = max(light.scan_angles_deg[0] for light in state.fields)
    assert widest_deg == pytest.approx(diesel2p.galvo_angle_deg(1.0))
    assert {light.diameter_mm for light in state.fields} == {7.0}


def test_undo_brings_the_scan_back():
    model = placed()
    model.record_undo_step()
    before = copy.deepcopy(model.state)
    model.set_instrument_inputs(0, {"field_mm": 1.0})
    model.record_undo_step()
    model.undo()
    assert model.state.instruments == before.instruments
    assert model.state.fields == before.fields


def test_saved_and_opened_again_it_is_the_same(tmp_path):
    model = placed(field_mm=2.0)
    path = tmp_path / "diesel2p.raycrafter"
    model.save_project(path)
    opened = OpticalModel()
    opened.load_project(path)
    assert opened.state.instruments == model.state.instruments
    assert opened.state.elements == model.state.elements
    np.testing.assert_allclose(landings_mm(opened.state), landings_mm(model.state), atol=1e-9)
    opened.set_instrument_inputs(0, {"field_mm": 2.5})  # still live


def test_a_fold_mirror_may_stand_in_front_of_it():
    """The galvos' outlines follow the number of mirrors in front; that is no change of the instrument."""
    model = placed()
    outline = model.state.elements[0].outline_mm
    model.insert_element(fold_mirrors.make_mirror(40.0, incidence_deg=45.0))
    assert model.state.elements[1].outline_mm != outline
    model.set_instrument_inputs(1, {"field_mm": 1.0})
    assert model.state.elements[1].outline_mm != outline  # and it stays right after a rebuild


def test_its_parts_change_only_through_its_input_until_it_is_detached():
    model = placed()
    with pytest.raises(ValueError, match="Diesel2p is an instrument"):
        model.set_mirror_scan(0, True, max_angle_deg=5.0)
    model.detach_instrument(0)
    model.set_mirror_scan(0, True, max_angle_deg=5.0)
    assert model.state.elements[0].scan.max_angle_deg == 5.0


def test_the_galvos_reach_the_largest_scan_and_clear_the_glass_beside_them():
    state = placed(field_mm=diesel2p.MAX_FIELD_MM).state
    for index in (0, 7):
        galvo = state.elements[index]
        assert isinstance(galvo, PlacedMirror) and galvo.scan is not None
        assert galvo.scan.max_angle_deg <= scanners.part_limit_deg(galvo.scan.part)
        # Its furthest corner stays clear of the glass whatever its angle: the first face's rim is
        # 3.11 mm nearer the galvo than its vertex.
        reach_mm = max(np.hypot(*corner) for corner in galvo.outline_mm) + galvo.scan.pivot_depth_mm
        assert reach_mm < design.GALVO_TO_RELAY_MM - 3.11


def test_its_results():
    model = placed()
    values = {r.name: r.value for r in instruments.instrument_results(model.state, 0)}
    assert values["objective_focal_length_mm"] == pytest.approx(30.43, abs=0.02)
    assert values["pupil_mm"] == pytest.approx(31.8, abs=0.1)
    assert values["galvo_angle_deg"] == pytest.approx(19.04, abs=0.01)


def test_the_na_shown_is_that_of_the_light_traced():
    """The bar gave the paper's 0.54, which a beam with a wider edge than 8 mm would make."""
    state = placed().state
    state.selected_field_index = field_at(state, 0.0, 0.0)
    (wave,) = wavefront.trace_wavefronts(state, [state.selected_field], 33)
    results = instruments.instrument_results(state, 0)
    values = {result.name: result.value for result in results}
    # Of the beam's faint edge; Twinkle and remote focusing give theirs at 1/e^2, and say so
    assert "NA (edge) = 0.523" in [result.text() for result in results]
    assert values["numerical_aperture"] == pytest.approx(wave.numerical_aperture, abs=0.001)


def test_its_text_explains_the_overlap_it_warns_of():
    model = placed()
    (clash,) = arm_clashes.clashes(model.state)
    text = " ".join(diesel2p.KIND.publication.introduction)
    assert f"elements {clash[0]} and {clash[1]} overlap" in text
