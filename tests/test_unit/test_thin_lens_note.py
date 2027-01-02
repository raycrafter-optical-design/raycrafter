"""A strong ideal thin lens hides part of the aberrations, and the results say so."""

import pytest

from raycrafter.core.examples import galvo_pair_scan_tube_catalogue
from raycrafter.core.model import OpticalModel
from raycrafter.core.placement import make_ideal_objective
from raycrafter.core.scan_map import compute_scan_map
from raycrafter.core.thin_lens_note import THIN_LENS_NOTE


def engine_into(focal_length_mm: float, as_objective: bool = False) -> OpticalModel:
    """The galvo pair's scan engine, and an ideal lens that focuses its light."""
    model = OpticalModel(empty=True)
    model.state = state = galvo_pair_scan_tube_catalogue()
    make = make_ideal_objective if as_objective else model.make_paraxial_lens
    lens = make(focal_length_mm, state.image_z + 2.0, 60.0)
    state.elements.append(lens)
    state.image_z = lens.z + focal_length_mm
    return model


@pytest.mark.parametrize(
    ("focal_length_mm", "as_objective", "said"),
    [(20.0, False, True), (20.0, True, False), (150.0, False, False)],
)
def test_it_is_said_of_a_strong_thin_lens_only(focal_length_mm, as_objective, said):
    model = engine_into(focal_length_mm, as_objective)
    map_ = compute_scan_map(model.state, 3)
    assert not map_.unavailable_reason
    assert (map_.thin_lens_note == THIN_LENS_NOTE) is said
    assert (THIN_LENS_NOTE in map_.notes) is said
    curve = model.compute_wavefront_vs_field(points=3)
    assert (curve.thin_lens_note == THIN_LENS_NOTE) is said
    assert (THIN_LENS_NOTE in curve.notes) is said


def test_what_it_says_is_true():
    """Its Strehl ratio is over that of the light in front of it, which the objective's is not."""
    in_front = compute_scan_map(galvo_pair_scan_tube_catalogue(), 3)
    thin = compute_scan_map(engine_into(20.0).state, 3)
    objective = compute_scan_map(engine_into(20.0, as_objective=True).state, 3)
    assert thin.rms_waves[0, 0] < 0.95 * in_front.rms_waves[0, 0]
    assert objective.rms_waves[0, 0] == pytest.approx(in_front.rms_waves[0, 0], rel=0.03)


def test_not_in_front_of_the_lens_nor_for_light_without_errors():
    model = engine_into(20.0)
    model.set_evaluation_plane(model.state.elements[-1].z - 1.0)
    assert compute_scan_map(model.state, 3).thin_lens_note == ""
    ideal = OpticalModel(empty=True)
    ideal.state = engine_into(20.0).state
    for element in ideal.state.elements[-1:]:
        ideal.state.elements = [element]
    assert ideal.compute_psf().notes == []
