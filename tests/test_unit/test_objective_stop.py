"""With a datasheet objective on the bench and no stop chosen, the analyses that fill the stop
fill the objective's back aperture (#361)."""

from __future__ import annotations

import numpy as np
import pytest

from raycrafter.core import image_simulation, overlays, vignetting
from raycrafter.core.model import OpticalModel
from raycrafter.core.objective import AplanaticObjective
from raycrafter.core.placement import make_objective, make_paraxial_lens
from raycrafter.core.plot_geometry import overlay_plane_labels, vignetting_notes
from raycrafter.core.state import BeamField, ObjectPoint, OpticalState, PlacedAperture
from raycrafter.core.stop import set_stop, stop_index, with_stop_filled

FOCAL_LENGTH_MM = 9.0
TUBE_FOCAL_LENGTH_MM = 180.0
SOURCE_Z_MM = 20.0
OBJECTIVE_Z_MM = SOURCE_Z_MM + FOCAL_LENGTH_MM


def microscope(
    numerical_aperture: float = 0.5,
    tube_gap_mm: float | None = 100.0,
    height_mm: float = 0.3,
    field_na: float = 0.2,
    **datasheet,
) -> OpticalState:
    """An air objective (f 9 mm) focused on the source plane, and a tube lens (25.4 mm radius)
    behind it unless ``tube_gap_mm`` is None."""
    elements = [
        make_objective(
            AplanaticObjective(FOCAL_LENGTH_MM, numerical_aperture, 1.0, **datasheet),
            z=OBJECTIVE_Z_MM,
        )
    ]
    if tube_gap_mm is not None:
        elements.append(make_paraxial_lens(TUBE_FOCAL_LENGTH_MM, z=OBJECTIVE_Z_MM + tube_gap_mm))
    return OpticalState(
        elements=elements,
        fields=[ObjectPoint(height_y_mm=height_mm, numerical_aperture=field_na)],
        source_z=SOURCE_Z_MM,
        source_gap_locked=False,
        image_z=elements[-1].z + TUBE_FOCAL_LENGTH_MM,
    )


def marginal_sines(result: overlays.Annotations) -> list[float]:
    """The sine of each marginal ray's angle at the sample."""
    return [
        float((ray.y[1] - ray.y[0]) / np.hypot(ray.y[1] - ray.y[0], ray.z[1] - ray.z[0]))
        for ray in result.rays
        if ray.kind == "marginal"
    ]


def marginal_heights_behind_objective(result: overlays.Annotations) -> list[float]:
    return [float(ray.y[1]) for ray in result.rays if ray.kind == "marginal"]


def test_the_overlays_fill_the_back_aperture_at_the_objectives_na():
    result = overlays.compute_annotations(microscope())
    stop = result.plane("stop")
    assert (stop.z_mm, stop.radius_mm) == pytest.approx((OBJECTIVE_Z_MM + 9.0, 4.5))  # f, f NA
    assert not stop.virtual
    # The marginal rays leave the objective at f NA, the sine condition's height, and all of
    # them reach the image.
    assert sorted(marginal_heights_behind_objective(result)) == pytest.approx([-4.5, 4.5], rel=1e-6)
    for ray in result.rays:
        assert np.isfinite(ray.y).all()
    # Object space is telecentric. The exit pupil is the back aperture's image in the tube lens,
    # 91 mm behind it: 1/s' = 1/180 - 1/91.
    assert result.plane("entrance_pupil") is None
    assert any("telecentric" in note for note in result.notes)
    image_mm = 1.0 / (1.0 / TUBE_FOCAL_LENGTH_MM - 1.0 / 91.0)
    exit_pupil = result.plane("exit_pupil")
    assert exit_pupil.z_mm == pytest.approx(OBJECTIVE_Z_MM + 100.0 + image_mm, abs=1e-4)
    assert exit_pupil.radius_mm == pytest.approx(4.5 * abs(image_mm) / 91.0, rel=1e-6)


def test_the_chief_ray_leaves_the_sample_parallel_to_the_axis():
    chief = overlays.compute_annotations(microscope()).rays[0]
    assert chief.y[1] == pytest.approx(0.3, abs=1e-6)  # its height at the sample
    assert chief.y[-1] == pytest.approx(-20.0 * 0.3, rel=1e-6)


def test_the_results_name_the_objectives_back_aperture():
    state = microscope()
    result = overlays.compute_annotations(state)
    assert not result.stop_chosen
    assert "objective's back aperture" in result.notes[0]
    assert overlay_plane_labels(result)["stop"] == "stop (objective's back aperture)"
    notes = vignetting_notes(vignetting.compute_vignetting(state))
    assert any("objective's back aperture stands in" in note for note in notes)


def test_a_smaller_back_aperture_is_the_one_filled_and_a_larger_one_only_to_the_na():
    small = overlays.compute_annotations(microscope(pupil_diameter_mm=6.0))
    assert small.plane("stop").radius_mm == 3.0
    assert sorted(marginal_heights_behind_objective(small)) == pytest.approx([-3.0, 3.0], rel=1e-6)
    large = overlays.compute_annotations(microscope(pupil_diameter_mm=20.0))
    assert large.plane("stop").radius_mm == pytest.approx(4.5)
    assert all(np.isfinite(ray.y).all() for ray in large.rays)


def test_an_objective_alone_has_overlays_and_vignetting():
    state = microscope(tube_gap_mm=None)
    result = overlays.compute_annotations(state)
    assert result.plane("stop").z_mm == pytest.approx(OBJECTIVE_Z_MM + 9.0)
    assert all(np.isfinite(ray.y).all() for ray in result.rays)
    lost = vignetting.compute_vignetting(state)
    assert lost.transmitted == pytest.approx(np.ones(lost.angles_deg.size))
    assert "collimated" in lost.illumination_note


def test_the_relative_illumination_of_a_telecentric_objective_is_even():
    """Every field point sends the whole NA cone through, and the magnification is the same
    everywhere, so an even scene has an even image (before, it wandered from 0.65 to 1.11)."""
    result = vignetting.compute_vignetting(microscope())
    np.testing.assert_allclose(result.relative_illumination, 1.0, rtol=1e-4)


def test_a_tube_lens_in_front_of_the_back_aperture_leaves_it_virtual():
    result = overlays.compute_annotations(microscope(tube_gap_mm=5.0))
    assert result.plane("stop").virtual
    assert result.plane("stop").z_mm == pytest.approx(OBJECTIVE_Z_MM + 9.0)
    assert sorted(marginal_heights_behind_objective(result)) == pytest.approx([-4.5, 4.5], rel=1e-6)


def test_a_lens_in_front_of_the_objective_does_not_take_the_stop_from_it():
    """Such as a cover glass: a wide, weak element between the sample and the objective."""
    state = microscope()
    state.elements.insert(0, make_paraxial_lens(1e6, z=SOURCE_Z_MM + 2.0))
    filled = with_stop_filled(state)
    assert stop_index(filled) == 1 and filled.elements[1].is_objective
    result = overlays.compute_annotations(state)
    assert all(np.isfinite(ray.y).all() for ray in result.rays)
    assert max(map(abs, marginal_sines(result))) == pytest.approx(0.5, rel=1e-4)


def test_a_chosen_stop_is_filled_as_before():
    state = microscope(tube_gap_mm=100.0)
    iris = PlacedAperture(z=OBJECTIVE_Z_MM + 50.0, diameter_mm=4.0)
    state.elements.insert(1, iris)
    set_stop(state, 1)
    result = overlays.compute_annotations(state)
    assert result.stop_chosen
    stop = result.plane("stop")
    assert (stop.z_mm, stop.radius_mm) == (OBJECTIVE_Z_MM + 50.0, 2.0)
    assert sorted(marginal_heights_behind_objective(result)) == pytest.approx([-2.0, 2.0], rel=1e-6)


def test_the_bench_itself_is_left_as_it_was():
    state = microscope()
    with_stop_filled(state)
    assert stop_index(state) is None and not state.fields_fill_stop


def test_a_beam_that_cannot_fill_the_back_aperture_is_said_to_be_so():
    """Parallel light in front of the objective comes to a point in its back focal plane."""
    state = microscope()
    state.fields = [BeamField(diameter_mm=1.0)]
    notes = overlays.compute_annotations(state).notes
    assert any("cannot be aimed" in note for note in notes)
    result = vignetting.compute_vignetting(state, max_angle_deg=1.0, points=3)
    assert np.isnan(result.relative_illumination).all()
    assert "cannot be filled" in result.illumination_note


def test_the_evaluation_plane_may_be_in_front_of_the_tube_lens():
    model = OpticalModel(empty=True)
    model.state = microscope()
    model.set_evaluation_plane(OBJECTIVE_Z_MM + 50.0)
    result = model.compute_vignetting()
    assert result.transmitted[0] == pytest.approx(1.0)


def test_a_picture_is_imaged_with_the_back_aperture_filled_by_a_wider_field():
    """The light of the sample is wider than the objective accepts: this raised "An objective's
    stop is its back aperture, not a stop to set"."""
    state = microscope(numerical_aperture=0.3, field_na=0.6)
    lit, notes = image_simulation.scene_lighting(state)
    assert stop_index(lit) == 0 and lit.fields_fill_stop
    assert any("aperture" in note for note in notes)
    result = image_simulation.compute_image_simulation(
        state, pixels=image_simulation.PIXEL_RANGE[0]
    )
    assert result.unavailable_reason == ""
