"""The aplanatic objective in Optiland (#355): the same rays as ``AplanaticObjective.trace``, and
the same rays as the prototype's own output for the same inputs (2p_tissue_phantom
``virtual_objective``; ``tests/data/objective/prototype_reference.json``, made with
``AplanaticObjective(...).trace`` there)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from optiland.interactions.base import BaseInteractionModel
from optiland.rays import RealRays

from raycrafter.core.objective import AplanaticObjective
from raycrafter.core.objective_field_limit import FieldFalloff, FrontAperture
from raycrafter.core.objective_optiland import AplanaticInteractionModel
from tests.objective_optic import objective_optic

REFERENCE = Path(__file__).parents[1] / "data" / "objective" / "prototype_reference.json"


def traced_by_optiland(objective, starts, directions, wavelength_um=0.55):
    """The first surface after the object: where Optiland's trace leaves each ray."""
    radius = objective.object_sphere_radius_mm
    optic = objective_optic(objective, after_distance_mm=40.0)
    count = len(starts)
    rays = RealRays(
        starts[:, 0],
        starts[:, 1],
        starts[:, 2] - radius,
        directions[:, 0],
        directions[:, 1],
        directions[:, 2],
        np.ones(count),
        np.full(count, wavelength_um),
    )
    optic.surfaces.trace(rays)
    return optic.surfaces.surfaces[1], radius


@pytest.mark.parametrize(
    "objective",
    [
        AplanaticObjective(9.0, 0.8, 1.0, working_distance_mm=2.0),
        AplanaticObjective(
            9.0,
            0.94,
            1.333,
            working_distance_mm=2.0,
            field_limit=FieldFalloff((0, 0.5, 1.0, 2.0), (1, 0.8, 0.4, 0.05)),
        ),
        AplanaticObjective(9.0, 0.95, 1.333, pupil_distance_mm=15.0),
        AplanaticObjective(20.0, 0.5, 1.0, field_limit=FrontAperture(14.0, 8.0)),
    ],
)
def test_optiland_surface_traces_the_same_rays_as_the_function(objective):
    rng = np.random.default_rng(3)
    count = 800
    starts = np.column_stack(
        [rng.uniform(-0.6, 0.6, count), rng.uniform(-0.6, 0.6, count), np.zeros(count)]
    )
    sine = rng.uniform(0, 1.05 * objective.sin_theta_max, count)  # some beyond the NA
    azimuth = rng.uniform(0, 2 * np.pi, count)
    directions = np.column_stack(
        [sine * np.cos(azimuth), sine * np.sin(azimuth), np.sqrt(1 - sine**2)]
    )
    expected = objective.trace(starts, directions)
    surface, radius = traced_by_optiland(objective, starts, directions)

    np.testing.assert_allclose(surface.x, expected.positions_mm[:, 0], atol=1e-10)
    np.testing.assert_allclose(surface.y, expected.positions_mm[:, 1], atol=1e-10)
    np.testing.assert_allclose(surface.z + radius, expected.positions_mm[:, 2], atol=1e-10)
    np.testing.assert_allclose(surface.L, expected.directions[:, 0], atol=1e-12)
    np.testing.assert_allclose(surface.M, expected.directions[:, 1], atol=1e-12)
    # Optiland's optical path to the sphere plus the model's correction is the function's path.
    np.testing.assert_allclose(surface.opd, expected.optical_path_mm, atol=1e-10)
    np.testing.assert_array_equal(np.asarray(surface.intensity) > 0, expected.accepted)
    assert 0 < expected.accepted.sum() < count


@pytest.mark.parametrize(
    "name", ["air_na08", "water_na094_falloff", "air_na05_far_pupil_front_aperture"]
)
def test_rays_agree_with_the_prototype_own_output(name):
    """Known values: the prototype's rays for the same inputs, through the function and through
    the Optiland surface, to about 1e-9 mm (the prototype's ``field_path`` "plane" is this
    module's only path, and its infinite conjugate the only one)."""
    case = json.loads(REFERENCE.read_text())[name]
    parameters = case["objective"]
    assert parameters.pop("magnification") is None
    assert parameters.pop("field_path") == "plane"
    objective = AplanaticObjective.from_dict(parameters)
    starts, directions = np.array(case["positions"]), np.array(case["directions"])
    accepted = np.array(case["accepted"])
    assert 0 < accepted.sum() < len(accepted)  # the clipping is in the data

    traced = objective.trace(starts, directions)
    np.testing.assert_array_equal(traced.accepted, accepted)
    np.testing.assert_allclose(traced.positions_mm, case["exit_positions"], atol=1e-9)
    np.testing.assert_allclose(traced.directions, case["exit_directions"], atol=1e-12)
    np.testing.assert_allclose(traced.optical_path_mm, case["optical_path"], atol=1e-9)
    np.testing.assert_allclose(traced.pupil_positions_mm, case["pupil"], atol=1e-9)
    np.testing.assert_allclose(
        objective.opd_mm(traced)[accepted], np.array(case["opd"])[accepted], atol=1e-9
    )

    surface, radius = traced_by_optiland(objective, starts, directions)
    np.testing.assert_allclose(
        surface.x[accepted], np.array(case["exit_positions"])[accepted, 0], atol=1e-9
    )
    np.testing.assert_allclose(
        surface.L[accepted], np.array(case["exit_directions"])[accepted, 0], atol=1e-12
    )
    np.testing.assert_allclose(
        surface.opd[accepted], np.array(case["optical_path"])[accepted], atol=1e-9
    )


def test_optiland_focal_length_and_serialisation():
    objective = AplanaticObjective(9.0, 0.8, 1.333, working_distance_mm=2.0)
    optic = objective_optic(objective)
    assert optic.paraxial.f2() == pytest.approx(9.0)
    assert optic.paraxial.f1() == pytest.approx(-9.0 * 1.333)
    model = optic.surfaces.surfaces[1].interaction_model
    assert isinstance(model, AplanaticInteractionModel)
    rebuilt = BaseInteractionModel.from_dict(
        model.to_dict(), parent_surface=optic.surfaces.surfaces[1]
    )
    assert rebuilt.objective == objective
    with pytest.raises(NotImplementedError):
        model.flip()


def test_a_medium_behind_the_objective_divides_the_output_slope_by_its_index():
    """The paraxial rule of Optiland's ideal lens, n' u' = n u - y / f, for a beam of an object
    point: in water (n' 1.333) the beam leaves at 1 / 1.333 of its slope in air."""
    objective = AplanaticObjective(9.0, 0.5, 1.0)
    starts, directions = np.array([[0.4, 0.0, 0.0]]), np.array([[0.0, 0.0, 1.0]])
    in_air = objective.trace(starts, directions).directions[0]
    in_water = objective.trace(starts, directions, image_index=1.333).directions[0]
    assert in_air[0] / in_air[2] == pytest.approx(-0.4 / 9.0)
    assert in_water[0] / in_water[2] == pytest.approx(-0.4 / 9.0 / 1.333)
