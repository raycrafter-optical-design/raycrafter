"""The datasheet objective's paraxial trace agrees with its real rays near the axis (#363).

The real rays are mapped with the datasheet's object index, whatever medium the bench has in
front of the objective; so must the paraxial ones be (``raycrafter.core.interaction_paraxial``).
"""

from __future__ import annotations

import numpy as np
import pytest
from optiland.rays import RealRays

from raycrafter.core import analysis
from raycrafter.core.materials import AIR, WATER
from raycrafter.core.model import OpticalModel
from raycrafter.core.objective import AplanaticObjective
from raycrafter.core.optic_builder import build_optic
from raycrafter.core.placement import make_objective, make_paraxial_lens
from raycrafter.core.state import BeamField, ObjectPoint, OpticalState

FOCAL_LENGTH_MM = 9.0
TUBE_FOCAL_LENGTH_MM = 180.0
WATER_INDEX = 1.333  # the datasheet's; the bench's Water is 1.3367 at 520 nm
WAVELENGTH_NM = 520.0


def microscope(object_index: float, front_medium: str, back_medium: str = AIR) -> OpticalState:
    """An objective (f 9 mm, NA 0.5) with its focus on the source plane, and a tube lens."""
    objective_z = 20.0 + object_index * FOCAL_LENGTH_MM
    objective = make_objective(
        AplanaticObjective(FOCAL_LENGTH_MM, 0.5, object_index), z=objective_z
    )
    objective.medium_after = back_medium
    tube_z = objective_z + 100.0
    return OpticalState(
        elements=[objective, make_paraxial_lens(TUBE_FOCAL_LENGTH_MM, z=tube_z)],
        fields=[ObjectPoint(height_y_mm=0.1, numerical_aperture=0.3, wavelength_nm=WAVELENGTH_NM)],
        source_z=20.0,
        source_gap_locked=False,
        source_medium=front_medium,
        image_z=tube_z + TUBE_FOCAL_LENGTH_MM,
    )


def real_heights_and_slopes(optic, height_mm: float, slope: float):
    """A real ray from ``height_mm`` on the first surface's vertex plane, with this slope:
    its height and slope behind every surface from the first on."""
    length = np.hypot(1.0, slope)
    first_z = float(np.ravel(optic.surfaces.positions[1])[0])
    start_mm = -1.0  # in front of the first surface
    ones = np.ones(1)
    rays = RealRays(
        0.0 * ones,
        (height_mm + start_mm * slope) * ones,
        (first_z + start_mm) * ones,
        0.0 * ones,
        slope / length * ones,
        ones / length,
        ones,
        ones * WAVELENGTH_NM / 1000.0,
    )
    for surface in optic.surfaces.surfaces[1:]:
        surface.trace(rays)
    behind = optic.surfaces.surfaces[1:]
    return (
        np.array([float(np.ravel(surface.y)[0]) for surface in behind]),
        np.array([float(np.ravel(surface.M)[0] / np.ravel(surface.N)[0]) for surface in behind]),
    )


MEDIA = [
    pytest.param(1.0, AIR, AIR, id="air objective in air"),
    pytest.param(WATER_INDEX, WATER, AIR, id="water objective in water"),
    pytest.param(WATER_INDEX, AIR, AIR, id="water objective in air"),
    pytest.param(1.0, WATER, AIR, id="air objective in water"),
    pytest.param(WATER_INDEX, WATER, WATER, id="water on both sides"),
]


@pytest.mark.parametrize(("object_index", "front_medium", "back_medium"), MEDIA)
def test_the_paraxial_trace_is_the_real_one_near_the_axis(object_index, front_medium, back_medium):
    optic = build_optic(microscope(object_index, front_medium, back_medium))
    first_z = float(np.ravel(optic.surfaces.positions[1])[0])
    for height_mm, slope in ((1e-4, 0.0), (0.0, 1e-4), (1e-4, -2e-4)):
        heights, slopes = optic.paraxial.trace_generic(
            height_mm, slope, first_z, WAVELENGTH_NM / 1000.0, skip=1
        )
        real_heights, real_slopes = real_heights_and_slopes(optic, height_mm, slope)
        np.testing.assert_allclose(np.ravel(heights), real_heights, rtol=1e-6, atol=1e-11)
        np.testing.assert_allclose(np.ravel(slopes), real_slopes, rtol=1e-6, atol=1e-11)

        # and the matrix of both lenses together does the same
        matrix = np.asarray(optic.paraxial.ray_transfer_matrix(1, 2, WAVELENGTH_NM / 1000.0))
        height_out, slope_out = matrix @ [height_mm, slope]
        assert height_out == pytest.approx(real_heights[1], rel=1e-6, abs=1e-11)
        assert slope_out == pytest.approx(real_slopes[1], rel=1e-6, abs=1e-11)


@pytest.mark.parametrize(("object_index", "front_medium", "back_medium"), MEDIA)
def test_the_backwards_paraxial_trace_retraces_the_forward_one(
    object_index, front_medium, back_medium
):
    """Optiland finds the front focal point and the entrance pupil with light from the back."""
    optic = build_optic(microscope(object_index, front_medium, back_medium))
    # The front focal point of the objective and tube lens together, d = 100 mm apart, against
    # a real ray from it, which must leave parallel to the axis.
    front_focus_mm = float(np.ravel(optic.paraxial.F1())[0])  # from the first surface
    slope = 1e-5
    _heights, slopes = real_heights_and_slopes(optic, -front_focus_mm * slope, slope)
    assert slopes[1] == pytest.approx(0.0, abs=1e-6 * slope)


@pytest.mark.parametrize(("object_index", "front_medium", "back_medium"), MEDIA[:4])
def test_the_paraxial_magnification_is_the_tube_lens_over_the_focal_length(
    object_index, front_medium, back_medium
):
    """-180 / 9 whatever the medium: what the real chief ray gives (it read -20.10 before)."""
    state = microscope(object_index, front_medium, back_medium)
    optic = build_optic(state)
    height_mm = state.fields[0].height_y_mm
    # The chief ray leaves the sample parallel to the axis.
    heights, _slopes = real_heights_and_slopes(optic, height_mm, 0.0)
    assert heights[-1] / height_mm == pytest.approx(-20.0, rel=1e-6)
    assert analysis.trace_fast(state).summary.magnification == pytest.approx(-20.0, rel=1e-9)


def test_a_black_box_and_an_objective_on_one_bench_each_use_their_own_matrix():
    """The objective in water, then a scan lens given as a black box as the tube lens."""
    model = OpticalModel(empty=True)
    model.state = microscope(WATER_INDEX, WATER)
    model.state.fields = [ObjectPoint(numerical_aperture=0.05, wavelength_nm=850.0)]
    model.state.elements.pop(1)
    model.insert_elements([model.make_lens("Thorlabs LSM54-850", front_z=60.0)])
    box = model.state.elements[1]
    assert box.is_black_box

    box_alone = OpticalModel(empty=True)
    box_alone.state.fields = [BeamField(diameter_mm=2.0, wavelength_nm=850.0)]
    box_alone.insert_elements([box_alone.make_lens("Thorlabs LSM54-850", front_z=60.0)])
    box_focal_length_mm = float(build_optic(box_alone.state).paraxial.f2())

    model.state.image_z = box.back_z + 40.0
    optic = build_optic(model.state)
    behind_box = optic.surfaces.num_surfaces - 2
    matrix = np.asarray(optic.paraxial.ray_transfer_matrix(1, behind_box, 0.85))
    sample_to_objective = np.array([[1.0, WATER_INDEX * FOCAL_LENGTH_MM], [0.0, 1.0]])
    (_, _), (_, slope_per_slope) = matrix @ sample_to_objective
    # A ray from the sample's centre at slope u leaves the objective parallel to the axis at
    # height n f u, and so the box at the slope -n f u / f_box.
    expected = -WATER_INDEX * FOCAL_LENGTH_MM / box_focal_length_mm
    assert slope_per_slope == pytest.approx(expected, rel=1e-6)
