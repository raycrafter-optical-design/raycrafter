"""Field curvature as Zemax defines it (#215): the focus of rays very close to the chief ray."""

import numpy as np
import pytest

from raycrafter.api import Bench
from raycrafter.core import OpticalModel
from raycrafter.core.materials import WATER
from raycrafter.core.media import medium_index
from raycrafter.core.state import BeamField, OpticalState

# The evaluation design 100mm_TL_biconvex_obj_at_infinity: a Thorlabs LB1630-A with a 40 mm beam
# at 555 nm, the image 91.0102 mm behind the lens. Zemax's Field Curvature plot (OpticStudio,
# the design exported by RayCrafter) gives, in mm behind the image surface:
#   0 deg:   tangential 5.2106, sagittal 5.2106  (the paraxial focus, far behind the best focus
#                                                 the image sits at because of spherical aberration)
#   2 deg:   tangential 5.0187, sagittal 5.1192
ZEMAX_AT_0_DEG = 5.2106
ZEMAX_AT_2_DEG = {"tangential": 5.0187, "sagittal": 5.1192}
TOLERANCE_MM = 0.005


def biconvex_bench() -> Bench:
    bench = Bench(empty=True)
    bench.add_lens("LB1630-A", front_z_mm=100.0)
    bench.set_field(0, diameter_mm=40.0, wavelength_nm=555.0)
    bench.add_field(angle_deg=2.0)
    bench.select_field(0)
    bench.set_image_z(100.0 + 9.47 + 91.0102)
    return bench


@pytest.mark.parametrize("largest_deg", [2.0, 12.0])
def test_field_curvature_spans_the_designs_fields_as_its_distortion_does(largest_deg):
    """From 0 to the most oblique field, as Zemax's plot and the distortion curve beside it in
    the window; it stopped at 10 degrees (#345 review)."""
    bench = biconvex_bench()
    bench.add_field(angle_deg=largest_deg)
    curvature = bench.field_curvature()
    assert curvature.angles[0] == 0.0 and curvature.max_angle_deg == pytest.approx(largest_deg)
    assert curvature.angles.size == 11  # the same cost: one trace of 11 angles
    distortion = bench.distortion()
    assert distortion.curve_values[-1] == pytest.approx(largest_deg)


def test_field_curvature_matches_zemax_for_a_lens_with_spherical_aberration():
    curvature = biconvex_bench().field_curvature()
    assert curvature.tangential_shift[0] == pytest.approx(ZEMAX_AT_0_DEG, abs=TOLERANCE_MM)
    assert curvature.sagittal_shift[0] == pytest.approx(ZEMAX_AT_0_DEG, abs=TOLERANCE_MM)
    at_2_deg = int(np.argmin(np.abs(curvature.angles - 2.0)))
    assert curvature.tangential_shift[at_2_deg] == pytest.approx(
        ZEMAX_AT_2_DEG["tangential"], abs=TOLERANCE_MM
    )
    assert curvature.sagittal_shift[at_2_deg] == pytest.approx(
        ZEMAX_AT_2_DEG["sagittal"], abs=TOLERANCE_MM
    )


def test_on_axis_the_focus_is_the_paraxial_one_not_the_best_focus_of_the_fan():
    bench = biconvex_bench()
    bench.autofocus()  # the best focus of the whole beam, in front of the paraxial focus
    paraxial_focus_z = bench.summary().back_focal_length_mm + bench.element(0).back_z_mm
    curvature = bench.field_curvature()
    shift_to_paraxial_focus = paraxial_focus_z - bench.image_z_mm
    assert shift_to_paraxial_focus > 1.0  # the lens is far from corrected
    assert curvature.tangential_shift[0] == pytest.approx(shift_to_paraxial_focus, abs=0.01)
    assert curvature.sagittal_shift[0] == pytest.approx(shift_to_paraxial_focus, abs=0.01)


def test_a_rim_that_cuts_the_beam_does_not_change_the_focus_of_rays_near_the_chief_ray():
    bench = biconvex_bench()
    whole = bench.field_curvature()
    bench.add_aperture(95.0, diameter_mm=8.0)  # a quarter of the beam gets through
    stopped = bench.field_curvature()
    np.testing.assert_allclose(stopped.tangential_shift[:3], whole.tangential_shift[:3], atol=0.002)
    np.testing.assert_allclose(stopped.sagittal_shift[:3], whole.sagittal_shift[:3], atol=0.002)


def test_fold_mirrors_leave_field_curvature_as_it_is_without_them():
    # A flat mirror adds no aberration: the tangential and sagittal foci are those of the
    # straight path, whichever way it turns the light (tangential stays the pupil's y).
    straight = Bench(empty=True)
    straight.add_lens("AC254-100-A", front_z_mm=100.0)
    straight.add_lens("AC254-100-A", front_z_mm=300.0)
    straight.add_field(angle_deg=2.0)
    straight.select_field(0)
    expected = straight.field_curvature()
    for turn_deg in (90.0, 0.0):
        folded = Bench(empty=True)
        folded.add_lens("AC254-100-A", front_z_mm=100.0)
        folded.add_lens("AC254-100-A", front_z_mm=300.0)
        folded.add_mirror(z_mm=200.0, turn_deg=turn_deg)
        folded.add_field(angle_deg=2.0)
        folded.select_field(0)
        curvature = folded.field_curvature()
        np.testing.assert_allclose(curvature.tangential_shift[:3], expected.tangential_shift[:3])
        np.testing.assert_allclose(curvature.sagittal_shift[:3], expected.sagittal_shift[:3])


def test_in_water_the_shift_is_that_in_air_as_zemax_gives_it():
    # An ideal lens focuses in water (index n) at n f behind it. With the image plane 10 mm short
    # of that focus the shift is 10 mm in the water; Zemax quotes it as it would be in air,
    # 10 / n (checked on the evaluation's paraxial_excitation_chamber: Zemax -0.08434 mm, ours,
    # from the 0.1316 mm in the glass of n = 1.56, -0.0843).
    model = OpticalModel(empty=True)
    model.state = OpticalState(
        elements=[model.make_paraxial_lens(100.0, z=10.0, diameter_mm=40.0)],
        fields=[BeamField(diameter_mm=20.0), BeamField(diameter_mm=20.0, angle_deg=1.0)],
        image_z=200.0,
    )
    model.set_gap_medium(0, WATER)
    model.autofocus()
    focus_z = model.state.image_z
    model.state.image_z = focus_z - 10.0
    index = medium_index(WATER, model.state.selected_field.wavelength_nm)
    curvature = model.compute_field_curvature()
    assert curvature.tangential_shift[0] == pytest.approx(10.0 / index, rel=2e-3)
    assert curvature.sagittal_shift[0] == pytest.approx(10.0 / index, rel=2e-3)
