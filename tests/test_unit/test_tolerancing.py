"""One build of a design and its criterion (#252, ``raycrafter.core.tolerancing``).

The reference numbers are those of the issue's prototype for scan lens D and the original lens
it replaced (``tests.scan_lenses``): an independent ray trace whose Strehl ratio is Marechal's
estimate, so agreement is to about 0.01 (the issue: within 0.0003 for D and 0.01 for the
original).
"""

import numpy as np
import pytest

from raycrafter import Bench
from raycrafter.core.perturbation import ElementErrors
from raycrafter.core.tolerance_analyses import evaluate_errors
from raycrafter.core.tolerancing import evaluate_build, field_grid
from tests.scan_lenses import DESIGN_D, ORIGINAL, scan_lens_bench

AC300 = 2  # the element index of D's AC300-100-B


@pytest.fixture(scope="module")
def design_d():
    state = scan_lens_bench(DESIGN_D).state()
    return state, field_grid(state)


@pytest.fixture(scope="module")
def original():
    state = scan_lens_bench(ORIGINAL).state()
    return state, field_grid(state)


def test_the_field_grid_reaches_the_largest_field_in_x_y_and_the_diagonals(design_d):
    state, grid = design_d
    assert len(grid.lights) == 13 and grid.max_angle_deg == 11.0
    assert grid.wavelengths_nm == [920.0]
    angles = {(round(light.angle_x_deg, 3), round(light.angle_deg, 3)) for light in grid.lights}
    assert {(0.0, 11.0), (-11.0, 0.0), (0.0, -5.5), (7.778, -7.778)} <= angles


def test_a_design_with_no_image_is_refused():
    with pytest.raises(ValueError, match="no lens"):
        field_grid(Bench(empty=True).state())
    telescope = Bench(empty=True)
    telescope.add_lens("AC254-100-A", front_z_mm=100.0)
    telescope.add_lens("AC254-100-A", front_z_mm=300.0)
    telescope.set_image_z(500.0)
    with pytest.raises(ValueError, match="collimated"):
        field_grid(telescope.state())


def test_the_designs_score_as_in_the_prototype(design_d, original):
    state, grid = design_d
    nominal = evaluate_build(state, grid, {})
    assert nominal.worst_strehl == pytest.approx(0.996, abs=0.002)
    assert nominal.focal_pv_um == pytest.approx(25.0, abs=2.0)  # field curvature as designed
    assert nominal.focal_tilt_mrad == pytest.approx(0.0, abs=1e-9)
    state, grid = original
    nominal = evaluate_build(state, grid, {})
    assert nominal.worst_strehl == pytest.approx(0.848, abs=0.01)
    assert nominal.focal_pv_um == pytest.approx(134.0, abs=5.0)


def test_a_shimmed_gap_finds_the_originals_better_spacing(original):
    """Re-spacing the LC1120 -> LB1106 gap from 30.10 to 31.62 mm lifts the original's worst
    Strehl ratio from 0.86 to 0.92 (the issue)."""
    state, grid = original
    shimmed = evaluate_build(state, grid, {}, [0])
    assert shimmed.worst_strehl == pytest.approx(0.92, abs=0.01)
    assert shimmed.gap_changes_mm[0] == pytest.approx(31.62 - 30.10, abs=0.15)


def test_decentres_in_x_and_y_cost_the_same_on_a_round_design(design_d):
    state, grid = design_d
    in_x = evaluate_build(state, grid, {AC300: ElementErrors(decentre_x_mm=0.05)}, [1])
    in_y = evaluate_build(state, grid, {AC300: ElementErrors(decentre_y_mm=0.05)}, [1])
    assert in_x.worst_strehl == pytest.approx(in_y.worst_strehl, abs=1e-5)
    assert in_x.focal_tilt_mrad == pytest.approx(in_y.focal_tilt_mrad, rel=1e-4)
    # Each field's Strehl ratio is that of its twin turned by 90 degrees.
    np.testing.assert_allclose(sorted(in_x.strehl), sorted(in_y.strehl), atol=1e-5)


def test_the_ac300s_decentre_costs_and_tilts_as_in_the_prototype(design_d):
    """A 50 um decentre of the AC300-100-B, with refocus and the shim: -0.014 of Strehl and a
    focal plane tilted 5.5 mrad (the issue's prototype)."""
    state, grid = design_d
    nominal = evaluate_build(state, grid, {}, [1])
    build = evaluate_build(state, grid, {AC300: ElementErrors(decentre_x_mm=0.05)}, [1])
    assert build.worst_strehl - nominal.worst_strehl == pytest.approx(-0.014, abs=0.002)
    assert build.focal_tilt_mrad == pytest.approx(5.5, abs=0.3)


def test_the_ac300s_focal_length_costs_a_tenth_with_refocus_alone(design_d):
    state, grid = design_d
    nominal = evaluate_build(state, grid, {})
    worst = min(
        evaluate_build(state, grid, {AC300: ElementErrors(focal_length_percent=sign)}).worst_strehl
        for sign in (1.0, -1.0)
    )
    assert worst - nominal.worst_strehl == pytest.approx(-0.10, abs=0.01)
    # A shim takes it out, wherever the 1 % has put the focus.
    shimmed = evaluate_build(state, grid, {AC300: ElementErrors(focal_length_percent=-1.0)}, [1])
    assert shimmed.worst_strehl > 0.99


def test_what_if_gives_a_build_against_the_design(design_d):
    state, _grid = design_d
    answer = evaluate_errors(state, {AC300: ElementErrors(decentre_y_mm=0.08)}, [])
    assert answer["design"]["worst_strehl"] > answer["build"]["worst_strehl"]
    assert answer["worst_strehl_change"] < -0.01
    assert answer["axis_image_shift_um"] > 10.0
    assert len(answer["build"]["fields"]) == 13
    with pytest.raises(ValueError, match="no element 9"):
        evaluate_errors(state, {9: ElementErrors(decentre_y_mm=0.08)})
