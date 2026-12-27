"""One build of a design and its criterion (#252, ``raycrafter.core.tolerancing``).

The reference numbers are those of the issue's prototype for scan lens D and the original lens
it replaced (``tests.scan_lenses``): an independent ray trace whose Strehl ratio is Marechal's
estimate, so agreement is to about 0.01 (the issue: within 0.0003 for D and 0.01 for the
original).
"""

import copy
from dataclasses import replace

import numpy as np
import pytest

from raycrafter import Bench
from raycrafter.core import cut_pupil_quadrature
from raycrafter.core.evaluation_plane import set_evaluation_plane
from raycrafter.core.fields import pivoted
from raycrafter.core.perturbation import SOURCE_INDEX, ElementErrors
from raycrafter.core.tolerance_analyses import evaluate_errors
from raycrafter.core.tolerancing import evaluate_build, field_grid
from raycrafter.core.wavefront import SWEEP_PUPIL_SAMPLES, trace_wavefronts
from tests.act508 import act508_bench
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
    assert {(0.0, 11.0), (-11.0, 0.0), (0.0, -5.5)} <= angles
    # A diagonal point leans at 45 deg, 11 deg from the axis in all.
    diagonal = grid.lights[11]
    slopes = np.tan(np.radians([diagonal.angle_x_deg, diagonal.angle_deg]))
    assert slopes[0] == pytest.approx(-slopes[1]) and slopes[0] > 0.0
    assert np.hypot(*slopes) == pytest.approx(np.tan(np.radians(11.0)))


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


def test_a_pivoted_beam_is_swung_alike_in_x_and_y(design_d):
    """A beam aimed through a pivot keeps it in x as in y, so on a round design the x and y
    points of the grid image alike (they did not when x was set by its angle alone)."""
    state, grid = design_d
    pivoting = copy.copy(state)
    pivoting.fields = [
        pivoted(state, replace(light, pivot_z_mm=state.source_z + 5.0)) for light in state.fields
    ]
    grid = field_grid(pivoting)
    plus_y, minus_y, plus_x, minus_x = (grid.lights[n] for n in (5, 6, 7, 8))
    assert plus_y.offset_mm != 0.0
    assert plus_x.offset_x_mm == pytest.approx(plus_y.offset_mm, abs=1e-9)
    assert minus_x.offset_x_mm == pytest.approx(minus_y.offset_mm, abs=1e-9)
    assert plus_x.offset_mm == 0.0 and plus_y.offset_x_mm == 0.0
    strehl = evaluate_build(pivoting, grid, {}).strehl
    assert strehl[7] == pytest.approx(strehl[5], abs=1e-4)
    assert strehl[8] == pytest.approx(strehl[6], abs=1e-4)


def test_focus_travel_is_the_optical_change_not_the_gap():
    """Two ideal f = 100 mm lenses 50 mm apart focus 33.33 mm behind the second. A gap 0.1 mm
    longer carries the image plane with it, but the focus is then 33.289 mm behind it: the
    travel is the change of that distance, -0.0443 mm, and the plane ends up 0.0557 mm on."""
    bench = Bench(empty=True)
    bench.add_paraxial_lens(100.0, front_z_mm=100.0)
    bench.add_paraxial_lens(100.0, front_z_mm=150.0)
    bench.set_field(0, diameter_mm=2.0, wavelength_nm=633.0)
    bench.autofocus()
    state = bench.state()
    grid = field_grid(state)
    design = evaluate_build(state, grid, {})
    build = evaluate_build(state, grid, {0: ElementErrors(gap_mm=0.1)})
    distance_mm = 1.0 / (1.0 / 100.0 + 1.0 / 49.9)
    travel_mm = distance_mm - 100.0 / 3.0
    assert build.refocus_mm - design.refocus_mm == pytest.approx(travel_mm, abs=2e-4)
    assert build.image_z_mm - design.image_z_mm == pytest.approx(0.1 + travel_mm, abs=2e-4)
    answer = evaluate_errors(state, {0: ElementErrors(gap_mm=0.1)}, [])
    assert answer["refocus_um"] == pytest.approx(travel_mm * 1e3, abs=0.2)
    assert answer["image_plane_shift_um"] == pytest.approx((0.1 + travel_mm) * 1e3, abs=0.2)


def test_refocus_weights_a_gaussian_beam_as_the_rms_wavefront_does():
    """The refocus parabola of a field is its RMS wavefront error against the plane's shift:
    at no shift it is ``rms_waves`` squared, and it is lowest at ``best_focus_offset_mm``, both
    of which count each ray by its amplitude (#244). Counting by brightness instead moved a
    Gaussian beam's best focus and changed its variance by several per cent."""
    bench = Bench()  # one aberrated lens
    bench.set_field(0, angle_deg=3.0)
    bench.set_beam_profile("gaussian", fill_factor=0.5)
    bench.autofocus()
    state = bench.state()
    (wave,) = trace_wavefronts(state, [state.fields[0]], SWEEP_PUPIL_SAMPLES)
    assert np.ptp(wave.amplitude) > 0.5  # strongly apodised, so the weighting matters
    variance, cross, curvature = wave.focus_parabola()
    assert variance == pytest.approx(wave.rms_waves**2, rel=1e-9)
    assert -cross / curvature == pytest.approx(wave.best_focus_offset_mm(), rel=1e-9)


def test_a_builds_rms_and_refocus_use_the_quadrature_as_the_window_does(design_d):
    """The refocus parabola and the RMS of a build are integrated over the quadrature points of
    an uncut pupil (``PupilWave.nodes``, #271, #275), as the window's RMS wavefront and autofocus
    are: the RMS reported is that of a trace of the chief field at the plane the build ended at."""
    state, grid = design_d
    build = evaluate_build(state, grid, {})
    refocused = replace(state, image_z=build.image_z_mm)
    (wave,) = trace_wavefronts(refocused, [grid.lights[0]], SWEEP_PUPIL_SAMPLES, quadrature=True)

    assert wave.quadrature is not None
    assert build.rms_waves[0] == pytest.approx(wave.rms_waves, rel=1e-9)


# ----------------------------------------------------------------- the evaluation plane (#253)

DECENTRE_MM = 0.3  # an error large enough to see in the tests below
FOCAL_ERROR_PERCENT = 1.0  # +1 % on f = 100 mm moves the focus by about 1 mm


@pytest.fixture(scope="module")
def intermediate_image():
    """A collimated beam, an AC254-100-A, and an AC254-050-A far behind its focus: the design
    is judged at the intermediate image (z = 203.7 mm) between them, a poor image at the image
    plane. Returns the state with and without the evaluation plane, and the field grid of each."""
    bench = Bench(empty=True)
    bench.add_lens("AC254-100-A", front_z_mm=100.0)
    bench.add_lens("AC254-050-A", front_z_mm=300.0)
    bench.set_field(0, diameter_mm=8.0, angle_deg=2.0, wavelength_nm=587.6)
    bench.autofocus()
    plain = bench.state()
    separate = copy.deepcopy(plain)
    set_evaluation_plane(separate, 203.7)
    return plain, separate, field_grid(plain), field_grid(separate)


def test_a_build_is_judged_at_the_evaluation_plane_when_it_is_separate(intermediate_image):
    """A decentre and a tilt of the lens behind the plane change nothing there; at the image
    plane they do (and the design's own score there is another, poor, number)."""
    plain, separate, plain_grid, separate_grid = intermediate_image
    behind = {1: ElementErrors(decentre_y_mm=DECENTRE_MM, tilt_x_deg=0.5)}
    at_plane = evaluate_build(separate, separate_grid, {})
    assert at_plane.worst_strehl == pytest.approx(0.94, abs=0.02)  # the first lens's own image
    rebuilt = evaluate_build(separate, separate_grid, behind)
    np.testing.assert_array_equal(rebuilt.strehl, at_plane.strehl)
    assert rebuilt.refocus_mm == at_plane.refocus_mm
    # The plane it was refocused to is between the lenses, not at the image plane.
    assert 106.5 < at_plane.image_z_mm < 300.0 and at_plane.image_z_mm == pytest.approx(
        203.5, abs=0.5
    )
    at_image = evaluate_build(plain, plain_grid, {})
    assert at_image.image_z_mm > 311.5 and at_image.worst_strehl < 0.1
    assert evaluate_build(plain, plain_grid, behind).worst_strehl != at_image.worst_strehl


def test_the_lenses_in_front_of_the_plane_keep_their_misalignments(intermediate_image):
    """The first lens decentred sends the chief ray of the axis off by the decentre at the
    plane, which is then refocused for the first lens's own focal length error."""
    _plain, separate, _, grid = intermediate_image
    design = evaluate_build(separate, grid, {})
    build = evaluate_build(
        separate,
        grid,
        {0: ElementErrors(decentre_y_mm=DECENTRE_MM, focal_length_percent=FOCAL_ERROR_PERCENT)},
    )
    assert build.axis_image_um[1] - design.axis_image_um[1] == pytest.approx(
        DECENTRE_MM * 1e3, rel=0.01
    )
    # The compensator is the evaluation plane: it moved by the focus's move, about 1 mm.
    assert build.refocus_mm - design.refocus_mm == pytest.approx(1.0, abs=0.1)
    assert build.image_z_mm - design.image_z_mm == pytest.approx(1.0, abs=0.1)


def test_without_a_separate_evaluation_plane_nothing_changes(intermediate_image):
    """With the plane coupled (its z kept for next time) a build is scored exactly as before
    the plane existed: same numbers, to the last bit."""
    plain, _separate, grid, _ = intermediate_image
    coupled = copy.deepcopy(plain)
    coupled.evaluation_z = 203.7
    errors = {0: ElementErrors(decentre_y_mm=0.1, gap_mm=0.05), 1: ElementErrors(tilt_y_deg=0.1)}
    assert coupled.evaluation_plane_separate is False
    for each in ({}, errors):
        before = evaluate_build(plain, grid, each)
        after = evaluate_build(coupled, grid, each)
        np.testing.assert_array_equal(before.strehl, after.strehl)
        np.testing.assert_array_equal(before.rms_waves, after.rms_waves)
        assert before.image_z_mm == after.image_z_mm
        assert before.refocus_mm == after.refocus_mm


def test_an_error_of_the_gap_the_plane_is_in_moves_it_with_the_lens_behind(intermediate_image):
    """The evaluation plane keeps its distance from the lens behind it (Rob, #253), so a gap
    error between the lenses carries the plane with the second lens, away from the image the
    first lens forms: the plane is refocused back, and that is the build's focus travel."""
    _plain, separate, _, grid = intermediate_image
    design = evaluate_build(separate, grid, {})
    build = evaluate_build(separate, grid, {0: ElementErrors(gap_mm=0.3)})
    assert build.refocus_mm - design.refocus_mm == pytest.approx(-0.3, abs=0.01)
    assert build.image_z_mm == pytest.approx(design.image_z_mm, abs=0.01)
    np.testing.assert_allclose(build.strehl, design.strehl, atol=0.01)


# ------------------------------------------------------------ a plane far from focus (#281)


@pytest.fixture(scope="module")
def one_lens():
    """An AC254-100-A with an 8 mm beam at 2 deg, focused, and its field grid."""
    bench = Bench(empty=True)
    bench.add_lens("AC254-100-A", front_z_mm=100.0)
    bench.set_field(0, diameter_mm=8.0, angle_deg=2.0, wavelength_nm=587.6)
    bench.autofocus()
    state = bench.state()
    return state, field_grid(state), evaluate_build(state, field_grid(state), {})


@pytest.mark.parametrize("short_mm", [10.0, 40.0, 80.0])
def test_a_plane_far_from_focus_is_refocused_to_the_focus(one_lens, short_mm):
    """From 26 waves RMS (40 mm short) the first parabola step overshoots, and three steps did
    not settle (0.34 mm off, worst Strehl 0.475); 151 waves (80 mm short) ended 158 mm off. The
    steps now go on until one is below the tolerance."""
    state, grid, focused = one_lens
    far = replace(state, image_z=focused.image_z_mm - short_mm)
    build = evaluate_build(far, grid, {})
    assert build.refocus_converged
    assert build.image_z_mm == pytest.approx(focused.image_z_mm, abs=0.005)
    assert build.refocus_mm == pytest.approx(short_mm, abs=0.005)
    assert build.worst_strehl == pytest.approx(focused.worst_strehl, abs=0.005)


def test_a_build_near_focus_stops_after_one_step(one_lens, monkeypatch):
    """A build a few waves from focus is refocused by one move, as it was with a fixed three
    steps: it does not matter that the most steps is cut to one more than that."""
    state, grid, focused = one_lens
    near = replace(state, image_z=focused.image_z_mm - 2.0)
    monkeypatch.setattr("raycrafter.core.tolerancing.REFOCUS_MOST_STEPS", 2)
    build = evaluate_build(near, grid, {})
    assert build.refocus_converged
    assert build.refocus_mm == pytest.approx(2.0, abs=0.005)


def test_a_refocus_that_does_not_converge_is_flagged(one_lens, monkeypatch):
    """After the most steps a build still moving is marked, in its numbers and, for the
    analysis, in its notes: not a wrong number left silent."""
    state, grid, focused = one_lens
    far = replace(state, image_z=focused.image_z_mm - 80.0)
    monkeypatch.setattr("raycrafter.core.tolerancing.REFOCUS_MOST_STEPS", 1)
    build = evaluate_build(far, grid, {})
    assert not build.refocus_converged
    assert build.to_dict(grid)["refocus_converged"] is False
    assert "refocus_converged" not in focused.to_dict(grid)


def _beam_through_iris(iris_mm: float, beam_mm: float = 30.0):
    """The state of the ACT508-200-A with a beam through an iris (diameters), and its field grid
    (the axis alone)."""
    bench = act508_bench()
    bench.set_field(0, diameter_mm=beam_mm)
    bench.autofocus()
    bench.add_aperture(95.0, diameter_mm=iris_mm)
    state = bench.state()
    return state, field_grid(state)


@pytest.mark.parametrize("iris_mm", [29.9999, 29.99, 29.9, 29.0])
def test_a_beam_cut_by_a_rim_scores_as_an_uncut_beam_of_that_width(iris_mm):
    """On the grid of rays the RMS fell by 1 % as soon as the rim cut a sliver (#530)."""
    cut = evaluate_build(*_beam_through_iris(iris_mm), {})
    as_wide = evaluate_build(*_beam_through_iris(40.0, beam_mm=iris_mm), {})
    assert cut.vignetted and not as_wide.vignetted
    assert cut.rms_waves[0] == pytest.approx(as_wide.rms_waves[0], rel=1e-3)
    assert cut.image_z_mm == pytest.approx(as_wide.image_z_mm, abs=1e-4)


@pytest.mark.parametrize("iris_mm", [29.7, 20.0])
def test_a_cut_builds_rms_agrees_with_a_dense_grid(iris_mm):
    """257 rays across with the edge of the light in its place (``rim_quadrature``)."""
    state, grid = _beam_through_iris(iris_mm)
    build = evaluate_build(state, grid, {})
    in_focus = replace(state, image_z=build.image_z_mm)
    (dense,) = trace_wavefronts(in_focus, grid.lights, 257, edge_rays=True)
    assert build.rms_waves[0] == pytest.approx(dense.rms_waves, rel=1e-3)


def test_a_beam_moved_against_a_rim_is_cut_alike_in_every_direction():
    """The beam moved 0.6 mm in an iris 1 mm wider than it. Moved along x, the grid's outermost
    ray is cut; at 42 degrees the rim passes between the grid's rays, and only the quadrature's
    rays meet it: the RMS was then the grid's, 1 % lower than an uncut beam's."""
    state, grid = _beam_through_iris(31.0)
    along_x = evaluate_build(state, grid, {SOURCE_INDEX: ElementErrors(decentre_x_mm=0.6)})
    slanted = ElementErrors(
        decentre_x_mm=0.6 * np.cos(np.radians(42.0)), decentre_y_mm=0.6 * np.sin(np.radians(42.0))
    )
    at_a_slant = evaluate_build(state, grid, {SOURCE_INDEX: slanted})
    assert at_a_slant.rms_waves[0] == pytest.approx(along_x.rms_waves[0], rel=1e-3)
    assert at_a_slant.image_z_mm == pytest.approx(along_x.image_z_mm, abs=1e-4)


def test_a_cut_build_with_errors_of_zero_is_the_design():
    state, grid = _beam_through_iris(25.0)
    design = evaluate_build(state, grid, {})
    build = evaluate_build(state, grid, {0: ElementErrors(), SOURCE_INDEX: ElementErrors()})
    assert build.rms_waves[0] == design.rms_waves[0]
    assert build.image_z_mm == design.image_z_mm and build.worst_strehl == design.worst_strehl


def test_the_edge_of_the_light_is_found_once_for_each_build_and_never_if_uncut(monkeypatch):
    found = []
    find = cut_pupil_quadrature.lit_nodes
    monkeypatch.setattr(
        cut_pupil_quadrature, "lit_nodes", lambda *args: found.append(1) or find(*args)
    )
    evaluate_build(*_beam_through_iris(40.0), {})
    assert not found
    evaluate_build(*_beam_through_iris(25.0), {})
    assert len(found) == 1


def test_a_gap_that_runs_to_the_end_of_its_range_is_marked(original):
    """The tube lens ACT508-400-A + 100 mm + AC508-300-A: a longer gap goes on improving the mean
    over the fields beyond the 2 mm allowed."""
    bench = Bench(empty=True)
    bench.add_lens("ACT508-400-A", front_z_mm=100.0)
    bench.add_lens("AC508-300-A", front_z_mm=300.0)
    bench.set_gap(0, 100.0)
    bench.lock_source_gap(False)
    bench.set_source_z(bench.elements[0].front_z_mm - 100.0)
    bench.lock_source_gap(True)
    bench.set_field(0, diameter_mm=18.0, wavelength_nm=555.0)
    bench.add_field(angle_deg=2.5)
    bench.autofocus()
    state = bench.state()
    build = evaluate_build(state, field_grid(state), {}, [0])
    assert build.gap_changes_mm == [pytest.approx(2.0)] and build.gaps_at_limit == [True]
    # The original scan lens has its best gap within the range.
    build = evaluate_build(*original, {}, [0])
    assert abs(build.gap_changes_mm[0]) < 2.0 and build.gaps_at_limit == [False]
