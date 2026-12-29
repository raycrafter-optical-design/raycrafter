"""The builds of a search (``quick_builds``) against those of the tolerance analysis (#593)."""

import numpy as np
import pytest

from raycrafter import Bench
from raycrafter.core.build_model import MANY_RAYS, _brightest_tilt, _peak, imaging_model
from raycrafter.core.gaps import touching_gap_mm
from raycrafter.core.perturbation import ElementErrors
from raycrafter.core.pupil_quadrature import polar_nodes
from raycrafter.core.quick_builds import Builds, _with_gap_set, simulated_builds, strehl_of_build
from raycrafter.core.searched_design import _as_built_of
from raycrafter.core.tolerance_analyses import run_tolerance_analysis
from raycrafter.core.tolerance_terms import error_terms
from raycrafter.core.tolerances import with_tolerances
from raycrafter.core.tolerancing import (
    MIN_COMPENSATOR_GAP_MM,
    FieldGrid,
    evaluate_build,
    field_grid,
)

BUILDS = 6
WAVELENGTHS_NM = [920.0, 1040.0]
FAST_PAIR = [("LF1822-B", False), ("LB1471-B", False)]


def bench_of(parts, gaps_mm, beam_mm, angle_deg=0.0, wavelength_nm=980.0) -> Bench:
    """Lenses on the axis, focused."""
    bench = Bench(empty=True)
    for number, (part_number, turned) in enumerate(parts):
        bench.add_lens(part_number, 100.0 + 60.0 * number)
        if turned:
            bench.flip_lens(number)
    for number, gap_mm in enumerate(gaps_mm):
        bench.set_gap(number, gap_mm)
    light = {"wavelength_nm": wavelength_nm, "vergence_dioptres": 0.0, "angle_deg": angle_deg}
    bench.set_field(0, diameter_mm=beam_mm, **light)
    bench.autofocus()
    return bench


def quick_and_full(state, wavelengths_nm=WAVELENGTHS_NM):
    """The same builds by the search's way and by the tolerance analysis."""
    settings = {"monte_carlo_builds": BUILDS, "wavelengths_nm": wavelengths_nm}
    state = with_tolerances(state, settings)
    *_, quick = simulated_builds(state, wavelengths_nm, BUILDS, 4, lambda fraction, text: None)
    return quick, run_tolerance_analysis(state, builds_only=True)


@pytest.mark.parametrize("angle_deg", [0.0, 0.5])
def test_every_build_comes_out_as_in_the_tolerance_analysis(angle_deg):
    bench = bench_of(FAST_PAIR, [2.8], 10.0, angle_deg=angle_deg)
    quick, full = quick_and_full(bench.state())
    assert quick.strehl.shape == (BUILDS, len(quick.grid.lights))
    assert ([] if quick.adjusted_gap is None else [quick.adjusted_gap]) == full.compensator_gaps
    # The gap that is set in each goes a few hundredths of a millimetre further or less far
    assert quick.strehl == pytest.approx(full.monte_carlo.strehls, abs=0.025)
    difference = quick.strehl.min(axis=1) - full.monte_carlo.worst_strehl
    assert np.mean(difference) == pytest.approx(0.0, abs=0.01)
    assert quick.design_strehl == pytest.approx(full.nominal_compensated.worst_strehl, abs=0.005)


def test_they_come_in_batches_and_the_last_one_has_them_all():
    state = bench_of([("AC254-200-B", False)], [], 10.0).state()
    told = []
    batches = simulated_builds(state, [980.0], 5, 2, lambda fraction, text: told.append(text))
    results = list(batches)
    assert [len(each.strehl) for each in results] == [2, 4, 5]
    assert np.array_equal(results[0].strehl, results[-1].strehl[:2])
    assert told[-1] == "build 5 of 5"


def test_a_poor_image_comes_out_as_in_the_tolerance_analysis_too():
    # Its brightest place is off the middle, and few rays gave one of its wavelengths 0.7 for 0.05
    state = bench_of([("AC254-050-AB", False)], [], 22.0, wavelength_nm=550.0).state()
    quick, full = quick_and_full(state, [500.0, 600.0])
    assert full.monte_carlo.worst_strehl.max() < 0.06
    assert quick.strehl == pytest.approx(full.monte_carlo.strehls, abs=0.03)
    difference = quick.strehl.min(axis=1) - full.monte_carlo.worst_strehl
    assert difference == pytest.approx(0.0, abs=0.01)


def test_the_brightest_place_of_a_ring_is_found():
    # Two waves of defocus across the pupil: dark in the middle, and a bright ring round it
    x, y, share = polar_nodes(*MANY_RAYS)
    defocus = 1.0 * (x**2 + y**2) - 0.5
    tilts = 2.0 * np.stack([x, y])[None]
    assert abs(np.sum(share * np.exp(2j * np.pi * defocus))) ** 2 < 1e-6
    around = 0.5 * np.linspace(0.0, 1.0, 201)
    ring = [abs(np.sum(share * np.exp(2j * np.pi * (defocus + r * 2.0 * x)))) ** 2 for r in around]
    assert max(ring) > 0.04
    start = _brightest_tilt(defocus[None], tilts, share[None])
    found = _peak(defocus[None], tilts, share[None], start)
    assert found == pytest.approx(max(ring), abs=2e-3)


def test_no_gap_is_set_inside_an_assembly_or_against_the_design_s_own_choice():
    bench = bench_of(FAST_PAIR, [2.8], 10.0)

    def adjusted_gap():
        state = with_tolerances(bench.state(), {"wavelengths_nm": WAVELENGTHS_NM})
        return next(simulated_builds(state, WAVELENGTHS_NM, 1, 1, lambda *_: None)).adjusted_gap

    assert adjusted_gap() == 0
    bench.set_tolerances(auto_pick_gap=False)
    assert adjusted_gap() is None
    bench.set_tolerances(auto_pick_gap=True)
    bench.make_assembly(0, 1)
    assert adjusted_gap() is None


def test_a_build_with_no_light_scores_nothing():
    state = bench_of(FAST_PAIR, [2.8], 10.0).state()
    grid = field_grid(state, WAVELENGTHS_NM)
    assert strehl_of_build(state, grid, {}).min() > 0.8
    assert strehl_of_build(state, grid, {0: ElementErrors(decentre_y_mm=40.0)}).max() == 0.0


def test_light_that_a_rim_cuts_gets_rays_enough():
    # With few, the edge of the light fell between them. The image is too good for the other reason
    # for many rays (``SCATTERED_WAVES``).
    bench = bench_of([("AC254-200-B", False)], [], 16.0)
    bench.lock_source_gap(False)
    bench.set_source_gap(200.0)
    bench.set_field(0, angle_deg=1.5)
    state = bench.state()
    grid = field_grid(state, [980.0])
    full = evaluate_build(state, grid, {})
    assert full.vignetted and full.rms_waves.max() < 0.1
    # 0.01 off with few
    assert strehl_of_build(state, grid, {}) == pytest.approx(np.ravel(full.strehl), abs=0.005)


def test_the_seed_of_the_design_chooses_the_builds():
    state = bench_of(FAST_PAIR, [2.8], 10.0).state()

    def strehl(**settings):
        *_, last = simulated_builds(
            with_tolerances(state, settings), [980.0], 3, 3, lambda *_: None
        )
        return last.strehl

    assert np.array_equal(strehl(), strehl())
    assert not np.allclose(strehl(), strehl(seed=state.tolerances.seed + 1), atol=1e-3)


def test_no_gap_is_set_where_it_wins_next_to_nothing():
    state = with_tolerances(bench_of(FAST_PAIR, [2.8], 3.0).state(), {})
    first = next(simulated_builds(state, WAVELENGTHS_NM, 1, 1, lambda *_: None))
    assert first.design_strehl > 0.99 and first.adjusted_gap is None


def test_a_gap_is_not_closed_until_the_lenses_touch():
    bench = bench_of(FAST_PAIR, [2.8], 10.0)
    front, back = bench.state().elements[:2]
    room_mm = 0.05
    bench.set_gap(0, touching_gap_mm(front, back) + MIN_COMPENSATOR_GAP_MM + room_mm)
    state = bench.state()
    focal = [term for term in error_terms(state, []) if term.error == "focal_length_percent"]
    model = imaging_model(state, field_grid(state, [980.0]), focal, [(0, "gap_mm")])
    off = np.zeros((2, len(model.coordinates)))
    off[:, 0] = 3.0, -3.0
    changes_mm = _with_gap_set(state, model, 0, off)[:, model.coordinates.index((0, "gap_mm"))]
    assert min(changes_mm) == pytest.approx(-room_mm, abs=1e-6) and max(changes_mm) > 0.0


def test_a_design_and_each_place_count_by_the_worst():
    # Two builds of three places (the middle, half way, the edge) at two wavelengths
    points = [(0.0, 0.0), (0.0, 0.5), (0.0, -0.5), (1.0, 0.0)]
    grid = FieldGrid([], points, [500.0, 600.0], 2.0, 0)
    strehl = np.full((2, 8), 0.9)
    strehl[:, 4] = 0.8  # the middle, second wavelength
    strehl[:, 2] = 0.7  # half way, the other side
    strehl[:, 7] = 0.6, 0.4  # the edge, second wavelength
    found = _as_built_of(Builds(grid, strehl, 0.95, 1), [500.0, 600.0])
    assert found.median_strehl == pytest.approx(0.5) and found.adjusted_gap == 2
    places = [(each.at, each.median_strehl) for each in found.by_place]
    assert places == [
        (0.0, pytest.approx(0.8)),
        (0.5, pytest.approx(0.7)),
        (1.0, pytest.approx(0.5)),
    ]
