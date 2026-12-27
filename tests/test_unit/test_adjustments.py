"""What to make adjustable in a found design (#593): the fast model of its builds against the
tolerance analysis, and designs whose answer is known beforehand."""

import json

import numpy as np
import pytest

from raycrafter import Bench
from raycrafter.core import adjustments
from raycrafter.core.adjustments import CENTRING, GAP, expander_advice, imaging_advice
from raycrafter.core.build_model import expander_model, imaging_model
from raycrafter.core.expander_measures import adjusted_gap, set_spacing, strehl_of_build
from raycrafter.core.perturbation import SOURCE_INDEX, SOURCE_KEY
from raycrafter.core.quick_builds import errors_of
from raycrafter.core.searched_design import Stopped
from raycrafter.core.tolerance_analyses import error_terms
from raycrafter.core.tolerances import with_tolerances
from raycrafter.core.tolerancing import field_grid

NEAR_INFRARED_NM = 980.0


def bench_of(parts, gaps_mm, beam_mm, angle_deg=0.0, focused=True) -> Bench:
    """Lenses on the axis, made with ordinary ``Bench`` calls."""
    bench = Bench(empty=True)
    for number, (part_number, turned) in enumerate(parts):
        bench.add_lens(part_number, 100.0 + 60.0 * number)
        if turned:
            bench.flip_lens(number)
    for number, gap_mm in enumerate(gaps_mm):
        bench.set_gap(number, gap_mm)
    light = {"wavelength_nm": NEAR_INFRARED_NM, "vergence_dioptres": 0.0, "angle_deg": angle_deg}
    bench.set_field(0, diameter_mm=beam_mm, **light)
    if focused:
        bench.autofocus()
    return bench


@pytest.fixture(scope="module")
def fast_pair() -> Bench:
    """A negative and a positive singlet at f/5 whose spherical aberrations cancel: sharp on
    paper, and only as long as both lenses are where and what they should be."""
    return bench_of([("LF1822-B", False), ("LB1471-B", False)], [2.8], 18.0)


def with_only(state, *kinds):
    return with_tolerances(state, {"included_tolerances": list(kinds)})


def plain(model, row) -> dict:
    """A row of a model's errors as ``Bench.what_if`` takes them."""
    errors: dict = {}
    for (element, error), value in zip(model.coordinates, row, strict=True):
        key = SOURCE_KEY if element == SOURCE_INDEX else element
        errors.setdefault(key, {})[error] = float(value)
    return errors


def test_a_slow_doublet_needs_nothing_but_the_focus():
    bench = bench_of([("AC254-200-B", False)], [], 10.0)
    advice = imaging_advice(bench.state(), [NEAR_INFRARED_NM])
    assert advice.needed == [] and advice.fixed_gaps == []
    assert advice.strehl_focus_only > 0.97 and advice.next_gain < 0.02
    assert advice.advice.startswith("Nothing but the focus needs to be adjustable")
    assert advice.focus_travel_mm == pytest.approx(2.0, abs=1.0)  # 1 % of 200 mm, at most


def test_a_gap_that_is_off_is_put_right_by_that_gap_and_nothing_else():
    """A pair at f/4 with an error of its spacing alone: setting the gap takes back exactly that
    error, so the travel is the error's and the design is as good as on paper."""
    pair = bench_of([("LF1822-B", False), ("LB1471-B", False)], [3.3], 22.0)
    pair.set_tolerances(included_tolerances=["gap_mm"], gap_mm=1.2)
    on_paper = pair.what_if({}, compensator_gaps=[])["build"]["worst_strehl"]
    advice = imaging_advice(pair.state(), [NEAR_INFRARED_NM])
    (needed,) = advice.needed
    assert (needed.kind, needed.number) == (GAP, 1)
    assert needed.gain > 0.05 and needed.is_sure
    assert needed.strehl_with == pytest.approx(on_paper, abs=0.02)
    assert 0.5 <= needed.travel_mm <= 1.5
    assert advice.fixed_gaps == []
    for tried in advice.tried:
        if tried.kind == CENTRING:  # no centring can do anything about it
            assert abs(tried.gain) < 1e-3
    assert "Make the first gap (between lens 1 and lens 2) adjustable, ±" in advice.advice


def test_with_lenses_only_off_the_axis_centring_one_of_them_helps(fast_pair):
    advice = imaging_advice(with_only(fast_pair.state(), "decentre_mm"), [NEAR_INFRARED_NM])
    (needed,) = advice.needed
    assert needed.kind == CENTRING and needed.strehl_with > 0.97 and needed.gain > 0.3
    assert needed.precision_mm < 0.05 < needed.travel_mm
    assert advice.fixed_gaps == [1] and "plain spacer" in advice.advice
    (gap,) = [each for each in advice.tried if each.kind == GAP]
    assert gap.gain < 0.02


def test_the_model_gives_what_the_tolerance_analysis_gives(fast_pair):
    """Off the axis too, for random builds, before and after a gap and a lens are set: each build
    traced with ``Bench.what_if``."""
    bench = bench_of([("LF1822-B", False), ("LB1471-B", False)], [2.8], 12.0, angle_deg=0.5)
    state = bench.state()
    moves = [(0, "gap_mm"), (1, "decentre_x_mm"), (1, "decentre_y_mm")]
    grid = field_grid(state, [NEAR_INFRARED_NM])
    model = imaging_model(state, grid, error_terms(state, []), moves)
    errors = model.draw(8, np.random.default_rng(3))
    columns = [model.coordinates.index(move) for move in moves]
    span = np.array([2.0, 1.0, 1.0])
    settings = model.best_settings(errors, columns, -span, span)
    adjusted = errors.copy()
    adjusted[:, columns] += settings
    for rows in (errors, adjusted):
        modelled, _ = model.worst_strehl(rows)
        traced = [
            bench.what_if(plain(model, row), compensator_gaps=[])["build"]["worst_strehl"]
            for row in rows
        ]
        # The model leaves out products of two errors: a little out in a build, not on the whole
        assert modelled == pytest.approx(np.array(traced), abs=0.04)
        assert np.mean(modelled) == pytest.approx(np.mean(traced), abs=0.015)
    assert np.all(model.worst_strehl(adjusted)[0] > model.worst_strehl(errors)[0] - 0.01)

    # The gap alone, set by the tolerance analysis itself
    only_gap = model.best_settings(errors, columns[:1], -span[:1], span[:1])
    by_model = errors[0].copy()
    by_model[columns[0]] += only_gap[0, 0]
    itself = bench.what_if(plain(model, errors[0]), compensator_gaps=[0])
    assert model.worst_strehl(by_model[None])[0][0] == pytest.approx(
        itself["build"]["worst_strehl"], abs=0.04
    )


def test_settings_stay_within_their_travel(fast_pair):
    state = fast_pair.state()
    moves = [(0, "gap_mm"), (0, "decentre_x_mm"), (0, "decentre_y_mm")]
    model = imaging_model(
        state, field_grid(state, [NEAR_INFRARED_NM]), error_terms(state, []), moves
    )
    errors = model.draw(50, np.random.default_rng(3))
    columns = [model.coordinates.index(move) for move in moves]
    low, high = np.array([-0.1, -0.05, -0.05]), np.array([0.3, 0.05, 0.05])
    settings = model.best_settings(errors, columns, low, high)
    assert np.all(settings >= low) and np.all(settings <= high)
    assert np.any(settings == high) and np.any((settings > low) & (settings < high))

    def error_of(moved):
        left = errors.copy()
        left[:, columns] += moved
        weights = model._weights(left)
        return np.einsum("ba,ac,bc->b", weights, model._products, weights)

    best = error_of(settings)
    for column in range(3):  # no small move within the travel is better
        for step in (-0.01, 0.01):
            tried = settings.copy()
            tried[:, column] = np.clip(tried[:, column] + step, low[column], high[column])
            assert np.all(error_of(tried) >= best - 1e-6)


@pytest.mark.parametrize("one_spacing", [True, False])
def test_an_expanders_model_gives_what_its_own_builds_give(one_spacing):
    bench = bench_of([("LC2679-B", False), ("LB1471-B", False)], [20.0], 4.0, focused=False)
    state = bench.state()
    lights = [
        type(state.fields[0])(**{**vars(state.fields[0]), "wavelength_nm": each})
        for each in (920.0, 1040.0)
    ]
    spacing = adjusted_gap(state, lights)
    state, _, _ = set_spacing(state, lights, spacing)  # a design's light is parallel
    model = expander_model(state, lights, error_terms(state, [0]), [], spacing.gap, one_spacing)
    errors = model.draw(3, np.random.default_rng(1))
    modelled, _ = model.worst_strehl(errors)
    for row, strehl in zip(errors, modelled, strict=True):
        traced, _ = strehl_of_build(
            state, errors_of(model.coordinates, row), lights, spacing, one_spacing
        )
        assert strehl == pytest.approx(min(traced), abs=0.02)
    advice = expander_advice(state, lights, spacing, one_spacing, builds=50)
    assert "for parallel light" in advice.advice
    assert advice.fixed_gaps == []  # its one gap sets the light parallel
    assert not any(each.kind == GAP for each in advice.tried)
    json.dumps(advice.to_plain())


def test_where_the_model_is_off_the_builds_are_traced_instead(fast_pair, monkeypatch):
    monkeypatch.setattr(adjustments, "MODEL_OFF_STREHL", 0.0)
    monkeypatch.setattr(adjustments, "TRACED_IF_OFF", 5)
    advice = imaging_advice(fast_pair.state(), [NEAR_INFRARED_NM])
    assert advice.builds == advice.checked_builds == 5
    assert advice.tried == [] and advice.needed
    assert "known only roughly" in advice.advice


def test_it_can_be_stopped(fast_pair):
    asked = []

    def stop() -> bool:
        asked.append(1)
        return len(asked) > 2

    with pytest.raises(Stopped):
        imaging_advice(fast_pair.state(), [NEAR_INFRARED_NM], stop=stop)
