"""The x-y galvo pair instrument (#428, ``raycrafter.core.galvo_pair``).

Physics: the y mirror is sized in real, folded space so that every ray the x mirror reflects
lands on it at every angle of both scans. Here the unfolded trace (``scanner_optiland``, which
turns each ray at the turned faces) is the independent check: rays just inside the x mirror's
rim, over the whole grid of scan angles, all reach past a y mirror of the size needed and some
are lost on one a hair smaller; the beam's centre walks d tan(a) across the y mirror. Then the
layout and results, the clipping warning, and the instrument's life on the bench: rebuild, undo,
Detach, project files (user parts: ``test_instrument_parts``).
"""

from __future__ import annotations

import copy
import json
import math
from dataclasses import replace

import numpy as np
import pytest

from raycrafter.core import galvo_pair, instruments, scanner_relay, scanners
from raycrafter.core.model import OpticalModel
from raycrafter.core.optic_builder import build_optic
from raycrafter.core.ray_launch import join_rays, launch_fields_reporting, trace_rays
from raycrafter.core.state import MirrorShape, OpticalState, PlacedMirror, ScanPattern

PAIR = galvo_pair.KIND.name
X_MIRROR, Y_MIRROR = 0, 1  # element indices on an empty bench

# Pairs to check: the defaults, a wide x scan with y scanning too, and a small, very close one.
DESIGNS = [
    {},
    {"gap_mm": 10.0, "scanner_1_max_angle_deg": 10.0, "scanner_2_max_angle_deg": 8.0},
    {"mirror_diameter_mm": 5.0, "gap_mm": 3.0, "scanner_1_max_angle_deg": 12.0},
]


def model_with_pair(pattern: ScanPattern = ScanPattern.GRID, **inputs) -> OpticalModel:
    """An empty bench with a galvo pair; every combination of the scans' angles is a field."""
    model = OpticalModel(empty=True)
    model.state.scan_pattern = pattern
    model.add_instrument(PAIR, inputs)
    return model


def pair_inputs(state: OpticalState) -> dict:
    (instrument,) = state.instruments.values()
    return instrument.inputs


def rays_lost_at(state: OpticalState, field_pupils: list[tuple[np.ndarray, np.ndarray]]) -> list:
    """How many rays each element loses, tracing each field at its own pupil points."""
    optic = build_optic(state)
    launched = []
    for light, (pupil_x, pupil_y) in zip(state.fields, field_pupils):
        rays, _unaimable = launch_fields_reporting(state, [light], optic, pupil_x, pupil_y)
        launched += rays
    trace_rays(optic, join_rays(launched))
    intensity = np.asarray(optic.surfaces.intensity, dtype=float)
    alive = (intensity > 0.0) & np.isfinite(np.asarray(optic.surfaces.x, dtype=float))
    lost = []
    for index in range(len(state.elements)):
        first, last = state.surface_range(index)
        lost.append(sum(int((alive[s - 1] & ~alive[s]).sum()) for s in range(first, last + 1)))
    return lost


def x_mirror_rim_pupils(state: OpticalState, fraction: float) -> list[tuple]:
    """For each field, pupil points whose rays meet the turned x mirror at ``fraction`` of the
    way out to its rim, for both signs of the field's angle (the light that fills the mirror).

    Worked out here on its own: the x mirror turns the light to +x, so its face turns about y.
    At incidence 45 deg + or - half the optical angle, a rim point (D/2 cos t across, D/sqrt(2)
    sin t along the tilt) is seen from the source, along z, at x = D/sqrt(2) sin t cos(i),
    y = D/2 cos t.
    """
    mirror_mm = pair_inputs(state)["mirror_diameter_mm"]
    rim = np.linspace(0.0, 2.0 * np.pi, 720, endpoint=False)
    pupils = []
    for light in state.fields:
        half_turn = 0.5 * math.radians(light.scan_angles_deg[0])
        radius_mm = 0.5 * light.diameter_mm
        xs, ys = [], []
        for incidence in (math.pi / 4 + half_turn, math.pi / 4 - half_turn):
            xs.append(mirror_mm / math.sqrt(2.0) * np.sin(rim) * math.cos(incidence))
            ys.append(0.5 * mirror_mm * np.cos(rim))
        pupils.append(
            (fraction * np.concatenate(xs) / radius_mm, fraction * np.concatenate(ys) / radius_mm)
        )
    return pupils


def filled_x_mirror(model: OpticalModel) -> OpticalState:
    """A copy of the bench whose beams are wider than the x mirror at any angle: it is filled."""
    state = copy.deepcopy(model.state)
    mirror_mm = pair_inputs(state)["mirror_diameter_mm"]
    state.fields = [replace(light, diameter_mm=1.6 * mirror_mm) for light in state.fields]
    return state


# ------------------------------------------------------------------ physics


@pytest.mark.parametrize("inputs", DESIGNS)
def test_every_ray_the_x_mirror_reflects_lands_on_the_y_mirror_at_every_scan_angle(inputs):
    """The unfolded trace against the folded geometry of the sizing: rays meeting the x mirror
    just inside its rim reach past a y mirror of the needed size, at every point of the grid of
    both scans; on one 1e-4 smaller, some are lost there. So the size is the least that holds
    the light, to 1e-4."""
    model = model_with_pair(**inputs)
    state = filled_x_mirror(model)
    counts = [
        scanner.scan.angle_count for scanner in scanners.scanning_mirrors(state) if scanner.scan
    ]
    assert len(state.fields) == math.prod(counts)  # the whole grid
    needed_mm = galvo_pair.needed_second_mirror_mm(pair_inputs(state))
    pupils = x_mirror_rim_pupils(state, 0.99999)

    state.elements[Y_MIRROR].diameter_mm = needed_mm * (1.0 + 1e-4)
    lost_at_x, lost_at_y = rays_lost_at(state, pupils)
    assert lost_at_y == 0
    assert lost_at_x < sum(len(pupil_x) for pupil_x, _ in pupils) / 2  # half are the wrong sign

    state.elements[Y_MIRROR].diameter_mm = needed_mm * (1.0 - 1e-4)
    assert rays_lost_at(state, pupils)[Y_MIRROR] > 0


@pytest.mark.parametrize("inputs", DESIGNS)
def test_a_beam_that_fills_the_x_mirror_stays_on_the_y_mirror_as_built(inputs):
    """The whole beam, not only its rim: a dense grid of rays over a beam wider than the x
    mirror. The x mirror cuts it; the y mirror as built (rounded up) loses none of what is
    left, and the clipping check names only the x mirror, which the beam overfills."""
    model = model_with_pair(**inputs)
    state = filled_x_mirror(model)
    grid = np.linspace(-1.0, 1.0, 121)
    pupil_x, pupil_y = (values.ravel() for values in np.meshgrid(grid, grid))
    inside = pupil_x**2 + pupil_y**2 <= 1.0
    lost_at_x, lost_at_y = rays_lost_at(
        state, [(pupil_x[inside], pupil_y[inside])] * len(state.fields)
    )
    assert lost_at_x > 0 and lost_at_y == 0
    warnings = [
        result.text() for result in instruments.instrument_results(state, 0) if result.warning
    ]
    assert warnings == ["mirror 1 clips the beam"]


def test_the_beam_walks_d_tan_a_across_the_y_mirror_along_its_turning_axis():
    """The chief ray of every field meets the y mirror d tan(a_x) from its pivot, across its
    tilt (unfolded x), whatever the y mirror's own angle."""
    gap_mm = 20.0
    state = model_with_pair(gap_mm=gap_mm, scanner_1_max_angle_deg=10.0).state
    optic = build_optic(state)
    launched, _unaimable = launch_fields_reporting(
        state, state.fields, optic, np.zeros(1), np.zeros(1)
    )
    trace_rays(optic, join_rays(launched))
    surface = state.surface_range(Y_MIRROR)[0]
    at_x = np.asarray(optic.surfaces.x, dtype=float)[surface]
    at_y = np.asarray(optic.surfaces.y, dtype=float)[surface]
    expected = gap_mm * np.tan(np.radians([light.scan_angles_deg[0] for light in state.fields]))
    np.testing.assert_allclose(np.abs(at_x), np.abs(expected), atol=1e-9)
    np.testing.assert_allclose(at_y, 0.0, atol=1e-9)
    walk = next(
        result
        for result in galvo_pair.results(pair_inputs(state))
        if result.name.startswith("walk")
    )
    assert walk.value == pytest.approx(np.max(np.abs(at_x)), rel=1e-12)
    assert walk.text() == f"walk on mirror 2 = ±{walk.value:.4g} mm"


def test_with_no_scan_the_y_mirror_is_the_x_mirrors_size():
    """At rest a 45 degree elliptical face seen along the light is round: the light that fills
    the x mirror fills a y mirror of the same size exactly."""
    inputs = {"scanner_1_max_angle_deg": 0.0, "scanner_2_max_angle_deg": 0.0}
    state = model_with_pair(**inputs).state
    assert galvo_pair.needed_second_mirror_mm(pair_inputs(state)) == pytest.approx(12.0, rel=1e-12)
    assert state.elements[Y_MIRROR].diameter_mm == 12.0


def test_the_size_needed_grows_with_the_gap_by_a_little_under_2_tan_a():
    """Mostly the walk: a mm more of gap moves every ray d tan(a_x) further across the y mirror,
    so the size needed grows by at most 2 tan(a_x) per mm; a little less, as the ray that sets
    it is not on the line of the walk (the turned x face makes the beam out of round)."""
    inputs = {**galvo_pair.KIND.default_inputs(), "scanner_2_max_angle_deg": 0.0}
    sizes = [
        galvo_pair.needed_second_mirror_mm({**inputs, "gap_mm": gap_mm}) for gap_mm in (10.0, 20.0)
    ]
    per_mm = (sizes[1] - sizes[0]) / 10.0
    twice_tan = 2.0 * math.tan(math.radians(5.0))
    assert 0.95 * twice_tan < per_mm < twice_tan


# ------------------------------------------------------------------ layout and results


def test_it_is_an_x_mirror_and_a_y_mirror_the_gap_apart():
    state = model_with_pair(gap_mm=20.0, scanner_2_max_angle_deg=4.0).state
    x_mirror, y_mirror = state.elements
    assert isinstance(x_mirror, PlacedMirror) and isinstance(y_mirror, PlacedMirror)
    assert y_mirror.z - x_mirror.z == 20.0
    assert (x_mirror.turn_deg, y_mirror.turn_deg) == (0.0, 90.0)  # x then y
    assert x_mirror.shape == y_mirror.shape == MirrorShape.ELLIPSE
    assert x_mirror.scan == scanners.MirrorScan(5.0, 3, 0.0)
    assert y_mirror.scan == scanners.MirrorScan(4.0, 3, 0.0)
    assert x_mirror.diameter_mm == scanner_relay.DEFAULT_MIRROR_MM
    needed_mm = galvo_pair.needed_second_mirror_mm(pair_inputs(state))
    # Rounded up to the 0.5 mm step.
    assert needed_mm <= y_mirror.diameter_mm < needed_mm + scanner_relay.MIRROR_SIZE_STEP_MM
    assert y_mirror.diameter_mm % scanner_relay.MIRROR_SIZE_STEP_MM == 0.0
    [size] = [r for r in galvo_pair.results(pair_inputs(state)) if r.name == "mirror_2_diameter_mm"]
    assert size.value == y_mirror.diameter_mm


def test_the_defaults_give_a_15_5_mm_y_mirror():
    """A 12 mm x mirror, 15 mm gap, both scans 5 degrees: 15.43 mm needed (12 + 2 x 15 tan 5 deg
    = 14.62 for the walk alone; the turned faces take the rest), so 15.5 mm."""
    inputs = galvo_pair.KIND.default_inputs()
    assert galvo_pair.needed_second_mirror_mm(inputs) == pytest.approx(15.435, abs=1e-3)
    assert galvo_pair.second_mirror_diameter_mm(inputs) == 15.5
    assert galvo_pair.walk_mm(inputs) == pytest.approx(15.0 * math.tan(math.radians(5.0)))


def test_the_kind_has_no_axis_inputs():
    """Scanner 1 is the x mirror and scanner 2 the y mirror (#428)."""
    names = [spec.name for spec in galvo_pair.KIND.inputs]
    assert not any(name.endswith("_axis") for name in names)
    assert names[:2] == ["mirror_diameter_mm", "gap_mm"]


# ------------------------------------------------------------------ clipping


def test_the_default_pair_on_an_empty_bench_clips_nothing():
    model = OpticalModel(empty=True)
    model.add_instrument(PAIR)
    assert model.state.fields[0].diameter_mm == 10.0
    assert not any(result.warning for result in instruments.instrument_results(model.state, 0))


def test_a_y_mirror_too_small_for_the_walk_is_named():
    """The 10 mm beam walks 1.3 mm each way on y: a y mirror of 11 mm (as a file could hold)
    loses its edge, and the results say so first."""
    state = model_with_pair(pattern=ScanPattern.LINES_AND_OUTLINE).state
    state.elements[Y_MIRROR].diameter_mm = 11.0
    results = instruments.instrument_results(state, 0)
    assert results[0].text() == "mirror 2 clips the beam"
    assert [result.warning for result in results] == [True, False, False]


# ------------------------------------------------------------------ on the bench


def test_a_rebuild_resizes_and_moves_the_y_mirror_and_makes_the_scan_fields_again():
    model = model_with_pair(pattern=ScanPattern.LINES_AND_OUTLINE)
    front_z = model.state.elements[X_MIRROR].z
    model.set_instrument_inputs(0, {"gap_mm": 30.0, "scanner_1_angle_count": 5.0})
    x_mirror, y_mirror = model.state.elements
    assert x_mirror.z == front_z and y_mirror.z == front_z + 30.0
    assert y_mirror.diameter_mm == galvo_pair.second_mirror_diameter_mm(pair_inputs(model.state))
    assert y_mirror.diameter_mm > 15.5
    assert len(model.state.fields) == 15  # lines and outline of 5 x 3 angles


def test_a_rebuild_is_one_undo_step_and_redo_brings_it_back():
    model = model_with_pair()
    model.record_undo_step()
    model.set_instrument_inputs(0, {"mirror_diameter_mm": 8.0})
    model.record_undo_step()
    rebuilt = copy.deepcopy(model.state)
    assert model.undo()
    assert model.state.elements[X_MIRROR].diameter_mm == 12.0
    assert model.state.elements[Y_MIRROR].diameter_mm == 15.5
    assert model.redo()
    assert model.state == rebuilt


def test_editing_a_mirror_is_refused_until_it_is_detached():
    model = model_with_pair()
    with pytest.raises(ValueError, match="X-Y galvo pair"):
        model.set_mirror(Y_MIRROR, diameter_mm=20.0)
    model.detach_instrument(0)
    assert model.state.instruments == {}
    assert model.assembly_name(0) == "X-Y galvo pair"
    model.set_mirror(Y_MIRROR, diameter_mm=20.0)
    assert model.state.elements[Y_MIRROR].diameter_mm == 20.0


def test_the_recipe_and_its_mirrors_survive_a_project_file(tmp_path):
    model = model_with_pair(gap_mm=12.0, scanner_2_max_angle_deg=3.0)
    path = tmp_path / "pair.raycrafter"
    model.save_project(path)
    data = json.loads(path.read_text())
    [entry] = data["instruments"]
    assert entry["kind"] == PAIR and entry["inputs"]["gap_mm"] == 12.0

    reopened = OpticalModel(empty=True)
    reopened.load_project(path)
    assert reopened.state.instruments == model.state.instruments
    assert reopened.state.elements == model.state.elements
    assert reopened.state.fields == model.state.fields
    reopened.set_instrument_inputs(0, {"gap_mm": 20.0})  # still live
    assert reopened.state.elements[Y_MIRROR].z - reopened.state.elements[X_MIRROR].z == 20.0
