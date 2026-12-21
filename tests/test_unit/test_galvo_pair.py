"""The x-y galvo pair instrument (#428, ``raycrafter.core.galvo_pair``).

Physics: the y mirror is a rectangle sized each way in real, folded space so that every ray the
x mirror reflects of a round beam as wide as it lands on it at every angle of both scans. Here
the unfolded trace (``scanner_optiland``, which turns each ray at the turned faces) is the
independent check: rays at the edge of that light, over the whole grid of scan angles, all reach
past a y mirror of the size needed and some are lost on one a hair narrower or shorter; the
beam's centre walks d tan(a) across the y mirror. Then the layout and results, the warnings
(clipping, mirrors without room), and the instrument's life on the bench: rebuild, undo,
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
from raycrafter.core.ray_launch import (
    join_rays,
    launch_fields_reporting,
    trace_rays,
)
from raycrafter.core.state import MirrorShape, OpticalState, PlacedMirror, ScanPattern

PAIR = galvo_pair.KIND.name
X_MIRROR, Y_MIRROR = 0, 1  # element indices on an empty bench

# Pairs to check, all with room between the mirrors: the defaults, a wide x scan with y scanning
# too, and a small pair whose walk makes the y mirror wider than it is long.
DESIGNS = [
    {},
    {"gap_mm": 14.0, "scanner_1_max_angle_deg": 10.0, "scanner_2_max_angle_deg": 8.0},
    {"mirror_diameter_mm": 5.0, "gap_mm": 6.0, "scanner_1_max_angle_deg": 12.0},
]


def model_with_pair(pattern: ScanPattern = ScanPattern.GRID, **inputs) -> OpticalModel:
    """An empty bench with a galvo pair; every combination of the scans' angles is a field."""
    model = OpticalModel(empty=True)
    model.add_instrument(PAIR, inputs)
    model.set_scan_pattern(pattern.value)  # after: new scanners start with the cheapest pattern
    return model


def pair_inputs(state: OpticalState) -> dict:
    (instrument,) = state.instruments.values()
    return instrument.inputs


def warnings_of(state: OpticalState) -> list[str]:
    return [result.text() for result in instruments.instrument_results(state, 0) if result.warning]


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


def edge_pupils(state: OpticalState, fraction: float) -> list[tuple]:
    """For each field (a beam as wide as the x mirror), pupil points at the edge of the light
    the x mirror reflects, ``fraction`` of the way out: the beam's edge, and the x mirror's rim
    seen from the source where it lies inside the beam, for both signs of the field's angle.

    Worked out here on its own: the x mirror turns the light to +x, so its face turns about y.
    At incidence 45 deg + or - half the optical angle, a rim point (D/2 cos t across, D/sqrt(2)
    sin t along the tilt) is seen from the source, along z, at x = D/sqrt(2) sin t cos(i),
    y = D/2 cos t; the beam's pupil radius is D/2.
    """
    mirror_mm = pair_inputs(state)["mirror_diameter_mm"]
    around = np.linspace(0.0, 2.0 * np.pi, 1440, endpoint=False)
    pupils = []
    for light in state.fields:
        assert light.diameter_mm == mirror_mm
        half_turn = 0.5 * math.radians(light.scan_angles_deg[0])
        xs, ys = [np.cos(around)], [np.sin(around)]
        for incidence in (math.pi / 4 + half_turn, math.pi / 4 - half_turn):
            rim_x = math.sqrt(2.0) * np.sin(around) * math.cos(incidence)
            rim_y = np.cos(around)
            inside_beam = np.hypot(rim_x, rim_y) <= 1.0
            xs.append(rim_x[inside_beam])
            ys.append(rim_y[inside_beam])
        pupils.append((fraction * np.concatenate(xs), fraction * np.concatenate(ys)))
    return pupils


def filling_beam(model: OpticalModel) -> OpticalState:
    """A copy of the bench whose beams are as wide as the x mirror (they fill it)."""
    state = copy.deepcopy(model.state)
    mirror_mm = pair_inputs(state)["mirror_diameter_mm"]
    state.fields = [replace(light, diameter_mm=mirror_mm) for light in state.fields]
    return state


def set_y_size(state: OpticalState, width_mm: float, length_mm: float) -> None:
    y_mirror = state.elements[Y_MIRROR]
    y_mirror.width_mm, y_mirror.length_mm = width_mm, length_mm


# ------------------------------------------------------------------ physics


@pytest.mark.parametrize("inputs", DESIGNS)
def test_the_light_that_fills_the_x_mirror_lands_on_the_y_mirror_at_every_scan_angle(inputs):
    """The unfolded trace against the folded geometry of the sizing: rays at the edge of the
    light the x mirror reflects (1e-5 inside) reach past a y mirror of the needed size + 1e-4,
    at every point of the grid of both scans; some are lost on one 1e-4 narrower, and some on
    one 1e-4 shorter. So each side is the least that holds the light, to 1e-4."""
    model = model_with_pair(**inputs)
    state = filling_beam(model)
    counts = [mirror.scan.angle_count for mirror in scanners.scanning_mirrors(state) if mirror.scan]
    assert len(state.fields) == math.prod(counts)  # the whole grid
    assert galvo_pair.room_problems(pair_inputs(state)) == []
    width_mm, length_mm = galvo_pair.needed_second_mirror_mm(pair_inputs(state))
    pupils = edge_pupils(state, 0.99999)

    set_y_size(state, width_mm * (1.0 + 1e-4), length_mm * (1.0 + 1e-4))
    assert rays_lost_at(state, pupils)[Y_MIRROR] == 0
    set_y_size(state, width_mm * (1.0 - 1e-4), length_mm * (1.0 + 1e-4))
    assert rays_lost_at(state, pupils)[Y_MIRROR] > 0
    set_y_size(state, width_mm * (1.0 + 1e-4), length_mm * (1.0 - 1e-4))
    assert rays_lost_at(state, pupils)[Y_MIRROR] > 0


@pytest.mark.parametrize("inputs", DESIGNS)
def test_a_beam_that_fills_the_x_mirror_stays_on_the_y_mirror_as_built(inputs):
    """The whole beam, not only its edge: a dense grid of rays over a beam as wide as the x
    mirror. The turned x mirror cuts it at some angles (before launch: the rays start across
    its face as the beam sees it, ``scanners.face_window``); the y mirror as built (rounded up)
    loses none of what is left, and the clipping check names only the x mirror."""
    model = model_with_pair(**inputs)
    state = filling_beam(model)
    grid = np.linspace(-1.0, 1.0, 121)
    pupil_x, pupil_y = (values.ravel() for values in np.meshgrid(grid, grid))
    inside = pupil_x**2 + pupil_y**2 <= 1.0
    lost_at_x, lost_at_y = rays_lost_at(
        state, [(pupil_x[inside], pupil_y[inside])] * len(state.fields)
    )
    windows = [scanners.face_window(state, light) for light in state.fields]
    assert any(window is not None and min(window) < 1.0 for window in windows)  # x cuts it
    assert lost_at_x == 0 and lost_at_y == 0  # nothing more is lost in the trace
    assert warnings_of(state) == ["x mirror clips the beam"]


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
    [walk] = [r for r in galvo_pair.results(pair_inputs(state)) if r.name.startswith("walk")]
    assert walk.value == pytest.approx(np.max(np.abs(at_x)), rel=1e-12)
    assert walk.text() == f"walk on y mirror = ±{walk.value:.4g} mm"


def test_with_no_scan_the_y_mirror_holds_the_round_beam_at_45_degrees():
    """At rest the round beam as wide as the x mirror meets the y mirror at 45 degrees: D by
    D sqrt 2, exactly."""
    inputs = {"scanner_1_max_angle_deg": 0.0, "scanner_2_max_angle_deg": 0.0}
    state = model_with_pair(**inputs).state
    width_mm, length_mm = galvo_pair.needed_second_mirror_mm(pair_inputs(state))
    assert width_mm == pytest.approx(12.0, rel=1e-9)
    assert length_mm == pytest.approx(12.0 * math.sqrt(2.0), rel=1e-6)
    y_mirror = state.elements[Y_MIRROR]
    assert (y_mirror.width_mm, y_mirror.length_mm) == (12.0, 17.0)


def test_the_width_needed_grows_with_the_gap_by_2_tan_a_and_the_length_not_at_all():
    """The walk is along the y mirror's turning axis, across its tilt: a mm more of gap moves
    every ray tan(a_x) further that way, so the width grows by 2 tan(a_x) per mm and the length
    stays."""
    inputs = galvo_pair.KIND.default_inputs()
    sizes = [
        galvo_pair.needed_second_mirror_mm({**inputs, "gap_mm": gap_mm}) for gap_mm in (15.0, 25.0)
    ]
    per_mm = (sizes[1][0] - sizes[0][0]) / 10.0
    assert per_mm == pytest.approx(2.0 * math.tan(math.radians(5.0)), rel=1e-3)
    assert sizes[1][1] == pytest.approx(sizes[0][1], rel=1e-9)


# ------------------------------------------------------------------ layout and results


def test_it_is_an_elliptical_x_mirror_and_a_rectangular_y_mirror_the_gap_apart():
    state = model_with_pair(gap_mm=20.0, scanner_2_max_angle_deg=4.0).state
    x_mirror, y_mirror = state.elements
    assert isinstance(x_mirror, PlacedMirror) and isinstance(y_mirror, PlacedMirror)
    assert y_mirror.z - x_mirror.z == 20.0
    assert (x_mirror.turn_deg, y_mirror.turn_deg) == (0.0, 90.0)  # x then y
    assert x_mirror.shape == MirrorShape.ELLIPSE and y_mirror.shape == MirrorShape.RECTANGLE
    assert x_mirror.scan == scanners.MirrorScan(5.0, 3, 0.0)
    assert y_mirror.scan == scanners.MirrorScan(4.0, 3, 0.0)
    assert x_mirror.diameter_mm == scanner_relay.DEFAULT_MIRROR_MM
    needed = galvo_pair.needed_second_mirror_mm(pair_inputs(state))
    step_mm = scanner_relay.MIRROR_SIZE_STEP_MM
    for built_mm, needed_mm in zip((y_mirror.width_mm, y_mirror.length_mm), needed):
        assert needed_mm <= built_mm < needed_mm + step_mm  # rounded up to the 0.5 mm step
        assert built_mm % step_mm == 0.0
    results = {r.name: r.value for r in galvo_pair.results(pair_inputs(state))}
    assert results["y_mirror_width_mm"] == y_mirror.width_mm
    assert results["y_mirror_length_mm"] == y_mirror.length_mm


def test_the_defaults_give_a_15_by_18_mm_y_mirror():
    """A 12 mm x mirror, 15 mm gap, both scans 5 degrees: 14.72 by 17.76 mm needed (12 + 2 x 15
    tan 5 deg = 14.62 for the walk alone, 12 sqrt 2 = 16.97 at rest along the tilt; the turned
    faces take the rest), so 15 by 18 mm."""
    inputs = galvo_pair.KIND.default_inputs()
    width_mm, length_mm = galvo_pair.needed_second_mirror_mm(inputs)
    assert (width_mm, length_mm) == pytest.approx((14.725, 17.762), abs=1e-3)
    assert galvo_pair.second_mirror_size_mm(inputs) == (15.0, 18.0)
    assert galvo_pair.walk_mm(inputs) == pytest.approx(15.0 * math.tan(math.radians(5.0)))
    assert [result.text() for result in galvo_pair.results(inputs)] == [
        "y mirror width = 15 mm",
        "y mirror length = 18 mm",
        "walk on y mirror = ±1.312 mm",
    ]


def test_the_kind_has_no_axis_inputs():
    """Scanner 1 is the x mirror and scanner 2 the y mirror (#428)."""
    names = [spec.name for spec in galvo_pair.KIND.inputs]
    assert not any(name.endswith("_axis") for name in names)
    assert names[:2] == ["mirror_diameter_mm", "gap_mm"]
    assert galvo_pair.KIND.inputs[0].label == "x mirror ⌀"


# ------------------------------------------------------------------ warnings


def test_the_default_pair_on_an_empty_bench_has_no_warning():
    model = OpticalModel(empty=True)
    model.add_instrument(PAIR)
    assert model.state.fields[0].diameter_mm == 10.0
    assert warnings_of(model.state) == []


def test_a_y_mirror_too_narrow_for_the_walk_is_named():
    """The 10 mm beam walks 1.3 mm each way on y: a y mirror 11 mm wide (as a file could hold)
    loses its edge, and the results say so first."""
    state = model_with_pair(pattern=ScanPattern.LINES_AND_OUTLINE).state
    state.elements[Y_MIRROR].width_mm = 11.0
    results = instruments.instrument_results(state, 0)
    assert results[0].text() == "y mirror clips the beam"
    assert [result.warning for result in results] == [True, False, False, False]


@pytest.mark.parametrize(
    ("gap_mm", "problems"),
    [
        (5.0, {galvo_pair.FACES_CROSS, galvo_pair.Y_MIRROR_IN_BEAM}),
        (8.0, {galvo_pair.FACES_CROSS, galvo_pair.Y_MIRROR_IN_BEAM}),
        (9.0, {galvo_pair.FACES_CROSS}),
        (10.0, set()),
    ],
)
def test_a_gap_too_small_for_the_mirrors_is_warned_of(gap_mm, problems):
    """With the default 12 mm x mirror and 5 degree scans. The y face's line at 45 degrees comes
    within d / sqrt 2 of the axis, so it leaves the 12 mm incoming beam only past d = 6 sqrt 2 =
    8.5 mm (and a little more as it turns); the faces clear each other from about 10 mm."""
    state = model_with_pair(gap_mm=gap_mm).state
    assert set(galvo_pair.room_problems(pair_inputs(state))) == problems
    results = instruments.instrument_results(state, 0)
    warnings = [result.text() for result in results if result.warning]
    assert set(warnings) >= problems
    assert all(result.warning for result in results[: len(warnings)])  # warnings first


@pytest.mark.parametrize("gap_mm", [8.0, 8.25, 8.5, 8.75])
def test_the_room_warnings_come_in_a_fixed_order(gap_mm):
    """With both problems at once, the faces crossing is named first (commit 312067c). Found
    in the order of the scan angles tried, the beam check came first here, and the list
    reordered as the user widened the gap."""
    problems = galvo_pair.room_problems({**galvo_pair.KIND.default_inputs(), "gap_mm": gap_mm})
    assert problems == [galvo_pair.FACES_CROSS, galvo_pair.Y_MIRROR_IN_BEAM]


def test_the_beam_check_agrees_with_a_point_of_the_y_face_on_the_axis():
    """Independently of the sampling: at rest, the y face's point nearest the axis (on its line
    at 45 degrees, half way across at z = -W/2 ... W/2) is d / sqrt 2 from it."""
    inputs = {**galvo_pair.KIND.default_inputs(), "scanner_1_max_angle_deg": 0.0}
    inputs["scanner_2_max_angle_deg"] = 0.0
    just_clear = 6.0 * math.sqrt(2.0) * (1.0 + 1e-3)
    just_in = 6.0 * math.sqrt(2.0) * (1.0 - 1e-3)
    assert galvo_pair.Y_MIRROR_IN_BEAM not in galvo_pair.room_problems(
        {**inputs, "gap_mm": just_clear}
    )
    assert galvo_pair.Y_MIRROR_IN_BEAM in galvo_pair.room_problems({**inputs, "gap_mm": just_in})


# ------------------------------------------------------------------ on the bench


def test_a_rebuild_resizes_and_moves_the_y_mirror_and_makes_the_scan_fields_again():
    model = model_with_pair(pattern=ScanPattern.LINES_AND_OUTLINE)
    front_z = model.state.elements[X_MIRROR].z
    model.set_instrument_inputs(0, {"gap_mm": 30.0, "scanner_1_angle_count": 5.0})
    x_mirror, y_mirror = model.state.elements
    assert x_mirror.z == front_z and y_mirror.z == front_z + 30.0
    assert (y_mirror.width_mm, y_mirror.length_mm) == (17.5, 18.0)
    assert len(model.state.fields) == 15  # lines and outline of 5 x 3 angles


def test_a_rebuild_is_one_undo_step_and_redo_brings_it_back():
    model = model_with_pair()
    model.record_undo_step()
    model.set_instrument_inputs(0, {"mirror_diameter_mm": 8.0})
    model.record_undo_step()
    rebuilt = copy.deepcopy(model.state)
    assert model.undo()
    assert model.state.elements[X_MIRROR].diameter_mm == 12.0
    assert model.state.elements[Y_MIRROR].width_mm == 15.0
    assert model.redo()
    assert model.state == rebuilt


def test_editing_a_mirror_is_refused_until_it_is_detached():
    model = model_with_pair()
    with pytest.raises(ValueError, match="X-Y galvo pair"):
        model.set_mirror(Y_MIRROR, width_mm=20.0)
    model.detach_instrument(0)
    assert model.state.instruments == {}
    assert model.assembly_name(0) == "X-Y galvo pair"
    model.set_mirror(Y_MIRROR, width_mm=20.0)
    assert model.state.elements[Y_MIRROR].width_mm == 20.0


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
    assert reopened.state.elements[Y_MIRROR].shape == MirrorShape.RECTANGLE
    assert reopened.state.fields == model.state.fields
    reopened.set_instrument_inputs(0, {"gap_mm": 20.0})  # still live
    assert reopened.state.elements[Y_MIRROR].z - reopened.state.elements[X_MIRROR].z == 20.0
