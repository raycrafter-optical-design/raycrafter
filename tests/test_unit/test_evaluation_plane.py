"""The evaluation plane (#245): the design cut off at a plane, aimed by the whole design."""

import copy
import math

import numpy as np
import pytest

from raycrafter.core import analysis, evaluation_plane, examples, fold_mirrors, key_planes
from raycrafter.core.evaluation_plane import (
    allowed_evaluation_z,
    couple_evaluation_plane,
    cut_off,
    evaluated_state,
    evaluation_z,
    separate_evaluation_plane,
    set_evaluation_plane,
)
from raycrafter.core.field_launch import (
    pupil_points,
    transmitted,
)
from raycrafter.core.materials import WATER
from raycrafter.core.model import OpticalModel
from raycrafter.core.optic_builder import build_optic
from raycrafter.core.plot_geometry import ray_extensions
from raycrafter.core.ray_launch import (
    join_rays,
    launch_fields,
    trace_rays,
)
from raycrafter.core.state import BeamField, EvaluatedState, OpticalState
from raycrafter.core.stop import aiming_design, filled_stop
from tests.act508 import act508_model


def rms_um(state: OpticalState) -> list[float]:
    """Every field's RMS spot radius (um) at the image plane of ``state``."""
    return [spot.rms_radius * 1000.0 for spot in analysis.trace_fast(state).spots]


def singlet() -> OpticalModel:
    """The default ACT508-200-A, in focus, with a beam on and one off the axis."""
    model = act508_model()
    model.state.fields = [BeamField(diameter_mm=10.0, angle_deg=angle) for angle in (0.0, 2.0)]
    model.autofocus()
    return model


def objective_like(stop_behind: bool) -> OpticalModel:
    """A lens, then an iris that is the stop and that the fields fill, then a second lens. The
    evaluation plane goes at 140 mm: the iris is behind it (at 160 mm, as an objective's back
    aperture) or in front of it (at 120 mm)."""
    model = OpticalModel(empty=True)
    model.insert_element(model.make_paraxial_lens(200.0, 50.0, 25.4))
    model.insert_element(model.make_aperture(160.0 if stop_behind else 120.0, 5.0))
    model.insert_element(model.make_paraxial_lens(80.0, 400.0, 25.4))
    model.state.fields = [BeamField(diameter_mm=8.0, angle_deg=angle) for angle in (0.0, 1.5)]
    model.set_stop(1)
    model.set_fields_fill_stop(True)
    model.state.image_z = 600.0
    return model


def rays_at_plane(state: OpticalState, z_mm: float, pupil_x, pupil_y) -> np.ndarray:
    """Every field's rays where they cross z (x, y; NaN where blocked), traced through the
    whole design and carried straight on from the last surface in front of z."""
    optic = build_optic(state)
    trace_rays(optic, join_rays(launch_fields(state, state.fields, optic, pupil_x, pupil_y)))
    in_front = [n for n, element in enumerate(state.elements) if element.back_z <= z_mm]
    last_surface = state.surface_range(in_front[-1])[1]
    offset = state.first_surface_z() - float(optic.surfaces[1].geometry.cs.z)
    record = {
        name: np.asarray(getattr(optic.surfaces, name), dtype=float)[last_surface]
        for name in ("x", "y", "z", "L", "M", "N", "intensity")
    }
    along = (z_mm - (record["z"] + offset)) / record["N"]
    points = np.column_stack([record["x"] + along * record["L"], record["y"] + along * record["M"]])
    points[record["intensity"] <= 0] = np.nan
    return points


def rays_at_evaluation_plane(state: OpticalState, pupil_x, pupil_y) -> np.ndarray:
    """Every field's rays on the image plane of the cut-off design (NaN where blocked)."""
    cut = evaluated_state(state)
    optic = build_optic(cut)
    rays = trace_rays(optic, join_rays(launch_fields(cut, cut.fields, optic, pupil_x, pupil_y)))
    points = np.column_stack([np.asarray(rays.x, dtype=float), np.asarray(rays.y, dtype=float)])
    points[~transmitted(rays)] = np.nan
    return points


# ------------------------------------------------------------------------- the physics


def test_a_singlet_evaluated_at_its_focus_is_as_with_the_image_plane_there():
    model = singlet()
    focus_z = model.state.image_z
    at_focus = rms_um(model.state)
    model.state.image_z = focus_z + 30.0
    model.set_evaluation_plane(focus_z)
    np.testing.assert_allclose(rms_um(model.evaluated_state()), at_focus, rtol=1e-9)
    # Moved off the focus, the spot grows.
    model.set_evaluation_plane(focus_z - 5.0)
    assert min(rms_um(model.evaluated_state())) > 10.0 * max(at_focus)


def test_a_4f_system_at_its_intermediate_image_is_its_first_half_alone():
    state = examples.scan_relay()
    pair = key_planes.lens_unit(state, 0)
    (rear_focal,) = [
        plane
        for plane in key_planes.focal_planes(state, pair)
        if plane.kind == key_planes.REAR_FOCAL
    ]
    set_evaluation_plane(state, rear_focal.z_mm)
    first_half = copy.deepcopy(state)
    first_half.elements = first_half.elements[: len(pair)]
    first_half.image_z = rear_focal.z_mm
    first_half.evaluation_plane_separate = False
    first_half.detector = None
    np.testing.assert_allclose(
        rms_um(evaluated_state(state)), rms_um(first_half), rtol=1e-9, atol=1e-9
    )


@pytest.mark.parametrize("stop_behind", [True, False])
def test_the_stop_sets_the_pupil_wherever_it_is(stop_behind):
    """The rays on the evaluation plane are those of the whole design there, whether the stop
    they fill is in front of the plane or behind it."""
    model = objective_like(stop_behind)
    set_evaluation_plane(model.state, 140.0)
    cut = evaluated_state(model.state)
    assert (filled_stop(cut) is None) == stop_behind
    assert (aiming_design(cut) is model.state) == stop_behind
    pupil_x, pupil_y = pupil_points("hexapolar", 4)
    whole = rays_at_plane(model.state, 140.0, pupil_x, pupil_y)
    np.testing.assert_allclose(
        rays_at_evaluation_plane(model.state, pupil_x, pupil_y), whole, atol=1e-9
    )
    # The rim rays fill the stop: the light at the plane is as wide as the stop makes it.
    assert np.all(np.isfinite(whole))


def test_a_naive_cut_would_lose_a_stop_behind_the_plane():
    """Without the whole design's aiming, the fields would be launched as typed (8 mm wide)
    and not be the light that fills the 5 mm stop: the test above has teeth."""
    model = objective_like(stop_behind=True)
    set_evaluation_plane(model.state, 140.0)
    naive = cut_off(model.state, 140.0)
    naive.whole_design = None
    pupil_x, pupil_y = pupil_points("hexapolar", 4)
    with_aim = rays_at_evaluation_plane(model.state, pupil_x, pupil_y)
    optic = build_optic(naive)
    rays = trace_rays(optic, join_rays(launch_fields(naive, naive.fields, optic, pupil_x, pupil_y)))
    assert np.max(np.abs(np.asarray(rays.y, dtype=float) - with_aim[:, 1])) > 0.1


def test_elements_behind_the_plane_clip_nothing():
    model = singlet()
    focus_z = model.state.image_z
    model.state.image_z = focus_z + 30.0
    model.set_evaluation_plane(focus_z)
    open_trace = analysis.trace_fast(model.evaluated_state())
    open_spots = [spot.rms_radius * 1000.0 for spot in open_trace.spots]
    drawn = open_trace.spots[0].pattern_rays_through
    # A small iris behind the plane would cut most of the light, but the light is not there yet.
    model.insert_element(model.make_aperture(focus_z + 10.0, 0.05))
    spots = analysis.trace_fast(model.evaluated_state()).spots
    assert all(spot.pattern_rays_through == drawn for spot in spots)
    np.testing.assert_allclose([s.rms_radius * 1000.0 for s in spots], open_spots, rtol=1e-12)
    assert analysis.trace_fast(model.state).spots[0].pattern_rays_through < drawn / 2


def test_the_plane_is_flat_in_its_gap_and_leaves_the_image_its_detector_and_curve():
    model = singlet()
    model.set_image_radius(-150.0, -150.0)
    model.set_detector()
    model.set_gap_medium(0, WATER)
    model.set_evaluation_plane(model.state.image_z - 20.0)
    cut = model.evaluated_state()
    assert isinstance(cut, EvaluatedState)
    assert math.isinf(cut.image_tangential_radius_mm) and cut.detector is None
    assert cut.image_medium() == model.state.image_medium() != "air"
    assert model.state.detector is not None and model.state.image_tangential_radius_mm == -150.0


def test_a_plane_between_fold_mirrors_works():
    model = singlet()
    focus_z = model.state.image_z
    plain = copy.deepcopy(model.state)
    for z_mm, turn in ((focus_z - 60.0, 90.0), (focus_z - 10.0, 0.0)):
        model.state.elements.append(
            fold_mirrors.make_mirror(z_mm, diameter_mm=200.0, turn_deg=turn)
        )
    set_evaluation_plane(model.state, focus_z - 30.0)
    set_evaluation_plane(plain, focus_z - 30.0)
    cut = evaluated_state(model.state)
    assert len(cut.elements) == 2  # the lens and the first mirror
    np.testing.assert_allclose(rms_um(cut), rms_um(evaluated_state(plain)), rtol=1e-9)


def test_collimated_light_at_the_plane_is_a_collimated_output():
    """Half-way down the collimated space of a 4f system (behind its tube lens) the analyses say
    what they say of a collimated output."""
    state = examples.scan_relay()
    tube_back = state.elements[2].back_z
    set_evaluation_plane(state, 0.5 * (tube_back + state.elements[3].z))
    cut = evaluated_state(state)
    model = OpticalModel(empty=True)
    model.state = state
    reasons = model.unavailable_analyses()
    assert "ollimated" in reasons["mtf"] and not reasons["psf"]
    assert model.compute_psf().far_field is not None  # an angle (#596)
    assert len(cut.elements) == 3  # not the back aperture


def test_reference_sphere_is_centred_on_the_chief_ray_on_the_plane():
    model = objective_like(stop_behind=True)
    model.autofocus()
    set_evaluation_plane(model.state, 140.0)
    from raycrafter.core.wavefront import trace_wavefronts

    cut = model.evaluated_state()
    (wave,) = trace_wavefronts(cut, [cut.fields[1]], 33)
    chiefs = rays_at_plane(model.state, 140.0, np.zeros(1), np.zeros(1))  # one per field
    assert np.isfinite(wave.phase_mm).all()
    np.testing.assert_allclose(wave.chief_point_mm, chiefs[1], atol=1e-9)


# ------------------------------------------------------------------------- editing rules


def test_a_plane_inside_a_lens_is_refused():
    model = singlet()
    lens = model.state.lenses[0]
    with pytest.raises(ValueError, match="inside ACT508-200-A"):
        model.set_evaluation_plane(0.5 * (lens.z + lens.back_z))
    assert not model.state.evaluation_plane_separate


def test_a_plane_in_front_of_the_first_lens_is_refused():
    model = singlet()
    with pytest.raises(ValueError, match="behind the first lens"):
        model.set_evaluation_plane(model.state.lenses[0].z - 1.0)
    with pytest.raises(ValueError, match="needs a z"):
        model.set_evaluation_plane(math.nan)
    empty = OpticalState(elements=[])
    with pytest.raises(ValueError, match="lens on the bench"):
        set_evaluation_plane(empty, 10.0)


def test_the_plane_keeps_its_z_and_moves_out_of_the_way_only_while_it_must():
    model = singlet()
    lens = model.state.lenses[0]
    plane_z = lens.back_z + 46.0
    model.set_evaluation_plane(plane_z)
    # A second lens dragged over the plane: the plane goes to its nearer face meanwhile.
    model.insert_element(model.make_lens("LA1708-A", lens.back_z + 45.0))
    second = model.state.elements[1]
    assert second.z < plane_z < second.back_z
    assert model.evaluation_z() in (second.z, second.back_z)
    model.delete_element(1)
    assert model.evaluation_z() == plane_z
    # The image plane brought in front of it: the plane stays, now behind the image.
    model.state.image_z = plane_z - 10.0
    assert model.evaluation_z() == plane_z
    assert allowed_evaluation_z(model.state, -100.0) == lens.back_z


def test_behind_the_image_plane_the_light_goes_on_as_with_the_image_there():
    model = singlet()
    focus_z = model.state.image_z
    at_focus = rms_um(model.state)
    model.state.image_z = focus_z - 30.0
    model.set_evaluation_plane(focus_z)
    assert model.evaluation_z() == focus_z
    np.testing.assert_allclose(rms_um(model.evaluated_state()), at_focus, rtol=1e-9)
    # The ghost rays of the side view reach where those of the cut design do.
    paths = analysis.trace_fast(model.state).paths
    cut_paths = analysis.trace_fast(model.evaluated_state()).paths
    for field_paths, field_cut in zip(paths, cut_paths):
        segments = ray_extensions(field_paths, focus_z)
        assert len(segments) == field_paths.z.shape[1]
        np.testing.assert_allclose([y[-1] for _z, y in segments], field_cut.y[-1], atol=1e-6)
    assert ray_extensions(paths[0], model.state.image_z) == []  # nothing in front of them


def test_coupling_keeps_the_z_for_next_time():
    model = singlet()
    model.set_evaluation_plane(model.state.image_z - 40.0)
    couple_evaluation_plane(model.state)
    assert evaluation_z(model.state) is None
    assert model.evaluated_state() is model.state
    assert separate_evaluation_plane(model.state) == model.state.image_z - 40.0


def test_a_new_plane_starts_half_way_to_the_image():
    model = singlet()
    z_mm = model.separate_evaluation_plane()
    assert z_mm == pytest.approx(0.5 * (model.state.lenses[0].back_z + model.state.image_z))


def test_nearest_focus_moves_the_plane_not_the_image():
    state = examples.scan_relay()
    image_z = state.image_z
    model = OpticalModel(empty=True)
    model.state = state
    model.set_evaluation_plane(state.elements[1].back_z + 120.0)
    z_mm = model.move_evaluation_plane_to_nearest_focus()
    assert model.state.image_z == image_z
    assert state.elements[1].back_z < z_mm < state.elements[2].z  # the intermediate image
    assert model.evaluation_z() == z_mm


def test_the_plane_snaps_to_focal_points_and_foci():
    state = examples.scan_relay()
    planes = key_planes.evaluation_plane_targets(state)
    assert any(plane.kind == key_planes.REAR_FOCAL for plane in planes)
    assert any(plane.kind == key_planes.FOCUS for plane in planes)
    # Only where the plane may go: none in front of the first lens.
    assert all(state.lenses[0].back_z <= plane.z_mm for plane in planes)


def test_the_cut_design_is_left_as_it_is_and_never_cut_twice():
    model = singlet()
    model.set_evaluation_plane(model.state.image_z - 10.0)
    cut = model.evaluated_state()
    assert evaluated_state(cut) is cut
    assert evaluation_plane.evaluation_plane_text(cut).startswith("at the evaluation plane, z = ")
    assert evaluation_plane.evaluation_plane_text(model.state) == (
        evaluation_plane.evaluation_plane_text(cut)
    )
    couple_evaluation_plane(model.state)
    assert evaluation_plane.evaluation_plane_text(model.state) == ""


def test_the_plane_changes_no_optics_of_an_imported_design():
    model = singlet()
    from raycrafter.core.state import ImportedSource

    model.state.imported_from = ImportedSource(
        file_format="zmx",
        file_name="made_up.zmx",
        content_base64="",
        sha256="0" * 64,
        imported_by="test",
        imported_design=copy.deepcopy(model.state),
    )
    model.set_evaluation_plane(model.state.image_z - 10.0)
    assert model.state.modified_since_import() is False


def test_every_front_end_gives_the_through_focus_at_the_evaluation_plane():
    # The MCP tool and the comparison chart once traced at the image plane, so they put the
    # best focus at the image plane while ``Bench.through_focus`` put it at the evaluation plane.
    from raycrafter import Bench
    from raycrafter.control.tools import DesignTools
    from raycrafter.report.comparison_charts import overlay_charts

    bench = Bench()
    bench.autofocus()
    bench.evaluation_plane = bench.state().image_z - 20.0
    model = OpticalModel(empty=True)
    model.state = bench.state()
    from_bench = bench.through_focus()
    from_mcp = DesignTools(model).get_through_focus()
    assert from_bench.best_offset == pytest.approx(20.0, abs=0.5)
    assert from_mcp["best_offset_mm"] == pytest.approx(from_bench.best_offset, abs=1e-3)
    assert model.compute_through_focus().best_offset == pytest.approx(from_bench.best_offset)
    charts = {title: chart for title, chart, _ in overlay_charts(["a"], [model.state])}
    series = charts["Through-focus"].series[0]
    assert series.x[int(np.nanargmin(series.y))] == pytest.approx(from_bench.best_offset)
