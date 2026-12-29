"""The unscattered rays of a tissue phantom's emitter: they fill the objective, start at the
emitter's depth and are refracted at the tissue's top."""

from __future__ import annotations

import copy
import math
from dataclasses import replace

import numpy as np
import pytest

from raycrafter.core import (
    analysis,
    emitter_points,
    examples,
    focal_links,
    focus_curves,
    focusing,
)
from raycrafter.core.analysis import transmitted
from raycrafter.core.field_launch import launch_from_point
from raycrafter.core.gaps import SOURCE_GAP_INDEX
from raycrafter.core.lens_swap_first_order import BenchFirstOrder
from raycrafter.core.lens_swap_request import LensSwapRequest
from raycrafter.core.media import medium_index
from raycrafter.core.model import OpticalModel
from raycrafter.core.objective import AplanaticObjective
from raycrafter.core.optic_builder import build_optic
from raycrafter.core.placement import make_paraxial_lens
from raycrafter.core.project_file import project_contents_from_dict, project_to_dict
from raycrafter.core.ray_launch import launch_rays, trace_rays
from raycrafter.core.scattered_collection import (
    COVERSLIP_GAP_MM,
    compute_scattered_collection,
    phantom_medium,
)
from raycrafter.core.seidel import _paraxial_system
from raycrafter.core.seidel_chief_ray import ChiefRayShift
from raycrafter.core.state import (
    ObjectPoint,
    OpticalState,
    PointInTissue,
    state_from_dict,
    state_to_dict,
)
from raycrafter.core.wavefront import trace_wavefronts
from raycrafter.core.windows import make_window

WAVELENGTH_NM = 520.0
WATER = medium_index("WATER", WAVELENGTH_NM)
SOURCE_Z_MM = 20.0
FOCAL_LENGTH_MM = 9.0  # a 20x with a 180 mm tube lens


def objective_bench(
    numerical_aperture: float = 1.0,
    tissue_index: float = 1.36,
    depth_mm: float = 0.1,
    focus_depth_mm: float = 0.0,
) -> OpticalModel:
    """A dipping datasheet objective and an ideal tube lens over a phantom, the middle of the
    emitter ``depth_mm`` deep. The objective's own focus, in water, is ``focus_depth_mm`` below
    the tissue's top."""
    model = OpticalModel(empty=True)
    objective = AplanaticObjective(
        focal_length_mm=FOCAL_LENGTH_MM, numerical_aperture=numerical_aperture, object_index=WATER
    )
    objective_z = SOURCE_Z_MM + objective.object_sphere_radius_mm - focus_depth_mm
    tube_lens = make_paraxial_lens(180.0, z=objective_z + 150.0, diameter_mm=40.0)
    model.state.elements += [model.make_objective(objective, z=objective_z), tube_lens]
    model.state.source_z, model.state.source_medium = SOURCE_Z_MM, "WATER"
    model.state.image_z = tube_lens.z + 180.0
    model.set_tissue_phantom(
        scattering_length_um=100.0,
        anisotropy_g=0.9,
        refractive_index=tissue_index,
        wavelength_nm=WAVELENGTH_NM,
    )
    model.set_emitter("disc", radius_um=50.0, thickness_um=2.0, depth_um=1000.0 * depth_mm - 1.0)
    return model


def with_tissue_as_glass(state: OpticalState) -> OpticalState:
    """The same bench with the tissue in the optical system: the source plane at the emitter's
    depth in the tissue's glass, and a window of that glass whose back is the tissue's top."""
    assert state.tissue_phantom is not None
    in_tissue = state.fields[0].in_tissue
    glass = phantom_medium(state.tissue_phantom)
    half_mm = 0.5 * in_tissue.depth_mm
    tissue = make_window(30.0, half_mm, glass, z=state.source_z - half_mm)
    tissue.medium_after = state.source_medium
    at_source = PointInTissue(0.0, medium_index(glass, WAVELENGTH_NM), in_tissue.cone_about_axis)
    return replace(
        copy.deepcopy(state),
        tissue_phantom=None,
        emitter=None,
        elements=[tissue, *copy.deepcopy(state.elements)],
        source_medium=glass,
        source_z=state.source_z - in_tissue.depth_mm,
        fields=[replace(point, in_tissue=at_source) for point in state.fields],
    )


def test_the_rays_fill_the_objectives_back_aperture():
    """The marginal rays of both points reach the edge of the back aperture, f NA from the axis,
    within 1 %, and get through."""
    model = objective_bench(numerical_aperture=1.0)
    assert [light.numerical_aperture for light in model.state.fields] == [1.0, 1.0]
    optic = build_optic(model.state)
    for light in model.state.fields:
        rays = launch_rays(model.state, light, optic, np.zeros(2), np.array([-1.0, 1.0]))
        trace_rays(optic, rays)
        assert transmitted(rays).all()
        slope = np.asarray(optic.surfaces.M[1]) / np.asarray(optic.surfaces.N[1])
        at_pupil = np.asarray(optic.surfaces.y[1]) + slope * FOCAL_LENGTH_MM  # the back focus
        assert np.abs(at_pupil) == pytest.approx(FOCAL_LENGTH_MM * 1.0, rel=0.01)


def test_a_perfect_objective_focused_at_the_emitter_gives_a_strehl_ratio_of_1():
    """In tissue of water's index, where the tissue's top bends nothing."""
    state = objective_bench(tissue_index=WATER, depth_mm=0.1, focus_depth_mm=0.1).state
    (wave,) = trace_wavefronts(state, [state.fields[0]], 64)
    assert wave.strehl()[0] == pytest.approx(1.0, abs=1e-4)
    assert analysis.trace_spot(state, state.fields[0]).rms_radius < 1e-6


def test_an_objective_focused_on_the_tissues_top_shows_the_defocus():
    """By hand: seen from the objective's focus, a point d deeper in tissue of index n gives a ray
    of sine NA / n the path d sqrt(n^2 - NA^2). From the centre to the edge at NA 1, with d 10 um
    and n 1.36: 10 (1.36 - 0.9217) = 4.38 um, 8.4 waves. (d is small: 4 mm of defocus at
    the image, 180 mm behind the tube lens, where the wavefront is measured, make 0.4 %.)"""
    state = objective_bench(tissue_index=1.36, depth_mm=0.01).state
    (wave,) = trace_wavefronts(state, [state.fields[0]], 64)
    radius_squared = wave.pupil_x**2 + wave.pupil_y**2  # NA 1: the sine in the tissue, times n
    by_hand_mm = 0.01 * (np.sqrt(1.36**2 - radius_squared) - 1.36)
    phase_mm = wave.phase_mm - wave.phase_mm[np.argmin(radius_squared)]
    by_hand_mm = by_hand_mm - by_hand_mm[np.argmin(radius_squared)]
    assert np.ptp(by_hand_mm) > 0.004
    assert np.abs(phase_mm) == pytest.approx(np.abs(by_hand_mm), abs=2e-5)


def test_a_ray_is_refracted_at_the_tissues_top():
    """By hand, NA 0.8 from 1 mm deep in 1.37 into water: 35.73 deg in the tissue, so it comes out
    0.7193 mm to the side, at asin(0.8 / n_water)."""
    state = objective_bench(numerical_aperture=0.8, tissue_index=1.37, depth_mm=1.0).state
    optic = build_optic(state)
    rays = launch_rays(state, state.fields[0], optic, np.zeros(1), np.ones(1))
    assert float(rays.y[0]) == pytest.approx(math.tan(math.asin(0.8 / 1.37)), abs=1e-9)
    assert float(rays.y[0]) == pytest.approx(0.7193, abs=1e-4)
    assert float(rays.M[0]) == pytest.approx(0.8 / WATER, abs=1e-9)


@pytest.mark.parametrize(("depth_mm", "tissue_index"), [(0.1, 1.36), (1.0, 1.37)])
def test_the_analyses_match_the_tissue_traced_as_glass(depth_mm, tissue_index):
    """Spot, wavefront and best focus are those of a bench that has the tissue as a real medium
    with a surface, at NA 1.0: no approximation."""
    state = objective_bench(1.0, tissue_index, depth_mm, focus_depth_mm=depth_mm).state
    as_glass = with_tissue_as_glass(state)
    for wave, expected in zip(
        trace_wavefronts(state, state.fields, 32), trace_wavefronts(as_glass, as_glass.fields, 32)
    ):
        assert wave.phase_mm.size == expected.phase_mm.size
        # The glass has the tissue's index to 1e-6, so 1e-6 mm (0.002 waves) at 1 mm
        assert wave.phase_mm == pytest.approx(expected.phase_mm, abs=1e-6)
    spots = [analysis.trace_spot(each, each.fields[0]).rms_radius for each in (state, as_glass)]
    assert spots[0] == pytest.approx(spots[1], rel=1e-3)
    best = [
        focus_curves.compute_through_focus(each, analysis.trace_fast(each)).best_offset
        for each in (state, as_glass)
    ]
    assert best[0] == pytest.approx(best[1], abs=1e-3)


def test_a_cone_without_a_stated_na_is_as_wide_as_the_back_aperture_lets_through():
    """The 4f relay: 10 mm behind an ideal 50 mm lens. One 1 % wider is stopped."""
    state = examples.phantom_relay()
    point = state.fields[0]
    assert point.in_tissue.cone_about_axis
    optic = build_optic(state)
    for wider, through in ((1.0, True), (1.01, False)):
        rays = launch_from_point(state, point, optic, np.zeros(1), np.array([wider]))
        trace_rays(optic, rays)
        assert bool(transmitted(rays)[0]) is through


def test_with_only_a_lens_the_cone_fills_the_lens():
    model = OpticalModel(empty=True)
    model.state.source_z = 0.0
    model.set_tissue_phantom("ZINTER_2011_LS100")
    assert model.state.fields[0].numerical_aperture == 0.1  # nothing to fill
    assert "until there is an objective" in emitter_points.unscattered_rays_text(model.state)
    model.insert_element(make_paraxial_lens(50.0, z=50.0, diameter_mm=25.0))
    assert model.state.fields[0].numerical_aperture == pytest.approx(
        math.sin(math.atan(12.5 / (model.state.elements[0].z - model.state.source_z))), rel=5e-3
    )
    assert not model.state.fields[0].in_tissue.cone_about_axis


def test_the_cone_follows_the_edits():
    model = objective_bench(numerical_aperture=0.8)
    assert emitter_points.unscattered_rays_text(model.state) == (
        "Unscattered rays fill the objective, NA 0.80"
    )
    objective = model.state.elements[0].objective
    model.state.fields[1].colour = "#123456"
    model.set_objective(0, replace(objective, numerical_aperture=0.5))
    assert [light.numerical_aperture for light in model.state.fields] == [0.5, 0.5]
    assert model.state.fields[1].colour == "#123456"  # the user's own colour stays
    model.delete_element(0)
    model.set_source_gap_locked(False)
    for gap_mm in (100.0, 150.0):  # the tube lens alone, 40 mm across
        model.set_source_gap(gap_mm)
        assert model.state.fields[0].numerical_aperture == pytest.approx(
            WATER * math.sin(math.atan(20.0 / gap_mm)), rel=4e-3
        )


def test_the_na_stays_below_the_least_index_above_the_tissue():
    """A water objective of NA 1.0 left in air: no ray above NA 1 leaves the tissue."""
    model = objective_bench(numerical_aperture=1.0)
    model.set_gap_medium(-1, "air")
    assert model.state.fields[0].numerical_aperture == pytest.approx(0.999)
    model.trace_fast()


def test_a_file_of_an_earlier_version_says_that_its_plots_change():
    """A file of 0.1.8 or of a build since, with points of NA 0.1 at the tissue's top."""
    model = objective_bench()
    data = project_to_dict(model.state)
    assert "in_tissue" not in data["fields"][0]  # earlier versions can open the file
    project = project_contents_from_dict(copy.deepcopy(data))
    assert project.notes == [] and project.state.fields == model.state.fields
    for light in data["fields"]:
        light["numerical_aperture"] = 0.1
    project = project_contents_from_dict(data)
    assert any("unscattered rays" in note and "plots differ" in note for note in project.notes)
    assert project.state.fields == model.state.fields


def test_the_photons_do_not_depend_on_the_unscattered_rays():
    state = objective_bench().state
    other = copy.deepcopy(state)
    other.fields = [ObjectPoint(height_y_mm=0.05, wavelength_nm=WAVELENGTH_NM)]
    shares = [
        compute_scattered_collection(each, each.tissue_phantom, each.emitter, photons=4000)
        .depths[0]
        .places
        for each in (state, other)
    ]
    # As text: a share that does not exist is nan, and from Python 3.13 on two dataclasses that
    # hold the same nan are no longer equal.
    assert repr(shares[0]) == repr(shares[1])


def test_the_state_keeps_the_points_through_the_agent_link():
    state = objective_bench().state
    assert state_from_dict(state_to_dict(state)).fields == state.fields


def test_the_zmx_file_has_the_object_in_the_tissue(tmp_path):
    """Opened again, the file gives the axial point's wavefront of the design."""
    model = OpticalModel(empty=True)
    model.state = examples.phantom_relay()
    model.set_tissue_phantom(refractive_index=1.37)
    model.save_zmx(str(tmp_path / "relay.zmx"))
    text = (tmp_path / "relay.zmx").read_text()
    assert "  DISZ 0.3025\n" in text and "FTYP 1 1 " in text
    opened = OpticalModel(empty=True)
    notes = opened.load_zmx(str(tmp_path / "relay.zmx"))
    assert any("telecentric" in note for note in notes)
    waves = [
        trace_wavefronts(each, [each.fields[0]], 32)[0] for each in (model.state, opened.state)
    ]
    spots = [analysis.trace_spot(each, each.fields[0]) for each in (model.state, opened.state)]
    for wave in waves:
        assert not wave.unavailable_reason
    assert np.ptp(waves[0].phase_mm) == pytest.approx(np.ptp(waves[1].phase_mm), abs=2e-5)
    assert np.max(np.abs(spots[0].slope_y)) == pytest.approx(
        np.max(np.abs(spots[1].slope_y)), rel=1e-3
    )


def lens_bench(coverslip: bool, tissue_index: float = 1.45, depth_mm: float = 2.0) -> OpticalModel:
    """Two achromats relaying an emitter 1 mm in radius, in water, with or without a coverslip on
    the tissue (0.17 mm, its front 5 um behind the source plane, as it must be to be one)."""
    model = OpticalModel(empty=True)
    model.state.fields = [ObjectPoint()]  # so that the source plane keeps its place
    model.state.source_z, model.state.source_medium = SOURCE_Z_MM, "WATER"
    model.state.elements = [
        model.make_lens("AC254-050-A", SOURCE_Z_MM + 62.0),
        model.make_lens("AC254-100-A", SOURCE_Z_MM + 110.0),
    ]
    if coverslip:
        glass = make_window(25.0, 0.17, "N-BK7", z=SOURCE_Z_MM + 0.5 * COVERSLIP_GAP_MM)
        glass.medium_after = "WATER"
        model.state.elements.insert(0, glass)
    model.state.image_z = SOURCE_Z_MM + 210.0
    model.set_tissue_phantom(
        scattering_length_um=100.0,
        anisotropy_g=0.9,
        refractive_index=tissue_index,
        wavelength_nm=WAVELENGTH_NM,
    )
    model.set_emitter("disc", radius_um=1000.0, thickness_um=2.0, depth_um=1000.0 * depth_mm - 1.0)
    return model


@pytest.mark.parametrize("fills_stop", [False, True])
def test_under_a_coverslip_the_rays_go_to_the_lens_not_to_the_coverslip(fills_stop):
    """They were aimed at the middle of the coverslip, 5 um above the source plane: those of the
    emitter's edge set off almost sideways, and none got through."""
    model = lens_bench(coverslip=True)
    if fills_stop:
        model.set_stop(1)
        model.set_fields_fill_stop(True)
    state = model.state
    optic = build_optic(state)
    edge = state.fields[1]
    rays = launch_rays(state, edge, optic, np.zeros(1), np.zeros(1))
    trace_rays(optic, rays)
    front = state.surface_range(1)[0]
    assert float(optic.surfaces.y[front][0]) == pytest.approx(0.0, abs=2e-3)  # its chief ray
    axial, off_axis = (analysis.trace_spot(state, light) for light in state.fields)
    assert off_axis.measuring_ray_count >= axial.measuring_ray_count
    # As without the coverslip, but for its glass
    without = lens_bench(coverslip=False).state
    without.image_z = state.image_z
    assert off_axis.rms_radius == pytest.approx(
        analysis.trace_spot(without, without.fields[1]).rms_radius, rel=0.02
    )


def test_under_a_coverslip_the_analyses_match_the_tissue_traced_as_glass():
    state = lens_bench(coverslip=True).state
    as_glass = with_tissue_as_glass(state)
    for wave, expected in zip(
        trace_wavefronts(state, state.fields, 32), trace_wavefronts(as_glass, as_glass.fields, 32)
    ):
        assert not wave.unavailable_reason
        assert wave.phase_mm == pytest.approx(expected.phase_mm, abs=2e-6)


def test_the_zmx_file_of_a_coverslip_design_has_its_stop_at_the_lens(tmp_path):
    """With the stop on the coverslip the file's rays from the emitter's edge missed the lens."""
    model = lens_bench(coverslip=True)
    model.save_zmx(str(tmp_path / "coverslip.zmx"))
    opened = OpticalModel(empty=True)
    opened.load_zmx(str(tmp_path / "coverslip.zmx"))
    spots = [analysis.trace_spot(each, each.fields[1]) for each in (model.state, opened.state)]
    assert spots[1].has_light
    assert spots[0].rms_radius == pytest.approx(spots[1].rms_radius, rel=1e-2)


@pytest.mark.parametrize(("numerical_aperture", "tissue_index"), [(0.5, 1.36), (1.0, 1.36)])
def test_put_source_on_focus_puts_the_emitter_where_autofocus_finds_it(
    numerical_aperture, tissue_index
):
    """Then the smallest spot is on the rear focal point of the tube lens, to within the emitter's
    depth of focus (0.1 um in the tissue, 0.04 mm at 20x). With the paraxial focus of the emitter
    there instead it is 0.45 mm away at NA 1, and with the tissue's top, 40 mm."""
    model = objective_bench(numerical_aperture, tissue_index, depth_mm=0.1)
    state = model.state
    assert focal_links.put_source_on_focus_text(state).startswith("Put emitter on F of")
    with pytest.raises(ValueError, match="locked gap holds the tissue"):
        model.put_source_on_focus()
    model.set_source_gap_locked(False)
    model.put_source_on_focus()
    apparent_depth_mm = 0.1 * WATER / tissue_index
    moved_mm = state.source_z - SOURCE_Z_MM
    assert 0.9 * apparent_depth_mm < moved_mm < apparent_depth_mm  # a wide cone: less deep
    state.image_z = state.elements[1].z + 180.0
    assert focusing.focus_z(state) == pytest.approx(state.image_z, abs=0.04)
    assert focal_links.put_source_on_focus_text(state) is None  # there is nothing left to do
    model.set_emitter("disc", depth_um=20.0)
    assert focal_links.put_source_on_focus_text(state) is not None


def test_put_source_on_focus_moves_the_coverslip_with_the_tissue():
    """The emitter looks to be on F through the coverslip too."""
    model = lens_bench(coverslip=True, depth_mm=0.5)
    state = model.state
    for element in state.elements:
        element.z += 100.0
    state.source_z += 100.0
    state.image_z += 100.0
    gap_mm = state.elements[0].z - state.source_z
    model.put_source_on_focus()
    assert state.elements[0].z - state.source_z == pytest.approx(gap_mm, abs=1e-9)
    # A narrow cone about the axis leaves the lens parallel to it.
    optic = build_optic(state)
    narrow = replace(state.fields[0], numerical_aperture=0.9 * state.fields[0].numerical_aperture)
    front, back = state.surface_range(1)
    rays = launch_rays(state, narrow, optic, np.zeros(1), np.full(1, 0.02))
    trace_rays(optic, rays)
    slope = [float(optic.surfaces.M[number][0]) for number in (front - 1, back)]
    assert abs(slope[1]) < 0.01 * abs(slope[0])


def test_the_image_of_the_emitter_is_not_that_of_the_tissues_top():
    state = lens_bench(coverslip=False).state
    state.elements[0].z += 10.0
    expected = focusing.source_image_z(with_tissue_as_glass(state))
    assert focusing.source_image_z(state) == pytest.approx(expected, abs=1e-3)


def test_the_gap_optimiser_reports_what_the_design_then_has():
    """The cone fills the lens anew at the gap it finds: it said 4 mrad, and there were 189."""
    model = OpticalModel(empty=True)
    model.state.fields = [ObjectPoint()]
    model.state.elements = [model.make_lens("LA1951-A", 60.0)]
    model.state.image_z = 200.0
    model.set_tissue_phantom("ZINTER_2011_LS100")
    model.set_source_gap_locked(False)
    result = model.optimise_gap(SOURCE_GAP_INDEX, "collimate")
    model.apply_gap_optimisation(result)
    again = model.optimise_gap(SOURCE_GAP_INDEX, "collimate")
    assert result.merit_after == pytest.approx(again.merit_before, rel=0.02)
    assert "0.55" in emitter_points.held_cone_note(model.state)
    assert emitter_points.held_cone_note(objective_bench().state) == ""  # its NA is stated


def test_the_first_order_rays_start_at_the_emitter():
    state = lens_bench(coverslip=False).state
    request = LensSwapRequest(1, "relay", (SOURCE_GAP_INDEX, 0, 1), 2.0).design_request()
    height, slope = BenchFirstOrder(state, request, 1).start
    assert height / slope == pytest.approx(2.0 * WATER / 1.45)


@pytest.mark.parametrize("coverslip", [False, True])
def test_the_chief_ray_of_the_seidel_terms_is_the_one_launched(coverslip):
    """Towards the middle of the first lens, and parallel to the axis for a cone about it."""
    model = lens_bench(coverslip)
    state = model.state
    state.selected_field_index = 1
    lens = 1 if coverslip else 0
    for marked, about_axis in ((None, False), (lens, True)):
        model.set_back_aperture(marked)
        assert state.fields[1].in_tissue.cone_about_axis is about_axis
        optic, _largest = _paraxial_system(state)
        shift, _notes = ChiefRayShift.of(optic, state)
        heights, slopes = shift.chief_ray(optic)
        front = state.surface_range(lens)[0]
        assert heights[front] == pytest.approx(1.0 if about_axis else 0.0, abs=1e-6)
        if about_axis:
            assert slopes[0] == pytest.approx(0.0, abs=1e-12)
