"""The datasheet objective turned round, for light that goes to the sample (#648): its optics
against closed forms, and the bench it stands on."""

import copy
import json
import math

import numpy as np
import pytest

from raycrafter.api import Bench
from raycrafter.control.tools import DesignTools
from raycrafter.core import two_photon_light
from raycrafter.core.analysis import trace_fast
from raycrafter.core.collection_phantom import source_problem
from raycrafter.core.element_drawing import (
    gap_outline,
    lens_outline,
    objective_shape,
    objective_side_text,
)
from raycrafter.core.examples import galvo_pair_scan_tube_catalogue
from raycrafter.core.focal_bow import sample_scale
from raycrafter.core.gaps import SOURCE_GAP_INDEX
from raycrafter.core.immersion import immersion_warnings
from raycrafter.core.key_planes import (
    BACK_APERTURE_ANCHOR,
    LEAST_WALK,
    REAR_FOCAL,
    KeyPlane,
    least_walk_at_objective,
    least_walk_plane,
    new_element_anchors,
    snap,
    takes,
    targets,
)
from raycrafter.core.media import medium_index
from raycrafter.core.model import OpticalModel
from raycrafter.core.objective import AplanaticObjective, trace_rays
from raycrafter.core.objective_field_limit import AutomaticFieldLimit, FrontAperture
from raycrafter.core.optic_builder import build_optic
from raycrafter.core.overlays import compute_annotations
from raycrafter.core.own_focus import at_own_focus
from raycrafter.core.perturbation import ElementErrors, perturbed
from raycrafter.core.placement import make_objective, make_paraxial_lens
from raycrafter.core.project_file import project_from_dict, project_to_dict
from raycrafter.core.state import BeamField, BeamProfile, OpticalState
from raycrafter.core.stop import back_aperture_behind_mm, with_stop_filled
from raycrafter.core.two_photon import compute_two_photon_spot
from raycrafter.core.wavefront import trace_wavefronts
from raycrafter.core.wavefront_results import compute_psf

FOCAL_LENGTH_MM = 9.0
LENS_Z_MM = 50.0
WAVELENGTH_NM = 920.0
WATER = medium_index("Water", WAVELENGTH_NM)


def bench_to_sample(
    numerical_aperture: float,
    diameter_mm: float,
    medium: str = "air",
    object_index: float | None = None,
    datasheet: dict | None = None,
    profile: BeamProfile = BeamProfile.UNIFORM,
    **beam,
) -> OpticalState:
    """A turned objective alone, the image plane at its focus and the source plane at its back
    aperture, so that ``offset_mm`` is how far the beam stands off the middle of that."""
    index = medium_index(medium, WAVELENGTH_NM)
    objective = AplanaticObjective(
        FOCAL_LENGTH_MM, numerical_aperture, object_index or index, **(datasheet or {})
    )
    lens = make_objective(objective, LENS_Z_MM, to_sample=True)
    lens.medium_after = medium
    return OpticalState(
        elements=[lens],
        fields=[BeamField(diameter_mm=diameter_mm, wavelength_nm=WAVELENGTH_NM, **beam)],
        source_z=LENS_Z_MM - objective.pupil_plane_distance_mm,
        source_gap_locked=False,
        image_z=LENS_Z_MM + index * FOCAL_LENGTH_MM,
        beam_profile=profile,
    )


def light_through(state: OpticalState) -> float:
    (light,) = two_photon_light.lights_at_focus(state, [state.fields[0]])
    return light.power


@pytest.mark.parametrize("angle_deg", [0.0, 2.0])
@pytest.mark.parametrize(
    ("medium", "numerical_aperture"), [("air", 0.3), ("air", 0.95), ("Water", 1.05)]
)
def test_a_plane_wave_comes_to_a_perfect_point(medium, numerical_aperture, angle_deg):
    """n f behind the objective, on the axis and off it, and all of its light gets there."""
    wide = 0.97 * 2.0 * FOCAL_LENGTH_MM * numerical_aperture
    state = bench_to_sample(numerical_aperture, wide, medium, angle_deg=angle_deg)
    psf = compute_psf(state)
    assert psf.strehl == pytest.approx(1.0, abs=1e-6)
    (wave,) = trace_wavefronts(state, state.fields, 33)
    assert wave.rms_waves < 1e-6
    assert light_through(state) == pytest.approx(1.0, abs=1e-6)
    # The sine condition: f sin(angle) off the axis, whatever the medium
    assert np.hypot(*wave.chief.point[:2]) == pytest.approx(
        FOCAL_LENGTH_MM * math.sin(math.radians(angle_deg)), abs=1e-6
    )
    edge = np.hypot(wave.cosine_l - wave.chief.direction[0] * wave.image_index, wave.cosine_m)
    assert edge.max() <= numerical_aperture


@pytest.mark.parametrize(("object_index", "medium"), [(1.0, "air"), (WATER, "Water")])
def test_light_out_of_an_objective_and_back_through_a_turned_one_meets_its_point(
    object_index, medium
):
    """The unturned objective takes a point 0.35 mm off the axis to parallel light at the tangent
    f tan, the turned one has the sine: the same to 0.1 % at these 2.2 degrees."""
    objective = AplanaticObjective(FOCAL_LENGTH_MM, 0.7, object_index)
    height_mm = 0.35
    sines = np.linspace(-0.6, 0.6, 7) * objective.sin_theta_max
    directions = np.column_stack([np.zeros(7), sines, np.sqrt(1.0 - sines**2)])
    out = trace_rays(objective, [[0.0, height_mm, 0.0]] * 7, directions)
    assert out.accepted.all()

    up = out.directions[3]
    angle_deg = math.degrees(math.atan(up[1] / up[2]))
    state = bench_to_sample(0.7, 1.0, medium, angle_deg=angle_deg)
    (wave,) = trace_wavefronts(state, state.fields, 9)
    assert abs(wave.chief.point[1]) == pytest.approx(height_mm, rel=1e-3)


def circles_overlap(first: float, second: float, apart: float) -> float:
    """The area two circles of these radii share."""
    one = np.arccos((apart**2 + first**2 - second**2) / (2.0 * apart * first))
    two = np.arccos((apart**2 + second**2 - first**2) / (2.0 * apart * second))
    return first**2 * (one - np.sin(2 * one) / 2.0) + second**2 * (two - np.sin(2 * two) / 2.0)


@pytest.mark.parametrize("by_back_aperture", [False, True])
@pytest.mark.parametrize("offset_mm", [1.5, 3.0])
def test_light_off_the_middle_is_lost_by_the_area_that_is_cut(by_back_aperture, offset_mm):
    """An even beam as wide as the opening, which the NA sets or a smaller back aperture does."""
    numerical_aperture, datasheet = 0.5, {}
    if by_back_aperture:
        numerical_aperture, datasheet = 0.9, {"pupil_diameter_mm": 9.0}
    state = bench_to_sample(numerical_aperture, 9.0, datasheet=datasheet, offset_mm=offset_mm)
    kept = circles_overlap(4.5, 4.5, offset_mm) / (math.pi * 4.5**2)
    assert light_through(state) == pytest.approx(kept, abs=0.004)


def test_a_gaussian_beam_off_the_middle_loses_its_share():
    waist_mm, offset_mm, radius_mm = 4.0, 2.0, 4.5
    state = bench_to_sample(0.5, 2.0 * waist_mm, profile=BeamProfile.GAUSSIAN, offset_mm=offset_mm)
    x, y = np.meshgrid(*[np.linspace(-20.0, 20.0, 2001)] * 2)
    light = np.exp(-2.0 * (x**2 + (y - offset_mm) ** 2) / waist_mm**2)
    launched = x**2 + (y - offset_mm) ** 2 <= waist_mm**2  # the beam ends at 1/e^2
    kept = light[launched & (x**2 + y**2 <= radius_mm**2)].sum() / light[launched].sum()
    assert light_through(state) == pytest.approx(kept, abs=0.005)


def test_a_back_aperture_elsewhere_than_the_focal_plane_cuts_there():
    """A tilted beam centred on it passes, and centred on the focal plane does not."""
    datasheet = {"pupil_distance_mm": 60.0}
    state = bench_to_sample(0.5, 8.9, datasheet=datasheet, angle_deg=3.0)
    assert back_aperture_behind_mm(state.elements[0]) == -60.0
    walked = (60.0 - FOCAL_LENGTH_MM) * math.tan(math.radians(3.0))  # where the NA is the limit
    kept = circles_overlap(4.5, 4.45, walked) / (math.pi * 4.45**2)
    assert light_through(state) == pytest.approx(kept, abs=0.006)
    state.fields[0].offset_mm = -walked
    assert light_through(state) < 0.999  # now the back aperture cuts it
    state.fields[0].diameter_mm = 2.0
    assert light_through(state) == pytest.approx(1.0, abs=1e-6)


def test_the_field_limit_applies_to_the_point_in_the_sample():
    """12 degrees is 1.9 mm in the sample, where the automatic one has closed in part."""
    limits = {"none": None, "small": FrontAperture(0.5, 2.0), "automatic": AutomaticFieldLimit()}
    passed = {}
    for name, limit in limits.items():
        state = bench_to_sample(0.5, 5.0, "Water", datasheet={"field_limit": limit}, angle_deg=12.0)
        (wave,) = trace_wavefronts(state, state.fields, 33)
        passed[name] = 0.0 if wave.unavailable_reason else light_through(state)
        state.fields[0].angle_deg = 0.0
        assert light_through(state) > (0.05 if name == "small" else 0.999)
    assert passed["none"] == pytest.approx(1.0, abs=1e-6) and passed["small"] == 0.0
    assert passed["automatic"] < 0.95


def test_an_aberration_in_front_is_as_large_behind():
    """A corrector plate at the back aperture: one wave of spherical aberration."""
    bench = Bench(empty=True)
    bench.set_field(0, diameter_mm=8.0, wavelength_nm=WAVELENGTH_NM)
    bench.add_aberrated_lens(1e6, 0.0, diameter_mm=8.0, w040_waves=1.0, wavelength_nm=WAVELENGTH_NM)
    in_front = bench.state()
    in_front.image_z = 1.0
    (wave,) = trace_wavefronts(in_front, in_front.fields, 65)
    before = wave.against_plane_wave()

    bench.add_objective(FOCAL_LENGTH_MM, 0.9, WATER, front_z_mm=FOCAL_LENGTH_MM, to_sample=True)
    bench.set_gap_medium(1, "Water")
    state = bench.state()
    state.image_z = FOCAL_LENGTH_MM * (1.0 + WATER)
    (after,) = trace_wavefronts(state, state.fields, 65)
    assert before.rms_waves == pytest.approx(2.0 / (3.0 * math.sqrt(5.0)), rel=0.02)  # of rho^4
    assert after.rms_waves == pytest.approx(before.rms_waves, rel=0.005)
    assert after.strehl()[0] == pytest.approx(before.strehl()[0], abs=0.005)


@pytest.mark.parametrize("medium", ["air", "Water"])
def test_refocusing_light_off_the_middle_of_the_back_aperture_costs_astigmatism(medium):
    """Parallel light that is a little out of focus, beside the middle of the back aperture, comes
    to the sample as a tilted cone. Moving the sample along z takes out C (1 + t^2) along the tilt
    for C across it, t the tangent of the tilt, so a defocus C x^2 leaves astigmatism of
    C t^2 / (2 + t^2) r^2 / sqrt(6) RMS at the best focus. In a real objective too: it is not a
    fault of the model. (Judged in front of the objective this light is perfect.)"""
    offset_mm, radius_mm, dioptres = 6.0, 1.0, 2.0
    state = bench_to_sample(
        0.8, 2.0 * radius_mm, medium, offset_mm=offset_mm, vergence_dioptres=dioptres
    )
    (wave,) = trace_wavefronts(state, state.fields, 65)
    index = wave.image_index
    sine = offset_mm / FOCAL_LENGTH_MM / index
    tangent_squared = sine**2 / (1.0 - sine**2)
    defocus = dioptres * 1e-3 / 2.0
    left_mm = defocus * tangent_squared / (2.0 + tangent_squared) * radius_mm**2 / math.sqrt(6.0)
    expected = left_mm / (1e-6 * WAVELENGTH_NM)
    assert expected > 0.03
    assert at_own_focus([wave]).rms_waves[0] == pytest.approx(expected, rel=0.05)

    state.fields[0].offset_mm = 0.0
    (wave,) = trace_wavefronts(state, state.fields, 65)
    assert at_own_focus([wave]).rms_waves[0] < 0.003


def published_widths_um(numerical_aperture: float, index: float) -> tuple[float, float]:
    """Zipfel, Williams and Webb 2003 (Nat. Biotechnol. 21, 1369), as in ``test_two_photon``."""
    wavelength = 1e-3 * WAVELENGTH_NM / math.sqrt(2.0)
    if numerical_aperture <= 0.7:
        across = 0.320 * wavelength / numerical_aperture
    else:
        across = 0.325 * wavelength / numerical_aperture**0.91
    along = 0.532 * wavelength / (index - math.sqrt(index**2 - numerical_aperture**2))
    to_half_maximum = 2.0 * math.sqrt(math.log(2.0))
    return to_half_maximum * across, to_half_maximum * along


@pytest.mark.parametrize("numerical_aperture", [0.5, 0.8, 1.05])
def test_an_evenly_filled_one_has_the_published_spot(numerical_aperture):
    filled = 2.0 * FOCAL_LENGTH_MM * numerical_aperture
    spot = compute_two_photon_spot(bench_to_sample(numerical_aperture, filled, "Water"))
    across, _across_y, along = spot.width_um
    assert (across, along) == pytest.approx(
        published_widths_um(numerical_aperture, WATER), rel=0.03
    )
    assert spot.stated_numerical_aperture == pytest.approx(numerical_aperture)
    assert spot.width_um == pytest.approx(spot.filled_width_um, rel=0.01)


def test_a_beam_that_does_not_fill_it_has_the_spot_of_its_own_na():
    spot = compute_two_photon_spot(bench_to_sample(1.0, 2.0 * FOCAL_LENGTH_MM * 0.5, "Water"))
    across, _across_y, along = spot.width_um
    assert (across, along) == pytest.approx(published_widths_um(0.5, WATER), rel=0.03)
    assert spot.stated_numerical_aperture == pytest.approx(1.0)
    assert spot.filled_width_um[0] < 0.6 * across


# --- The bench


def scan_engine_end(**objective) -> Bench:
    """A bench with a lens on it and an objective behind, as the light goes to the sample."""
    bench = Bench(empty=True)
    bench.set_field(0, diameter_mm=4.0, wavelength_nm=WAVELENGTH_NM)
    bench.add_paraxial_lens(200.0, 0.0)
    bench.add_objective(FOCAL_LENGTH_MM, 0.8, 1.333, front_z_mm=220.0, **objective)
    return bench


def test_a_new_one_faces_the_way_the_light_goes():
    assert scan_engine_end().element(1).flipped
    assert not scan_engine_end(to_sample=False).element(1).flipped
    empty = Bench(empty=True)
    assert not empty.element(empty.add_objective(FOCAL_LENGTH_MM, 0.8).index).flipped
    dipping = Bench(empty=True)
    dipping.add_window(20.0, 25.0, 0.17)
    assert not dipping.element(
        dipping.add_objective(FOCAL_LENGTH_MM, 0.8, front_z_mm=60.0).index
    ).flipped
    from_points = Bench(empty=True)
    from_points.add_paraxial_lens(200.0, 0.0)
    from_points.set_finite_object(True)
    added = from_points.add_objective(FOCAL_LENGTH_MM, 0.8, front_z_mm=220.0)
    assert not from_points.element(added.index).flipped


def test_turned_twice_and_undone_it_is_the_same_bench():
    model = OpticalModel(empty=True)
    model.insert_element(
        model.make_objective(AplanaticObjective(FOCAL_LENGTH_MM, 0.8, 1.333), LENS_Z_MM)
    )
    before = copy.deepcopy(model.state)
    model.clear_undo_history()
    model.flip_lens(0)
    turned = copy.deepcopy(model.state)
    assert turned.elements[0].is_objective_to_sample
    assert turned.elements[0].objective == before.elements[0].objective
    model.flip_lens(0)
    assert model.state == before
    model.flip_lens(0)
    model.record_undo_step()
    model.undo()
    assert model.state == before
    model.redo()
    assert model.state == turned


def test_the_settings_can_be_changed_and_it_stays_turned():
    bench = scan_engine_end()
    bench.set_objective(1, numerical_aperture=0.6)
    lens = bench.state().elements[1]
    assert lens.flipped and lens.objective.numerical_aperture == 0.6


def test_the_file_says_it_only_of_a_turned_one():
    for to_sample in (True, False):
        state = scan_engine_end(to_sample=to_sample).state()
        plain = json.loads(json.dumps(project_to_dict(state)))
        saved = next(each for each in plain["elements"] if "objective" in each)
        assert ("flipped" in saved) is to_sample
        assert project_from_dict(plain) == state


def test_agents_turn_it_with_the_lens_tool():
    tools = DesignTools(OpticalModel(empty=True))
    tools.add_objective(FOCAL_LENGTH_MM, 0.8)
    tools.flip_lens(0)
    assert tools.model.state.elements[0].is_objective_to_sample


def test_an_assembly_with_one_in_it_can_be_turned():
    bench = scan_engine_end()
    bench.make_assembly(0, 1, "end")
    lens, objective = bench.state().elements
    bench.flip_assembly(0)
    first, second = bench.state().elements
    assert first.is_objective and not first.flipped
    assert second.z - first.z == pytest.approx(objective.z - lens.z)


def test_it_is_drawn_the_other_way_round():
    objective = AplanaticObjective(FOCAL_LENGTH_MM, 0.8, 1.333, working_distance_mm=2.0)
    lens = make_objective(objective, LENS_Z_MM)
    turned = make_objective(objective, LENS_Z_MM, to_sample=True)
    there, back = objective_shape(lens), objective_shape(turned)
    assert back.front_z - LENS_Z_MM == pytest.approx(LENS_Z_MM - there.front_z)
    assert back.back_z - LENS_Z_MM == pytest.approx(LENS_Z_MM - there.back_z)
    assert back.start_z < LENS_Z_MM < back.end_z == back.front_z
    assert back.front_radius == there.front_radius
    assert objective_side_text(turned) == "light goes to the sample"


def test_the_medium_is_that_of_the_gap_behind_it():
    bench = scan_engine_end()
    (warning,) = immersion_warnings(bench.state())
    assert "the gap after it (it is turned round) holds Air" in warning
    bench.set_gap_medium(1, "Water")
    assert immersion_warnings(bench.state()) == []
    bench.autofocus()
    focus_mm = bench.state().image_z - 220.0
    assert focus_mm > FOCAL_LENGTH_MM * 1.2


def test_off_its_axis_it_takes_the_focus_along_and_cuts_the_beam():
    """A simulated build moves it 0.5 mm sideways, as tolerance analyses do."""
    state = bench_to_sample(0.5, 9.0, "Water")
    moved = perturbed(state, {0: ElementErrors(decentre_y_mm=0.5)})
    (wave,) = trace_wavefronts(moved, moved.fields, 33)
    assert wave.chief.point[1] == pytest.approx(0.5, abs=1e-9)
    assert wave.rms_waves < 1e-6
    kept = circles_overlap(4.5, 4.5, 0.5) / (math.pi * 4.5**2)
    assert light_through(moved) == pytest.approx(kept, abs=0.004)


def test_the_overlays_fill_the_back_aperture_in_front_of_it():
    state = bench_to_sample(0.5, 2.0, "Water", angle_deg=2.0)
    state.source_z -= 30.0
    result = compute_annotations(state)
    stop = result.plane("stop")
    assert (stop.z_mm, stop.radius_mm) == pytest.approx(
        (LENS_Z_MM - FOCAL_LENGTH_MM, FOCAL_LENGTH_MM * 0.5)
    )
    filled = with_stop_filled(state)
    (wave,) = trace_wavefronts(filled, filled.fields, 33)
    # Telecentric at the sample: the chief ray is parallel to the axis, and the cone is the NA
    assert np.hypot(*wave.chief.direction[:2]) < 1e-3
    assert np.hypot(wave.cosine_l, wave.cosine_m).max() == pytest.approx(0.5, rel=0.01)


def test_the_bow_goes_by_its_own_focal_length_and_medium():
    """No objective is assumed any more; nor for an ideal lens that stands in its place."""
    from raycrafter.core.examples import galvo_pair_scan_tube_catalogue

    def engine(lens, medium):
        state = galvo_pair_scan_tube_catalogue()
        lens.z = state.image_z + 2.0
        lens.medium_after = medium
        state.elements.append(lens)
        state.image_z = lens.z + FOCAL_LENGTH_MM * medium_index(medium, WAVELENGTH_NM)
        return sample_scale(state)

    objective = AplanaticObjective(FOCAL_LENGTH_MM, 0.5, 1.333)
    in_water = engine(make_objective(objective, to_sample=True), "Water")
    assert in_water.assumed == "" and in_water.um_per_mm == pytest.approx(1000.0, rel=0.01)
    ideal = engine(make_paraxial_lens(FOCAL_LENGTH_MM), "air")
    assert ideal.assumed == "" and ideal.um_per_mm == pytest.approx(1330.0)


def test_what_it_cannot_do_is_still_refused_in_words():
    bench = scan_engine_end()
    with pytest.raises(ValueError, match="ZMX"):
        bench.save_zmx("/nonexistent/never_written.zmx")
    with pytest.raises(ValueError, match="back aperture"):
        bench.set_stop(1)


def test_light_from_tissue_is_not_looked_for_behind_one_that_faces_the_sample():
    bench = Bench(empty=True)
    bench.set_finite_object(True)
    bench.set_source_medium("WATER")
    bench.add_objective(12.5, 0.8, 1.333)
    bench.set_tissue_phantom("ZINTER_2011_LS100")
    bench.flip_lens(0)
    assert "turn it round" in source_problem(bench.state())


def water_objective_in(medium: str, working_distance_mm: float | None = 3.0) -> OpticalState:
    state = bench_to_sample(
        0.8,
        13.0,
        medium,
        object_index=WATER,
        datasheet={"working_distance_mm": working_distance_mm},
    )
    lens = state.elements[0]
    state.image_z = lens.z + lens.objective.focus_behind_plane_mm(
        medium_index(medium, WAVELENGTH_NM)
    )
    return state


@pytest.mark.parametrize("working_distance_mm", [3.0, 0.5, None])
def test_a_water_objective_in_air_still_focuses_outside_its_housing(working_distance_mm):
    """At WD / n from its front near the axis, and steeper rays nearer, each bent at the flat front
    by Snell's law: the spherical aberration is that of the closed form."""
    state = water_objective_in("air", working_distance_mm)
    (lens,) = state.elements
    objective = lens.objective
    front_z = objective_shape(lens).front_z
    distance_mm = objective.drawn_working_distance_mm
    assert state.image_z - front_z == pytest.approx(distance_mm / WATER, rel=1e-3)
    optic = build_optic(state)
    assert float(np.squeeze(optic.paraxial.f2())) == pytest.approx(FOCAL_LENGTH_MM, rel=1e-6)
    focus = next(plane for plane in targets(state) if plane.kind == REAR_FOCAL)
    assert focus.z_mm == pytest.approx(state.image_z, abs=1e-9)

    (paths,) = trace_fast(state).paths
    turned, front, image = (
        np.stack([paths.z[row], paths.y[row]]) for row in (-3, -2, -1)
    )  # a point more than the surfaces
    assert front[0] == pytest.approx(front_z, abs=1e-9)
    assert np.all(turned[0] < front_z)
    sines = []
    for start, end in ((turned, front), (front, image)):
        step = end - start
        sines.append(step[1] / np.hypot(*step))
    assert sines[1] == pytest.approx(WATER * sines[0], abs=1e-9)
    steep = np.abs(sines[1]) > 0.1  # not the ray on the axis
    sine, height_mm = sines[1][steep], front[1][steep]
    past_front_mm = -height_mm * np.sqrt(1.0 - sine**2) / sine
    expected = distance_mm * np.sqrt((1.0 - sine**2) / (WATER**2 - sine**2))
    assert past_front_mm == pytest.approx(expected, rel=1e-6)


def test_the_wave_of_a_water_objective_in_air_is_the_closed_form():
    """WD sqrt(n^2 - p^2) in water, less WD / n sqrt(1 - p^2) in air, with p the sine in air."""
    state = water_objective_in("air")
    (wave,) = trace_wavefronts(state, state.fields, 33)
    sine = np.hypot(wave.cosine_l, wave.cosine_m)
    form = 3.0 * np.sqrt(WATER**2 - sine**2) - 3.0 / WATER * np.sqrt(1.0 - sine**2)
    difference = np.abs(wave.phase_mm - wave.phase_mm.mean()) - np.abs(form - form.mean())
    assert np.ptp(form) > 5.0 * WAVELENGTH_NM * 1e-6
    assert np.abs(difference).max() < 1e-3 * np.ptp(form)


def test_the_right_medium_bends_nothing_at_the_front():
    state = water_objective_in("Water")
    assert state.image_z == pytest.approx(LENS_Z_MM + WATER * FOCAL_LENGTH_MM, abs=1e-9)
    assert compute_psf(state).strehl == pytest.approx(1.0, abs=1e-6)


@pytest.mark.parametrize("flipped", [True, False])
def test_a_medium_is_drawn_from_the_front_of_the_objective(flipped):
    """Not from its principal plane, which is inside it."""
    state = water_objective_in("Water")
    lens = state.elements[0]
    lens.flipped = flipped
    shape = objective_shape(lens)
    assert gap_outline(state, 0)[0].min() == pytest.approx(shape.end_z)
    state.source_medium = "Water"
    assert gap_outline(state, SOURCE_GAP_INDEX)[0].max() == pytest.approx(shape.start_z)


def test_the_back_aperture_is_drawn():
    lens = water_objective_in("Water").elements[0]
    blades = lens_outline(lens).blades
    assert len(blades) == 2
    for z, y in blades:
        assert z == pytest.approx(objective_shape(lens).back_z)
        assert np.abs(y).min() == pytest.approx(0.8 * FOCAL_LENGTH_MM)


def test_the_back_aperture_snaps_to_where_the_scanned_beams_move_least():
    """The walk there is less than just in front of it and behind it, by RayCrafter's own trace of
    an objective put there; and the plane does not depend on where the objective was."""
    state = galvo_pair_scan_tube_catalogue()
    state.elements.pop()  # an iris, in the way of the image plane below
    (plane,) = least_walk_plane(state)
    lens = make_objective(AplanaticObjective(12.0, 0.8, WATER), plane.z_mm + 12.4, to_sample=True)
    found = snap(lens.z, new_element_anchors(state, lens), targets(state), 1.0)
    assert found is not None
    front_z, anchor, on = found
    assert front_z + back_aperture_behind_mm(lens) == pytest.approx(plane.z_mm, abs=1e-9)
    assert anchor.name == "its F, back aperture"
    assert on.kind == LEAST_WALK

    def walk_mm(z_mm: float) -> float:
        bench = copy.deepcopy(state)
        bench.image_z = z_mm
        middle = bench.rays_per_field // 2
        paths = trace_fast(bench).paths
        middles = np.array([[each.x[-1, middle], each.y[-1, middle]] for each in paths])
        return float(np.hypot(*(middles - middles.mean(axis=0)).T).max())

    at_plane = walk_mm(plane.z_mm)
    assert at_plane == pytest.approx(float(plane.owner.split(", ")[1].split()[0]), abs=0.05)
    assert at_plane < walk_mm(plane.z_mm - 5.0)
    assert at_plane < walk_mm(plane.z_mm + 5.0)

    lens.z = front_z + 7.0
    state.elements.append(lens)
    (again,) = least_walk_plane(state, (len(state.elements) - 1,))
    assert again.z_mm == pytest.approx(plane.z_mm, abs=1e-9)
    assert least_walk_at_objective(state) == [again]


def test_there_is_no_least_beam_walk_without_a_scan():
    assert least_walk_plane(water_objective_in("Water")) == []


def test_only_what_belongs_there_goes_on_the_least_beam_walk():
    plane = KeyPlane(100.0, LEAST_WALK, (0,), LEAST_WALK)
    lens = water_objective_in("Water").elements[0]
    state = galvo_pair_scan_tube_catalogue()
    taken = [each.name for each in new_element_anchors(state, lens) if takes(plane, each)]
    assert taken == ["its F, back aperture"]
    elsewhere = make_objective(
        AplanaticObjective(9.0, 0.8, WATER, pupil_distance_mm=5.0), 50.0, to_sample=True
    )
    (anchor,) = (each for each in new_element_anchors(state, elsewhere) if takes(plane, each))
    assert (anchor.name, anchor.offset_mm) == (BACK_APERTURE_ANCHOR, -5.0)
