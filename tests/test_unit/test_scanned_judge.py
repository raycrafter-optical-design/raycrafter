"""The one judge of a scanned design (``core.scanned_judge``, #627)."""

import copy
import math
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from raycrafter.core import focusing, scanners
from raycrafter.core.back_aperture import back_aperture_index
from raycrafter.core.examples import (
    galvo_pair_scan_tube_catalogue,
    parabolic_scan_engine_catalogue,
    relay_4f_galvos_catalogue,
    two_photon_cousa,
)
from raycrafter.core.field_sweep import PlaneFootprint, trace_to_surface
from raycrafter.core.model import OpticalModel
from raycrafter.core.placement import make_lens
from raycrafter.core.scan_map import compute_scan_map
from raycrafter.core.scanned_judge import (
    BeamWalk,
    _walk_on,
    _width_mm,
    beam_walks,
    judge_scan,
    objective_index,
    places_of_scan,
    scanner_rooms,
    why_light_is_lost,
)
from raycrafter.core.state import BeamProfile, MirrorShape, PlacedLens, PlacedMirror
from raycrafter.core.wavefront import SWEEP_PUPIL_SAMPLES, trace_wavefronts
from raycrafter.core.wavefront_results import judge_waves
from raycrafter.lenscatalog.vendors import load_catalog

from .test_field_names import without_second_scanner


def scan_mirrors(state):
    return [
        number
        for number, each in enumerate(state.elements)
        if isinstance(each, PlacedMirror) and each.scan is not None
    ]


@pytest.mark.parametrize("ignores", [True, False])
@pytest.mark.parametrize("bench", [relay_4f_galvos_catalogue, two_photon_cousa])
def test_the_strehl_ratio_is_that_of_the_map(bench, ignores):
    """Of light that leaves parallel, whose bow in mm is not a number, and of an image."""
    state = bench()
    state.ignore_field_curvature = ignores
    judged, shown = judge_scan(state), compute_scan_map(state)
    known = np.nan_to_num(shown.strehl)
    assert judged.worst_strehl == pytest.approx(known.min(), abs=1e-6)
    assert np.sort(judged.strehl) == pytest.approx(np.sort(known.ravel()), abs=1e-6)
    assert judged.worst_rms_waves == pytest.approx(np.nanmax(shown.rms_waves), abs=1e-6)
    assert judged.sheet.bow_mm == pytest.approx(shown.sheet.bow_mm, nan_ok=True)
    assert judged.sheet.at_sample_um == pytest.approx(shown.sheet.at_sample_um, nan_ok=True)
    assert judged.light_through == judged.through.min()


def test_the_middle_of_the_scan_has_every_scanner_at_rest_and_one_scanner_gives_a_line():
    state = two_photon_cousa()
    lights = places_of_scan(state, 3)
    assert len(lights) == 9 and not any(lights[4].scan_angles_deg)
    line = places_of_scan(without_second_scanner(state), 5)
    assert len(line) == 5 and not any(line[2].scan_angles_deg)
    with pytest.raises(ValueError, match="No mirror on the bench scans"):
        places_of_scan(OpticalModel(empty=True).state)
    for points in (1, 4):
        with pytest.raises(ValueError, match="odd number"):
            places_of_scan(state, points)


def test_every_scanner_that_turns_is_turned():
    """A fast one that is set to 0 does not hide the other, and a third one joins in."""
    state = relay_4f_galvos_catalogue()
    first, second = scan_mirrors(state)
    still = state.elements[first]
    still.scan = replace(still.scan, max_angle_deg=0.0)
    lights = places_of_scan(state)
    largest = state.elements[second].scan.max_angle_deg
    assert [light.scan_angles_deg[1] for light in lights] == pytest.approx(
        np.linspace(-largest, largest, 5)
    )
    state = relay_4f_galvos_catalogue()
    third = copy.deepcopy(state.elements[first])
    third.z -= 30.0
    third.id = "third"
    state.elements.insert(first, third)
    light = replace(state.selected_field, scan_angles_deg=(1.0, 2.0, 3.0))
    state.fields, state.selected_field_index = [light], 0
    lights = places_of_scan(state, 5)
    assert len(lights) == 5 * 5 * 3
    assert lights[len(lights) // 2].scan_angles_deg == (0.0, 0.0, 0.0)


def test_with_no_lens_between_two_mirrors_the_beam_walks_by_distance_times_tangent():
    state = galvo_pair_scan_tube_catalogue()
    first, second = scan_mirrors(state)
    lights = places_of_scan(state)
    walk = beam_walks(state, lights, len(lights) // 2)[0]
    assert walk.element_index == second
    apart_mm = state.elements[second].z - state.elements[first].z
    angle = math.radians(state.elements[first].scan.max_angle_deg)
    assert walk.walk_mm == pytest.approx(apart_mm * math.tan(angle), rel=0.02)


@pytest.mark.parametrize("profile", list(BeamProfile))
def test_the_width_is_the_beams_own_whatever_its_profile(profile):
    """A Gaussian beam's rays start from 1.5 times its 1/e^2 radius, which is not its width."""
    state = relay_4f_galvos_catalogue()
    state.beam_profile = profile
    lights = places_of_scan(state)
    middle = len(lights) // 2
    second = scan_mirrors(state)[1]
    # The relay makes the beam twice as wide
    print_there = trace_to_surface(state, second, [lights[middle]])[0][0]
    width = _width_mm(print_there, np.array([0.0, 1.0]))
    assert width == pytest.approx(2.0 * state.selected_field.diameter_mm, rel=0.05)


def seen(x, y, rays=4000):
    """An even beam 4 mm by 2 mm about a point."""
    turn, out = np.arange(rays) * 2.399963, np.sqrt((np.arange(rays) + 0.5) / rays)
    over = (x + 2.0 * out * np.cos(turn), y + out * np.sin(turn))
    return PlaneFootprint(*over, np.empty(0), np.empty(0), (x, y), 1.0, np.ones(rays))


def test_the_share_goes_by_the_width_of_the_beam_the_way_it_walks():
    along, across = (_walk_on(3, "M", [seen(0, 0), seen(*to)], 0) for to in ((1, 0), (0, 1)))
    assert along.walk_mm == across.walk_mm == pytest.approx(1.0)
    assert (along.share, across.share) == pytest.approx((0.25, 0.5), rel=1e-2)
    assert _walk_on(3, "M", [seen(0, 0), seen(0, 0)], 0) == BeamWalk(3, "M", 0.0, 0.0)
    # The furthest counts, wherever it is in the list
    assert _walk_on(3, "M", [seen(0, 0), seen(2, 0), seen(1, 0)], 0).walk_mm == pytest.approx(2.0)


def test_what_is_not_known_is_never_called_still():
    lost = _walk_on(3, "M", [seen(0, 0), seen(math.nan, 0)], 0)
    assert math.isnan(lost.walk_mm) and math.isnan(lost.share)
    few = _walk_on(3, "M", [seen(0, 0, rays=3), seen(1, 0)], 0)
    assert few.walk_mm == pytest.approx(1.0) and math.isnan(few.share)


def test_a_walk_that_is_not_known_is_the_worst():
    judged = judge_scan(two_photon_cousa(), 3)
    known, lost = BeamWalk(1, "a", 1.0, 0.3), BeamWalk(2, "b", math.nan, math.nan)
    assert replace(judged, walks=(known, lost)).worst_walk is lost
    assert replace(judged, walks=()).worst_walk is None


def test_the_objective_is_looked_at_last():
    state = two_photon_cousa()
    judged = judge_scan(state, 3)
    assert objective_index(state) is not None
    assert judged.walks[-1].element_index == objective_index(state)
    assert [each.element_index for each in judged.walks[:-1]] == scan_mirrors(state)[1:]


def test_a_scan_lens_is_no_objective_even_if_it_is_marked():
    state = parabolic_scan_engine_catalogue()
    assert any(each.is_back_aperture for each in state.elements)
    assert objective_index(state) is None
    # An open aperture behind a relay stands for one
    relay = relay_4f_galvos_catalogue()
    marked = back_aperture_index(relay)
    assert marked is not None and objective_index(relay) == marked


def test_the_room_of_a_scanner_is_to_the_nearest_part_either_way():
    state = relay_4f_galvos_catalogue()
    first, second = scan_mirrors(state)
    rooms = {each.element_index: each.free_mm for each in scanner_rooms(state)}
    lenses = [each for each in state.elements if isinstance(each, PlacedLens)]
    before = [each for each in lenses if each.z < state.elements[second].z]
    assert rooms[first] == pytest.approx(before[0].z - state.elements[first].z)
    assert rooms[second] == pytest.approx(state.elements[second].z - before[-1].back_z)
    assert judge_scan(state, 3).least_room_mm == min(rooms.values())


def test_a_mirror_takes_room_but_not_the_other_of_a_pair():
    state = parabolic_scan_engine_catalogue()
    assert all(math.isfinite(each.free_mm) for each in scanner_rooms(state))
    pair = galvo_pair_scan_tube_catalogue()
    first, second = scan_mirrors(pair)
    apart_mm = pair.elements[second].z - pair.elements[first].z
    assert min(each.free_mm for each in scanner_rooms(pair)) > apart_mm
    for number in (first, second):  # two single ones are in each other's way
        pair.elements[number].assembly_id = None
    assert scanner_rooms(pair)[0].free_mm == pytest.approx(apart_mm)


def test_light_cut_at_the_edge_of_the_scan_counts():
    state = relay_4f_galvos_catalogue()
    whole = judge_scan(state, 3)
    mirror = state.elements[scan_mirrors(state)[0]]
    mirror.scan = replace(mirror.scan, part=None, max_angle_deg=2.5 * mirror.scan.max_angle_deg)
    wide = judge_scan(state, 3)
    assert wide.light_through < whole.light_through


def test_what_the_first_scanners_face_cuts_off_is_lost():
    state = relay_4f_galvos_catalogue()
    state.beam_profile = BeamProfile.UNIFORM
    state.fields = [replace(light, diameter_mm=20.0) for light in state.fields]
    judged = judge_scan(state, 3)
    faces = [scanners.launched_power_share(state, light) for light in places_of_scan(state, 3)]
    assert max(faces) < 0.3
    assert judged.light_through <= min(faces)


def test_a_bound_on_the_strehl_ratio_is_not_taken_for_one():
    """A singlet at 5 degrees: what is known of its edge is a bound of 0.38, and the ratio is 0.02."""
    state = relay_4f_galvos_catalogue()
    mirror = state.elements[scan_mirrors(state)[0]]
    mirror.scan = replace(mirror.scan, part=None, max_angle_deg=5.0)
    mirror.shape, mirror.width_mm, mirror.length_mm = MirrorShape.RECTANGLE, 60.0, 90.0
    lens = make_lens(load_catalog().find("LA1255-A", "Thorlabs"), mirror.z + 40.0)
    lens.flipped = True
    state.elements = [mirror, lens]
    state.fields = [replace(state.fields[0], scan_angles_deg=(0.0,), diameter_mm=5.0)]
    state.selected_field_index = 0
    state.ignore_field_curvature = True
    state.image_z = lens.back_z + 30.0
    state.image_z = focusing.autofocus(state)
    lights = places_of_scan(state)
    shown = judge_waves(state, lights, trace_wavefronts(state, lights, SWEEP_PUPIL_SAMPLES), [2])
    assert np.isnan(shown.strehl).any() and np.nanmax(shown.strehl_bound) > 0.3
    judged = judge_scan(state)
    assert judged.worst_strehl == 0.0
    assert judged.worst_rms_waves > 0.2


def test_light_aimed_at_the_stop_is_refused():
    state = relay_4f_galvos_catalogue()
    state.elements[back_aperture_index(state)].is_stop = True
    state.fields_fill_stop = True
    with pytest.raises(ValueError, match="aimed at the stop"):
        judge_scan(state)


def test_the_evaluation_plane_is_followed():
    state = two_photon_cousa()
    at_image = judge_scan(state, 3)
    state.evaluation_plane_separate = True
    state.evaluation_z = state.elements[objective_index(state)].z - 5.0
    shown = compute_scan_map(state, 3)
    judged = judge_scan(state, 3)
    assert judged.worst_strehl == pytest.approx(np.nan_to_num(shown.strehl).min(), abs=1e-6)
    assert judged.worst_strehl != pytest.approx(at_image.worst_strehl, abs=0.01)
    assert judged.walks == at_image.walks and judged.length_mm == at_image.length_mm
    first_z = min(each.z for each in state.elements)
    assert judged.length_mm == pytest.approx(state.image_z - first_z)


def test_why_light_is_lost():
    fine = SimpleNamespace(light_through=1.0, warnings=[], smallest_air_mm=0.95)
    assert why_light_is_lost(fine, 1.0) == ""
    for changed, why in (
        ({"light_through": 0.99}, "lost at a rim"),
        ({"warnings": ["x"]}, "outside a clear aperture"),
        ({"smallest_air_mm": 0.8}, "too close"),
    ):
        assert why in why_light_is_lost(SimpleNamespace(**{**vars(fine), **changed}), 1.0)
