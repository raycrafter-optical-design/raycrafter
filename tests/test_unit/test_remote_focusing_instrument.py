"""The remote focusing microscopes (``remote_focusing``) held to the paper two of them follow,
Rupprecht et al., Biomed. Opt. Express 7, 1656 (2016), doi:10.1364/BOE.7.001656 ("the paper"), and
to the rule for a pair of objectives; and as instruments on a bench.

The paper's equations are for an objective of f 10 mm and leave out the index of what is behind it,
so they are checked with ideal lenses in air. Its mirror position D and ours have opposite signs:
its Eq. 3 and 4 are those of a trace if its D is positive away from the lens.
"""

from __future__ import annotations

import math

import pytest

from raycrafter import Bench
from raycrafter.control.tools import DesignTools
from raycrafter.core import light_on_target, polarisation, remote_focus_bench, return_pass
from raycrafter.core import remote_focusing as remote
from raycrafter.core.instruments import KINDS
from raycrafter.core.model import OpticalModel
from raycrafter.core.remote_focus_bench import WATER, LensChoice, RemoteFocusSystem
from raycrafter.core.state import BeamProfile, PlacedMirror, is_beam_splitter_cube

BEAM_MM = remote.BEAM_DIAMETER_MM
PLAY = remote.PLAY_KIND.default_inputs()
SYSTEMS = tuple(remote.SYSTEMS)

# The paper's Section 2: focal lengths (mm) of objective, tube, scan and remote lens, and how far
# the scanners are from the remote lens's focal plane with no telescope
F0, F1, F2, FZ, XZ = 10.0, 200.0, 50.0, 30.0, 45.0


def paper_system(telescope: bool, medium: str = "air") -> RemoteFocusSystem:
    """The paper's system with ideal lenses of its focal lengths."""
    pair = (LensChoice("", 75.0), LensChoice("", 150.0)) if telescope else None
    return RemoteFocusSystem(
        LensChoice("", FZ),
        pair,
        LensChoice("", F2),
        LensChoice("", F1),
        remote_to_scanners_mm=0.0 if telescope else 75.0,
        objective=LensChoice("", F0),
        sample_medium=medium,
    )


def on_bench(kind: str = "remote_focusing", **inputs) -> OpticalModel:
    model = OpticalModel(empty=True)
    model.add_instrument(kind, inputs)
    return model


def sharp_range(inputs: dict) -> tuple[float, float]:
    curve = remote.curve(inputs, lambda: False)
    assert curve is not None and curve.marked is not None
    return curve.marked


# ------------------------------------------------------------------------------ the paper


@pytest.mark.parametrize("mirror_mm", [-2.0, -1.0, 1.0, 2.0])
def test_with_a_telescope_the_focus_moves_as_eq_2_says(mirror_mm):
    expected_um = 2000.0 * (F0 * F2 * 2.0 / (F1 * FZ)) ** 2 * mirror_mm  # 55.6 um per mm
    shift_um = remote.focus_shift_um(paper_system(True), mirror_mm, 3.0)
    assert shift_um == pytest.approx(expected_um, rel=0.015)


@pytest.mark.parametrize("mirror_mm", [-3.0, -1.0, 1.0, 3.0])
def test_without_one_it_moves_as_eq_3_and_the_beam_widens_as_eq_4(mirror_mm):
    paper_d = -mirror_mm
    expected_um = -2000.0 * (F0 * F2 / F1) ** 2 / (FZ**2 - 2.0 * paper_d * XZ) * paper_d
    system = paper_system(False)
    assert remote.focus_shift_um(system, mirror_mm, 3.0) == pytest.approx(expected_um, rel=0.03)
    widening = remote.measure(system, mirror_mm, 3.0)[0].numerical_aperture
    widening /= remote.measure(system, 0.0, 3.0)[0].numerical_aperture
    magnification = F1 / F2
    eq_4 = magnification - 2.0 * paper_d * (F0 * F2 / F1 + F1 * XZ / F2) / FZ**2
    assert widening == pytest.approx(eq_4 / magnification, abs=0.006)


def test_with_a_telescope_the_na_stays_as_eq_5():
    system = paper_system(True)
    at_rest, moved = (remote.measure(system, d, 3.0)[0].numerical_aperture for d in (0.0, 2.0))
    assert moved == pytest.approx(at_rest, rel=0.012)  # Eq. 5: by 1.1 %


def test_in_water_the_focus_moves_further_by_its_index():
    """What the paper's equations leave out."""
    air, water = (
        remote.focus_shift_um(paper_system(True, each), 1.0, 3.0) for each in ("air", WATER)
    )
    assert water / air == pytest.approx(1.33, abs=0.01)


def test_the_system_with_a_telescope_moves_its_focus_as_they_measured():
    """56 um per mm, measured; the objective here has n f^2 = 107 mm^2, not their formulas' 100."""
    per_mm = 0.5 * (
        remote.focus_shift_um(remote.SYSTEMS["rupprecht_2"], 1.0, BEAM_MM)
        - remote.focus_shift_um(remote.SYSTEMS["rupprecht_2"], -1.0, BEAM_MM)
    )
    assert per_mm == pytest.approx(56.0, rel=0.08)


@pytest.mark.parametrize("system", ["rupprecht_1", "rupprecht_2"])
def test_the_two_photon_spot_at_rest_is_as_long_as_theirs(system):
    focus = remote.measure(remote.SYSTEMS[system], 0.0, BEAM_MM)[0]
    assert focus.two_photon_length_um == pytest.approx(2.6, abs=0.1)
    assert focus.strehl > 0.95


def test_without_a_telescope_the_spot_stays_under_7_um_over_the_range_they_found():
    """About 150 um, for about 18 mm of the mirror."""
    system = remote.SYSTEMS["rupprecht_1"]
    short = [
        mirror_mm
        for mirror_mm in range(-6, 21)
        if remote.measure(system, float(mirror_mm), BEAM_MM)[0].two_photon_length_um <= 7.0
    ]
    assert short == list(range(short[0], short[-1] + 1))  # one stretch
    assert short[-1] - short[0] == pytest.approx(18, abs=2)
    ends = [remote.focus_shift_um(system, float(end), BEAM_MM) for end in (short[0], short[-1])]
    assert ends[1] - ends[0] == pytest.approx(150.0, abs=20.0)


# ------------------------------------------------------------------------------- the rule


def test_a_matched_pair_keeps_the_focus_sharp_and_an_unmatched_one_does_not():
    for shift_mm in (-0.2, 0.2):
        strehl = {}
        for name in ("matched_pair", "same_objective"):
            system = remote.SYSTEMS[name]
            mirror_mm = remote_focus_bench.mirror_for_shift_mm(system, shift_mm)
            strehl[name] = remote.measure(system, mirror_mm, BEAM_MM)[0].strehl
        assert strehl["matched_pair"] > 0.93 and strehl["same_objective"] < 0.65


@pytest.mark.parametrize("shift_mm", [-0.3, -0.15, 0.15, 0.3])
def test_with_a_perfect_relay_the_pair_holds_to_300_um(shift_mm):
    system = remote.system_of(PLAY)
    assert system.rule_ratio == pytest.approx(1.0, abs=1e-6)
    mirror_mm = remote_focus_bench.mirror_for_shift_mm(system, shift_mm)
    assert remote.measure(system, mirror_mm, BEAM_MM)[0].strehl > 0.95


def test_the_sharp_range_shrinks_as_the_magnification_goes_wrong():
    widths = []
    for magnification in (0.95, 0.9, 0.8):
        low, high = sharp_range({**PLAY, "magnification": magnification})
        widths.append(high - low)
    assert widths[0] > 1.8 * widths[1] > 1.8 * 1.5 * widths[2]


def test_the_mirror_in_air_wants_a_longer_lens():
    """The rule for a perfect lens: f_r = n f_s / (M n_m)."""
    in_air = {**PLAY, "remote_lens": "perfect", "mirror_medium": "air"}
    assert remote.verdict({**in_air, "remote_focal_length_mm": 11.94}).is_good
    said = remote.verdict({**in_air, "remote_focal_length_mm": 9.0})
    assert not said.is_good and "25% less" in said.text and "f 11.9 mm" in said.text
    said = remote.verdict({**in_air, "remote_focal_length_mm": 9.0, "magnification": 1.5})
    assert "more than" in said.text


def test_the_curve_can_be_stopped_and_has_its_range_in_words():
    inputs = {**remote.KIND.default_inputs(), "system": "same_objective"}
    assert remote.curve(inputs, lambda: True) is None
    curve = remote.curve(inputs, lambda: False)
    low, high = curve.marked
    assert low < 0.0 < high and f"{high - low:.0f} \u00b5m" in curve.text
    assert max(curve.y) <= 1.0 + 1e-9


# --------------------------------------------------------------------------- on the bench


@pytest.mark.parametrize("system", SYSTEMS)
def test_each_is_a_whole_microscope(system):
    model = on_bench(system=system)
    state = model.state
    cubes = [each for each in state.elements if is_beam_splitter_cube(each)]
    scanners = [
        each for each in state.elements if isinstance(each, PlacedMirror) and each.scan is not None
    ]
    assert len(cubes) == 2 and len(scanners) == 2  # the cube is met twice
    assert state.beam_profile == BeamProfile.GAUSSIAN
    assert return_pass.difference(state) is None
    assert not any(element.is_stop for element in state.elements)
    assert state.elements[-1].medium_after.lower() == "water"


@pytest.mark.parametrize("system", SYSTEMS)
def test_the_light_left_is_what_the_cube_and_plate_give(system):
    """95 % of the right polarisation through the cube, 99.5 % off it on the way back."""
    model = on_bench(system=system, scan_um=0.0)
    left = polarisation.share_at(model.state, remote.WAVELENGTH_NM, None)
    assert left == pytest.approx(0.95 * 0.995, abs=1e-4)
    shown = {each.name: each.value for each in remote.results(model.state.instruments[1].inputs)}
    on_target = light_on_target.compute_light_on_target(model.state).share
    assert shown["light"] == pytest.approx(on_target, abs=0.004)


@pytest.mark.parametrize("kind", ["remote_focusing", "remote_focusing_play"])
def test_the_image_plane_follows_the_focus_as_the_mirror_moves(kind):
    model = on_bench(kind)
    model.record_undo_step()
    at_rest_mm = model.state.image_z - model.state.elements[-1].back_z
    model.set_instrument_inputs(0, {"mirror_mm": 0.05})
    model.record_undo_step()
    moved_mm = model.state.image_z - model.state.elements[-1].back_z
    (instrument,) = model.state.instruments.values()
    shown = {each.name: each.value for each in remote.results(instrument.inputs)}
    assert 1000.0 * (moved_mm - at_rest_mm) == pytest.approx(shown["focus_shift_um"], abs=1e-3)
    assert shown["focus_shift_um"] > 1.0  # deeper as the mirror comes nearer its lens
    assert return_pass.difference(model.state) is None
    assert model.undo()
    assert model.state.image_z - model.state.elements[-1].back_z == pytest.approx(at_rest_mm)


def test_a_name_and_a_coating_are_kept_on_both_passes_as_it_is_rebuilt():
    model = on_bench(system="rupprecht_2")
    places = return_pass.layout(model.state)
    index = places.first + 2
    model.set_label(index, "My lens")
    twin = places.twin(index)
    assert model.state.elements[twin].label == "My lens"
    model.set_instrument_inputs(0, {"mirror_mm": 0.5})
    assert [model.state.elements[each].label for each in (index, twin)] == ["My lens"] * 2


def test_another_system_takes_the_place_of_the_one_there():
    model = on_bench(system="rupprecht_1")
    model.set_instrument_inputs(0, {"system": "matched_pair", "mirror_mm": 0.0})
    fresh = on_bench(system="matched_pair", mirror_mm=0.0)
    names = [[each.name for each in one.state.elements] for one in (model, fresh)]
    assert names[0] == names[1]
    assert return_pass.difference(model.state) is None


def test_it_is_edited_only_through_its_inputs_until_it_is_detached():
    model = on_bench()
    before = [element.z for element in model.state.elements]
    with pytest.raises(ValueError, match="instrument"):
        model.delete_element(3)
    with pytest.raises(ValueError, match="detach it first"):
        model.release_return_pass()
    model.detach_instrument(0)
    assert not model.state.instruments and len(model.state.return_passes) == 1
    assert return_pass.difference(model.state) is None
    model.move_element(3, before[3] + 1.0)  # now a return pass of the user's own
    assert return_pass.difference(model.state) is None


def test_only_one_can_be_on_a_bench_and_it_leaves_whole():
    model = on_bench()
    with pytest.raises(ValueError, match="already has light sent back"):
        model.add_instrument("remote_focusing_play")
    model.remove_instrument(0)
    assert not model.state.elements and not model.state.return_passes
    model.add_instrument("remote_focusing_play")
    assert return_pass.owner(model.state) in model.state.instruments


def test_it_is_the_same_from_a_file(tmp_path):
    model = on_bench(system="matched_pair", mirror_mm=0.04)
    path = tmp_path / "pair.raycrafter"
    model.save_project(path)
    reopened = OpticalModel(empty=True)
    reopened.load_project(path)
    assert reopened.state.instruments == model.state.instruments
    reopened.set_instrument_inputs(0, {"mirror_mm": 0.0})
    assert return_pass.difference(reopened.state) is None


def test_inputs_that_make_no_microscope_are_refused_and_leave_the_bench_alone():
    model = on_bench(system="rupprecht_2")
    before = model.state
    with pytest.raises(ValueError):
        model.set_instrument_inputs(0, {"mirror_mm": 50.0})  # inside the remote lens
    assert model.state.instruments == before.instruments


# ----------------------------------------------------------------- the list, scripts, agents


@pytest.mark.parametrize("system", SYSTEMS)
def test_the_mirror_can_go_to_both_ends_of_its_slider(system):
    """With no telescope the slider ends where the mirror all but touches the lens."""
    inputs = {**remote.KIND.default_inputs(), "system": system}
    for end_mm in remote.slider_limits(inputs)["mirror_mm"]:
        shown_mm = round(end_mm, remote.MIRROR_INPUT.decimals)
        assert remote.KIND.build({**inputs, "mirror_mm": shown_mm})


def test_every_preset_can_be_built_and_says_where_it_comes_from():
    for preset in remote.PRESETS:
        kind = KINDS[preset.kind]
        assert kind.build({**kind.default_inputs(), **preset.inputs})
        assert preset.publication.url.startswith("https://doi.org/")


def test_each_system_links_its_own_comparison_with_zemax():
    """The system without the telescope has none, and says that the page is of another one."""
    said = {preset.title: preset.publication for preset in remote.PRESETS}
    for system, page in (
        (remote.RUPPRECHT_2, "rupprecht_2x"),
        (remote.SAME_OBJECTIVE, "same_objective"),
        (remote.MATCHED_PAIR, "matched_pair"),
    ):
        publication = said[remote.SYSTEM_TITLES[system]]
        assert publication.validation == f"from_raycrafter/remote_focusing_{page}"
        assert publication.validation_text.startswith("This system, traced in Zemax")
    simplest = said[remote.SYSTEM_TITLES[remote.RUPPRECHT_1]]
    assert simplest.validation_text.startswith("Not this system itself")


def test_agents_are_given_the_list_and_what_is_said_of_the_result():
    tools = DesignTools(OpticalModel(empty=True))
    kinds = {each["kind"]: each for each in tools.list_instrument_kinds()["kinds"]}
    presets = kinds["remote_focusing"]["presets"]
    assert [each["title"] for each in presets] == [each.title for each in remote.PRESETS]
    chosen = presets[3]
    placed = tools.add_instrument(chosen["kind"], chosen["inputs"])["instruments"][0]
    assert placed["verdict"].startswith("The rule is met")
    assert placed["results"]["strehl"] > 0.99


def test_a_focus_that_is_not_sharp_has_no_length_in_a_script():
    bench = Bench(empty=True)
    placed = bench.add_instrument("remote_focusing_play", mirror_medium="air")
    assert placed.results["two_photon_length_um"] is None
    inputs = bench.instrument(0).inputs
    assert math.isnan(
        remote.measure(remote.system_of(inputs), 0.0, BEAM_MM)[0].two_photon_length_um
    )
