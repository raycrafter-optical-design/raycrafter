"""Polarisation along the central ray (#592): closed formulas, warnings, files, tools and what stays
as it was. The comparison with a calculation in space is ``test_polarisation_in_space``."""

from __future__ import annotations

import json
import math

import numpy as np
import pytest

from raycrafter import Bench
from raycrafter.core import project_file
from raycrafter.core.beam_splitter_cube import shares_from_extinction
from raycrafter.core.design_fingerprint import design_fingerprint
from raycrafter.core.history import UndoHistory
from raycrafter.core.plot_geometry import percent_text
from raycrafter.core.polarisation import (
    SHARE_NAME,
    compute_polarisation,
    is_followed,
    leaving_text,
    share_percent,
    share_spectrum,
    share_words,
)
from raycrafter.core.state import state_from_dict, state_to_dict
from raycrafter.core.transmission import compute_transmission_spectrum, objective_to_leave_out
from raycrafter.core.zmx_left_out import left_out_of_zmx

PERFECT = {"p_transmitted": 1.0, "s_turned": 1.0}
HALF, QUARTER, POLARISER = "half_wave_plate", "quarter_wave_plate", "linear_polariser"
WAVELENGTH_NM = 633.0


def double_pass(axis_deg: float = 45.0, source_deg: float = 90.0, **cube) -> Bench:
    """The case of the issue: linear light, a polarising cube straight on, a quarter-wave plate, a
    lens, a mirror, back through both, and out of the cube's side to another lens."""
    bench = Bench(empty=True)
    bench.set_field(0, wavelength_nm=WAVELENGTH_NM, diameter_mm=5.0)
    bench.set_source_polarisation("linear", source_deg)
    bench.add_beam_splitter_cube(front_z_mm=50.0, **{**PERFECT, **cube})
    bench.add_polarisation_plate(QUARTER, axis_deg=axis_deg)
    bench.add_lens("AC254-100-A")
    mirror = bench.add_mirror(incidence_deg=0.0, diameter_mm=25.4)
    bench.send_light_back(mirror.index, 0)
    bench.add_lens("AC254-050-A")
    return bench


def one_pass(*parts: tuple[str, float], source: tuple = ("linear", 90.0)) -> Bench:
    """Plates one behind another: each a kind and an axis; polarisers as good as perfect."""
    bench = Bench(empty=True)
    bench.set_field(0, wavelength_nm=WAVELENGTH_NM)
    bench.set_source_polarisation(*source)
    for kind, axis_deg in parts:
        bench.add_polarisation_plate(kind, axis_deg=axis_deg, extinction_ratio=1e12)
    return bench


def share(bench: Bench) -> float:
    return bench.polarisation()[0].share


# --------------------------------------------------------------------------- closed formulas


@pytest.mark.parametrize("axis_deg", [0.0, 10.0, 22.5, 45.0, 60.0, 90.0, 137.0])
def test_a_quarter_wave_plate_sends_sin_squared_out_of_the_side(axis_deg: float) -> None:
    result = double_pass(axis_deg).polarisation()[0]
    expected = math.sin(math.radians(2.0 * axis_deg)) ** 2
    assert result.share == pytest.approx(expected, abs=1e-12)
    last_cube = [step for step in result.steps if step.leaves is not None][-1]
    assert last_cube.leaves == pytest.approx(1.0 - expected, abs=1e-12)  # back to the source
    assert last_cube.leaves_to == "straight on" and last_cube.is_return


@pytest.mark.parametrize("wavelength_nm", [400.0, 532.0, 633.0, 800.0, 1266.0])
def test_another_retardance_sends_sin_squared_of_it_out_of_the_side(wavelength_nm: float) -> None:
    """At 45 degrees, twice through a plate of retardance Gamma: sin^2(Gamma)."""
    bench = double_pass(45.0)
    bench.set_field(0, wavelength_nm=wavelength_nm)
    gamma = 0.5 * math.pi * WAVELENGTH_NM / wavelength_nm
    assert share(bench) == pytest.approx(math.sin(gamma) ** 2, abs=1e-12)


@pytest.mark.parametrize("axis_deg", [0.0, 15.0, 22.5, 45.0, 100.0])
def test_a_half_wave_plate_turns_linear_light_by_twice_the_angle(axis_deg: float) -> None:
    final = one_pass((HALF, axis_deg)).polarisation()[0].final
    assert final.axis_ratio == pytest.approx(0.0, abs=1e-12)
    assert final.angle_deg is not None
    off_deg = (final.angle_deg - (2.0 * axis_deg - 90.0) + 90.0) % 180.0 - 90.0
    assert off_deg == pytest.approx(0.0, abs=1e-9)


@pytest.mark.parametrize("angle_deg", [0.0, 20.0, 45.0, 90.0])
def test_malus_and_crossed_polarisers(angle_deg: float) -> None:
    result = share(one_pass((POLARISER, 90.0), (POLARISER, 90.0 - angle_deg)))
    assert result == pytest.approx(math.cos(math.radians(angle_deg)) ** 2, abs=1e-6)


def test_unpolarised_light_is_halved_by_a_polariser_and_by_a_polarising_cube() -> None:
    bench = one_pass((POLARISER, 30.0), source=("unpolarised",))
    assert share(bench) == pytest.approx(0.5, abs=1e-12)
    assert bench.polarisation()[0].final.text == "linear, 30 deg"
    cube = Bench(empty=True)
    cube.add_beam_splitter_cube(**PERFECT)
    step = cube.polarisation()[0].steps[0]
    assert (step.share, step.leaves) == pytest.approx((0.5, 0.5))
    assert (step.state.text, step.leaves_state.text) == ("linear, 90 deg", "linear, 0 deg")


def test_a_polariser_across_the_light_passes_one_over_its_extinction_ratio() -> None:
    bench = Bench(empty=True)
    bench.set_source_polarisation("linear", 0.0)
    bench.add_polarisation_plate(POLARISER, axis_deg=90.0, extinction_ratio=200.0)
    step = bench.polarisation()[0].steps[0]
    assert step.share == pytest.approx(1.0 / 200.0)
    assert step.absorbed == pytest.approx(1.0 - 1.0 / 200.0)


def test_the_slow_axis_lags_so_the_hand_is_right() -> None:
    """Light along 90 deg, fast axis along 45: the field along 45 runs ahead of the one along 135, so
    it turns from 45 towards 135: anticlockwise for an eye the light comes to (x right, y up)."""
    turned = one_pass((QUARTER, 45.0)).polarisation()[0].final
    # E along 45: cos(wt); along 135: cos(wt - 90) = sin(wt). From 45 to 135 is anticlockwise.
    assert turned.text == "circular, left-handed"
    other = one_pass((QUARTER, 135.0)).polarisation()[0].final
    assert other.text == "circular, right-handed"


@pytest.mark.parametrize("hand", ["right", "left"])
def test_a_mirror_turns_the_hand_of_circular_light(hand: str) -> None:
    bench = Bench(empty=True)
    bench.set_source_polarisation(f"{hand}_circular")
    bench.add_mirror(incidence_deg=0.0)
    other = {"right": "left", "left": "right"}[hand]
    assert bench.polarisation()[0].source.text == f"circular, {hand}-handed"
    assert bench.polarisation()[0].final.text == f"circular, {other}-handed"


def test_a_split_shares_the_light_whatever_its_polarisation() -> None:
    for source in (("unpolarised",), ("linear", 35.0), ("right_circular",)):
        bench = Bench(empty=True)
        bench.set_source_polarisation(*source)
        bench.add_beam_splitter_cube(turned_share=0.3)
        step = bench.polarisation()[0].steps[0]
        assert (step.share, step.leaves) == pytest.approx((0.7, 0.3))
        assert step.state.text == bench.polarisation()[0].source.text


def test_the_extinction_ratios_of_a_cube_give_its_shares() -> None:
    p_transmitted, s_turned = shares_from_extinction(1000.0, 20.0)
    assert p_transmitted / (1.0 - s_turned) == pytest.approx(1000.0)
    assert s_turned / (1.0 - p_transmitted) == pytest.approx(20.0)
    cube = Bench(empty=True).add_beam_splitter_cube(extinction_straight=1000, extinction_turned=20)
    assert cube.beam_splitter_cube["kind"] == "polarising"
    assert cube.beam_splitter_cube["p_transmitted"] == pytest.approx(p_transmitted)


def test_an_isolator_lets_nothing_back_but_at_other_wavelengths() -> None:
    """A polariser, a quarter-wave plate at 45 degrees to it and a mirror: what comes back is
    crossed. At another wavelength cos^2 of the retardance gets through again."""
    bench = one_pass((POLARISER, 90.0), (QUARTER, 45.0), source=("unpolarised",))
    mirror = bench.add_mirror(incidence_deg=0.0)
    bench.send_light_back(mirror.index, 0)
    assert share(bench) == pytest.approx(0.0, abs=1e-9)
    bench.set_field(0, wavelength_nm=500.0)
    retardance = 0.5 * math.pi * WAVELENGTH_NM / 500.0
    assert share(bench) == pytest.approx(0.5 * math.cos(retardance) ** 2, abs=1e-9)


@pytest.mark.parametrize("axis_deg", [0.0, 10.0, 22.5, 45.0])
def test_a_half_wave_plate_and_a_polarising_cube_are_an_attenuator(axis_deg: float) -> None:
    bench = one_pass((HALF, axis_deg))
    bench.add_beam_splitter_cube(p_transmitted=0.95, s_turned=0.995)
    along_p = math.cos(math.radians(2.0 * axis_deg)) ** 2
    result = bench.polarisation()[0]
    assert result.share == pytest.approx(0.95 * along_p + 0.005 * (1.0 - along_p), abs=1e-12)
    assert result.share_range == pytest.approx((result.share, result.share), abs=1e-12)


def test_a_third_polariser_between_crossed_ones_lets_a_quarter_through() -> None:
    crossed = one_pass((POLARISER, 0.0), (POLARISER, 90.0), source=("linear", 0.0))
    assert share(crossed) == pytest.approx(0.0, abs=1e-9)
    third = one_pass((POLARISER, 0.0), (POLARISER, 45.0), (POLARISER, 90.0), source=("linear", 0.0))
    assert share(third) == pytest.approx(0.25, abs=1e-6)


# --------------------------------------------------------------------- phases nobody knows


def coherent_share(phase: float) -> float:
    """What a cube (95 %, 99.5 %) turns out, on the way back, of light at 45 degrees that went twice
    through a quarter-wave plate at 22.5 degrees, if its coating delayed s by ``phase`` going in."""
    p_field, s_field = math.sqrt(0.95 / 2.0), math.sqrt(0.005 / 2.0) * np.exp(1j * phase)
    # Twice a quarter-wave plate at 22.5 degrees is a half-wave plate: x -> (x + y) / sqrt(2)
    back_s, back_p = (s_field + p_field) / math.sqrt(2.0), (s_field - p_field) / math.sqrt(2.0)
    return 0.995 * abs(back_s) ** 2 + 0.05 * abs(back_p) ** 2


def test_a_cubes_leak_gives_the_middle_and_the_range_it_may_be_in() -> None:
    result = double_pass(22.5, 45.0, p_transmitted=0.95, s_turned=0.995).polarisation()[0]
    possible = [coherent_share(phase) for phase in np.linspace(0.0, 2.0 * np.pi, 361)]
    assert result.share == pytest.approx(np.mean(possible[:-1]), abs=1e-12)
    assert result.share_range == pytest.approx((min(possible), max(possible)), abs=1e-4)
    assert result.steps[0].share_range == pytest.approx((0.4775, 0.4775))
    (warning,) = result.warnings
    assert "about 21.7% to 28.2%" in warning and "cube" in warning


def test_a_fold_may_undo_what_the_plate_does_and_the_range_says_so() -> None:
    """Circular light at a fold, both ways: its coating may bring the light back as it came."""
    bench = Bench(empty=True)
    bench.set_source_polarisation("linear", 90.0)
    bench.add_beam_splitter_cube(front_z_mm=50.0, **PERFECT)
    bench.add_polarisation_plate(QUARTER, axis_deg=45.0)
    bench.add_mirror(incidence_deg=45.0)
    mirror = bench.add_mirror(incidence_deg=0.0)
    bench.send_light_back(mirror.index, 0)
    result = bench.polarisation()[0]
    assert result.share == pytest.approx(1.0)
    assert result.share_range == pytest.approx((0.0, 1.0), abs=1e-4)
    cube_back = result.steps[-1]
    assert cube_back.leaves_range == pytest.approx((0.0, 1.0), abs=1e-4)
    assert leaving_text(cube_back) == "0.0% (0.0 to 100.0%) straight on"
    note = next(note for note in bench.transmission().notes if "left by polarisation" in note)
    assert "100.0% (0.0 to 100.0%)" in note


def test_a_cube_with_the_usual_values_says_they_are_no_makers() -> None:
    typical = Bench(empty=True)
    typical.add_beam_splitter_cube(kind="polarising")
    assert any("not a maker's" in note for note in typical.polarisation()[0].notes)
    own = double_pass(p_transmitted=0.96)
    assert not any("not a maker's" in note for note in own.polarisation()[0].notes)


def test_what_only_shares_the_light_does_not_make_found_gaps_stale() -> None:
    """The gaps of a search (#593) hold for another angle of a plate or another split."""
    bench = double_pass(20.0)
    before = design_fingerprint(bench._state())
    bench.set_polarisation_plate(1, axis_deg=40.0, design_wavelength_nm=780.0)
    bench.set_beam_splitter_cube(0, turned_share=0.3)
    bench.set_source_polarisation("right_circular")
    assert design_fingerprint(bench._state()) == before
    bench.set_polarisation_plate(1, thickness_mm=1.0)
    assert design_fingerprint(bench._state()) != before


# --------------------------------------------------------------------------- one part, two passes


def test_a_plate_on_the_way_back_is_the_same_plate() -> None:
    bench = double_pass(45.0)
    back = next(e for e in bench.elements if e.polarisation_plate and e.return_of is not None)
    bench.set_polarisation_plate(back.index, axis_deg=15.0)
    axes = [e.polarisation_plate["axis_deg"] for e in bench.elements if e.polarisation_plate]
    assert axes == [15.0, 15.0]
    assert share(bench) == pytest.approx(0.25, abs=1e-12)


def test_a_plate_turned_round_has_its_axis_mirrored() -> None:
    bench = double_pass(30.0)
    bench.flip_lens(1)
    axes = [e.polarisation_plate["axis_deg"] for e in bench.elements if e.polarisation_plate]
    assert axes == [150.0, 150.0]


# --------------------------------------------------------------------------------- the losses


def test_the_total_is_the_glass_and_coating_losses_times_the_share() -> None:
    bench = double_pass(20.0)
    result = bench.transmission()
    lenses = np.prod([lens.total for lens in result.lenses])
    assert result.polarisation is not None
    assert result.total == pytest.approx(lenses * math.sin(math.radians(40.0)) ** 2, rel=1e-12)
    spectrum = bench.transmission_spectrum(wavelengths_nm=np.array([500.0, WAVELENGTH_NM]))
    assert spectrum.total[1] == pytest.approx(result.total, rel=1e-12)
    np.testing.assert_allclose(
        spectrum.total, spectrum.surfaces * spectrum.glass * spectrum.polarisation, rtol=1e-14
    )


def test_what_is_left_out_of_the_losses_still_changes_the_light() -> None:
    """Behind a polariser that is not counted, one along it passes everything."""
    bench = one_pass((POLARISER, 30.0), (POLARISER, 30.0), source=("unpolarised",))
    state = bench._state()
    assert compute_polarisation(state, leave_out=[0]).share == pytest.approx(1.0)
    assert share_spectrum(state, np.array([500.0]), [0])[0] == pytest.approx(1.0)


@pytest.mark.parametrize("mark, objective", [(2, {2, 3, 4}), (4, {2, 3, 4}), (7, {7})])
def test_the_objective_ends_at_the_mirror_that_sends_the_light_back(
    mark: int, objective: set[int]
) -> None:
    """The back aperture marked on the lens in front of the sample's mirror took all of the way back
    for the objective, so the cube there lost nothing and turning the plate changed no total."""
    bench = double_pass(0.0)
    bench.set_back_aperture(mark)
    state = bench._state()
    assert objective_to_leave_out(state) == objective
    losses = bench._tools.model.compute_transmission(objective)
    assert losses.polarisation.share == pytest.approx(0.0, abs=1e-12)
    assert {lens.element_index for lens in losses.lenses} == {0, 1, 2, 4, 5, 6, 7} - objective


def test_polarisation_moves_no_ray() -> None:
    """Spots, wavefront and MTF are those of windows of the same glass."""
    polarised = double_pass(20.0)
    plain = Bench(empty=True)
    plain.set_field(0, wavelength_nm=WAVELENGTH_NM, diameter_mm=5.0)
    plain.add_beam_splitter_cube(front_z_mm=50.0)
    plain.add_window(diameter_mm=25.4, thickness_mm=2.0, material="SILICA")
    plain.add_lens("AC254-100-A")
    mirror = plain.add_mirror(incidence_deg=0.0, diameter_mm=25.4)
    plain.send_light_back(mirror.index, 0)
    plain.add_lens("AC254-050-A")
    assert [e.front_z_mm for e in polarised.elements] == [e.front_z_mm for e in plain.elements]
    first, second = polarised.spots()[0], plain.spots()[0]
    assert np.array_equal(first.x, second.x) and np.array_equal(first.y, second.y)
    assert polarised._tools.get_zernike() == plain._tools.get_zernike()
    assert polarised._tools.get_psf() == plain._tools.get_psf()
    assert np.array_equal(polarised.mtf().tangential, plain.mtf().tangential)


def test_a_design_with_nothing_polarised_is_left_alone() -> None:
    bench = Bench()
    assert not is_followed(bench._state())
    result = bench.transmission()
    assert result.polarisation is None
    assert result.total == float(np.prod([lens.total for lens in result.lenses]))
    assert compute_transmission_spectrum(bench._state()).polarisation is None
    data = project_file.project_to_dict(bench._state())
    assert "source_polarisation" not in data  # so that an older RayCrafter opens it
    assert bench._tools.model.compute_polarisation() == []


# ------------------------------------------------------------------------------- the warnings


def folded(*source, incidence_deg: float = 45.0, turn_deg: float = 90.0, polariser=True) -> Bench:
    """A fold mirror, and a polariser behind it that lets through what depends on its coating."""
    bench = Bench(empty=True)
    bench.set_source_polarisation(*source)
    bench.add_mirror(z_mm=100.0, incidence_deg=incidence_deg, turn_deg=turn_deg)
    if polariser:
        bench.add_polarisation_plate(POLARISER, axis_deg=30.0, front_z_mm=150.0)
    return bench


def of_the_mirror(bench: Bench) -> list[str]:
    return [each for each in bench.polarisation()[0].warnings if "neither s nor p" in each]


def test_only_light_with_s_and_p_in_step_is_warned_about_at_a_mirror() -> None:
    for quiet in (("linear", 0.0), ("linear", 90.0), ("unpolarised",)):
        assert folded(*quiet).polarisation()[0].warnings == []
    assert folded("linear", 45.0, incidence_deg=0.0).polarisation()[0].warnings == []
    assert folded("linear", 45.0, turn_deg=45.0).polarisation()[0].warnings == []
    for warned in (("linear", 45.0), ("linear", 10.0), ("right_circular",)):
        (warning,) = of_the_mirror(folded(*warned))
        assert warning in folded(*warned).summary().warnings


def test_a_mirror_is_not_warned_about_where_nothing_behind_depends_on_it() -> None:
    result = folded("linear", 45.0, polariser=False).polarisation()[0]
    assert result.warnings == [] and result.share == 1.0
    assert any("neither s nor p" in note for note in result.notes)


def test_a_curved_mirror_met_head_on_has_no_s_and_p_to_delay() -> None:
    """Every curved mirror but an off-axis one is met head-on, as a flat mirror at 0 degrees: a
    telescope in circular light had a warning and a range (#592, review of the whole)."""
    bench = Bench(empty=True)
    bench.set_source_polarisation("right_circular")
    bench.add_mirror(z_mm=100.0, incidence_deg=0.0, radius_mm=400.0, diameter_mm=25.4)
    bench.add_polarisation_plate("quarter_wave_plate", axis_deg=45.0, front_z_mm=150.0)
    bench.add_polarisation_plate("linear_polariser", axis_deg=0.0, front_z_mm=170.0)
    result = bench.polarisation()[0]
    assert result.steps[0].state.text == "circular, left-handed"
    assert not result.warnings
    assert result.share_range == (result.share, result.share)


def test_the_warning_names_the_light_as_it_arrives() -> None:
    (warning,) = of_the_mirror(folded("right_circular"))
    assert "circular, right-handed" in warning


def test_the_usual_double_pass_has_no_warning() -> None:
    assert double_pass(45.0).polarisation()[0].warnings == []


# ---------------------------------------------------------------------------- files and tools


def test_a_project_keeps_the_plates_the_cube_and_the_light(tmp_path) -> None:
    bench = double_pass(20.0, p_transmitted=0.9, s_turned=0.99)
    bench.add_polarisation_plate(
        POLARISER, axis_deg=70.0, extinction_ratio=300.0, coating="Thorlabs A"
    )
    path = tmp_path / "polarised.raycrafter"
    bench.save_project(path)
    state = project_file.load_project(path)
    assert state.elements == bench._state().elements
    assert state.source_polarisation == bench._state().source_polarisation
    assert compute_polarisation(state).share == share(bench)


def test_a_state_sent_to_another_process_keeps_them() -> None:
    state = double_pass(20.0)._state()
    again = state_from_dict(json.loads(json.dumps(state_to_dict(state))))
    assert again.elements == state.elements
    assert again.source_polarisation == state.source_polarisation


def test_a_cube_from_before_its_shares_were_kept_is_half_and_half() -> None:
    data = project_file.project_to_dict(double_pass()._state())
    for element in data["elements"]:
        for key in ("kind", "turned_share", "p_transmitted", "s_turned"):
            if element["type"] == "beam_splitter_cube":
                del element[key]
    cube = project_file.project_from_dict(data).elements[0].cube
    assert (cube.kind, cube.turned_share) == ("split", 0.5)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"kind": "third_wave_plate"}, "not a polarisation plate"),
        ({"extinction_ratio": 0.5}, "extinction ratio"),
        ({"design_wavelength_nm": 0.633}, "design wavelength"),
    ],
)
def test_a_file_with_an_impossible_plate_is_refused(change: dict, message: str) -> None:
    data = project_file.project_to_dict(one_pass((QUARTER, 45.0))._state())
    data["elements"][0] |= change
    with pytest.raises(project_file.ProjectFileError, match=message):
        project_file.project_from_dict(data)


def test_refusals_say_why() -> None:
    bench = double_pass()
    with pytest.raises(ValueError, match="cannot be tilted"):
        bench.set_plate_tilt(1, 5.0)
    with pytest.raises(ValueError, match="its own settings"):
        bench.set_window(1, thickness_mm=3.0)
    with pytest.raises(ValueError, match="not a wave plate"):
        bench.set_polarisation_plate(2, axis_deg=3.0)
    with pytest.raises(ValueError, match="between 0 and 1"):
        bench.set_beam_splitter_cube(0, p_transmitted=95.0)
    with pytest.raises(ValueError, match="not both"):
        bench.set_beam_splitter_cube(0, p_transmitted=0.9, turned_share=0.5)
    with pytest.raises(ValueError, match="both extinction ratios"):
        bench.set_beam_splitter_cube(0, extinction_straight=100.0)
    with pytest.raises(ValueError, match="choose from"):
        bench.set_source_polarisation("circular")
    with pytest.raises(ValueError, match="has an angle"):
        bench.set_source_polarisation("right_circular", 20.0)
    assert share(bench) == pytest.approx(1.0)


def test_a_change_of_the_light_is_a_step_to_undo() -> None:
    model = double_pass(45.0)._tools.model
    history = UndoHistory(model.state)
    model.set_source_polarisation("unpolarised")
    history.record(model.state)
    assert history.can_undo
    assert history.undo().source_polarisation.kind == "linear"


def test_the_agents_tool_gives_the_shares() -> None:
    answer = double_pass(15.0)._tools.get_polarisation()
    (at_633,) = answer["wavelengths"]
    assert at_633["share_at_the_end"] == 0.25
    assert at_633["parts"][-1]["share_leaving_the_other_way"] == 0.75
    json.dumps(answer, allow_nan=False)
    plain = Bench()._tools.get_polarisation()
    assert plain["wavelengths"] == [] and plain["note"]


def test_the_leak_of_a_polariser_is_out_of_step_too() -> None:
    """Light at 45 degrees through polarisers at 0 and 45: the leak of the first, sqrt(1/1000) of the
    field, adds to the rest or takes from it at the second, by its unknown phase."""
    bench = one_pass(source=("linear", 45.0))
    for axis_deg in (0.0, 45.0):
        bench.add_polarisation_plate(POLARISER, axis_deg=axis_deg, extinction_ratio=1000.0)
    result = compute_polarisation(bench._state())
    along, leak = 0.5, 0.5 / 1000.0
    middle = 0.5 * (along + leak) * (1.0 + 1.0 / 1000.0)
    swing = math.sqrt(along * leak) * (1.0 - 1.0 / 1000.0)
    assert result.share == pytest.approx(middle, abs=1e-12)
    assert result.share_range == pytest.approx((middle - swing, middle + swing), abs=1e-5)
    assert any("uncertain" in warning for warning in result.warnings)
    assert any("out of step" in note for note in result.notes)


def test_compared_designs_say_how_much_light_is_left() -> None:
    tools = double_pass(15.0)._tools
    tools.save_design("15 degrees")
    tools.set_polarisation_plate(1, axis_deg=45.0)
    tools.save_design("45 degrees")
    designs = tools.compare_designs()["designs"]
    left = [design["readouts"][SHARE_NAME] for design in designs]
    assert left == ["25.0%", "100.0%"]


def test_compared_designs_leave_the_objective_out_of_the_polarisation_too() -> None:
    """As the footer and the glass losses do: a polariser in the objective is not counted."""
    tools = one_pass((POLARISER, 90.0), (POLARISER, 45.0), source=("unpolarised",))._tools
    tools.set_back_aperture(1)
    tools.save_design("marked")
    readouts = tools.compare_designs()["designs"][0]["readouts"]
    assert readouts[SHARE_NAME] == "50.0%"


def test_each_wavelength_has_a_result_of_its_own() -> None:
    bench = double_pass(45.0)
    bench.add_field(wavelength_nm=2.0 * WAVELENGTH_NM)
    shares = {each.wavelength_nm: each.share for each in bench.polarisation()}
    assert shares == pytest.approx({WAVELENGTH_NM: 1.0, 2.0 * WAVELENGTH_NM: 0.5})


def test_a_zmx_file_has_the_glass_and_says_what_it_leaves_out(tmp_path) -> None:
    bench = one_pass((QUARTER, 45.0), (POLARISER, 90.0))
    left_out = " ".join(left_out_of_zmx(bench._state()))
    assert "wave plates and polarisers" in left_out and "polarisation of the light" in left_out
    with pytest.warns(UserWarning, match="polarisation of the light"):
        bench.save_zmx(tmp_path / "plates.zmx")
    again = Bench(empty=True)
    again.load_zmx(tmp_path / "plates.zmx")
    assert [e.thickness_mm for e in again.elements] == [2.0, 2.0]
    assert not any(e.polarisation_plate for e in again.elements)


# ------------------------------------------------------------------ small faults in the window


def test_the_same_share_reads_the_same_however_it_was_worked_out() -> None:
    """47.75% reaches the table as 47.749999999999996 and the footer as 47.75."""
    noisy, exact = 0.47749999999999998 - 1e-16, 0.4775
    assert share_percent(noisy) == share_percent(exact) == percent_text(noisy) == "47.8%"
    assert share_words(0.4775, (noisy, exact)) == "47.8%"
    bench = Bench(empty=True)  # unpolarised light through a polarising cube, Tp 95%, Rs 99.5%
    bench.add_beam_splitter_cube(kind="polarising")
    result = bench.polarisation()[0]
    assert share_percent(result.steps[0].share) == share_percent(result.share) == "47.8%"


@pytest.mark.parametrize(
    "side_deg, turned_deg, straight_deg", [(90, 0, 90), (270, 0, 90), (0, 90, 0), (180, 90, 0)]
)
def test_a_cube_says_so_when_the_light_is_polarised_the_other_way(
    side_deg: int, turned_deg: int, straight_deg: int
) -> None:
    """A cube set to turn light that is polarised for going straight through, with the typical
    shares too, which leak 5% of it to the side."""

    def notes(source_deg: float, turns: bool = True) -> list[str]:
        bench = Bench(empty=True)
        bench.set_source_polarisation("linear", source_deg)
        bench.add_beam_splitter_cube(kind="polarising", side_deg=side_deg, turns=turns)
        return [note for note in bench.polarisation()[0].notes if "turn the source" in note]

    assert notes(straight_deg) == [
        f"This cube turns light at {turned_deg} deg and lets light at {straight_deg} deg "
        "straight through: turn the source or the plate"
    ]
    assert notes(turned_deg) == []  # it is turned
    assert notes(45.0) == []  # half of it is
    assert notes(straight_deg, turns=False) == []  # the cube is not set to turn on this pass


def test_the_note_is_for_the_way_back_without_a_quarter_wave_plate() -> None:
    bench = double_pass(axis_deg=0.0)  # the plate along the light's direction: it does nothing
    assert any("turn the source or the plate" in note for note in bench.polarisation()[0].notes)
    bench = double_pass(axis_deg=45.0)
    assert not any("turn the source" in note for note in bench.polarisation()[0].notes)
