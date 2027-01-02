"""A relay of off-axis parabolas as the user's own design in the search for a relay from one scan mirror
onto the next (#631): the parabolic scan engine's."""

import copy
from dataclasses import replace

import pytest

from raycrafter.core import parabolic_scan_engine, scan_relay_adapter, tolerancing
from raycrafter.core.design_fingerprint import design_fingerprint
from raycrafter.core.model import OpticalModel
from raycrafter.core.own_design import own_lenses
from raycrafter.core.own_design_adapter import judge
from raycrafter.core.perturbation import ElementErrors
from raycrafter.core.quick_builds import strehl_of_build
from raycrafter.core.search_forms import MIRROR_RELAY, SCAN_AND_TUBE, SCAN_LENS
from raycrafter.core.single_errors import SingleErrors
from raycrafter.core.state import BeamProfile, OpticalState, PlacedLens
from raycrafter.core.wavefront_results import compute_psf
from raycrafter.lenscatalog.vendors import load_catalog

# The engine's own light, but even, for which the figures below are known
LIGHT = {
    "beam_mm": 5.0,
    "next_mm": 5.0,
    "angle_deg": 10.0,
    "from_nm": 790.0,
    "to_nm": 790.0,
    "beam_profile": "uniform",
}
VALUES = {**scan_relay_adapter.joined_form(to_mirror=True).starting_values(), **LIGHT}


@pytest.fixture
def engine() -> OpticalState:
    model = OpticalModel(load_catalog(), empty=True)
    model.add_instrument("parabolic_scan_engine")
    return model.state


@pytest.fixture(scope="module")
def judged():
    """The engine's relay with its simulated builds."""
    model = OpticalModel(load_catalog(), empty=True)
    model.add_instrument("parabolic_scan_engine")
    before = design_fingerprint(model.state)
    result = judge(MIRROR_RELAY, VALUES, model.state)
    assert design_fingerprint(model.state) == before  # the user's bench is never changed
    return result


def on_paper(bench: OpticalState, **values):
    return judge(MIRROR_RELAY, {**VALUES, **values}, bench, in_practice=False).design


def copy_on_a_flat_plane(state: OpticalState) -> OpticalState:
    return replace(state, ignore_field_curvature=False)


def lens_at(z: float) -> PlacedLens:
    model = OpticalModel(load_catalog(), empty=True)
    return replace(model.add_lens("AC254-100-B", "Thorlabs"), z=z)


def with_element(bench: OpticalState, element) -> OpticalState:
    bench.instruments = {}
    bench.elements = sorted([*bench.elements, element], key=lambda each: each.z)
    return bench


def test_the_engines_relay_is_judged_as_the_lens_relays_are(judged):
    design = judged.design
    assert [part.part_number for part in design.parts] == [parabolic_scan_engine.OAP] * 2
    assert all(part.maker == "Thorlabs" for part in design.parts)
    facts = {fact.name: fact.value for fact in design.facts}
    assert facts["Magnification"].startswith("1.00") and facts["Length"] == "406 mm"
    assert "Scanner to first mirror" in facts
    assert any("direction of the one on its bench" in note for note in design.notes)
    assert not any("Not judged" in note for note in design.notes)
    assert len(judged.versions) == 2  # with a scanner, and with fixed beams


def test_on_paper_it_is_as_good_as_on_its_own_bench(judged, engine):
    """The figure at the edge of the scan is that of the first scanner's largest angle there."""
    engine.beam_profile = BeamProfile.UNIFORM
    edge = next(
        number
        for number, light in enumerate(engine.fields)
        if tuple(light.scan_angles_deg) == (10.0, 0.0)
    )
    on_bench = compute_psf(replace(engine, selected_field_index=edge), with_picture=False)
    shown = dict(judged.design.places)
    assert shown["edge"] == pytest.approx(on_bench.strehl, abs=5e-3)
    assert shown["middle"] > 0.99


def test_its_builds_are_those_of_the_full_tolerance_analysis(judged):
    """A mirror tipped or turned by its tolerance: the quick trace against ``evaluate_build``."""
    state = judged.bench
    grid = tolerancing.field_grid(state, [790.0], along_y=True)
    assert len(grid.lights) == len(tolerancing.LINE_POINTS)
    for errors in (
        {},
        {0: ElementErrors(turn_deg=1.0 / 6.0)},
        {1: ElementErrors(tilt_x_deg=1.0 / 6.0)},
    ):
        full = tolerancing.evaluate_build(state, grid, errors).strehl
        assert strehl_of_build(state, grid, errors) == pytest.approx(full, abs=5e-3)
    # Judged all round the axis, as lenses are, it would be hopeless with no error at all
    assert 0.8 < judged.design.value < 0.97
    everywhere = tolerancing.field_grid(copy_on_a_flat_plane(state), [790.0])
    assert strehl_of_build(state, everywhere, {}).min() < 0.05


def test_the_engine_turned_about_the_axis_gets_the_same_figures(engine):
    turned = copy.deepcopy(engine)
    for element in turned.elements[:4]:
        element.turn_deg = (element.turn_deg + 35.0) % 360.0
    assert on_paper(turned).value == pytest.approx(on_paper(engine).value, abs=1e-6)


def test_a_scan_in_the_parabolas_plane_is_not_flattered(engine):
    """There the light does not leave parallel; the good direction must not be judged instead."""
    engine.elements[0].turn_deg += 90.0
    with pytest.raises(ValueError, match="makes the light parallel"):
        on_paper(engine, flat_field=True)
    # With a tilted focal plane allowed (#646) it is a relay, of a poor image far out of flat
    design = on_paper(engine)
    assert design.value < 0.5
    (shift,) = [fact.value for fact in design.facts if fact.name == "Focus shifts by"]
    assert float(shift.split()[0]) > 50.0


def test_with_no_scanner_in_front_the_note_says_what_was_assumed(engine):
    engine.instruments = {}
    del engine.elements[0]
    engine.fields = [replace(engine.fields[12], scan_angles_deg=())]
    assert any("does not say which way" in note for note in on_paper(engine).notes)


def test_what_stands_outside_the_two_scanners_is_no_part_of_the_relay(engine):
    real_scan_lens = with_element(copy.deepcopy(engine), lens_at(engine.elements[3].z + 60.0))
    own = own_lenses(real_scan_lens, with_parabolas=True)
    assert [each.name for each in own.lenses] == ["Parabola 1", "Parabola 2"]

    collimator = parabolic_scan_engine.make_parabola(20.0, collimates=True)
    lens_relay = OpticalModel(load_catalog(), empty=True).state
    scanner = copy.deepcopy(engine.elements[0])
    lens_relay.elements = [collimator, scanner, lens_at(200.0), lens_at(400.0)]
    kept = own_lenses(lens_relay, with_parabolas=True)
    assert [each.part_number for each in kept.lenses] == ["AC254-100-B"] * 2


def test_a_relay_of_parabolas_and_lenses_is_refused(engine):
    between = with_element(engine, lens_at(engine.elements[1].z + 60.0))
    with pytest.raises(ValueError, match="both parabolas and lenses"):
        on_paper(between)


@pytest.mark.parametrize("search", [SCAN_LENS, SCAN_AND_TUBE])
def test_other_searches_say_that_it_is_the_curved_mirrors(engine, search):
    with pytest.raises(ValueError, match="curved mirror, and this search judges lenses only"):
        judge(search, {}, engine)


def test_the_comparison_page_shows_what_its_errors_cost(judged):
    """The page judged it in every direction, where it is worth nothing in some, so that no error cost it
    anything; and it left out the turn about the axis, which costs the most."""
    errors = SingleErrors(copy_on_a_flat_plane(judged.bench), [790.0], parallel=False)
    assert errors.designed > 0.99
    worst = errors.costs()[0]
    assert (worst.kind, worst.part) == ("turn", "Parabola 1")
    assert worst.lost > 0.05
    # Without what only tilts the focal plane, the turn costs no more than the tilts
    own = {
        (each.kind, each.part): each.lost
        for each in SingleErrors(judged.bench, [790.0], parallel=False).costs()
    }
    assert own["turn", "Parabola 1"] < worst.lost
    assert own["tilt", "Parabola 1"] > 0.05


def test_a_relay_of_parabolas_is_judged_after_both_alignments(engine):
    """#642: the angles are the bench's own, and what fine alignment is worth stands beside."""
    engine.tolerances.mirror_coarse_tilt_deg = 20.0 / 60.0
    engine.tolerances.mirror_fine_tilt_deg = 2.0 / 60.0
    result = judge(MIRROR_RELAY, VALUES, engine)
    assert result.bench.tolerances.mirror_coarse_tilt_deg == pytest.approx(20.0 / 60.0)
    facts = {fact.name: fact for fact in result.design.facts}
    coarse = facts["After coarse alignment only (±20′)"]
    fine = facts["After fine alignment (±2′)"]
    assert float(coarse.value) == pytest.approx(result.design.value, abs=0.006)
    assert float(fine.value) > float(coarse.value) + 0.05
    assert "wavefront sensor" in fine.detail


def test_a_tilted_parabola_costs_the_search_what_it_costs_the_tolerance_report(engine):
    """The search once took parabolas as perfectly placed, and so rated them too high."""
    bench = judge(MIRROR_RELAY, VALUES, engine, in_practice=False).bench
    grid = tolerancing.field_grid(bench, [790.0], True)
    errors = {0: ElementErrors(turn_deg=10.0 / 60.0)}
    quick = float(strehl_of_build(bench, grid, errors).min())
    full = tolerancing.evaluate_build(bench, grid, errors).worst_strehl
    assert quick == pytest.approx(full, abs=0.01)
    assert full < 0.99
