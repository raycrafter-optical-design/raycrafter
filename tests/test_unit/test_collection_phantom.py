"""The light collection search from a tissue phantom behind an objective (#593, recipe B): the
photons as a source, how closely their light is packed, the bounds, a search checked by the bench's
own analysis, the form, and its use from scripts and by agents.

The lenses and the photons are few, so that the tests take seconds."""

import copy
from dataclasses import replace

import numpy as np
import pytest

from raycrafter import Bench
from raycrafter.core import (
    collection_adapter,
    collection_bench_form,
    collection_bounds,
    collection_phantom,
    collection_problem,
    collection_results,
    collection_search,
)
from raycrafter.core.collection_build_errors import ACROSS, ALL_WAYS, ALONG, MOVES
from raycrafter.core.collection_phantom import CENTRE, EDGE, phantom_source, source_problem
from raycrafter.core.collection_scene import (
    LensSlot,
    ceiling,
    check_scene,
    recipe_a,
    scene_from_plain,
    scene_to_plain,
)
from raycrafter.core.collection_search import search_collection
from raycrafter.core.collection_trace import scores
from raycrafter.core.own_design import own_lenses
from raycrafter.core.own_design_adapter import judge
from raycrafter.core.own_design_collected import collection_judged
from raycrafter.core.own_design_phantom import path_judged
from raycrafter.core.search_forms import PHANTOM_PATH
from raycrafter.core.state import OpticalState, state_to_dict
from raycrafter.mcp_server.collection_search_tools import collection_search_job_tools

FEW = LensSlot(focal_length_range_mm=(15.0, 21.0), diameter_range_mm=(24.0, 25.6))


def fewer_photons(patch) -> None:
    patch.setattr(collection_phantom, "HALF_THE_PHOTONS", 2**15)
    patch.setattr(collection_phantom, "FEWEST_PHOTONS", 2**11)
    patch.setattr(collection_phantom, "PHOTONS_A_RUN", 2**16)
    patch.setattr(collection_phantom, "CHECK_PHOTONS", 2**17)
    for name, value in (
        ("FIRST_TUNING_RAYS", 256),
        ("TUNING_RAYS", 1024),
        ("LEADER_STARTS", 8),
        ("LEADER_REFINED", 2),
        ("FIRST_TRY_STARTS", 8),
        ("FIRST_TRY_REFINED", 2),
    ):
        patch.setattr(collection_results, name, value)
    patch.setattr(collection_bounds, "FORWARD_RAYS", 512)
    patch.setattr(collection_bounds, "BACKWARD_RAYS", 2048)
    patch.setattr(collection_search, "LEADERS_KEPT", 12)


@pytest.fixture(autouse=True)
def few_photons(monkeypatch):
    fewer_photons(monkeypatch)


@pytest.fixture(scope="module")
def bench() -> Bench:
    made = Bench(empty=True)
    made.set_finite_object(True)
    made.set_field_wavelengths([520.0])
    made.set_source_medium("WATER")
    made.add_objective(12.5, 0.8, 1.333, working_distance_mm=3.0)
    made.set_tissue_phantom("ZINTER_2011_LS100")
    made.set_emitter(depth_um=300.0)
    return made


@pytest.fixture(scope="module")
def light(bench):
    with pytest.MonkeyPatch.context() as patch:
        fewer_photons(patch)
        source = bench.phantom_light(field_width_mm=0.8)
        collection_phantom.phantom_rays(source, 64, 0)
        yield source


def small_scene(light, **settings):
    scene = recipe_a(cubes=1, cube="C4W", suppliers=("Thorlabs",), source=light, **settings)
    return replace(
        scene, parts=tuple(FEW if isinstance(each, LensSlot) else each for each in scene.parts)
    )


@pytest.fixture(scope="module")
def found(light):
    with pytest.MonkeyPatch.context() as patch:
        fewer_photons(patch)
        yield collection_results.finish(search_collection(small_scene(light)))


# --- the source ---


def test_a_bench_without_phantom_or_objective_says_what_to_do(bench):
    assert "no tissue phantom" in source_problem(OpticalState())
    unmarked = bench._state()
    unmarked = replace(unmarked, elements=[])
    assert "No objective is marked" in source_problem(unmarked)
    assert source_problem(bench._state()) == ""
    with pytest.raises(ValueError, match="does not fit"):
        bench.phantom_light(field_width_mm=500.0)
    with pytest.raises(ValueError, match="wider than 0"):
        bench.phantom_light(field_width_mm=0.0)


def test_what_stands_behind_the_objective_does_not_matter_and_the_bench_stays(light):
    other = Bench(empty=True)
    other.set_finite_object(True)
    other.set_field_wavelengths([520.0])
    other.set_source_medium("WATER")
    other.add_objective(12.5, 0.8, 1.333, working_distance_mm=3.0)
    other.set_tissue_phantom("ZINTER_2011_LS100")
    other.set_emitter(depth_um=300.0)
    other.add_lens("AC254-050-A")
    before = state_to_dict(other._state())
    source = other.phantom_light(field_width_mm=0.8)
    assert state_to_dict(other._state()) == before
    mine, theirs = collection_phantom.bench_of(source), collection_phantom.bench_of(light)
    assert len(mine.elements) == len(theirs.elements) == 1
    assert mine.emitter == theirs.emitter and mine.emitter.radius_um == pytest.approx(400.0)


def test_the_photons_are_even_and_those_of_the_figure_are_others(light):
    everyone = collection_phantom._photons(light.bench, collection_phantom.SEARCH_SEED).start
    wide = np.hypot(*everyone[:2])
    inside = np.quantile(wide, 0.5)
    shares = [
        np.mean(np.hypot(*collection_phantom.phantom_rays(light, 1024, seed).start[:2]) < inside)
        for seed in range(24)
    ]
    assert np.std(shares) < 0.85 * np.sqrt(0.25 / 1024)  # taken at random they scatter by that much
    figure = collection_phantom.figure_rays(light)
    assert not np.isin(figure.start[0], everyone[0]).any()
    assert figure.weight.sum() == pytest.approx(1.0)
    parts = [collection_phantom.figure_rays(light, part).weight.size for part in (CENTRE, EDGE)]
    of_all = np.array(parts) / figure.weight.size  # by area: 1/16, and 1 - 0.81
    assert of_all == pytest.approx([0.0625, 0.19], abs=0.02)


def test_the_photons_spread_as_the_benchs_own_do(light):
    """The bench hands them out with the least scattered first: a list cut short is too narrow."""
    state = collection_phantom.bench_of(light)
    phantom, emitter = collection_phantom.design_phantom(state)
    (whole,) = collection_phantom.phantom_objective_rays(state, phantom, emitter, 2**17, 1, 77)
    rays = {name: np.asarray(whole.leaving.rays[name], float) for name in "xyzLMN"}
    far = collection_phantom.start_z_mm(state) + 60.0 - rays["z"]
    theirs = np.hypot(
        rays["x"] + far * rays["L"] / rays["N"], rays["y"] + far * rays["M"] / rays["N"]
    )
    x, y, slope_x, slope_y, along = collection_phantom.figure_rays(light).start
    ours = np.hypot(x + 60.0 * slope_x / along, y + 60.0 * slope_y / along)
    for within_mm in (8.0, 12.0, 20.0):
        assert np.mean(ours < within_mm) == pytest.approx(np.mean(theirs < within_mm), abs=0.012)


def test_the_light_is_packed_closest_first(light):
    sizes = np.linspace(0.0, 400.0, 200)
    most = collection_phantom.most_light_in(light, sizes)
    assert most[0] == 0.0 and most[-1] == pytest.approx(1.0)
    assert (np.diff(most) >= 0.0).all() and (np.diff(most, 2) <= 1e-9).all()
    # No detector sees more than that much: here one of 5 mm behind nothing, over every angle
    rays = collection_phantom.figure_rays(light)
    lands = np.hypot(rays.start[0], rays.start[1]) < 2.5
    assert lands.mean() < collection_phantom.most_light_in(light, 2.5**2)


# --- the scene and the engine ---


def test_a_scene_with_a_phantom_goes_through_plain_data(light):
    scene = small_scene(light)
    check_scene(scene)
    assert scene.wavelengths_nm == (520.0,) and scene.source_name == "objective"
    assert scene_from_plain(scene_to_plain(scene)) == scene
    with pytest.raises(ValueError, match="one wavelength, its own: 520 nm"):
        check_scene(replace(scene, wavelengths_nm=(555.0,)))


def test_room_is_kept_free_behind_the_objective(light):
    prepared = collection_problem.prepare(small_scene(replace(light, room_mm=30.0)))
    chosen = np.array([[prepared.slot_rows[0][0], prepared.slot_rows[1][0]]])
    starts, _least, _most = collection_problem.pair_starts(prepared, chosen, 4, 0)
    assert (starts[..., 0] >= 30.0).all()


def test_no_design_beats_its_bound(light):
    prepared = collection_problem.prepare(small_scene(light))
    first, last = prepared.slot_rows
    limits = []
    for rows, is_last in ((first, False), (last, True)):
        look = collection_bounds.first_look(prepared, rows, is_last)
        limits.append(
            collection_bounds.slot_bounds(prepared, rows, is_last, look, float(look.max()))
        )
    bound = collection_bounds.pair_bounds(prepared, *limits)
    pairs = np.array([[one, other] for one in range(len(first)) for other in range(len(last))])
    chosen = np.array([[first[one], last[other]] for one, other in pairs])
    _score, gaps, _ = collection_problem.evaluate(
        prepared, chosen, collection_problem.pair_starts(prepared, chosen, 4, 0)
    )
    rays = collection_phantom.figure_rays(light)
    score = scores(prepared.lenses, prepared.path, rays, chosen, gaps, 0)
    assert score.max() > 0.2
    assert (score <= bound[pairs[:, 0], pairs[:, 1]] + 1e-9).all()


# --- the result ---


def test_the_bench_agrees_with_the_search_from_other_photons(found):
    best = found.designs[0]
    assert best.score > 0.2 and best.score <= found.ceiling
    allowed = 4.0 * np.hypot(best.score_error, best.checked_error)
    assert 0.0 < allowed < 0.02
    assert best.checked == pytest.approx(best.whole_glass_score, abs=allowed)
    assert 0.0 < best.edge_score <= best.centre_score + 0.05


@pytest.mark.parametrize(("error", "shown"), [(0.00003, "0.1"), (0.0008, "0.1"), (0.004, "0.4")])
def test_a_figure_counted_on_photons_is_never_shown_without_an_error(found, error, shown):
    design = replace(found.designs[0], checked=0.842, checked_error=error)
    facts = {
        fact.name: fact.value
        for fact in collection_adapter._facts(design, found.scene, found.ceiling)
    }
    assert facts["As the bench shows it"] == f"84.2 \u00b1 {shown} %"


def test_the_design_stands_behind_the_users_own_objective_and_phantom(found, light):
    state = found.designs[0].state
    theirs = collection_phantom.bench_of(light)
    assert state.elements[0] == theirs.elements[0]
    assert state.tissue_phantom == theirs.tissue_phantom and state.light_guide is None
    assert state.detector is not None
    gap = state.elements[1].z - collection_phantom.start_z_mm(state)
    assert gap == pytest.approx(found.designs[0].gaps_mm[0])


def test_what_is_said_is_of_the_objectives_light(found):
    plain = collection_results.result_to_plain(found)
    assert plain["designs"][0]["delivered_from_field_edge"] is not None
    assert "light that leaves the objective" in " ".join(plain["notes"])
    shown = collection_adapter.report_of("asked", found).report
    said = repr(shown)
    assert "guide" not in said.replace("guided", "")
    assert shown.order_words.startswith("Shares of the light that the objective collects.")
    names = [fact.name for fact in shown.designs[0].facts]
    assert names[0] == "Nine builds in ten reach"
    assert [name.split(" moved ")[1] for name in names[1:4]] == [
        MOVES[w] for w in (ALONG, ACROSS, ALL_WAYS)
    ]
    assert names[4:6] == ["Centre of the field", "Edge of the field"]
    assert any("\u00b1" in fact.value for fact in shown.designs[0].facts)  # its statistical error


def test_designs_closer_than_their_errors_are_about_the_same(found):
    one = found.designs[0]
    other = replace(one, ranking=one.ranking - 0.02)
    assert not collection_results.are_tied(one, other)
    unsure = [replace(each, score_error=0.02) for each in (one, other)]
    assert collection_results.are_tied(*unsure)


# --- the form and the agents ---


def test_the_form_follows_the_bench(bench):
    now = [OpticalState()]
    form = collection_adapter.joined_phantom_form(lambda: now[0])
    from_phantom = form.starting_values()
    row, why = form.problem(from_phantom)
    assert row == collection_bench_form.BENCH and "no tissue phantom" in why
    now[0] = bench._state()
    assert form.problem(from_phantom) == ("", "")
    rows = {row.key for row in form.every_row}
    assert {"field_mm", "to_first_lens_mm"} <= rows and not {
        "source_mm",
        "aperture",
        "colours",
    } & rows
    assert not {"field_mm", "to_first_lens_mm"} & {
        row.key for row in collection_adapter.joined_form().every_row
    }
    said = " ".join(
        [form.asked(from_phantom), *form.hints(from_phantom).values()]
        + [" ".join(line) for line in form.outlook(from_phantom)]
    )
    assert "guide" not in said and "520 nm" in said
    form.sketch(from_phantom)
    two = form.outlook({**from_phantom, "most_lenses": 2})
    assert "It takes about 6 minutes" in [heading for heading, _ in two]


@pytest.mark.filterwarnings("ignore:The phantom's light cannot be followed")
def test_the_card_says_what_the_bench_lacks():
    made = Bench(empty=True)
    form = collection_adapter.joined_phantom_form(made._state)
    assert "tissue phantom as its source, and an objective" in form.missing()
    made.set_finite_object(True)
    made.set_tissue_phantom("ZINTER_2011_LS100")
    assert "needs an objective after its tissue phantom" in form.missing()
    # Any lens will do for the card; that it must be marked as the back aperture is said on the form
    made.add_lens("ACL25416U-A")
    assert not form.missing()
    row, why = form.problem(form.starting_values())
    assert row == collection_bench_form.BENCH and "Back aperture" in why


def test_the_first_lens_starts_80_mm_behind_the_objective_or_where_the_benchs_lens_stands(bench):
    now = [bench._state()]
    form = collection_adapter.joined_phantom_form(lambda: now[0])
    (box,) = next(row for row in form.rows if row.key == "to_first_lens_mm").boxes
    values = form.starting_values()
    assert box.follows(values) == values["to_first_lens_mm"] == 80.0
    (longest,) = next(row for row in form.every_row if row.key == "longest").boxes
    nearer = {**values, "to_first_lens_mm": 40.0}
    assert longest.follows(nearer) == longest.follows(values) - 40.0
    assert "first lens at 80 mm" in form.asked(values)
    behind = Bench(empty=True)
    behind.set_finite_object(True)
    behind.set_field_wavelengths([520.0])
    behind.set_source_medium("WATER")
    behind.add_objective(12.5, 0.8, 1.333, working_distance_mm=3.0)
    behind.set_tissue_phantom("ZINTER_2011_LS100")
    back_mm = collection_phantom.start_z_mm(behind._state())
    behind.add_lens("AC508-100-A", front_z_mm=back_mm + 130.0)
    now[0] = behind._state()
    assert box.follows(values) == 130.0


def test_an_agents_scene_gets_the_designs_phantom(bench):
    asked = []

    class Jobs:
        def start(self, scene, threads, time_limit_s):
            asked.append(scene)
            return "1"

        def status(self, job_id):
            return {"job_id": job_id}

    start = collection_search_job_tools(
        Jobs(), lambda: (state_to_dict(bench._state()), "headless")
    )[0]
    scene = {
        "source": {"kind": "phantom", "field_width_mm": 0.8},
        "parts": [{"kind": "lens"}, {"kind": "lens"}],
        "detector": {"part_number": "PDA45"},
    }
    start(scene)
    made = scene_from_plain(asked[0])
    assert made.source == phantom_source(bench._state(), 0.8)
    with pytest.raises(ValueError, match="no width"):
        start({**scene, "source": {"kind": "phantom", "width": 1}})


def test_the_ceiling_is_that_of_the_packed_light(light):
    scene = small_scene(light)
    small = replace(scene, detector=replace(scene.detector, part_number=None, size_mm=0.5))
    assert ceiling(small) < ceiling(scene) <= 1.0


def test_it_says_that_the_objectives_housing_is_not_known(bench, light):
    """A datasheet objective ends at its back aperture, here 29 mm from the tissue: a lens close
    behind that may be inside the housing of a real one."""
    form = collection_adapter.joined_phantom_form(bench._state)
    values = form.starting_values()

    def said_of(values) -> str:
        return " ".join(" ".join(line) for line in form.outlook(values))

    assert "49 mm from the tissue" in said_of({**values, "to_first_lens_mm": 20.0})
    assert "housing" not in said_of(values)
    assert collection_phantom.starts_at(light) == "back aperture"


def test_an_emitter_as_small_as_the_lasers_focus_is_not_the_scanned_field():
    made = Bench(empty=True)
    made.set_finite_object(True)
    made.set_field_wavelengths([520.0])
    made.set_source_medium("WATER")
    made.add_objective(12.5, 0.8, 1.333, working_distance_mm=3.0)
    made.set_tissue_phantom("ZINTER_2011_LS100")
    form = collection_adapter.joined_phantom_form(made._state)
    (field,) = next(row for row in form.rows if row.key == collection_bench_form.FIELD).boxes
    for radius_um, width_mm in ((0.5, collection_bench_form.USUAL_FIELD_MM), (400.0, 0.8)):
        made.set_emitter(shape="disc", radius_um=radius_um)
        assert field.follows(form.starting_values()) == width_mm


def test_a_design_found_is_judged_the_same_as_the_users_own(found, light):
    best = found.designs[0]
    scene = small_scene(light)
    own = own_lenses(best.state, with_cubes=True)
    judged = collection_judged(own, scene, 0.0)
    assert judged.score == pytest.approx(best.score, abs=2e-3)
    assert not any("asked for" in note for note in judged.notes)
    # Its lenses alone, with no objective in front: at the distance of the form, and it says so
    alone = copy.deepcopy(best.state)
    alone.elements = [each for each in alone.elements if not each.is_back_aperture]
    alone.tissue_phantom = None
    said = collection_judged(own_lenses(alone, with_cubes=True), scene, own.mirror_mm).notes
    assert any("The objective is not on its bench" in note for note in said)


def test_a_whole_bench_with_a_phantom_gets_the_figures_of_the_design_found(found, light):
    best = found.designs[0]
    before = state_to_dict(best.state)
    own = path_judged(best.state, small_scene(light))
    assert state_to_dict(best.state) == before
    for name in ("score", "whole_glass_score", "centre_score", "edge_score", "into_first_lens"):
        assert getattr(own, name) == pytest.approx(getattr(best, name), abs=3e-3), name
    assert own.score_range == pytest.approx(best.score_range, abs=3e-3)
    assert own.builds.at_least == pytest.approx(best.builds.at_least, abs=5e-3)
    assert own.checked == pytest.approx(own.whole_glass_score, abs=0.01)  # other photons
    assert (own.lenses, own.turned, own.cubes) == (best.lenses, best.turned, best.cubes)
    assert own.length_mm == pytest.approx(best.length_mm)
    assert not any("asked for" in note or "not fit" in note for note in own.notes)

    without = copy.deepcopy(best.state)
    without.detector = None
    without.image_z += 20.0
    set_anew = path_judged(without, small_scene(light))
    assert set_anew.score >= best.score - 3e-3
    assert "no detector on its bench" in set_anew.notes[0]


def test_a_path_behind_an_objective_is_added_however_it_is_built(bench):
    """More lenses than a search takes, windows, an iris, a fold mirror, a lens of no catalogue."""
    built = Bench(empty=True)
    built.set_finite_object(True)
    built.set_field_wavelengths([520.0])
    built.set_source_medium("WATER")
    built.add_objective(12.5, 0.8, 1.333, working_distance_mm=3.0)
    built.set_tissue_phantom("ZINTER_2011_LS100")
    built.set_emitter(depth_um=300.0)
    back_mm = collection_phantom.start_z_mm(built._state())
    built.add_window(back_mm + 20.0, 50.0, 1.0)
    built.add_aperture(back_mm + 30.0, 40.0)
    built.add_mirror(back_mm + 60.0, incidence_deg=45.0, diameter_mm=75.0)
    for number in range(6):
        built.add_lens("AC508-200-A", front_z_mm=back_mm + 100.0 + 20.0 * number)
    built.set_image_z(back_mm + 230.0)
    state = built._state()
    state.elements[-1].part_number, state.elements[-1].vendor = "", ""
    form = collection_adapter.joined_phantom_form(bench._state)
    values = {**form.starting_values(), "field_mm": 0.8}
    own = judge(PHANTOM_PATH, values, state, bench._state())
    assert len(own.design.parts) == 6 and 0.0 < own.design.value < 100.0
    assert any("not the" in note and "asked for" in note for note in own.design.notes)

    nothing = copy.deepcopy(state)
    nothing.elements = nothing.elements[:1]
    with pytest.raises(ValueError, match="no lens"):
        judge(PHANTOM_PATH, values, nothing, bench._state())


def test_a_medium_left_behind_the_objective_does_not_reach_the_lenses(bench, light):
    wet = copy.deepcopy(bench._state())
    wet.elements[0].medium_after = "WATER"
    source = phantom_source(wet, field_width_mm=0.8)
    assert collection_phantom.bench_of(source).elements[0].medium_after == "air"
    dry = collection_phantom.figure_rays(light).start
    assert np.allclose(collection_phantom.figure_rays(source).start, dry)
