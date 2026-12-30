"""Simulated builds of a collection path behind a tissue phantom, their limits, and the page that
compares such paths. An ideal bench with few photons, so that the tests take seconds."""

import copy
import json
import re
from dataclasses import replace

import pytest

from raycrafter import Bench
from raycrafter.core import collection_adapter, collection_builds, collection_phantom
from raycrafter.core.collection_build_errors import (
    KINDS,
    BuildErrors,
    errors_in_words,
    errors_of,
    errors_problem,
)
from raycrafter.core.collection_builds import BuildablePath, one_at_a_time, simulated
from raycrafter.core.collection_scene import scene_from_plain
from raycrafter.core.mount_presets import MOUNT, OWN_MOUNT
from raycrafter.core.own_design_adapter import judge
from raycrafter.core.own_design_phantom import path_judged
from raycrafter.core.search_forms import PHANTOM_PATH
from raycrafter.core.state import state_to_dict
from raycrafter.report import comparison_collection
from raycrafter.report.comparison import (
    ComparedDesign,
    build_comparison_from_data,
    comparison_request,
)

NONE = BuildErrors(**{name: 0.0 for name in BuildErrors.__dataclass_fields__})


@pytest.fixture(scope="module")
def setting():
    patch = pytest.MonkeyPatch()
    patch.setattr(collection_phantom, "HALF_THE_PHOTONS", 2**14)
    patch.setattr(collection_phantom, "FEWEST_PHOTONS", 2**11)
    patch.setattr(collection_phantom, "PHOTONS_A_RUN", 2**16)
    patch.setattr(collection_phantom, "CHECK_PHOTONS", 2**16)
    made = Bench(empty=True)
    made.set_finite_object(True)
    made.set_field_wavelengths([520.0])
    made.set_source_medium("WATER")
    made.add_objective(12.5, 0.8, 1.333, working_distance_mm=3.0)
    made.set_tissue_phantom("ZINTER_2011_LS100")
    made.set_emitter(depth_um=300.0)
    back_mm = collection_phantom.start_z_mm(made._state())
    made.add_lens("AC508-075-A", front_z_mm=back_mm + 60.0)
    made.add_lens("ACL25416U-A", front_z_mm=back_mm + 130.0)
    made.set_image_z(back_mm + 155.0)
    state = made._state()
    form = collection_adapter.joined_phantom_form(lambda: state)
    values = {**form.starting_values(), "field_mm": 0.8}
    yield state, values
    patch.undo()


def test_the_limits_come_from_the_form_and_are_said(setting):
    _, values = setting
    assert errors_of(values) == BuildErrors()
    assert errors_of({**values, "build_objective_mm": 2.0}).objective_mm == 2.0
    said = errors_in_words(BuildErrors(), "detector")
    for limit in ("1 mm", "0.15 mm", "0.5 mm", "10", "1 %"):
        assert limit in said
    assert len({kind.name for kind in KINDS}) == len(KINDS)


def test_an_own_path_is_built_with_the_limits_asked_for(setting):
    state, values = setting
    design = judge(PHANTOM_PATH, values, state, state).design
    assert design.in_builds is not None and 0.0 < design.in_builds <= design.value + 1.0
    exact = {**values, **{f"build_{name}": 0.0 for name in BuildErrors.__dataclass_fields__}}
    exact[MOUNT] = OWN_MOUNT
    perfect = judge(PHANTOM_PATH, exact, state, state).design
    assert perfect.in_builds == pytest.approx(perfect.value, abs=0.2)
    assert design.in_builds < perfect.in_builds


def _path(state, values) -> BuildablePath:
    scene = collection_adapter.asked_scene(PHANTOM_PATH, values, state_to_dict(state))
    own = path_judged(state, scene)
    return BuildablePath(own.state, scene)


def test_builds_repeat_and_grow_worse_with_the_errors(setting):
    path = _path(*setting)
    first, again = (simulated(path, BuildErrors(), 24, threads=1) for _ in range(2))
    assert first.at_least == again.at_least
    assert first.adjusted_at_least >= first.at_least - 1e-9
    none = simulated(path, NONE, 4, threads=1)
    assert none.at_least == pytest.approx(path.designed, abs=1e-6)
    large = replace(BuildErrors(), objective_mm=3.0, detector_mm=1.5)
    assert simulated(path, large, 24, threads=1).at_least < first.at_least


def test_one_error_at_a_time_and_where_the_light_goes(setting):
    path = _path(*setting)
    costs = one_at_a_time(path, BuildErrors())
    assert costs
    assert [loss.lost for loss in costs] == sorted((loss.lost for loss in costs), reverse=True)
    fates = collection_builds.where_light_goes(path)
    assert sum(fate.share for fate in fates) == pytest.approx(1.0)
    assert fates[0].share == pytest.approx(path.designed, abs=0.02)


def test_the_page_is_about_light_and_its_limits_and_not_about_images(setting, monkeypatch):
    monkeypatch.setattr(collection_builds, "BUILDS", 20)
    state, values = setting
    scene = collection_adapter.asked_scene(PHANTOM_PATH, values, state_to_dict(state))
    path = path_judged(state, scene).state
    designs = [ComparedDesign("first", "", path), ComparedDesign("second", "", path)]
    asked = json.loads(json.dumps(comparison_request(designs, PHANTOM_PATH, scene)))
    page = build_comparison_from_data(asked)
    for said in ("Which one to build", "What has to be right", "Where the light goes", "0.15 mm"):
        assert said in page, said
    text = re.sub(r"<(script|style).*?</\1>", "", page, flags=re.S)
    text = re.sub(r"<[^>]*>", " ", text)  # an embedded picture's letters are no words
    for imaging in ("Strehl", "MTF", "istortion", "Airy"):
        assert imaging not in text, imaging


def test_a_medium_left_behind_the_objective_changes_nothing_and_is_said(setting, monkeypatch):
    monkeypatch.setattr(collection_builds, "BUILDS", 4)
    state, values = setting
    scene = collection_adapter.asked_scene(PHANTOM_PATH, values, state_to_dict(state))
    dry = path_judged(state, scene)
    wet_bench = copy.deepcopy(state)
    wet_bench.elements[0].medium_after = "WATER"
    wet = path_judged(wet_bench, scene)
    assert wet.score == pytest.approx(dry.score) and wet.builds.at_least == dry.builds.at_least
    assert any("air behind the objective" in note for note in wet.notes)
    assert not any("air behind" in note for note in dry.notes)
    assert len(dry.builds.as_placed) == 4


def test_what_is_not_known_of_the_losses_is_said_on_the_page(setting, monkeypatch):
    monkeypatch.setattr(collection_builds, "BUILDS", 4)
    state, values = setting
    scene = collection_adapter.asked_scene(PHANTOM_PATH, values, state_to_dict(state))
    path = path_judged(state, scene).state
    (known,) = comparison_collection.study([("one", "")], [path], scene)
    assert comparison_collection._unknown_losses([known]) == []
    known.path.whole = replace(known.path.whole, reason="no data")
    (said,) = comparison_collection._unknown_losses([known])
    assert "no data" in said and "not known" in comparison_collection.fates_picture([known])


def test_errors_given_in_part_leave_the_others_as_they_start():
    plain = {"source": {"diameter_mm": 3.0, "numerical_aperture": 0.5}, "detector": {}}
    plain["parts"] = [{"kind": "lens"}, {"kind": "lens"}]
    made = scene_from_plain({**plain, "build_errors": {"lens_mm": 0.3}}).build_errors
    assert (made.objective_mm, made.lens_mm) == (0.5, 0.3)
    assert "a number is needed" in errors_problem(BuildErrors(lens_mm="much"))
