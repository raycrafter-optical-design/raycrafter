"""What a tolerance analysis tried and what it took as perfect (#614), and a mirror's tolerances
(#613)."""

import pytest

from raycrafter.control.tools import DesignTools
from raycrafter.core.model import OpticalModel
from raycrafter.core.project_file import load_project, save_project
from raycrafter.core.tolerance_analyses import run_tolerance_analysis
from raycrafter.core.tolerance_coverage import SET_TO_ZERO, SHIMMED, checked_parts
from raycrafter.core.tolerance_terms import error_terms
from raycrafter.core.tolerances import mirror_tolerances
from raycrafter.report.tolerance_checked import (
    checked_table_html,
    draw_checked,
    not_checked_words,
)
from raycrafter.report.tolerance_report import build_tolerance_report
from raycrafter.report.tolerance_summary import _drivers
from tests.return_pass_benches import double_pass_bench

PARABOLA = 1
IRIS, FOLD = 0, 1  # of ``folded_bench``
NOTHING = dict(decentre_mm=0.0, tilt_deg=0.0, turn_deg=0.0, focal_length_percent=0.0, gap_mm=0.0)


def engine() -> OpticalModel:
    model = OpticalModel(empty=True)
    model.add_instrument("parabolic_scan_engine", {})
    return model


def folded_bench() -> DesignTools:
    """An iris, a fold mirror and an achromat: quick to analyse."""
    tools = DesignTools(OpticalModel(empty=True))
    tools.add_mirror()
    tools.add_aperture(20.0)
    tools.add_lens("AC254-100-A")
    return tools


def parts_of(state, gaps=()):
    return checked_parts(state, error_terms(state, list(gaps)), list(gaps))


def test_every_mirror_of_the_scan_engine_is_tried():
    parts = parts_of(engine().state)
    assert [part.kind for part in parts[:5]] == [
        "Source",
        "Scanning mirror",
        "Off-axis parabola",
        "Off-axis parabola",
        "Scanning mirror",
    ]
    assert not any(part.is_unchecked_optic for part in parts)
    parabola = {"decentre_x_mm", "decentre_y_mm", "decentre_z_mm", "tilt_x_deg", "tilt_y_deg"}
    parabola |= {"turn_deg", "gap_mm", "focal_length_percent"}
    assert set(parts[2].tried) == parabola
    assert set(parts[1].tried) == parabola - {"focal_length_percent"}  # flat
    assert not_checked_words(parts) == ""


def test_a_part_with_nothing_tried_is_named_and_marked():
    model = engine()
    model.set_element_tolerances(PARABOLA, **NOTHING)
    parts = parts_of(model.state)
    unchecked = [part for part in parts if part.is_unchecked_optic]
    assert [part.element_index for part in unchecked] == [PARABOLA]
    assert unchecked[0].not_tried["tilt_deg"] == SET_TO_ZERO
    assert unchecked[0].name in not_checked_words(parts)
    assert 'class="unchecked"' in checked_table_html(parts)
    figure = draw_checked(model.state, parts, {}, [])
    words = " ".join(text.get_text() for axes in figure.axes for text in axes.texts)
    assert "NOT CHECKED" in words and all(part.name.split()[0] in words for part in parts)


def test_only_a_gap_tried_still_counts_as_taken_as_perfect():
    model = engine()
    model.set_tolerances(included_tolerances=["gap_mm"])
    assert all(part.is_unchecked_optic for part in parts_of(model.state) if part.bends_light)


def test_a_shimmed_gap_is_said_to_be_adjusted():
    model = engine()
    assert parts_of(model.state, [PARABOLA])[PARABOLA + 1].not_tried["gap_mm"] == SHIMMED


def test_every_element_is_listed_and_a_part_met_twice_once():
    tools = folded_bench()
    parts = parts_of(tools.model.state)
    assert [part.element_index for part in parts] == [-1, 0, 1, 2]
    iris = parts[IRIS + 1]
    assert iris.kind == "Aperture" and parts[FOLD + 1].kind == "Fold mirror"
    assert iris.is_taken_as_perfect and not iris.is_unchecked_optic and iris.reason
    twice = double_pass_bench().model.state
    indices = [part.element_index for part in parts_of(twice)]
    assert indices == sorted(set(indices)) and len(indices) < len(twice.elements) + 1


def test_the_report_and_its_numbers_say_what_was_checked():
    tools = folded_bench()
    tools.set_element_tolerances(FOLD, **{k: 0.0 for k in ("decentre_mm", "tilt_deg", "turn_deg")})
    state = tools.model.state
    result = run_tolerance_analysis(state, monte_carlo=False)
    listed = result.to_dict()["checked_parts"]
    assert [part["taken_as_perfect"] for part in listed] == [False, True, True, False]
    page = build_tolerance_report(result, "Folded", state)
    assert "What was checked" in page and "live-banner not-checked" in page
    assert "(1 part not checked)" in page
    tools.set_element_tolerances(FOLD, reset=True)
    result = run_tolerance_analysis(state, monte_carlo=False)
    assert "live-banner not-checked" not in build_tolerance_report(result, "Folded", state)


def test_a_mirrors_tolerances_are_the_mounts_unless_it_has_its_own(tmp_path):
    model = engine()
    tolerances = mirror_tolerances(model.state, PARABOLA)
    mounting = model.state.tolerances
    assert (tolerances.decentre_mm, tolerances.tilt_deg) == (
        mounting.decentre_mm,
        mounting.tilt_deg,
    )
    assert tolerances.turn_deg == mounting.tilt_deg and tolerances.focal_length_percent == 1.0
    assert tolerances.basis["decentre_mm"].startswith("assumed")
    model.set_element_tolerances(PARABOLA, turn_deg=0.02)
    path = tmp_path / "engine.raycrafter"
    save_project(model.state, path)
    assert mirror_tolerances(load_project(path), PARABOLA).turn_deg == 0.02


@pytest.mark.parametrize("name", ["wedge_deg", "centre_thickness_mm", "focal_length_percent"])
def test_a_flat_mirror_is_refused_a_tolerance_it_has_no_use_for(name):
    with pytest.raises(ValueError, match="flat mirror"):
        folded_bench().set_element_tolerances(FOLD, **{name: 0.1})


def test_x_and_y_are_named_together_only_where_they_cost_the_same():
    """Of a parabola, a tilt about x costs ten times one about y: "each" would be false."""
    model = engine()
    model.set_tolerances(included_tolerances=["tilt_deg"])
    for index in (0, 2, 3, 4):
        model.set_element_tolerances(index, tilt_deg=0.0)
    result = run_tolerance_analysis(model.state, monte_carlo=False)
    words = _drivers(result)
    assert len(words) == 2 and not any("each" in each for each in words)
    assert "tilt x" in words[0] and "tilt y" in words[1]
