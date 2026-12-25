"""The tolerance report an agent reads from the open window: its format and the stale flag (#295)."""

import copy
import json
import math

import pytest

from raycrafter import Bench
from raycrafter.control.tolerance_report_view import (
    NO_REPORT_MESSAGE,
    OpenToleranceReport,
    ReportSnapshot,
    describe_open_report,
    design_changes,
    without_builds,
)
from raycrafter.control.tool_names import BACKGROUND_TOOL_NAMES, READ_ONLY_TOOL_NAMES
from raycrafter.control.tools import DesignTools
from raycrafter.core.model import OpticalModel
from raycrafter.core.state import state_from_dict, state_to_dict
from raycrafter.core.tolerance_advice import result_and_advice
from raycrafter.core.tolerance_analyses import run_tolerance_analysis
from raycrafter.report.tolerance_data import read_data
from raycrafter.report.tolerance_report import build_tolerance_report
from tests.test_unit.test_tolerance_tools import pair_model

QUICK = {"included_tolerances": ["decentre_mm"], "monte_carlo_builds": 3}


@pytest.fixture(scope="module")
def made():
    """A finished quick analysis of the pair, with every build, and the design it ran on."""
    tools = DesignTools(pair_model())
    result = tools.run_tolerance_analysis(include_builds=True, **QUICK)
    return result, state_to_dict(tools.model.state)


def snapshot_of(made, **kwargs) -> ReportSnapshot:
    result, design = made
    return ReportSnapshot(
        OpenToleranceReport(result, design, "2026-12-06T10:00:00", "window", **kwargs)
    )


def test_the_tool_is_cheap_and_read_only():
    assert "get_open_tolerance_report" in READ_ONLY_TOOL_NAMES
    assert "get_open_tolerance_report" not in BACKGROUND_TOOL_NAMES  # no recompute


def test_without_builds_drops_only_every_builds_values(made):
    result, _design = made
    short = without_builds(result)
    assert "per_build" in result["monte_carlo"]  # the input is not changed
    assert "per_build" not in short["monte_carlo"]
    assert short["monte_carlo"]["yield"] == result["monte_carlo"]["yield"]
    assert short["advice"] == result["advice"]
    no_monte_carlo = {"monte_carlo": None}
    assert without_builds(no_monte_carlo) is no_monte_carlo


def test_no_report_says_so_and_a_run_under_way_says_that(made):
    result, design = made
    none = describe_open_report(ReportSnapshot(), design)
    assert none == {"report_open": False, "message": NO_REPORT_MESSAGE}
    running = describe_open_report(ReportSnapshot(None, "37 % done: Monte Carlo"), design)
    assert running["report_open"] is False and "37 % done" in running["message"]
    report = OpenToleranceReport(result, design, "t", "window")
    newer = describe_open_report(ReportSnapshot(report, "37 % done: Monte Carlo"), design)
    assert newer["report_open"] is True and "37 % done" in newer["running"]


def test_an_open_report_has_the_same_numbers_as_the_analysis_tool_and_no_builds_by_default(made):
    result, design = made
    answer = describe_open_report(snapshot_of(made, file="/x/design_tolerance.html"), design)
    assert answer["report_open"] is True and answer["stale"] is False
    assert answer["stale_reason"] is None and answer["changed"] == []
    assert answer["source"] == "window" and answer["report_file"] == "/x/design_tolerance.html"
    assert answer["builds_included"] is False
    assert answer["result"] == without_builds(result)
    # Settings, sensitivities, yield and the verdict are all there, as run_tolerance_analysis has.
    shown = answer["result"]
    assert shown["tolerance_set"]["monte_carlo_builds"] == 3 and shown["tolerance_set"]["seed"]
    assert shown["sensitivity"] and shown["advice"]["quality"] and "yield" in shown["monte_carlo"]

    with_builds = describe_open_report(snapshot_of(made), design, include_builds=True)
    assert with_builds["builds_included"] is True
    assert len(with_builds["result"]["monte_carlo"]["per_build"]["worst_strehl"]) == 3


def test_asking_for_builds_that_were_not_kept_says_so(made):
    result, design = made
    kept = OpenToleranceReport(without_builds(result), design, "t", "background job 1")
    answer = describe_open_report(ReportSnapshot(kept), design, include_builds=True)
    assert answer["builds_included"] is False and "per-build" in answer["note"]


def test_the_report_is_stale_when_the_optics_or_the_tolerances_changed(made):
    _result, design = made
    snapshot = snapshot_of(made)
    moved = copy.deepcopy(design)
    moved["elements"][1]["z"] += 1.0
    answer = describe_open_report(snapshot, moved)
    assert answer["stale"] is True and answer["changed"] == ["elements"]
    assert "lenses" in answer["stale_reason"]

    wider = copy.deepcopy(design)
    wider["tolerances"]["decentre_mm"] = 0.2
    wider["fields"][1]["angle_deg"] = 3.0
    answer = describe_open_report(snapshot, wider)
    assert answer["changed"] == ["fields", "tolerances"]
    assert "fields" in answer["stale_reason"] and "tolerance set" in answer["stale_reason"]


def test_what_changes_no_number_does_not_make_the_report_stale(made):
    _result, design = made
    same = copy.deepcopy(design)
    same["selected_field_index"] = 1
    same["rays_per_field"] = 50
    same["elements"][0]["label"] = "collimator"
    same["elements"][0]["is_back_aperture"] = True
    same["assembly_names"] = {"3": "pair"}
    assert design_changes(design, same) == []
    assert describe_open_report(snapshot_of(made), same)["stale"] is False


def test_a_report_from_before_the_return_mirrors_tilt_is_not_stale(made):
    _result, design = made
    earlier = copy.deepcopy(design)
    del earlier["tolerances"]["return_mirror_tilt_deg"]
    assert design_changes(earlier, design) == []


def test_the_tool_reads_the_front_ends_report_and_the_models_design_now(made):
    result, design = made
    tools = DesignTools(OpticalModel(empty=True))
    tools.model.state = state_from_dict(design)
    assert tools.get_open_tolerance_report()["report_open"] is False  # no front end keeps one
    tools.report_source = lambda: snapshot_of(made)
    assert tools.get_open_tolerance_report()["stale"] is False
    tools.model.state.fields[1].angle_deg = 3.0
    answer = tools.get_open_tolerance_report()
    assert answer["stale"] is True and answer["changed"] == ["fields"]
    assert answer["result"]["advice"] == result["advice"]  # still what was made, not recomputed


def test_a_headless_bench_has_no_open_report():
    assert Bench(empty=True).open_tolerance_report()["report_open"] is False


def test_the_same_design_opened_again_or_recoloured_is_not_stale(tmp_path):
    """Opening a design gives its elements new ids, which the tolerance set's own entries use;
    a field's colour changes no number."""
    model = pair_model()
    model.set_element_tolerances(1, decentre_mm=0.02)
    model.set_tolerances(compensator_gaps=[0])
    made = state_to_dict(model.state)
    path = tmp_path / "pair.raycrafter"
    model.save_project(path)
    model.load_project(path)
    model.set_field_colour(1, "#123456")
    reopened = state_to_dict(model.state)
    assert reopened["elements"][1]["element_id"] != made["elements"][1]["element_id"]
    assert design_changes(made, reopened) == []

    model.set_element_tolerances(1, decentre_mm=0.03)
    assert design_changes(made, state_to_dict(model.state)) == ["tolerances"]
    model.set_element_tolerances(1, decentre_mm=0.02)
    model.set_tolerances(compensator_gaps=[])
    assert design_changes(made, state_to_dict(model.state)) == ["tolerances"]


# ------------------------------------------------------------- numbers read back from a page

HOSTILE_LABEL = '</script><script>alert(1)</script> <!-- "µ"'


@pytest.fixture(scope="module")
def page_and_state():
    """A report page of the pair, with a label that could break it, and what made it."""
    model = pair_model()
    model.set_label(0, HOSTILE_LABEL)
    tools = DesignTools(model)
    state = tools.changed_design(QUICK, None)
    result = run_tolerance_analysis(state)
    page = build_tolerance_report(result, HOSTILE_LABEL, state)
    return page, result, state


def test_a_page_gives_back_its_numbers_and_design(page_and_state):
    page, result, state = page_and_state
    assert HOSTILE_LABEL not in page  # nothing of it is written where it could run
    data = read_data(page)
    assert data is not None and data.title == HOSTILE_LABEL
    # The numbers the analysis tool gives, as JSON carries them (NaN stays NaN).
    assert json.dumps(data.result, sort_keys=True) == json.dumps(
        result_and_advice(result), sort_keys=True
    )
    assert data.design["elements"][0]["label"] == HOSTILE_LABEL
    assert data.design["elements"][0] == state_to_dict(state)["elements"][0]  # inf radii too
    assert design_changes(data.design, state_to_dict(state)) == []  # so not stale


def test_a_nan_in_the_numbers_survives(page_and_state):
    page, *_ = page_and_state
    start = page.index('id="tolerance-data">') + len('id="tolerance-data">')
    end = page.index("</script>", start)
    data = json.loads(page[start:end])
    data["result"]["extra"] = [float("nan"), float("inf")]
    edited = page[:start] + json.dumps(data).replace("<", "\\u003c") + page[end:]
    read = read_data(edited).result["extra"]
    assert math.isnan(read[0]) and read[1] == math.inf


@pytest.mark.parametrize(
    "damage",
    [
        lambda page: "<html><body>An earlier version's report</body></html>",
        lambda page: page[: page.index('id="tolerance-data">') + 40],  # cut short
        lambda page: page.replace('"format":1', '"format":99'),
        lambda page: page.replace('"format":1,', '"format":1,,'),
        lambda page: page.replace('"elements":[{', '"elements":[7,{', 1),
        lambda page: page.replace('"design":{', '"design":null,"was":{'),
        lambda page: page.replace('"result":{', '"result":[],"was":{'),
    ],
)
def test_a_page_without_numbers_or_damaged_gives_none(page_and_state, damage):
    page, *_ = page_and_state
    damaged = damage(page)
    assert damaged != page
    assert read_data(damaged) is None


def test_a_reopened_page_without_numbers_is_said_so(made):
    _result, design = made
    answer = describe_open_report(ReportSnapshot(unreadable_file="/x/old.html"), design)
    assert answer["report_open"] is False
    assert "/x/old.html" in answer["message"] and "no numbers" in answer["message"]
