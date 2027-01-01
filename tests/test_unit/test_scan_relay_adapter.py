"""The search for a scan lens and a tube lens together in the search window (#593): its form, and one
real search on a small table of lenses, from the values to the report."""

import json
import math
from dataclasses import replace

import pytest

from raycrafter.core import relay_lists, relay_to_buy, search_adapter
from raycrafter.core import scan_relay_adapter as adapter
from raycrafter.core.relay_measures import without_objective
from raycrafter.core.relay_request import checked_relay
from raycrafter.core.relay_search import find_scan_relays
from raycrafter.core.scan_relay_form import asked_in_words, onto_mirror
from raycrafter.core.search_forms import MIRROR_RELAY, SCAN_AND_TUBE
from raycrafter.core.search_objective import AS_ANGLE, NA
from raycrafter.core.search_report import BOUGHT, SIMPLE, report_from_plain, report_to_plain
from tests.small_relay_table import small_relay_catalog


def values_with(**changes) -> dict:
    return {**adapter.joined_form().starting_values(), **changes}


def mirror_values(**changes) -> dict:
    return {**adapter.joined_form(to_mirror=True).starting_values(), **changes}


def kept_values(goes_to: str) -> dict:
    """As one form for both goals gave them: the rows of both, and which of the two counts."""
    return {**mirror_values(), **values_with(goes_to=goes_to)}


def test_the_form_starts_with_a_relay_that_can_be_searched_for():
    form, values = adapter.joined_form(), values_with()
    assert form.problem(values) == ("", "") and form.sketch(values)
    request = adapter.request_of(values)
    assert request.back_aperture_mm == pytest.approx(2.0 * 12.5 * values[NA])
    assert request.objective_focal_mm == 12.5
    assert request.wavelengths_nm == (920.0, 980.0, 1040.0) and request.free_space_mm == 50.0
    assert "5\u00d7 wider" in form.hints(values)["back"]


def test_the_scan_angle_follows_from_the_objective_and_its_field():
    values = values_with(field_mm=1.0)
    slope = 0.5 / 12.5 * 20.0 / 4.0
    assert adapter.request_of(values).field_deg == pytest.approx(math.degrees(math.atan(slope)))


def test_the_drawing_shows_the_objective_of_the_bench():
    form = adapter.joined_form()

    def objective_of(**changes):
        drawn = form.sketch(values_with(**changes))
        return drawn.names[0].text, form.hints(values_with(**changes))["back"]

    assert objective_of()[0] == "objective, f = 12.5 mm"
    name, words = objective_of(angle_how=AS_ANGLE)
    assert name == "objective, f = 15 mm" and "shortest" not in words
    name, words = objective_of(back_mm=30.0)
    assert name == "objective, f = 15.8 mm" and "the shortest for it in air" in words


def test_the_form_for_a_next_mirror_says_nothing_of_an_objective():
    form = adapter.joined_form(to_mirror=True)
    values = mirror_values(next_mirror="GVS001")
    request = adapter.request_of(values)
    assert (request.back_aperture_mm, request.next_mirror, request.field_deg) == (4.0, "GVS001", 13)
    assert request.objective_focal_mm is None and form.problem(values) == ("", "")
    drawn = form.sketch(values)
    assert not drawn.names and drawn.planes[1].name == "next mirror"
    shown = [row for row in form.every_row if row.shown is None or row.shown(values)]
    hints = form.hints(values)
    said = [hints.get(row.key, row.hint) for row in shown]
    said += [form.asked(values), form.folded(values), str(form.outlook(values))]
    assert "objective" not in " ".join(said) and "back aperture" not in " ".join(said)
    assert not {"objective", "field", "back"} & {row.key for row in shown}


def test_each_goal_has_a_form_of_its_own_with_no_row_to_choose_it():
    to_objective, to_mirror = adapter.joined_form(), adapter.joined_form(to_mirror=True)
    assert (to_objective.key, to_mirror.key) == (SCAN_AND_TUBE, MIRROR_RELAY)
    assert to_mirror.name == "Relay one scan mirror onto the next"
    keys = [{row.key for row in form.every_row} for form in (to_objective, to_mirror)]
    assert not any("goes_to" in each for each in keys)
    assert keys[0] - keys[1] == {"back", "objective", "field"} and keys[1] - keys[0] == {"next"}
    rows = [f"{row.name} {row.hint}" for row in to_objective.every_row]
    assert "next mirror" not in " ".join([to_objective.sentence, *rows])


def test_between_mirrors_the_words_are_of_relay_lenses():
    said = []

    def stop():
        return True

    result = adapter.run(mirror_values(), said.append, stop)
    assert "Trying relay lens pairs" in said[0].stages and "tube" not in " ".join(said[0].stages)
    assert result.report.stopped
    said.clear()
    adapter.run(values_with(), said.append, stop)
    assert "Trying scan and tube lens pairs" in said[0].stages


@pytest.mark.parametrize("to_mirror", [False, True])
def test_each_form_starts_with_the_room_and_length_of_its_own_goal(to_mirror):
    values = adapter.joined_form(to_mirror).starting_values()
    assert values["room_mm"] == (18.0 if to_mirror else 50.0)
    assert values["longest"] == adapter._usual_length_mm(values) == (500.0 if to_mirror else 750.0)
    focal_mm = checked_relay(adapter.request_of(values)).scan_focal_mm
    assert focal_mm is not None and (focal_mm[1] == 100.0) == to_mirror


@pytest.mark.parametrize("goes_to", ["objective", "mirror"])
def test_values_kept_from_the_one_form_for_both_ask_for_the_same_as_before(goes_to):
    kept = kept_values(goes_to)
    assert onto_mirror(kept) == (goes_to == "mirror")
    now = mirror_values() if goes_to == "mirror" else values_with()
    kept.update(room_mm=now["room_mm"], longest=now["longest"])
    assert adapter.request_of(kept) == adapter.request_of(now)
    assert asked_in_words(kept) == asked_in_words(now)


@pytest.mark.parametrize(
    ("changes", "row"),
    [
        ({"field_mm": 1.3}, "field"),  # further than the scanner turns
        ({"angle_how": AS_ANGLE, "angle_deg": 14.0}, "angle"),
        ({"back_mm": 3.0}, "back"),
    ],
)
def test_what_cannot_be_asked_is_said_at_its_row(changes, row):
    where, why = adapter.joined_form().problem(values_with(**changes))
    assert where == row and why


@pytest.fixture(scope="module")
def searched():
    """What was told while a search on the small table ran, and its result."""
    told, asked = [], adapter.request_of
    with pytest.MonkeyPatch.context() as patch:
        catalog = small_relay_catalog()
        patch.setattr(
            adapter,
            "find_scan_relays",
            lambda request, _catalog, *others: find_scan_relays(
                replace(request, designs=1, as_built_builds=10, scan_focal_mm=(50.0, 50.0)),
                catalog,
                *others,
            ),
        )
        patch.setattr(relay_lists, "MIRROR_SHIFTS", relay_lists.MIRROR_SHIFTS[3:4])
        patch.setattr(relay_to_buy, "PAIRS_TO_BUY", 1)
        patch.setattr(relay_to_buy, "MIRROR_TRIALS", (0.0,))
        patch.setattr(search_adapter, "load_catalog", lambda: catalog)
        patch.setattr(adapter, "request_of", asked)
        values = values_with(from_nm=980.0, to_nm=980.0, angle_how=AS_ANGLE, angle_deg=13.0)
        values["most_lenses"] = 4
        result = adapter.run(values, told.append, lambda: False)
    return told, result


def test_a_search_from_values_to_report(searched):
    told, result = searched
    report = result.report
    assert [each.fraction for each in told] == sorted(each.fraction for each in told)
    first = next(each for each in told if each.best is not None)
    assert first.stage == 1 and first.can_finish  # while the lists are still made
    assert told[-1].best.low is not None  # judged as built
    apart, bought, plossls = report.beside  # at another magnification nothing symmetric
    assert (apart.kind, bought.kind, plossls.kind) == (SIMPLE, BOUGHT, SIMPLE)
    assert bought.title.startswith("Pre-built: fills ") and bought.title.endswith("%")
    facts = {fact.name: fact.value for fact in report.designs[0].facts}
    assert facts["Fills"].startswith("100") and "%" in facts["Beam moves by"]
    plain = json.loads(json.dumps(report_to_plain(report)))
    assert json.loads(json.dumps(report_to_plain(report_from_plain(plain)))) == plain


def test_a_design_is_drawn_up_to_the_objective_and_opened_with_it(searched):
    result = searched[1]
    design = result.report.designs[0]
    bench = result.benches[design.key]
    assert bench.elements[-1].is_paraxial  # it stands for the objective
    scanning, fixed = result.on_bench[design.key]
    assert scanning.name.startswith("CRS 8 kHz") and fixed.name.startswith("Fixed beams")
    assert scanning.state.elements[-1].paraxial_focal_length_mm == 15.0
    (sample,) = (fact for fact in design.facts if fact.name == "Scan at the sample")
    assert "f = 15 mm, assumed, as none was given" in sample.detail
    assert len(design.parts) == len(bench.elements) - 1 == len(design.lengths)
    assert design.lengths[-1].end_mm == without_objective(bench).image_z
    assert all(point.place_mm is None for point in design.curve.points)
    words = " ".join(design.notes) + " ".join(each.gain for each in design.adjustments)
    assert "camera" not in words


def test_a_search_that_is_ended_at_once_says_so():
    result = adapter.run(values_with(), lambda news: None, lambda: True)
    assert not result.report.designs and "ended the search" in result.report.why_nothing


def test_the_result_says_that_the_next_mirrors_housing_must_fit():
    asked = adapter.request_of(mirror_values(next_mirror="GVS001"))
    said = adapter._housing_words(asked)
    assert "housing fits behind the last lens" in said and "18 mm" in said
    assert adapter._housing_words(replace(asked, next_mirror=None)) == ""


def test_the_form_onto_a_mirror_says_whether_it_enlarges_the_beam():
    form = adapter.joined_form(to_mirror=True)
    values = {**form.starting_values(), "beam_mm": 3.0, "next_mm": 3.0}
    assert form.hints(values)["next"] == "keeps the beam's width (1:1)"
    assert form.outlook(values)[0][0] == "Keeps the beam's width (1:1)"
    wider = {**values, "next_mm": 8.0, "next_mirror": "QS7X-AG"}
    said = form.hints(wider)["next"]
    assert said.startswith("enlarges the beam 2.67\u00d7") and "TOO WIDE for this mirror" in said
    heading, words = form.outlook(wider)[0]
    assert heading == "Enlarges the beam 2.67\u00d7"
    assert "From 3 mm" in words and "to 8 mm" in words and "only work 1:1" in words
    assert "enlarges the beam 2.67\u00d7" in form.asked(wider)
    assert "up to" in form.hints({**wider, "next_mm": 6.0})["next"]
    narrower = {**values, "beam_mm": 8.0, "next_mm": 4.0}  # which the search refuses
    assert "enlarges the beam" not in form.hints(narrower)["next"] + str(form.outlook(narrower)[0])
    assert form.problem(narrower)[0] == "next"
    # Into an objective it always widens the beam, and says so at the back aperture
    into_objective = adapter.joined_form()
    assert "1:1" not in str(into_objective.outlook(into_objective.starting_values()))
