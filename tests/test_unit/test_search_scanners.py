"""The scanners that the searches' forms offer (``core.search_scanners``)."""

import pytest

from raycrafter.core import scan_lens_adapter, scan_relay_adapter
from raycrafter.core.relay_request import checked_relay
from raycrafter.core.scan_lens_request import checked_scan
from raycrafter.core.search_scanners import NOT_LISTED, angle_within_reach
from raycrafter.lenscatalog.scanners import load_scanners

FORMS = {
    "scan lens": (scan_lens_adapter.joined_form(), scan_lens_adapter.request_of, checked_scan),
    "into an objective": (
        scan_relay_adapter.joined_form(),
        scan_relay_adapter.request_of,
        checked_relay,
    ),
    "onto a mirror": (
        scan_relay_adapter.joined_form(to_mirror=True),
        scan_relay_adapter.request_of,
        checked_relay,
    ),
}


@pytest.fixture(params=FORMS)
def form_and_light(request):
    """A form, and how wide the light is that a search judges with its values."""
    form, request_of, check = FORMS[request.param]
    return form, lambda values: check(request_of(values)).lit_diameter_mm


def box(form, key):
    return next(each for row in form.rows for each in row.boxes if each.key == key)


def test_every_single_scanner_of_the_catalogue_can_be_chosen(form_and_light):
    form, light_mm = form_and_light
    singles = {name for name, entry in load_scanners().items() if not entry.is_pair}
    choices = box(form, "scanner").choices
    assert {name for name, _words in choices} == singles | {""}
    assert choices[-1] == ("", NOT_LISTED) and choices[0][0] == "CRS 4 kHz"
    values = form.starting_values()
    assert values["scanner"] == "CRS 8 kHz"
    for name in singles:
        chosen = {**values, "scanner": name, "angle_deg": 5.0}
        assert light_mm(chosen) > 0.0 and "wide and turns it up to" in form.hints(chosen)["scanner"]


def test_the_scan_angle_stays_within_what_the_scanner_does():
    follows = angle_within_reach(13.0)
    found = [follows({"scanner": name}) for name in ("CRS 4 kHz", "CRS 8 kHz", "CRS 12 kHz")]
    assert found == [12.0, 13.0, 5.0]
    assert follows({"scanner": "QS10X-AG"}) == follows({"scanner": ""}) == 13.0


def test_one_that_is_not_listed_cuts_the_beam_as_one_that_is(form_and_light):
    form, light_mm = form_and_light
    values = {**form.starting_values(), "beam_mm": 4.0, "angle_deg": 5.0}
    by_hand = {**values, "scanner": "", "mirror_mm": 5.4}  # the face of a CRS 8 kHz
    assert light_mm(by_hand) == pytest.approx(
        light_mm({**values, "scanner": "CRS 8 kHz"}), abs=0.05
    )
    assert light_mm({**by_hand, "mirror_mm": 3.0}) == 3.0
    assert "too wide" in form.hints({**by_hand, "mirror_mm": 3.0})["beam"]
    assert "Look up the widest beam" in form.hints(by_hand)["scanner"]


def test_its_width_is_asked_for_only_then_and_older_searches_had_no_limit(form_and_light):
    form, light_mm = form_and_light
    width = box(form, "mirror_mm")
    assert width.shown({"scanner": ""}) and not width.shown({"scanner": "CRS 8 kHz"})
    values = {**form.starting_values(), "scanner": "", "angle_deg": 5.0}
    unlimited = {**values, "mirror_mm": 100.0}
    older = {key: value for key, value in values.items() if key != "mirror_mm"}
    assert light_mm(older) == light_mm(unlimited)
    assert width.before(older) == pytest.approx(1.5 * values["beam_mm"])
