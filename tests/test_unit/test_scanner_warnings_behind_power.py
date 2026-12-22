"""Scanner warnings on relays built by hand: the beam rating behind a lens (#485), and a scan in
the plane the off-axis parabolas fold in (#495)."""

from dataclasses import replace

import pytest

from raycrafter.core import examples, scanner_parts
from raycrafter.core.scan_fold_plane import fold_plane_warnings, scans_in_plane
from raycrafter.core.state import BeamField, PlacedMirror


def scanner_named(state, name: str) -> PlacedMirror:
    return next(
        element
        for element in state.elements
        if isinstance(element, PlacedMirror) and element.name == name
    )


def with_beam_mm(state, diameter_mm: float):
    state.fields = [
        replace(light, diameter_mm=diameter_mm) if isinstance(light, BeamField) else light
        for light in state.fields
    ]
    return state


def test_the_beam_behind_a_4f_relay_is_as_wide_as_its_magnification_makes_it() -> None:
    # f = 75 mm then f = 150 mm: the beam at the second galvo is twice as wide.
    state = examples.relay_4f_galvos_catalogue()
    second = scanner_named(state, "QS10Y-AG")
    heights = scanner_parts._marginal_ray_heights(state)

    width_mm = scanner_parts._beam_width_behind_power_mm(state, second, 3.5, heights)

    assert width_mm == pytest.approx(2 * 3.5, rel=0.01)


def test_a_galvo_behind_a_lens_warns_when_the_magnified_beam_is_too_wide() -> None:
    state = examples.relay_4f_galvos_catalogue()
    assert scanner_parts.beam_warnings(state) == []

    # 6 mm passes the first galvo (QS7X-AG: 7.6 mm at 5 degrees), but is about 12 mm at the
    # second, which passes 11.3.
    warnings = scanner_parts.beam_warnings(with_beam_mm(state, 6.0))

    assert len(warnings) == 1
    assert warnings[0].startswith("QS10Y-AG: the beam is about 11.9 mm across")


def test_the_rated_beam_still_counts_only_the_scanners_in_front_of_a_lens() -> None:
    state = examples.relay_4f_galvos_catalogue()
    in_front = scanner_parts.passing_beam_mm("QS7X-AG", None, (5.0,))

    assert scanner_parts.rated_beam_mm(state) == pytest.approx(in_front)


@pytest.mark.parametrize(
    ("scan_turn_deg", "fold_turn_deg", "in_plane"),
    [(90, 90, True), (90, 270, True), (0, 90, False), (180, 270, False), (30, 90, False)],
)
def test_a_scan_is_in_the_plane_when_it_is_nearer_the_fold_than_across_it(
    scan_turn_deg: float, fold_turn_deg: float, in_plane: bool
) -> None:
    assert scans_in_plane(scan_turn_deg, fold_turn_deg) is in_plane


def test_the_catalogue_pse_scans_across_the_oaps_and_is_not_warned_about() -> None:
    assert fold_plane_warnings(examples.parabolic_scan_engine_catalogue()) == []


def test_a_first_scanner_turned_into_the_oaps_plane_is_warned_about() -> None:
    state = examples.parabolic_scan_engine_catalogue()
    scanner_named(state, "QS7X-AG").turn_deg = 90.0

    warnings = scanner_parts.scanner_warnings(state)

    assert warnings == [
        "QS7X-AG scans in the plane the off-axis parabolas fold in: the relay corrects only "
        "a scan across it"
    ]
