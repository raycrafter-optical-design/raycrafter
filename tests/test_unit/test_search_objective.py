"""The largest angle from an objective and its field of view, in the searches' forms (#593)."""

from __future__ import annotations

import math

import pytest

from raycrafter.core import search_objective as objective
from raycrafter.core.scan_relay_form import scan_and_tube_form
from raycrafter.core.search_forms import tube_lens_form
from raycrafter.core.tube_lens_adapter import request_of

NIKON_12 = {objective.MAGNIFIES: 12.0, objective.FIELD_MM: 1.5}


def tube_values(**changes) -> dict:
    return {**tube_lens_form().starting_values(), **NIKON_12, **changes}


def test_a_nikon_12x_and_a_field_of_1_5_mm():
    values = tube_values()
    assert objective.objective_focal_mm(values) == pytest.approx(16.67, abs=0.005)
    assert objective.largest_angle_deg(values) == pytest.approx(2.58, abs=0.005)
    assert request_of(values).field_deg == objective.largest_angle_deg(values)
    hints = tube_lens_form().hints(values)
    assert "16.67 mm" in hints[objective.OBJECTIVE] and "nothing else" in hints[objective.OBJECTIVE]
    assert "2.58\u00b0" in hints[objective.ANGLE] and "18.0 mm across" in hints[objective.ANGLE]


def test_a_typed_angle_is_the_angle_and_no_objective_is_asked_for():
    values = tube_values(**{objective.ANGLE_HOW: objective.AS_ANGLE, "angle_deg": 4.0})
    assert request_of(values).field_deg == 4.0
    assert objective.tube_lens_mm(values) is None
    rows = {row.key: row for row in tube_lens_form().rows}
    assert not rows[objective.OBJECTIVE].shown(values) and not rows[objective.FIELD].shown(values)
    assert rows[objective.ANGLE].boxes[1].shown(values)
    assert "Nikon" not in tube_lens_form().asked(values)


@pytest.mark.parametrize(
    ("maker", "tube_mm"),
    [
        ("Nikon", 200.0),
        ("Leica", 200.0),
        ("Olympus / Evident", 180.0),
        ("Zeiss", 164.5),
        ("Thorlabs", 200.0),
        ("Mitutoyo", 200.0),
    ],
)
def test_the_tube_lens_is_the_makers_own(maker, tube_mm):
    values = tube_values(**{objective.MAKER: maker})
    assert objective.tube_lens_mm(values) == tube_mm
    assert objective.magnification_words(values, tube_mm) == ""
    assert objective.BY_NAME[maker].source
    # A focal length that no page of the maker's gives is said to be one, beside the objective
    words = objective.objective_words(values)
    assert (f"not confirmed by {maker}" in words) == (maker == "Zeiss")
    said = " ".join(heading for heading, _words in tube_lens_form().outlook(values))
    assert (f"taken to be {tube_mm:g} mm" in said) == (maker == "Zeiss")


def test_another_tube_lens_changes_the_magnification():
    words = objective.magnification_words(tube_values(), 100.0)
    assert words.startswith("magnifies 6\u00d7")


def test_the_back_aperture_follows_the_numerical_aperture_only():
    assert objective.back_aperture_mm(tube_values()) is None
    assert objective.back_aperture_mm(tube_values(**{objective.NA: 0.3})) == 10.0


def test_too_wide_a_field_is_said_at_its_row():
    row, why = tube_lens_form().problem(tube_values(**{objective.FIELD_MM: 40.0}))
    assert row == objective.FIELD and "30\u00b0" in why


def test_the_mirror_turns_by_the_angle_at_the_objective_times_the_widening():
    form = scan_and_tube_form()
    values = {**form.starting_values(), **NIKON_12, "beam_mm": 4.0, "back_mm": 16.0}
    at_mirror = math.degrees(math.atan(4.0 * 0.75 / (200.0 / 12.0)))
    assert f"{at_mirror:.1f}\u00b0 at the mirror" in form.hints(values)[objective.ANGLE]
    assert "2.58\u00b0 at the objective" in form.hints(values)[objective.ANGLE]
    assert form.sketch(values) and form.asked(values)
