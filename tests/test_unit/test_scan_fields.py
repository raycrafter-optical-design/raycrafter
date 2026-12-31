"""How the design report names, sums up and lays out the points of a scan."""

import re
from dataclasses import replace

import pytest

from raycrafter.core import OpticalModel, scanners
from raycrafter.core.examples import parabolic_scan_engine
from raycrafter.core.footprint_diagram import compute_footprint_diagram
from raycrafter.core.state import BeamField, ColourRule, OpticalState
from raycrafter.report import build_report_html, scan_fields
from raycrafter.report.footprint_figures import draw_footprint_diagram
from raycrafter.report.report_linked import field_legend_html

MINUS = "\u2212"


@pytest.fixture
def scan() -> OpticalState:
    """Two scanners of 10 degrees each way, 5 angles each: 25 scan points of one beam."""
    return parabolic_scan_engine()


def test_a_scan_point_is_named_by_its_angles_and_other_fields_by_number(scan):
    assert scan_fields.field_label(scan, 0) == f"Scan {MINUS}10\u00b0, {MINUS}10\u00b0"
    assert scan_fields.label_with_position(scan, 24) == "Scan +10\u00b0, +10\u00b0"
    sentence = scan_fields.with_labels(scan, "Field 24 cannot fill the stop")
    assert sentence == "Scan +10\u00b0, +10\u00b0 cannot fill the stop"
    plain = OpticalState(fields=[BeamField(), BeamField(angle_deg=5.0)])
    assert scan_fields.field_label(plain, 1) == "Field 1"
    assert scan_fields.label_with_position(plain, 1) == "Field 1 at +5.0 deg"
    assert scan_fields.with_labels(plain, "Field 1 is cut") == "Field 1 is cut"


def test_two_scanned_beams_keep_their_numbers_so_that_names_differ(scan):
    scan.fields += [replace(light, offset_mm=1.0) for light in scan.fields]
    names = [scan_fields.field_label(scan, index) for index in range(len(scan.fields))]
    assert len(set(names)) == 50 and names[25].startswith("Field 25 (scan ")
    assert scan_fields.scan_grid_html(scan).count("<table") == 2


def test_the_scan_is_summed_up_in_a_line_and_by_its_extremes(scan):
    summary = scan_fields.scan_summary_text(scan)
    assert summary == "X scan \u00b110\u00b0, Y scan \u00b110\u00b0, 25 scan points"
    shares = [1.0] * 25
    shares[7] = 0.5
    text = scan_fields.extreme_shares_html(scan, shares, ["#000000"] * 25)
    assert text.count("<span") == 2 and scan_fields.field_label(scan, 7) in text


def test_the_grid_is_laid_out_as_the_scan(scan):
    """X across and Y up: the highest Y angle in the top row, the lowest X angle on its left."""
    grid = field_legend_html(scan)
    rows = re.findall(r"<tr>(.*?)</tr>", grid)
    fields = [[int(each) for each in re.findall(r'data-field="(\d+)"', row)] for row in rows]
    assert [scan.fields[index].scan_angles_deg for index in fields[0]] == [
        (angle, 10.0) for angle in (-10.0, -5.0, 0.0, 5.0, 10.0)
    ]
    assert [len(row) for row in fields] == [5, 5, 5, 5, 5, 0]  # and the X angles below
    assert grid.count('class="scan-line"') == 10


def test_a_scan_pattern_with_gaps_leaves_places_of_the_grid_empty(scan):
    scanners.set_scan_pattern(scan, "lines_and_corners")
    grid = field_legend_html(scan)
    assert grid.count("scan-dot") == len(scan.fields) < 25
    assert grid.count("<td></td>") == 25 - len(scan.fields) + 1  # and the corner


def test_the_footprint_diagram_of_a_scan_has_a_key_of_its_colours_not_of_25_fields(scan):
    figure = draw_footprint_diagram(scan, compute_footprint_diagram(scan))
    words = [text.get_text() for text in figure.axes[0].get_legend().get_texts()]
    assert words[0] == "Y scan +10\u00b0" and len(words) == 5
    scan.colour_rule = ColourRule.CUSTOM  # no short key: each field is listed
    figure = draw_footprint_diagram(scan, compute_footprint_diagram(scan))
    assert len(figure.axes[0].get_legend().get_texts()) == 25


def test_the_footprint_card_has_the_plot_alone(scan):
    figure = draw_footprint_diagram(scan, compute_footprint_diagram(scan), plot_only=True)
    assert figure.axes[0].get_legend() is None and not figure.texts
    assert figure.axes[0].get_title() == ""


def test_the_report_of_a_scan_never_says_field_and_a_number(scan):
    model = OpticalModel(empty=True)
    model.state = scan
    page = build_report_html(model)
    shown = re.sub(r"<(script|style)\b.*?</\1>", "", page, flags=re.DOTALL)
    assert re.findall(r"\bField \d+", shown) == []
    assert "collimated beam, 790 nm; X scan" in shown
