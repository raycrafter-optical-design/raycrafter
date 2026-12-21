"""The scanner catalogue (#451): it loads, every mirror is complete, and the figures are right."""

from __future__ import annotations

import math

import pytest

from raycrafter.lenscatalog import scanners
from raycrafter.lenscatalog.scanners import (
    ScannerEntry,
    find_scanner,
    load_scanners,
    optical_angle_each_side_deg,
)

# Mirror extents (across the shaft x along it, mm) from the vendors' CSV of 2026-12-17, which was
# measured on the same STEP files by bounding box: a slip in the outline shows up as a difference.
CSV_EXTENTS_MM = {
    "GVS001": [(10.0, 8.0)],
    "GVS002": [(10.0, 8.0), (14.5, 8.5)],
    "GVS011/M": [(19.0, 15.5)],
    "GVS012/M": [(19.0, 15.5), (25.0, 16.0)],
    "QG4X-AG": [(6.73, 6.38)],
    "QG4Y-AG": [(8.20, 5.74)],
    "QG5X-AG": [(9.75, 6.75)],
    "QG5Y-AG": [(12.50, 8.50)],
    "QS7X-AG": [(12.75, 8.50)],
    "QS7Y-AG": [(16.77, 11.00)],
    "QS10X-AG": [(20.19, 13.72)],
    "QS10Y-AG": [(24.38, 17.78)],
    "QS15X-AG": [(29.49, 19.49)],
    "QS20X-AG": [(37.46, 24.31)],
    "QS30X-AG": [(55.17, 34.49)],
    "QS45X-AG": [(72.50, 44.00)],
    "QS15Y-AG": [(35.00, 24.00)],
    "QS20Y-AG": [(46.05, 29.26)],
    "QS30Y-AG": [(61.44, 43.00)],
    "QS45Y-AG": [(87.32, 61.68)],
    "QS10XY-AG": [(19.69, 13.21), (23.88, 17.27)],
    "QS15XY-AG": [(29.49, 19.49), (34.49, 23.50)],
    "QS20XY-AG": [
        (37.46, 24.31),
        (45.54, 28.75),
    ],  # X mirror: the QS20X-AG's (its CAD has a bare disc)
    "QS30XY-AG": [(55.17, 34.49), (60.93, 42.49)],
    "QS45XY-AG": [(72.50, 44.00), (87.32, 61.68)],
    "Saturn 1B-3mm": [(7.11, 5.77), (12.19, 5.08)],  # the CSV lists them in no beam order
    "Saturn 5B-5mm": [(10.40, 6.80), (19.51, 7.60)],
    "Saturn 9B-10mm": [(18.50, 12.60), (26.75, 15.70)],
}


def _extent(mirror) -> tuple[float, float]:
    """The sorted (long, short) extent of a polygon outline."""
    us = [vertex[0] for vertex in mirror.outline.vertices_mm]
    vs = [vertex[1] for vertex in mirror.outline.vertices_mm]
    return tuple(sorted((max(us) - min(us), max(vs) - min(vs)), reverse=True))


def _area(mirror) -> float:
    """A polygon outline's area (shoelace; positive when counter-clockwise)."""
    vertices = mirror.outline.vertices_mm
    return 0.5 * sum(
        vertices[i][0] * vertices[(i + 1) % len(vertices)][1]
        - vertices[(i + 1) % len(vertices)][0] * vertices[i][1]
        for i in range(len(vertices))
    )


def test_everything_loads_and_is_complete():
    catalogue = load_scanners()
    assert len(catalogue) >= 20
    for entry in catalogue.values():
        assert isinstance(entry, ScannerEntry)
        assert entry.kind in ("galvo", "resonant")
        assert len(entry.mirrors) in (1, 2)
        assert "datasheet_urls" not in entry.sources  # no web links to keep up (Rob, 261221)
        for mirror in entry.mirrors:
            assert mirror.thickness_mm > 0
            assert mirror.max_optical_angle_deg > 0
            assert mirror.pivot_depth_mm >= 0
            outline = mirror.outline
            if outline.kind == "polygon":
                assert len(outline.vertices_mm) >= 4
                assert _area(mirror) > 0  # counter-clockwise
            else:
                assert outline.kind == "ellipse"
                assert outline.width_mm > 0 and outline.length_mm > 0


def test_find_scanner_ignores_case():
    assert find_scanner("gvs002") is load_scanners()["GVS002"]
    with pytest.raises(KeyError):
        find_scanner("no such scanner")


def test_pairs():
    for entry in load_scanners().values():
        if entry.kind == "resonant":
            assert len(entry.mirrors) == 1
        elif entry.is_pair:
            assert len(entry.mirrors) == 2
            assert entry.pivot_spacing_mm > 0 and entry.face_spacing_mm > 0
            assert entry.face_spacing_mm < entry.pivot_spacing_mm
            assert entry.mirrors[0].turn_deg == 0.0
            assert entry.mirrors[1].turn_deg in (90.0, 270.0)
            # the second mirror catches the beam the first one walks: it is the larger
            assert _area(entry.mirrors[1]) > _area(entry.mirrors[0])
        else:
            assert len(entry.mirrors) == 1
            assert entry.pivot_spacing_mm is None


def test_which_way_the_light_runs_over_each_face():
    """Every pair measured has -1 for its first mirror and +1 for its second (the shafts and
    motors lie on opposite sides of the beam, ``measure_scanners.py``); a single takes -1."""
    for entry in scanners.load_scanners().values():
        expected = [-1, 1] if entry.is_pair else [-1]
        assert [mirror.travel_sign for mirror in entry.mirrors] == expected, entry.part_number


def test_gvs002_spacing_is_the_drawings():
    # Thorlabs' drawing of the GVS002 gives the mirror spacing as 10.5 mm.
    assert find_scanner("GVS002").pivot_spacing_mm == pytest.approx(10.5, abs=0.05)


def test_angle_conversions():
    # mechanical, each side: ScannerMAX Saturn "Rotation Angle +/- 27.5 Degrees, Maximum
    # (110 degrees optical)": 55 degrees optical to each side
    assert optical_angle_each_side_deg(27.5, "mechanical_each_side") == 55.0
    # optical, peak to peak: Novanta CRS 4 kHz, 24 degrees p-p: 12 each side
    assert optical_angle_each_side_deg(24.0, "optical_peak_to_peak") == 12.0
    # optical, each side: Thorlabs QS7 "Rated Excursion +/-22.5 deg Optical"
    assert optical_angle_each_side_deg(22.5, "optical_each_side") == 22.5
    with pytest.raises(ValueError):
        optical_angle_each_side_deg(1.0, "furlongs")
    catalogue = load_scanners()
    assert catalogue["Saturn 1B-3mm"].mirrors[0].max_optical_angle_deg == 55.0
    assert catalogue["CRS 4 kHz"].mirrors[0].max_optical_angle_deg == 12.0
    assert catalogue["CRS 8 kHz"].mirrors[0].max_optical_angle_deg == 13.0
    assert catalogue["CRS 12 kHz"].mirrors[0].max_optical_angle_deg == 5.0
    assert catalogue["QS7X-AG"].mirrors[0].max_optical_angle_deg == 22.5
    assert catalogue["GVS002"].mirrors[0].max_optical_angle_deg == 25.0  # +/-12.5 mechanical


@pytest.mark.parametrize("part_number", sorted(CSV_EXTENTS_MM))
def test_outlines_match_the_csv_extents(part_number):
    entry = find_scanner(part_number)
    expected = CSV_EXTENTS_MM[part_number]
    assert len(entry.mirrors) == len(expected)
    for mirror, (long_side, short_side) in zip(entry.mirrors, expected, strict=True):
        # The QS7XY-like mirrors that are merged with a clamp in the CAD are not in this table;
        # everything here is within 0.6 mm (the CSV was a bounding box of a different cut).
        measured_long, measured_short = _extent(mirror)
        assert measured_long == pytest.approx(long_side, abs=0.6)
        assert measured_short == pytest.approx(short_side, abs=0.6)
        # a polygon cutting corners off its bounding box fills most of it
        assert 0.6 * long_side * short_side < _area(mirror) <= long_side * short_side * 1.02


def test_resonant_ellipses():
    eight = find_scanner("CRS 8 kHz").mirrors[0].outline
    assert (eight.width_mm, eight.length_mm) == (5.5, 7.8)  # along the tilt is the longer
    assert find_scanner("CRS 4 kHz").mirrors[0].outline.width_mm == 12.7


def test_grs8_is_the_vantagepro_8_khz_resonant_scanner():
    """The GRS8-AG user guide: 7910 Hz, 7.8 x 5.5 mm elliptical beryllium mirror, +/-13 deg
    optical, 5 mm beam; its CAD plate is 2.286 mm thick with the shaft in the mid-plane."""
    entry = find_scanner("GRS8-AG")
    mirror = entry.mirrors[0]
    assert entry.kind == "resonant" and entry.resonant_frequency_hz == 7910
    assert (mirror.outline.width_mm, mirror.outline.length_mm) == (5.5, 7.8)
    assert mirror.max_optical_angle_deg == 13.0
    assert mirror.thickness_mm == pytest.approx(2.3, abs=0.02)
    assert mirror.pivot_depth_mm == pytest.approx(mirror.thickness_mm / 2)
    assert entry.max_beam_diameter_mm == 5.0


@pytest.mark.parametrize(
    ("part_number", "beam_mm"),
    [("QS10XY-AG", 10), ("QS15XY-AG", 15), ("QS20XY-AG", 20), ("QS30XY-AG", 30), ("QS45XY-AG", 45)],
)
def test_thorlabs_qs_pairs_rated_22_5_degrees_with_the_smaller_mirror_first(part_number, beam_mm):
    entry = find_scanner(part_number)
    assert entry.is_pair and entry.max_beam_diameter_mm == beam_mm
    assert [mirror.max_optical_angle_deg for mirror in entry.mirrors] == [22.5, 22.5]
    # the two plates are of one thickness and the pair's pivots are further apart than its faces
    assert entry.mirrors[0].thickness_mm == pytest.approx(entry.mirrors[1].thickness_mm, abs=0.05)
    assert entry.pivot_spacing_mm > entry.face_spacing_mm > 0


def test_the_qs45_y_mirror_is_a_convex_hull_of_the_cad_plate():
    """The CAD plate has a notch where its shaft enters; the outline fills it in (convex, and
    a little larger than the plate's own 4469 mm2)."""
    area = _area(find_scanner("QS45Y-AG").mirrors[0])
    assert 4469 < area < 4469 * 1.03


def test_outlines_are_convex():
    """Stage 2 can use a convex point-in-polygon test: report if any outline is not."""
    nonconvex = [
        name
        for name, entry in load_scanners().items()
        if not all(mirror.outline.convex for mirror in entry.mirrors)
    ]
    assert nonconvex == []
    # and the flag agrees with the vertices
    for entry in load_scanners().values():
        for mirror in entry.mirrors:
            vertices = mirror.outline.vertices_mm
            for i in range(len(vertices)):
                a, b, c = (
                    vertices[i],
                    vertices[(i + 1) % len(vertices)],
                    vertices[(i + 2) % len(vertices)],
                )
                turn = (b[0] - a[0]) * (c[1] - b[1]) - (b[1] - a[1]) * (c[0] - b[0])
                assert turn >= -1e-6


def test_module_does_not_need_cad_or_qt():
    assert "OCP" not in vars(scanners) and "PyQt6" not in vars(scanners)
    assert math.isfinite(find_scanner("QS45X-AG").mirrors[0].pivot_depth_mm)
