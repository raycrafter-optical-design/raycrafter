"""What a search for a scan lens is asked (#593, recipe C): starting values and refusals."""

from dataclasses import replace

import pytest

from raycrafter.core.scan_lens_request import (
    ScanLensRequest,
    checked_scan,
    mirror_reach_mm,
    mirror_sentence,
    room_sentence,
    widest_beam_mm,
)
from raycrafter.core.scanner_parts import passing_beam_mm
from raycrafter.lenscatalog.scanners import find_scanner


def test_only_the_focal_length_is_needed():
    """The rest starts at the 8 kHz resonant scanner of the catalogue: 26 degrees peak to peak."""
    request = checked_scan(ScanLensRequest(50.0))
    assert request.field_deg == 13.0 and request.beam_diameter_mm == 4.0
    assert request.wavelengths_nm == (920.0, 980.0, 1040.0) and not request.colours_together
    assert request.most_mirror_distance_mm == 75.0 and request.longest_mm == 125.0
    assert request.least_room_behind_mm == 15.0 and request.largest_diameter_mm == 52.0
    assert request.clear_diameter_needed_mm == pytest.approx(
        5.4 + 2 * 18.0 * 0.23087, abs=0.01
    )  # the scanner's face
    assert checked_scan(request) == request  # as when a filled-in one is sent again


def test_the_scan_angle_may_be_given_instead_of_a_scanner():
    request = checked_scan(ScanLensRequest(60.0, scanner=None, field_deg=8.0))
    assert request.field_deg == 8.0 and mirror_sentence(request) == ""


def test_the_clear_aperture_of_the_mirror_counts_not_its_face():
    """7.2 x 5.0 mm of the CRS 8 kHz's 7.8 x 5.5 mm: a 4.5 mm beam stays on the face, not within
    what the maker calls clear."""
    assert find_scanner("CRS 8 kHz").mirrors[0].clear_aperture_mm == (5.0, 7.2)
    fits = mirror_sentence(checked_scan(ScanLensRequest(50.0)))
    assert "clear aperture takes a beam up to 4.3 mm" in fits and "stays whole and round" in fits
    wide = mirror_sentence(checked_scan(ScanLensRequest(50.0, beam_diameter_mm=4.5)))
    assert "WIDER THAN THAT (4.5 mm)" in wide
    far = mirror_sentence(checked_scan(ScanLensRequest(50.0, field_deg=15.0)))
    assert "DOES NOT TURN THE BEAM AS FAR AS THE" in far


def test_the_widest_beam_is_what_a_trace_through_the_scanner_gives():
    """The formula, given the whole face as clear, against ``passing_beam_mm`` (which rounds
    down to 0.1 mm); and a mirror whose LONG side lies along the shaft."""
    scanner = find_scanner("CRS 8 kHz")
    whole = replace(scanner.mirrors[0], clear_aperture_mm=(5.5, 7.8))
    traced_mm = passing_beam_mm("CRS 8 kHz", None, (13.0,))
    assert 0.0 <= widest_beam_mm(replace(scanner, mirrors=(whole,)), 13.0) - traced_mm < 0.1
    assert widest_beam_mm(find_scanner("QG4Y-AG"), 15.0) < 5.74 * 0.7071


def test_the_room_for_the_scanner_is_said_to_be_the_users_to_check():
    request = checked_scan(ScanLensRequest(50.0, least_mirror_room_mm=12.0))
    text = room_sentence(request)
    assert text.startswith("CHECK THE ROOM FOR THE SCANNER: 12 mm") and "take up 3.1 mm" in text
    assert mirror_reach_mm(request) == pytest.approx(3.9 * 0.78261, abs=1e-3)
    assert "take up" not in room_sentence(replace(request, scanner=None))


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"scanner": "CRS 9 kHz"}, "It has: .*CRS 8 kHz"),
        ({"scanner": None}, "Give the largest scan angle"),
        ({"field_deg": 0.0}, "scan angle must be more than 0"),
        ({"pupil_distance_mm": 30.0}, "The search chooses the distance"),
        ({"least_mirror_room_mm": 0.0}, "room for the scanner must be more than 0"),
        ({"least_mirror_room_mm": 80.0, "most_mirror_distance_mm": 60.0}, "less than the scanner"),
        ({"telecentric_limit_deg": -1.0}, "angle at the image must be more than 0"),
        ({"scan_law": "linear"}, "f-theta or f-tan-theta"),
        ({"fewest_lenses": 1}, "from 2 to 5"),
        ({"most_lenses": 6}, "from 2 to 5"),
        ({"beam_diameter_mm": float("nan")}, "beam"),
    ],
)
def test_what_makes_no_sense_is_refused_with_the_reason(change, message):
    with pytest.raises(ValueError, match=message):
        checked_scan(ScanLensRequest(50.0, **change))
