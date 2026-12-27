"""The Diesel2p mesoscope's published lenses (``core.diesel2p_design``): their paraxial properties at
910 nm against those worked out from the paper's tables with Optiland's indices."""

import numpy as np
import pytest

from raycrafter.core import diesel2p_design as design
from raycrafter.core import glass_catalogues

LENGTH_MM = 0.02  # the tolerance on a length


def focal_length_mm(lenses) -> float:
    return -1.0 / design.paraxial_matrix(lenses)[1, 0]


def test_the_relay_images_one_galvo_on_the_other_at_minus_one_and_is_afocal():
    whole = (
        design.gap_matrix(design.RELAY_TO_GALVO_MM)
        @ design.paraxial_matrix(design.relay_2_elements())
        @ design.gap_matrix(design.GALVO_TO_RELAY_MM)
    )
    assert whole[0, 0] == pytest.approx(-1.0, abs=0.001)
    assert whole[1, 1] == pytest.approx(-1.0, abs=0.001)
    assert -1.0 / whole[1, 0] == pytest.approx(1762.0, abs=5.0)  # 29 times its lenses' 60.9 mm


def test_the_second_half_of_the_relay_is_the_first_turned_round():
    rows = design.RELAY_2
    assert [row.radius for row in rows] == [-row.radius for row in reversed(rows)]
    assert [row.semi_diameter for row in rows] == [row.semi_diameter for row in reversed(rows)]
    between = [(row.thickness, row.glass) for row in rows[:-1]]
    assert between == between[::-1]


def test_the_scan_lens_is_the_first_half_of_the_relay():
    for scan, relay in zip(design.SCAN_LENS[:-1], design.RELAY_2):
        assert scan == relay
    assert focal_length_mm(design.scan_lens_elements()) == pytest.approx(60.94, abs=LENGTH_MM)


def test_the_tube_lens_and_the_magnification_onto_the_pupil():
    assert focal_length_mm(design.tube_lens_elements()) == pytest.approx(242.50, abs=LENGTH_MM)
    assert design.galvo_to_pupil_magnification() == pytest.approx(-3.979, abs=0.002)


def test_the_objective():
    matrix = design.paraxial_matrix(design.objective_elements())
    assert design.objective_focal_length_mm() == pytest.approx(30.43, abs=LENGTH_MM)
    assert -matrix[0, 0] / matrix[1, 0] == pytest.approx(10.173, abs=LENGTH_MM)  # behind the last
    front_focal_point_mm = matrix[1, 1] / matrix[1, 0]  # from the first vertex, + behind it
    assert front_focal_point_mm == pytest.approx(13.346, abs=LENGTH_MM)


def test_the_focus_is_where_the_paper_puts_the_sample():
    matrix = design.paraxial_matrix(design.objective_elements())
    in_air_mm = (
        design.OBJECTIVE_TO_COVERSLIP_MM
        + design.COVERSLIP_MM / design._index("N-BK7", 910.0)
        + design.TISSUE_MM / design._index(design.TISSUE_MEDIUM, 910.0)
    )
    assert -matrix[0, 0] / matrix[1, 0] == pytest.approx(in_air_mm, abs=LENGTH_MM)


def test_each_glass_is_the_makers_the_paper_means():
    rows = design.RELAY_2 + design.SCAN_LENS + design.TUBE_LENS + design.OBJECTIVE
    for glass in {row.glass for row in rows} - {""}:
        maker = "OHARA" if glass.startswith("S-") else "SCHOTT"
        assert glass_catalogues.find_glass(glass).catalogue == maker


def test_the_lenses_have_the_printed_faces_and_follow_each_other():
    lenses = design.objective_elements()
    assert len(lenses) == 6
    assert lenses[0].surface_semi_apertures_mm() == [22.0, 26.75]
    assert lenses[-1].surface_semi_apertures_mm() == [21.1, 10.0]
    printed_mm = sum(row.thickness for row in design.OBJECTIVE)
    assert lenses[-1].back_z == pytest.approx(printed_mm)
    assert lenses[0].is_negative and not lenses[1].is_negative
    assert np.all(np.diff([lens.z for lens in lenses]) > 0.0)
