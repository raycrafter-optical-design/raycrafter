"""Zernike coefficients of the wavefront (#504): the polynomials and their order, known values
from a paraxial lens with chosen aberrations, and the designs that are refused.

Known values: over the unit disc, with Noll's RMS-normalised polynomials,
rho^4 = 1/3 + (1/(2 sqrt 3)) Z4 + (1/(6 sqrt 5)) Z11, and
rho^3 sin(theta) = (2/3) rho sin(theta) + (1/3) (3 rho^3 - 2 rho) sin(theta)
= (1/3) Z3 + (1/(3 sqrt 8)) Z7. So W040 = 1 wave gives |Z4| = 0.2887, |Z11| = 0.0745, and coma
W131 = 1 wave in a field along y gives |Z7| = 0.1179, whatever else is there.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest
from optiland.zernike.noll import ZernikeNoll

from raycrafter import Bench
from raycrafter.core import OpticalModel
from raycrafter.core.cylinders import CYLINDER_REASON
from raycrafter.core.pupil_quadrature import polar_nodes
from raycrafter.core.zernike import (
    CUT_PUPIL_REASON,
    TERM_COUNT,
    compute_zernike,
    zernike_terms,
    zernike_values,
)

sys.path.insert(0, str(Path(__file__).parent))
from test_aberrated_lens import lens_bench  # noqa: E402

# The Noll index of each (n, m), from Noll (1976) and Zemax's "Zernike Standard" listing.
NOLL_ORDERS = {
    1: (0, 0),
    2: (1, 1),
    3: (1, -1),
    4: (2, 0),
    5: (2, -2),
    6: (2, 2),
    7: (3, -1),
    8: (3, 1),
    9: (3, -3),
    10: (3, 3),
    11: (4, 0),
    12: (4, 2),
    13: (4, -2),
    14: (4, 4),
    15: (4, -4),
    16: (5, 1),
    17: (5, -1),
    18: (5, 3),
    19: (5, -3),
    20: (5, 5),
    21: (5, -5),
}


def test_the_terms_are_in_nolls_order():
    terms = zernike_terms()
    assert len(terms) == TERM_COUNT
    assert {term.noll_index: (term.radial_order, term.azimuthal_order) for term in terms} == (
        NOLL_ORDERS
    )
    assert [term.noll_index for term in terms] == list(range(1, TERM_COUNT + 1))
    assert terms[10].name == "Spherical"
    assert terms[6].name == "Coma y"


def test_the_polynomials_are_orthonormal_over_the_quadrature_points():
    x, y, share = polar_nodes()
    values = np.array([zernike_values(term, x, y) for term in zernike_terms()])
    assert (values * share) @ values.T == pytest.approx(np.eye(TERM_COUNT), abs=1e-12)


def test_the_polynomials_are_optilands_noll_polynomials():
    x, y, _ = polar_nodes()
    radius, angle = np.hypot(x, y), np.arctan2(y, x)
    optiland = ZernikeNoll(num_terms=TERM_COUNT)
    for term in zernike_terms():
        n, m = term.radial_order, term.azimuthal_order
        assert optiland._index_to_number(n, m) == term.noll_index
        theirs = np.asarray(optiland.get_term(1.0, n, m, radius, angle))
        assert zernike_values(term, x, y) == pytest.approx(theirs, abs=1e-12)


def test_spherical_aberration_gives_defocus_and_spherical_alone():
    result = compute_zernike(lens_bench({"W040": 1.0}).state)
    assert not result.unavailable_reason
    coefficients = np.abs(result.coefficients_waves)
    assert coefficients[3] == pytest.approx(1.0 / (2.0 * math.sqrt(3.0)), rel=1e-4)
    assert coefficients[10] == pytest.approx(1.0 / (6.0 * math.sqrt(5.0)), rel=1e-4)
    others = np.delete(coefficients, [0, 3, 10])
    assert others.max() < 1e-6
    # Zemax's sign (#505): W040 > 0 is a positive wavefront error at the rim, so both terms are
    # positive, as Zemax's Zernike listing gives them for a lens whose Seidel W040 is positive.
    assert result.coefficients_waves[3] > 0 and result.coefficients_waves[10] > 0
    assert result.residual_rms_waves < 1e-6
    # The RMS of rho^4 about its mean: sqrt(1/5 - 1/9).
    assert result.rms_waves == pytest.approx(math.sqrt(1 / 5 - 1 / 9), rel=1e-4)


def test_coma_in_a_field_along_y_is_y_coma_and_y_tilt():
    model = lens_bench({"W131": 1.0})
    model.select_field(1)  # 5 degrees along y: the lens's full field
    result = compute_zernike(model.state)
    coefficients = np.abs(result.coefficients_waves)
    assert coefficients[6] == pytest.approx(1.0 / (3.0 * math.sqrt(8.0)), rel=1e-3)
    assert coefficients[2] == pytest.approx(1.0 / 3.0, rel=1e-3)  # tilt y, about the chief ray
    assert np.delete(coefficients, [0, 2, 6]).max() < 1e-3


def test_the_squares_of_the_terms_and_residual_add_up_to_the_rms():
    model = lens_bench({"W040": 0.7, "W131": -0.4, "W222": 0.3, "W220": 0.5})
    model.select_field(1)
    result = compute_zernike(model.state)
    from_terms = np.sum(result.coefficients_waves[1:] ** 2) + result.residual_rms_waves**2
    assert math.sqrt(from_terms) == pytest.approx(result.rms_waves, rel=1e-9)
    as_dict = result.to_dict()
    assert len(as_dict["terms"]) == TERM_COUNT
    assert as_dict["terms"][10] == {
        "j": 11,
        "n": 4,
        "m": 0,
        "name": "Spherical",
        "waves": (round(float(result.coefficients_waves[10]), 6)),
    }


@pytest.mark.parametrize("field_index", [0, 1])
def test_a_perfect_wavefront_has_terms_of_zero_not_a_refusal(field_index):
    """A perfect wavefront's RMS and its steps from ray to ray are both rounding; it is not
    refused as jumping (review before main: the plain paraxial lens at 5 degrees was)."""
    model = lens_bench(None)
    model.select_field(field_index)
    result = compute_zernike(model.state)
    assert not result.unavailable_reason
    assert np.abs(result.coefficients_waves).max() < 1e-6


def test_a_pupil_cut_by_the_lens_rim_is_refused():
    model = lens_bench({"W040": 1.0})
    model.state.selected_field.diameter_mm = 25.0  # wider than the 20 mm lens
    result = compute_zernike(model.state)
    assert result.unavailable_reason == CUT_PUPIL_REASON
    assert result.coefficients_waves.size == 0
    assert result.to_dict()["note"] == CUT_PUPIL_REASON


def test_a_central_obstruction_is_refused():
    model = lens_bench({"W040": 1.0})
    model.insert_element(model.make_obstruction(20.0, diameter_mm=4.0, vane_count=0))
    assert compute_zernike(model.state).unavailable_reason == CUT_PUPIL_REASON


def test_a_cylindrical_lens_is_refused():
    from raycrafter.api import Bench

    bench = Bench(empty=True)
    bench.add_lens("LJ1567L1-A", front_z_mm=20.0)  # a cylinder, f = +100 mm
    bench.set_field(0, diameter_mm=5.0)
    bench.autofocus()
    result = compute_zernike(bench.state())
    assert result.unavailable_reason == CYLINDER_REASON


def test_a_light_guide_is_refused():
    model = lens_bench({"W040": 1.0})
    model.set_light_guide(0.4, 0.05)
    assert compute_zernike(model.state).unavailable_reason


def test_a_collimated_output_is_fitted_against_a_plane_wave():
    # A Keplerian telescope of two lenses of 100 mm, the first with spherical aberration.
    model = lens_bench({"W040": 1.0})
    model.insert_element(model.make_paraxial_lens(100.0, 250.0, 25.0, None))
    model.state.image_z = 300.0
    result = compute_zernike(model.state)
    assert not result.unavailable_reason
    assert result.collimated
    # Not exactly W040's: the aberrated rays reach the second lens a little off their paraxial
    # heights, so the output wavefront is rho^4 of a slightly remapped pupil (2.5 % here).
    assert abs(result.coefficients_waves[10]) == pytest.approx(
        1.0 / (6.0 * math.sqrt(5.0)), rel=0.05
    )


@pytest.mark.parametrize(
    ("height_mm", "zemax_waves"),
    [
        (0.0, {3: 0.0, 4: 0.7424, 7: 0.0, 11: 0.1918}),
        (1.5, {4: 0.7942, 7: -0.1450}),
        (3.0, {3: -0.8162, 4: 0.9494, 7: -0.2897}),
    ],
)
def test_the_plane_wave_is_at_the_exit_pupil_as_zemaxs_is(height_mm, zemax_waves):
    """#509: an AC254-050-A sends an object to infinity through an 8 mm stop, 49.5 mm in front of
    the image plane. Zemax's Zernike Standard terms (the evaluation's design
    ``objective_at_infinity_AC254-050-A``); against a plane wave at the image plane they were 3 to
    7 % smaller."""
    bench = Bench(empty=True)
    bench.add_lens("AC254-050-A", front_z_mm=50.00651590596633)  # the object at its front focus
    stop = bench.add_aperture(front_z_mm=62.00651590596633, diameter_mm=8.0)
    bench.set_stop(stop.index)
    bench.set_image_z(111.50651590596633)
    bench.set_finite_object()
    bench.set_field(0, height_y_mm=height_mm, wavelength_nm=555.0)
    bench.set_fields_fill_stop(True)

    result = bench.zernike(0)

    assert result.collimated
    for noll_index, expected in zemax_waves.items():
        assert result.coefficients_waves[noll_index - 1] == pytest.approx(expected, abs=1e-4)


def test_the_bench_and_the_agent_tool_give_the_same_terms():
    from raycrafter.api import Bench
    from raycrafter.control.tool_names import READ_ONLY_TOOL_NAMES
    from raycrafter.control.tools import DesignTools

    bench = Bench()
    result = bench.zernike()
    assert result.coefficients_waves.shape == (TERM_COUNT,)
    assert "get_zernike" in READ_ONLY_TOOL_NAMES
    reply = DesignTools(OpticalModel()).get_zernike()
    assert [term["waves"] for term in reply["terms"]] == [
        term["waves"] for term in result.to_dict()["terms"]
    ]
    assert reply["convention"].startswith("Noll")


def test_the_report_has_the_zernike_card_and_both_plots_draw():
    from raycrafter.report import build_report_html
    from raycrafter.report.figures import draw_named_plot

    model = OpticalModel()
    page = build_report_html(model)
    assert 'data-key="zernike"' in page
    assert "Z11 Spherical" in page  # the triangle's words
    for kind in ("zernike", "zernike_triangle"):
        figure = draw_named_plot(model.evaluated_state(), kind)
        assert figure.axes
    # A cut pupil: the card is left out.
    model.state.selected_field.diameter_mm = 60.0  # wider than the 50.8 mm lens
    assert 'data-key="zernike"' not in build_report_html(model)


def test_the_map_and_fan_have_zemaxs_sign():
    """#505: RayCrafter's OPD had the opposite sign to Zemax's. With W040 = 1 wave at the
    paraxial focus the OPD at the rim is +1 wave (from the chief ray), and the map agrees."""
    from raycrafter.core.wavefront_map import compute_opd_fan, compute_wavefront_map

    state = lens_bench({"W040": 1.0}).state
    fan = compute_opd_fan(state)
    assert fan.tangential_waves[0][0] == pytest.approx(1.0, abs=0.01)
    assert fan.tangential_waves[0][-1] == pytest.approx(1.0, abs=0.01)
    assert np.nanmax(compute_wavefront_map(state).opd_waves) == pytest.approx(1.0, abs=0.05)
