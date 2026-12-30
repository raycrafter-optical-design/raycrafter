"""The Gaussian light of a lens search (#632): its rays and weights against integrals, and the fast
formulas against RayCrafter's own analyses in the same light."""

import math
from dataclasses import replace

import numpy as np
import pytest

from raycrafter.core import fast_trace
from raycrafter.core.expander_request import ExpanderRequest, checked_expander
from raycrafter.core.lens_shapes import LensShapeTable
from raycrafter.core.oriented_lenses import lenses_for_search
from raycrafter.core.relay_measures import share_inside
from raycrafter.core.relay_request import RelayRequest, checked_relay, light_of
from raycrafter.core.scan_lens_request import ScanLensRequest, checked_scan
from raycrafter.core.search_pupil import (
    EVEN,
    GAUSSIAN,
    WEIGHTED_RAYS,
    fill_factor,
    light_sentence,
    lit_width_mm,
    radial_rule,
    search_pupil,
)
from raycrafter.core.searched_design import PlacedPart, build_design, measure
from raycrafter.core.state import BeamProfile
from tests.small_lens_table import NEAR_INFRARED_NM, small_catalog


@pytest.mark.parametrize("fill", [None, 0.5, 2.0 / 3.0, 0.8, 1.0, 3.0])
def test_the_rays_integrate_the_amplitude_of_the_light(fill):
    nodes, weights = np.polynomial.legendre.leggauss(300)
    square = (nodes + 1.0) / 2.0
    weights = weights if fill is None else weights * np.exp(-square / fill**2)
    weights = weights / weights.sum()
    places, shares = radial_rule(3, fill)
    for power in range(6):  # exact up to rho^10
        assert (shares * places**power).sum() == pytest.approx((weights * square**power).sum())

    pupil = search_pupil(fill)
    x, y, share = (each[:WEIGHTED_RAYS] for each in (pupil.x, pupil.y, pupil.weights))
    assert share.sum() == pytest.approx(1.0)
    coma = (x**2 + y**2) * y
    coma = coma - (share * coma * y).sum() / (share * y * y).sum() * y
    assert (share * coma**2).sum() == pytest.approx(pupil.coma_variance)
    assert (share * (x * y) ** 2).sum() == pytest.approx(pupil.oblique_astigmatism_variance)


def test_even_light_has_the_textbook_variances():
    pupil = search_pupil(None)
    assert pupil.shape_covariance[0, 0] == pytest.approx(4.0 / 45.0)
    assert pupil.shape_covariance[3, 3] == pytest.approx(1.0 / 12.0)
    assert pupil.coma_variance == pytest.approx(1.0 / 72.0)
    assert pupil.oblique_astigmatism_variance == pytest.approx(1.0 / 24.0)


def test_a_gaussian_beam_is_judged_out_to_what_cuts_it():
    assert lit_width_mm(4.0, GAUSSIAN) == pytest.approx(6.0)
    assert lit_width_mm(4.0, GAUSSIAN, [None, 5.0, 9.0]) == pytest.approx(5.0)
    assert lit_width_mm(4.0, EVEN, [3.0]) == pytest.approx(4.0)
    assert fill_factor(4.0, GAUSSIAN, 5.0) == pytest.approx(0.8)
    assert fill_factor(4.0, EVEN, 4.0) is None
    assert "5.0 mm" in light_sentence(4.0, GAUSSIAN, 5.0)


def test_the_searches_for_a_laser_start_with_a_gaussian_beam():
    scan = checked_scan(ScanLensRequest(focal_length_mm=50.0))
    assert scan.beam_profile == GAUSSIAN
    assert scan.beam_diameter_mm < scan.lit_diameter_mm < 1.5 * scan.beam_diameter_mm  # the CRS

    onto_mirror = checked_relay(
        RelayRequest(back_aperture_mm=4.0, beam_diameter_mm=4.0, next_mirror="GVS002")
    )
    light = light_of(onto_mirror)
    assert light.beam_mm == pytest.approx(4.0)
    assert 2.0 * light.semi_diameter_mm == pytest.approx(scan.lit_diameter_mm)

    # An objective's back aperture cuts the beam that fills it
    objective = checked_relay(RelayRequest(back_aperture_mm=20.0))
    assert objective.lit_diameter_mm == pytest.approx(20.0 / objective.magnification)

    expander = checked_expander(ExpanderRequest(beam_in_mm=2.0, wavelengths_nm=(980.0,), ratio=3.0))
    assert 2.0 * expander.light.semi_diameter_mm == pytest.approx(3.0)
    with pytest.raises(ValueError, match="beam profile"):
        checked_relay(replace(onto_mirror, beam_profile="flat"))


def test_light_inside_an_aperture():
    # On the axis: the integral of the brightness
    whole = 1.0 - math.exp(-2.0 * 1.5**2)
    wanted = (1.0 - math.exp(-2.0)) / whole
    assert share_inside(4.0, 6.0, 0.0, 2.0 / 3.0) == pytest.approx(wanted, abs=1e-3)
    assert share_inside(4.0, 6.0, 1.0, 2.0 / 3.0) < wanted
    # So wide a Gaussian is even light
    assert share_inside(5.0, 6.0, 0.7, 10.0) == pytest.approx(share_inside(5.0, 6.0, 0.7), abs=5e-3)


@pytest.mark.parametrize("fill", [2.0 / 3.0, 1.0])
def test_the_fast_trace_agrees_with_raycrafters_analyses(fill):
    light = fast_trace.Light(10.0, 3.0, NEAR_INFRARED_NM, False, fill_factor=fill)
    catalog = small_catalog()
    lenses = lenses_for_search(LensShapeTable(catalog), NEAR_INFRARED_NM, lambda part: None, 17.8)
    shape = [part.part_number for part in lenses.parts].index("ACT508-200-B")
    oriented = lenses.oriented
    number = np.flatnonzero((oriented.shape_index == shape) & oriented.reversed)[0]
    traced = fast_trace.trace(
        oriented, np.array([[number]]), np.zeros((1, 0)), np.array([150.0]), light
    )
    part = PlacedPart(catalog.find("ACT508-200-B").vendor, "ACT508-200-B", True)
    state = build_design(catalog, [part], [], 150.0, light, float(traced.focus_mm[0]))
    assert state.beam_profile == BeamProfile.GAUSSIAN
    assert state.gaussian_fill_factor == pytest.approx(fill)
    measures = measure(state, light, catalog)
    fast = traced.rms_waves[0][[0, 1, 3]].max(axis=1)
    np.testing.assert_allclose(measures.rms_wavefront_waves, fast, rtol=0.1, atol=0.004)


def test_what_is_lost_of_a_gaussian_beam_is_its_power():
    """A lens that cuts off the outer rays: the share of the power, not of the rays."""
    catalog = small_catalog()
    part = PlacedPart(catalog.find("ACT508-200-B").vendor, "ACT508-200-B", True)
    light = fast_trace.Light(30.0, 0.0, (980.0,), False, fill_factor=2.0 / 3.0)
    measures = measure(build_design(catalog, [part], [], 50.0, light, 190.0), light, catalog)
    even = replace(light, fill_factor=None)
    rays = measure(build_design(catalog, [part], [], 50.0, even, 190.0), even, catalog)
    clear_mm = catalog.find("ACT508-200-B").semi_aperture

    def power(radius_mm: float) -> float:
        return 1.0 - math.exp(-2.0 * (radius_mm / 20.0) ** 2)

    assert measures.light_through == pytest.approx(power(clear_mm) / power(30.0), abs=0.02)
    assert rays.light_through == pytest.approx((clear_mm / 30.0) ** 2, abs=0.05)


def test_a_beam_that_nearly_all_misses_is_refused():
    with pytest.raises(ValueError, match="far wider"):
        checked_scan(ScanLensRequest(focal_length_mm=50.0, beam_diameter_mm=60.0))
