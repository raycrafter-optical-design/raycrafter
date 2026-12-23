"""The equivalent Airy radius of a Gaussian beam follows what really cuts it (#506).

The widths expected are worked out here from the diffraction integral over the lit pupil, summed on
a grid, not from ``beam_profile.equivalent_airy_ratio``.
"""

import math
from functools import lru_cache

import numpy as np
import pytest
from scipy.optimize import brentq

from raycrafter.control.tools import DesignTools
from raycrafter.core import (
    OpticalModel,
    apertures,
    encircled_energy,
    placement,
    plot_geometry,
    polychromatic,
    wavefront_results,
)
from raycrafter.core.analysis import trace_fast
from raycrafter.core.spots import airy_radius, airy_ring, single_airy_radius
from raycrafter.core.state import BeamField
from raycrafter.report import comparison_metrics, report_header
from tests.act508 import act508_model
from tests.test_unit.test_scanner_face import rectangle_bench

FOCAL_LENGTH_MM = 100.0


@lru_cache
def half_width(light_over_waist: float) -> float:
    """Where the image of an evenly phased disc falls to half its peak (any unit), its amplitude
    that of a Gaussian beam: exp(-(a r)^2) at r disc radii, a the disc's radius over the 1/e^2
    radius."""
    line = np.linspace(-1.0, 1.0, 401)
    x, y = np.meshgrid(line, line)
    inside = x**2 + y**2 <= 1.0
    x, y = x[inside], y[inside]
    amplitude = np.exp(-(light_over_waist**2) * (x**2 + y**2))

    def less_half(along: float) -> float:
        return (amplitude @ np.cos(along * x) / amplitude.sum()) ** 2 - 0.5

    return brentq(less_half, 0.1, 6.0 if light_over_waist > 1.5 else 3.8)


def expected_ratio(light_over_waist: float) -> float:
    """The equivalent Airy radius over the Airy radius."""
    return half_width(light_over_waist) / half_width(0.0)


def cut_beam(aperture_mm: float, fill_factor: float = 1.0, profile: str = "gaussian"):
    """A 10 mm beam through an aperture into an ideal 100 mm lens."""
    model = OpticalModel(empty=True)
    model.state.fields = [BeamField(diameter_mm=10.0)]
    model.set_beam_profile(profile)
    model.set_gaussian_fill_factor(fill_factor)
    lens = placement.make_paraxial_lens(FOCAL_LENGTH_MM, z=30.0, diameter_mm=40.0)
    model.state.elements.extend([apertures.make_aperture(20.0, aperture_mm), lens])
    model.state.image_z = 30.0 + FOCAL_LENGTH_MM
    return model


def shown_radii_um(model: OpticalModel) -> dict[str, float]:
    """The Airy radius each place shows."""
    state = model.state
    settled = trace_fast(state).spot
    dragged = trace_fast(state, exact_lit_pupil=False).spot
    judged_mm, _name = report_header.airy_scale(settled, False)
    return {
        "spot circle, status bar": 1000.0 * airy_ring(state, settled).x_mm,
        "while dragged": 1000.0 * airy_ring(state, dragged).x_mm,
        "through focus": 1000.0 * single_airy_radius(state, settled),
        "PSF": wavefront_results.compute_psf(state).airy_radius_um,
        "encircled energy": encircled_energy.compute_encircled_energy(state).airy_radius_um,
        "colours": polychromatic.compute_polychromatic_spot(state).airy_radius_um,
        "report": 1000.0 * judged_mm,
        "agent": DesignTools(model).get_summary()["spots"][0]["airy_radius_um"],
    }


@pytest.mark.parametrize(
    ("aperture_mm", "fill_factor", "light_over_waist"),
    [
        (4.0, 1.0, 0.4),  # the issue's: 1.014, where the label said 1.10
        (4.0, 0.5, 0.8),  # 1.06, where it said 1.50
        (4.0, 2.0, 0.2),
        (20.0, 1.0, 1.0),  # wider than the beam: cut at the beam's own edge, 1.10
        (20.0, 0.5, 2.0),
    ],
)
def test_every_radius_shown_is_that_of_the_light_that_gets_through(
    aperture_mm, fill_factor, light_over_waist
):
    ratio = expected_ratio(light_over_waist)
    gaussian = shown_radii_um(cut_beam(aperture_mm, fill_factor))
    uniform = shown_radii_um(cut_beam(aperture_mm, profile="uniform"))
    radius_mm = 0.5 * min(aperture_mm, 10.0)
    wavelength_um = cut_beam(aperture_mm).state.fields[0].wavelength_um
    airy_um = 0.61 * wavelength_um / math.sin(math.atan(radius_mm / FOCAL_LENGTH_MM))
    for place, radius_um in gaussian.items():
        assert radius_um / uniform[place] == pytest.approx(ratio, rel=2e-3), place
        assert radius_um == pytest.approx(airy_um * ratio, rel=0.01), place


def test_the_comparison_table_uses_it_too():
    model = act508_model()
    model.set_beam_profile("gaussian")
    state = model.state
    beam_mm = state.fields[0].diameter_mm
    front_z = state.elements[0].z - 10.0
    state.elements.insert(0, apertures.make_aperture(front_z, 0.4 * beam_mm))
    spot = trace_fast(state).spot
    assert spot.light_fill_factor == pytest.approx(2.5, rel=0.01)
    ratio = comparison_metrics.design_metrics(state)["RMS radius over the Airy radius"]
    expected_mm = airy_radius(spot) * expected_ratio(0.4)
    assert ratio == pytest.approx(spot.rms_radius / expected_mm, rel=2e-3)


def test_the_spot_view_reaches_the_circle():
    model = cut_beam(4.0)  # a point: the circle sets the view
    spot = trace_fast(model.state).spot
    view_um = plot_geometry.spot_view_half_width_um([spot], spot)
    circle_um = 1.2 * 1000.0 * airy_radius(spot) * expected_ratio(0.4)
    smallest_um = plot_geometry.MIN_SPOT_HALF_WIDTH_UM
    expected_um = max(smallest_um, min(circle_um, 3.0 * smallest_um))
    assert view_um == pytest.approx(expected_um, rel=2e-3)


@pytest.mark.parametrize(
    ("beam_over_face", "light_over_waist"),
    [
        (1.0, 1.0),  # cut by the face at the 1/e^2 radius
        (2.0, 0.5),  # overfilled: nearly even
        (0.5, 1.5),  # wholly on the face: rays out to 1.5 of its 1/e^2 radii
    ],
)
@pytest.mark.parametrize("fill_factor", [1.0, 0.5])
def test_a_scanned_beam_is_cut_by_the_face_or_at_its_rays_reach(
    beam_over_face, light_over_waist, fill_factor
):
    """The design's fill factor does not describe a scanned beam, whose width is its 1/e^2
    diameter."""
    face_mm = 4.0
    model = OpticalModel(empty=True)
    mirror = model.add_mirror(turn_deg=90.0)
    mirror.z, mirror.diameter_mm = 40.0, face_mm
    model.set_beam_profile("gaussian")
    model.set_gaussian_fill_factor(fill_factor)
    model.state.fields[0].diameter_mm = beam_over_face * face_mm
    model.set_mirror_scan(0, max_angle_deg=0.0, angle_count=1, pivot_depth_mm=0.0)
    model.state.elements.append(
        placement.make_paraxial_lens(FOCAL_LENGTH_MM, z=90.0, diameter_mm=40.0)
    )
    model.state.image_z = 90.0 + FOCAL_LENGTH_MM
    wavelength_um = model.state.fields[0].wavelength_um
    radius_mm = light_over_waist * 0.5 * beam_over_face * face_mm
    airy_um = 0.61 * wavelength_um / math.sin(math.atan(radius_mm / FOCAL_LENGTH_MM))
    for place, radius_um in shown_radii_um(model).items():
        assert radius_um == pytest.approx(airy_um * expected_ratio(light_over_waist), rel=0.01), (
            place
        )


def test_the_circle_does_not_jump_when_an_overfilled_rectangle_settles():
    model = rectangle_bench(6.0, "gaussian", scan_deg=0.0)
    radii = shown_radii_um(model)
    assert max(radii.values()) == pytest.approx(min(radii.values()), rel=0.01)


def test_each_field_has_the_radius_of_its_own_light():
    """The aperture cuts the first field's beam and not the second's; the third misses it."""
    model = cut_beam(4.0)
    model.state.fields = [
        BeamField(diameter_mm=10.0),
        BeamField(diameter_mm=3.0),
        BeamField(diameter_mm=3.0, offset_mm=8.0),
    ]
    cut, whole, blocked = trace_fast(model.state).spots
    assert cut.light_fill_factor == pytest.approx(2.5, rel=0.01)
    assert whole.light_fill_factor == pytest.approx(1.0)
    assert not blocked.has_light
    assert single_airy_radius(model.state, blocked) is None
    assert airy_ring(model.state, blocked) is None


def test_uniform_light_keeps_the_airy_radius():
    spot = trace_fast(cut_beam(4.0, profile="uniform").state).spot
    assert spot.light_fill_factor is None
