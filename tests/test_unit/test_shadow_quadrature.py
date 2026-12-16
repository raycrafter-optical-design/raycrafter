"""The RMS spot of a pupil that an obstruction shadows (#410, ``shadow_quadrature``).

The spot's Gauss-Legendre rings (``spot_pupil``) are exact for a whole pupil, but a shadow's
edge falls between two of them: the Newtonian's RMS spot read 0.84 % low. These check the rays
laid out over the lit part of the pupil instead, against closed forms and dense traces.

Defocus over an obstructed pupil, in closed form. A perfect (ideal) lens of focal length f
takes a collimated beam of radius a; the image plane is delta behind the focus. A ray through
the pupil at (x, y) (normalised to a) heads for the focus, so it lands at -(a delta / f) (x, y):
the spot is the lit pupil, scaled by s = a delta / f. Over a uniformly lit unit disc with a
round hole of radius b centred at (0, d), with area A = pi (1 - b^2):

- the centroid is at y_c = -(pi b^2 d) / A = -b^2 d / (1 - b^2) (the hole's moment taken off);
- the mean of r^2 is [pi / 2 - (pi b^4 / 2 + pi b^2 d^2)] / A (the hole's second moment about
  the origin is that about its centre, pi b^4 / 2, plus pi b^2 d^2);
- so RMS^2 / s^2 = [1/2 - b^4 / 2 - b^2 d^2] / (1 - b^2) - y_c^2, which for a centred hole
  (d = 0) is (1 + b^2) / 2.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from raycrafter import Bench
from raycrafter.core import obstructions, shadow_quadrature
from raycrafter.core.analysis import trace_fast
from raycrafter.core.beam_profile import ray_weights
from raycrafter.core.optic_builder import build_optic
from raycrafter.core.placement import make_paraxial_lens
from raycrafter.core.ray_launch import launch_rays, trace_rays, transmitted
from raycrafter.core.state import BeamField, OpticalState

BEAM_MM, FOCAL_MM, DEFOCUS_MM = 10.0, 100.0, 2.0


def defocused_lens(hole_radius: float, hole_centre: float, **settings) -> OpticalState:
    """A perfect lens at z = 20 mm with the image plane ``DEFOCUS_MM`` behind its focus, and
    an obstruction at z = 10 mm whose body is a disc of ``hole_radius`` of the beam's radius,
    centred ``hole_centre`` of it above the axis; no vanes unless given."""
    state = OpticalState(elements=[], fields=[BeamField(diameter_mm=BEAM_MM, wavelength_nm=500.0)])
    state.source_gap_locked = False
    state.elements.append(make_paraxial_lens(FOCAL_MM, 20.0, 25.4))
    obstruction = {
        "diameter_mm": hole_radius * BEAM_MM,
        "centre_y_mm": hole_centre * BEAM_MM / 2.0,
        "vane_count": 0,
        **settings,
    }
    state.elements.insert(0, obstructions.make_obstruction(10.0, **obstruction))
    state.image_z = 20.0 + FOCAL_MM + DEFOCUS_MM
    return state


def defocus_rms_mm(hole_radius: float, hole_centre: float) -> float:
    """The closed form of the module docstring."""
    b, d = hole_radius, hole_centre
    centroid = -(b**2) * d / (1.0 - b**2)
    mean_square = (0.5 - b**4 / 2.0 - b**2 * d**2) / (1.0 - b**2) - centroid**2
    scale_mm = BEAM_MM / 2.0 * DEFOCUS_MM / FOCAL_MM
    return scale_mm * math.sqrt(mean_square)


def dense_rms_mm(state: OpticalState, field_index: int = 0, rings: int = 150) -> float:
    """The RMS spot radius (mm) from equal-area rays: ``rings`` rings evenly spaced in r^2,
    2 ``rings`` rays round each, each ring turned a little against the last so that no line of
    rays follows a vane. Every ray stands for the same area; those blocked are left out."""
    optic = build_optic(state)
    light = state.fields[field_index]
    radius = np.sqrt((np.arange(rings) + 0.5) / rings)
    turn = (np.arange(rings) * 0.618034) % 1.0
    angle = 2.0 * np.pi * (np.arange(2 * rings)[None, :] + turn[:, None]) / (2 * rings)
    pupil_x = (radius[:, None] * np.cos(angle)).ravel()
    pupil_y = (radius[:, None] * np.sin(angle)).ravel()
    rays = trace_rays(optic, launch_rays(state, light, optic, pupil_x, pupil_y))
    through = transmitted(rays)
    x, y = np.asarray(rays.x)[through], np.asarray(rays.y)[through]
    weight = ray_weights(state, light, pupil_x, pupil_y)[through]
    centre_x, centre_y = np.average(x, weights=weight), np.average(y, weights=weight)
    return float(np.sqrt(np.average((x - centre_x) ** 2 + (y - centre_y) ** 2, weights=weight)))


def newtonian(angle_deg: float, **inputs) -> Bench:
    """The Newtonian instrument (#369), 200 mm F/5 with its diagonal's offset off unless given,
    under a 200 mm beam at 550 nm and ``angle_deg``, at prime focus."""
    bench = Bench(empty=True)
    bench.add_instrument("newtonian", **{"offset": "off", **inputs})
    bench.set_field(0, diameter_mm=200.0, angle_deg=angle_deg, wavelength_nm=550.0)
    return bench


# ------------------------------------------------------------------------ closed forms


def test_the_closed_form_is_right_for_an_open_pupil():
    """With no hole the defocused spot is the pupil scaled: RMS s / sqrt(2) (no obstruction
    traced, so the plain quadrature of ``spot_pupil`` gives it)."""
    state = defocused_lens(0.0, 0.0)
    spot = trace_fast(state).spots[0]
    assert spot.rms_radius == pytest.approx(defocus_rms_mm(0.0, 0.0), rel=1e-6)


@pytest.mark.parametrize(
    "hole_radius, hole_centre",
    [
        # What ``spot_pupil``'s rings alone gave (#410):
        (0.25, 0.0),  # 1.2 % high: the innermost ring, in the shadow, counted as all of it
        (0.17, 0.0),  # 1.4 % low: a shadow inside the innermost ring, which saw none of it
        (0.25, 0.3),  # 0.7 % low: a hole off the axis
    ],
)
def test_a_defocused_spot_through_a_holed_pupil_matches_the_closed_form(hole_radius, hole_centre):
    state = defocused_lens(hole_radius, hole_centre)
    spot = trace_fast(state).spots[0]
    assert spot.rms_radius == pytest.approx(defocus_rms_mm(hole_radius, hole_centre), rel=2e-4)
    # The measuring rays stand for the lit part of the pupil: 1 - b^2 of it. Less exactly for
    # a hole off the middle, which the spokes that graze its sides sample coarsely.
    assert spot.weight.sum() == pytest.approx(1.0 - hole_radius**2, rel=1e-3)


def test_a_vane_takes_its_strip_of_the_light():
    """Four vanes 0.5 mm wide across the annulus from 0.25 to 1 of a 5 mm radius: each takes
    a strip of 0.5 x (5 - 1.25) mm of the pupil (its ends' slight curve aside)."""
    state = defocused_lens(0.25, 0.0, vane_count=4, vane_width_mm=0.5, vane_angle_deg=45.0)
    spot = trace_fast(state).spots[0]
    beam_area_mm2 = math.pi * (BEAM_MM / 2.0) ** 2
    strips_mm2 = 4 * 0.5 * (BEAM_MM / 2.0) * (1.0 - 0.25)
    expected = 1.0 - 0.25**2 - strips_mm2 / beam_area_mm2
    assert spot.weight.sum() == pytest.approx(expected, rel=2e-3)
    assert spot.rms_radius == pytest.approx(dense_rms_mm(state), rel=1e-3)


# ---------------------------------------------------------------------- the Newtonian


def test_the_newtonian_rms_spot_matches_a_dense_trace():
    """#410: the Newtonian (200 mm F/5, defaults, offset off, 550 nm) at 0.25 degrees read
    8.812 um, 0.84 % below the 8.886 um that dense traces converge to (8.884 um from 400 rings
    of 800 equal-area rays; #369 gave 8.88). At 0.5 degrees, 18.044 against 18.085 um."""
    spots = [newtonian(angle).spots()[0] for angle in (0.25, 0.5)]
    assert spots[0].rms_radius * 1e3 == pytest.approx(8.886, rel=2e-3)
    assert spots[1].rms_radius * 1e3 == pytest.approx(18.085, rel=2e-3)


def test_a_newtonian_with_its_diagonal_offset_matches_a_dense_trace():
    """With the offset on, the shadow is off the axis, and at 0.5 degrees off the pupil's
    middle too; against a dense trace of equal-area rays, live."""
    bench = newtonian(0.5, offset="on")
    state = bench._evaluated()
    assert bench.spots()[0].rms_radius == pytest.approx(dense_rms_mm(state, rings=200), rel=1e-3)


def test_an_obstruction_that_misses_the_beam_changes_nothing():
    """The rays laid out round a shadow that falls outside the beam are a whole pupil's, so
    the RMS spot is that of the plain quadrature (``spot_pupil``) to within its exactness."""
    clear = newtonian(0.25)
    clear.detach_instrument(0)
    clear.delete_element(0)  # the diagonal's shadow
    missed = newtonian(0.25)
    missed.detach_instrument(0)
    missed.set_obstruction(0, diameter_mm=1.0, centre_y_mm=100.0, vane_count=0)
    expected = clear.spots()[0].rms_radius
    assert missed.spots()[0].rms_radius == pytest.approx(expected, rel=1e-5)
    assert missed.spots()[0].measuring_ray_count == shadow_quadrature.SPOKES * (
        shadow_quadrature.RINGS
    )
