"""The angle of incidence against image height (#229), on an ideal lens."""

import numpy as np
import pytest

from raycrafter.core import examples
from raycrafter.core.placement import make_paraxial_lens
from raycrafter.core.state import OpticalState
from raycrafter.core.telecentricity import AFOCAL_REASON, compute_incident_angles

FOCAL_LENGTH_MM = 100.0
LENS_Z_MM = 100.0


def ideal_lens(pivot_z_mm: float) -> OpticalState:
    """An ideal lens imaging beams of up to 5 degrees, which pivot at ``pivot_z_mm`` (the
    source plane)."""
    state = OpticalState(
        elements=[make_paraxial_lens(FOCAL_LENGTH_MM, LENS_Z_MM)],
        image_z=LENS_Z_MM + FOCAL_LENGTH_MM,
        source_z=pivot_z_mm,
    )
    state.fields[0].diameter_mm = 4.0
    state.fields[0].angle_deg = 5.0
    return state


def test_beams_pivoting_at_the_lens_meet_the_image_at_their_own_angle():
    # The chief ray goes straight through the centre of the lens, to a height f tan(theta).
    result = compute_incident_angles(ideal_lens(pivot_z_mm=LENS_Z_MM))
    np.testing.assert_allclose(result.angles_deg[0], result.field_angles_deg, atol=1e-6)
    np.testing.assert_allclose(
        result.image_height_mm, FOCAL_LENGTH_MM * np.tan(np.radians(result.field_angles_deg))
    )


def test_beams_pivoting_at_the_front_focal_point_are_telecentric():
    result = compute_incident_angles(ideal_lens(pivot_z_mm=LENS_Z_MM - FOCAL_LENGTH_MM))
    assert result.largest_chief_angle_deg == pytest.approx(0.0, abs=1e-6)
    # The marginal rays converge at the same angle at every height, on either side.
    rim_deg = np.degrees(np.arctan(2.0 / FOCAL_LENGTH_MM))
    np.testing.assert_allclose(np.abs(result.angles_deg[1:]), rim_deg, rtol=1e-3)
    assert np.all(result.angles_deg[1] * result.angles_deg[2] < 0.0)


def test_a_collimated_output_has_none():
    result = compute_incident_angles(examples.galilean_beam_expander())
    assert result.unavailable_reason == AFOCAL_REASON
