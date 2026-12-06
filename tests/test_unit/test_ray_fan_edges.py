"""A ray fan where a field's beam is cut (#228): its chief ray blocked, rays outside the image's
opening."""

import numpy as np
import pytest

from raycrafter.core import OpticalModel
from raycrafter.core.analysis import RAY_FAN_RAYS, compute_ray_fan, trace_fast
from raycrafter.core.state import BeamField
from tests.act508 import act508_model

MIDDLE = RAY_FAN_RAYS // 2


def lens_with_an_iris_that_cuts_the_chief_ray(iris_diameter_mm: float | None) -> OpticalModel:
    """A lens and a 15 degree beam. The iris behind the lens (19 mm across, 30 mm behind) is
    reached by the beam's centre 10.8 mm from the axis and by its lower edge about 7 mm from it,
    so it stops the chief ray and the upper half of the beam, and lets the lower part through."""
    model = act508_model()
    lens = model.state.elements[0]
    model.state.fields = [BeamField(diameter_mm=10.0, angle_deg=15.0)]
    if iris_diameter_mm is not None:
        model.insert_element(model.make_aperture(lens.back_z + 30.0, iris_diameter_mm))
    model.state.image_z = 310.0
    return model


def test_a_fan_is_drawn_against_the_chief_ray_even_where_an_aperture_blocks_it():
    cut = compute_ray_fan(lens_with_an_iris_that_cuts_the_chief_ray(19.0).state)
    free = compute_ray_fan(lens_with_an_iris_that_cuts_the_chief_ray(None).state)

    assert np.isnan(cut.tangential_error[MIDDLE])  # the blocked chief ray is not in the fan
    passing = np.isfinite(cut.tangential_error)
    assert 5 <= passing.sum() < MIDDLE  # the lower part of the beam
    np.testing.assert_allclose(cut.tangential_error[passing], free.tangential_error[passing])


def test_a_ray_that_lands_outside_the_images_opening_is_not_in_the_fan():
    model = act508_model()
    model.state.fields = [BeamField(diameter_mm=10.0, angle_deg=5.0)]
    model.autofocus()
    free = compute_ray_fan(model.state)
    chief_height_mm = trace_fast(model.state).chief_ray_image_points[0][1]
    edge_mm = abs(chief_height_mm) + 1e-6  # the chief ray's own distance from the axis
    model.set_image_semi_aperture(edge_mm)

    cut = compute_ray_fan(model.state)

    # With the opening's edge at the chief ray, the rays that land farther out are left out
    # (the 2e-6 keeps the rays at the edge itself out of the comparison).
    outside = free.tangential_error * np.sign(chief_height_mm) > 2e-6
    assert outside.any() and not outside.all()
    assert np.isnan(cut.tangential_error[outside]).all()
    np.testing.assert_allclose(cut.tangential_error[~outside], free.tangential_error[~outside])


def test_the_spot_keeps_the_rays_outside_the_opening():
    """Zemax's fan leaves them out, its spot operands do not (#228, #225)."""
    model = act508_model()
    model.state.fields = [BeamField(diameter_mm=10.0, angle_deg=5.0)]
    model.autofocus()
    free = trace_fast(model.state).spots[0]
    model.set_image_semi_aperture(0.01)
    assert trace_fast(model.state).spots[0].rms_radius == pytest.approx(free.rms_radius)
