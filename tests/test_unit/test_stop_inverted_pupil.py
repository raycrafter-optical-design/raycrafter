"""Pupil coordinates mean the entrance pupil, also when the stop is its inverted image (#212)."""

import numpy as np
import pytest

from raycrafter.core import analysis
from raycrafter.core.state import ObjectPoint
from raycrafter.core.stop import filled_stop
from tests.test_unit.test_stop import at_source, at_stop, bench, fill


def relay_and_iris(inverting: bool, angle_deg: float = 0.0):
    """Two f = 100 mm lenses 200 mm apart (a 4f relay turns a beam upside down) and a 5 mm
    iris behind them; a single f = 100 mm lens, which does not, for ``inverting`` False."""
    if inverting:
        model = bench(
            ("lens", 100.0, 100.0, 40.0), ("lens", 300.0, 100.0, 40.0), ("iris", 330.0, 5.0)
        )
        stop_index = 2
    else:
        model = bench(("lens", 100.0, 100.0, 40.0), ("iris", 130.0, 5.0))
        stop_index = 1
    model.state.fields[0].angle_deg = angle_deg
    fill(model, stop_index)
    return model


@pytest.mark.parametrize("angle_deg", [0.0, 2.0])
def test_a_beam_to_an_inverted_stop_keeps_its_pupil_coordinates_at_the_entrance(angle_deg):
    model = relay_and_iris(True, angle_deg)
    radius_mm = filled_stop(model.state).radius_mm
    x, y, launched, (pupil_x, pupil_y) = at_stop(model)
    source_x, source_y = at_source(model, launched)
    chief = np.flatnonzero((pupil_x == 0) & (pupil_y == 0))[0]
    # The 4f relay turns the beam over: a ray that enters at +y crosses the stop at -y ...
    np.testing.assert_allclose(x, -radius_mm * pupil_x, atol=3e-5 * radius_mm)
    np.testing.assert_allclose(y, -radius_mm * pupil_y, atol=3e-5 * radius_mm)
    # ... and pupil point (0, +1) is the ray at the +y edge of the beam entering.
    up, across = np.abs(pupil_y) > 1e-9, np.abs(pupil_x) > 1e-9
    assert np.all(np.sign(source_y - source_y[chief])[up] == np.sign(pupil_y)[up])
    assert np.all(np.sign(source_x - source_x[chief])[across] == np.sign(pupil_x)[across])


def test_an_upright_stop_is_filled_as_before():
    model = relay_and_iris(False)
    radius_mm = filled_stop(model.state).radius_mm
    x, y, _launched, (pupil_x, pupil_y) = at_stop(model)
    np.testing.assert_allclose(x, radius_mm * pupil_x, atol=3e-5 * radius_mm)
    np.testing.assert_allclose(y, radius_mm * pupil_y, atol=3e-5 * radius_mm)


def test_an_object_point_to_an_inverted_stop_keeps_its_pupil_coordinates_at_the_entrance():
    # An f = 100 mm lens 200 mm from the point images it 200 mm behind itself, upside down:
    # a stop beyond that image is crossed by a ray going up from the point at -y.
    model = bench(("lens", 200.0, 100.0, 40.0), ("iris", 450.0, 5.0))
    model.set_finite_object(True)
    model.state.source_z = 0.0
    fill(model, 1)
    assert isinstance(model.state.fields[0], ObjectPoint)
    x, y, launched, (pupil_x, pupil_y) = at_stop(model)
    radius_mm = filled_stop(model.state).radius_mm
    np.testing.assert_allclose(y, -radius_mm * pupil_y, atol=3e-5 * radius_mm)
    np.testing.assert_allclose(x, -radius_mm * pupil_x, atol=3e-5 * radius_mm)
    # The ray at pupil point (0, +1) leaves the object going up, towards the top of the lens.
    up, across = np.abs(pupil_y) > 1e-9, np.abs(pupil_x) > 1e-9
    assert np.all(np.sign(launched["M"])[up] == np.sign(pupil_y)[up])
    assert np.all(np.sign(launched["L"])[across] == np.sign(pupil_x)[across])


def test_the_ray_fan_is_not_turned_round_by_an_inverted_stop():
    """The relay is a little out of afocal, so the image is out of focus and the fan of
    paraxial lenses is a straight line, whose slope has the sign of the pupil coordinate at the
    entrance. Launching the beam the stop's width without filling the stop must give the same fan."""
    filled = bench(("lens", 100.0, 100.0, 40.0), ("lens", 290.0, 100.0, 40.0), ("iris", 320.0, 5.0))
    fill(filled, 2)
    _x, _y, launched, _pupil = at_stop(filled)
    _source_x, source_y = at_source(filled, launched)
    beam_diameter_mm = float(np.ptp(source_y))
    assert beam_diameter_mm > 0.0

    typed = bench(("lens", 100.0, 100.0, 40.0), ("lens", 290.0, 100.0, 40.0), ("iris", 320.0, 5.0))
    typed.state.fields[0].diameter_mm = beam_diameter_mm

    fan_filled = analysis.compute_ray_fan(filled.state)
    fan_typed = analysis.compute_ray_fan(typed.state)
    assert fan_filled.pupil[0] == -1.0 and fan_filled.pupil[-1] == 1.0
    assert abs(fan_typed.tangential_error[-1]) > 0.1  # a clear signal, not noise
    np.testing.assert_allclose(
        fan_filled.tangential_error, fan_typed.tangential_error, rtol=1e-3, atol=1e-5
    )


def test_an_object_point_in_front_of_its_entrance_pupil_keeps_its_pupil_coordinates_there():
    """#325: the entrance pupil behind the object point. An f = 100 mm lens 90 mm from the
    point images a stop 300 mm behind it 150 mm in front of itself, upside down: the entrance
    pupil is 60 mm behind the point. The ray at pupil point (0, +1) runs through the top of
    that pupil, so it leaves the point going down, and crosses the stop at -y."""
    model = bench(("lens", 100.0, 100.0, 60.0), ("iris", 400.0, 5.0))
    model.set_finite_object(True)
    model.state.source_z = 10.0
    fill(model, 1)
    assert isinstance(model.state.fields[0], ObjectPoint)
    x, y, launched, (pupil_x, pupil_y) = at_stop(model)
    radius_mm = filled_stop(model.state).radius_mm
    np.testing.assert_allclose(y, -radius_mm * pupil_y, atol=3e-5 * radius_mm)
    np.testing.assert_allclose(x, -radius_mm * pupil_x, atol=3e-5 * radius_mm)
    up, across = np.abs(pupil_y) > 1e-9, np.abs(pupil_x) > 1e-9
    assert np.all(np.sign(launched["M"])[up] == -np.sign(pupil_y)[up])
    assert np.all(np.sign(launched["L"])[across] == -np.sign(pupil_x)[across])
