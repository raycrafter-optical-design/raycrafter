"""WORKAROUND tests for Optiland issue 1248: the optical path through an ideal lens.

An ideal lens has no aberrations, so a system of ideal lenses in focus must have a flat
wavefront and a Strehl ratio of 1, on and off the axis, wherever the light comes from.
"""

import numpy as np
import pytest

from raycrafter.api import Bench
from raycrafter.core import wavefront
from raycrafter.core.ideal_lens_path import spherical_wave_path
from raycrafter.core.wavefront import trace_wavefronts


def collimated(pivot_in_front_mm: float) -> Bench:
    """Beams at 0, 5 and 10 degrees into a 100 mm lens, turning about a point in front."""
    bench = Bench(empty=True)
    bench.add_paraxial_lens(100.0, 200.0, diameter_mm=40.0)
    bench.lock_source_gap(False)
    bench.set_source_z(200.0 - pivot_in_front_mm)
    bench.set_field(0, diameter_mm=10.0)
    bench.add_field(angle_deg=5.0)
    bench.add_field(angle_deg=10.0)
    bench.set_image_z(300.0)
    return bench


def finite_conjugates() -> Bench:
    """An object 200 mm in front of a 100 mm lens, imaged 200 mm behind it."""
    bench = Bench(empty=True)
    bench.add_paraxial_lens(100.0, 200.0, diameter_mm=50.0)
    bench.set_finite_object()
    bench.lock_source_gap(False)
    bench.set_source_z(0.0)
    bench.set_field(0, numerical_aperture=0.05)
    bench.add_field(height_y_mm=5.0)
    bench.set_image_z(400.0)
    return bench


def microscope() -> Bench:
    """An object at the focus of a 30 mm lens, and a 200 mm tube lens."""
    bench = Bench(empty=True)
    bench.add_paraxial_lens(30.0, 100.0)
    bench.add_paraxial_lens(200.0, 280.0)
    bench.set_finite_object()
    bench.lock_source_gap(False)
    bench.set_source_z(70.0)
    bench.set_field(0, numerical_aperture=0.2)
    bench.add_field(height_y_mm=1.0)
    bench.set_image_z(480.0)
    return bench


def scan_relay() -> Bench:
    """A scanned beam through a 4f relay into an ideal objective."""
    bench = Bench(empty=True)
    bench.add_paraxial_lens(50.0, 100.0)
    bench.add_paraxial_lens(200.0, 350.0)
    bench.add_paraxial_lens(20.0, 570.0, diameter_mm=40.0)
    bench.lock_source_gap(False)
    bench.set_source_z(50.0)
    bench.set_field(0, diameter_mm=3.0)
    bench.add_field(angle_deg=5.0)
    bench.set_image_z(590.0)
    return bench


def negative_then_positive() -> Bench:
    bench = Bench(empty=True)
    bench.add_paraxial_lens(-50.0, 200.0)
    bench.add_paraxial_lens(40.0, 230.0)
    bench.set_field(0, diameter_mm=8.0)
    bench.add_field(angle_deg=4.0)
    bench.autofocus()
    return bench


def diverging_beam() -> Bench:
    bench = Bench(empty=True)
    bench.add_paraxial_lens(100.0, 200.0)
    bench.set_field(0, diameter_mm=10.0, vergence_dioptres=-5.0)
    bench.add_field(angle_deg=5.0)
    bench.autofocus()
    return bench


DESIGNS = {
    "pivot at the front focus": lambda: collimated(100.0),
    "pivot between": lambda: collimated(50.0),
    "pivot at the lens": lambda: collimated(0.0),
    "finite conjugates": finite_conjugates,
    "microscope": microscope,
    "scan relay": scan_relay,
    "negative lens": negative_then_positive,
    "diverging beam": diverging_beam,
}


def waves_of(bench: Bench):
    state = bench.state()
    return trace_wavefronts(state, list(state.fields), 33)


@pytest.mark.parametrize("name", DESIGNS)
def test_ideal_lenses_have_a_flat_wavefront_on_and_off_the_axis(name):
    for wave in waves_of(DESIGNS[name]()):
        assert wave.rms_waves < 1e-3
        assert wave.strehl()[0] == pytest.approx(1.0, abs=1e-5)


def test_optiland_still_needs_the_workaround(monkeypatch):
    """When this fails, Optiland computes the path rightly: delete ``ideal_lens_path``."""
    monkeypatch.setattr(
        wavefront,
        "path_correction",
        lambda _state, _optic, _groups, arrived, _wavelengths=None: 0.0 * arrived,
    )

    off_axis = waves_of(collimated(0.0))[1]

    assert off_axis.rms_waves > 0.1


def test_the_wave_path_is_the_distance_to_the_point_and_a_plane_when_it_is_far():
    x, y = np.array([3.0, -2.0]), np.array([1.0, 4.0])
    # A source at (-10, 5) and 100 mm in front: slopes (position - source) / distance.
    a_x, a_y, vergence = 0.1, -0.05, 0.01

    distance = np.sqrt((x + 10.0) ** 2 + (y - 5.0) ** 2 + 100.0**2)
    at_middle = np.sqrt(10.0**2 + 5.0**2 + 100.0**2)

    assert spherical_wave_path(a_x, a_y, vergence, x, y) == pytest.approx(distance - at_middle)
    plane = (a_x * x + a_y * y) / np.sqrt(a_x**2 + a_y**2 + 1.0)
    assert spherical_wave_path(a_x, a_y, 0.0, x, y) == pytest.approx(plane)
