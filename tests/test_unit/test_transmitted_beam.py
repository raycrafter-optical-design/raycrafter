"""Tests of the width and area of the part of a beam that gets through (``transmitted_beam``),
against closed forms: the f-number is only as good as the edge of the light is known."""

import math

import numpy as np
import pytest

from raycrafter.core import OpticalModel, transmitted_beam
from raycrafter.core.analysis import compute_f_number
from raycrafter.core.perturbation import ElementErrors, perturbed
from raycrafter.core.stop import set_stop
from raycrafter.core.transmitted_beam import EDGE_PRECISION, transmitted_beam_diameter

FOCAL_LENGTH_MM = 100.0
BEAM_DIAMETER_MM = 20.0
EDGE_MM = 2.0 * EDGE_PRECISION * BEAM_DIAMETER_MM / 2.0  # how closely a diameter is found


@pytest.fixture
def traces(monkeypatch) -> list[int]:
    """The number of rays in each trace the search makes, in order."""
    counts: list[int] = []
    trace = transmitted_beam.trace_reference_rays

    def counted(optic, rays):
        counts.append(np.size(rays.x))
        return trace(optic, rays)

    monkeypatch.setattr(transmitted_beam, "trace_reference_rays", counted)
    return counts


def lens_bench() -> OpticalModel:
    """A 20 mm beam on the axis and a perfect lens of f = 100 mm at z = 100 mm."""
    bench = OpticalModel(empty=True)
    lens = bench.make_paraxial_lens(FOCAL_LENGTH_MM, diameter_mm=40.0)
    lens.z = 100.0
    bench.insert_element(lens)
    bench.state.image_z = 100.0 + FOCAL_LENGTH_MM
    bench.state.fields[0].diameter_mm = BEAM_DIAMETER_MM
    return bench


def bench_with_aperture(diameter_mm=None, rectangle_mm=None) -> OpticalModel:
    """``lens_bench`` with an aperture at z = 60 mm, in the parallel light."""
    bench = lens_bench()
    bench.insert_element(bench.make_aperture(60.0, diameter_mm, rectangle_mm))
    return bench


def bench_with_mirror(**settings) -> OpticalModel:
    """``lens_bench`` with a fold mirror at z = 50 mm, in the parallel light."""
    bench = lens_bench()
    bench.insert_element(bench.make_mirror(50.0, **settings))
    return bench


def equal_area_diameter(area_mm2: float) -> float:
    """The diameter of the circle of this area."""
    return 2.0 * math.sqrt(area_mm2 / math.pi)


@pytest.mark.parametrize("diameter_mm", [0.13, 1.001, 9.983, 15.0, 19.96])
def test_a_round_aperture_between_two_rays_gives_its_own_diameter(diameter_mm):
    """The first rays are 0.1 mm of diameter apart: the last one through is up to that short
    (1.001 mm read 1.0, 9.983 mm read 9.9)."""
    bench = bench_with_aperture(diameter_mm)
    result = bench.compute_f_number()
    assert result.beam_is_clipped
    assert result.transmitted_beam_diameter == pytest.approx(diameter_mm, abs=EDGE_MM)
    assert result.f_number == pytest.approx(
        FOCAL_LENGTH_MM / diameter_mm, rel=EDGE_MM / diameter_mm
    )
    assert transmitted_beam_diameter(bench.state) == result.transmitted_beam_diameter


def test_an_aperture_in_front_of_a_filled_stop_gives_its_own_diameter():
    """The rays are aimed at the stop here, and those sent to find the edge are too."""
    bench = bench_with_aperture(5.003)
    bench.insert_element(bench.make_aperture(80.0, 8.0))
    set_stop(bench.state, 1)
    bench.state.fields_fill_stop = True
    result = bench.compute_f_number()
    assert result.beam_is_clipped
    assert result.transmitted_beam_diameter == pytest.approx(5.003, abs=EDGE_MM)


@pytest.mark.parametrize(
    "width_mm, height_mm", [(12.0, 12.0), (14.0, 12.0), (3.0, 3.0), (18.0, 4.5), (4.5, 18.0)]
)
def test_a_rectangle_gives_the_circle_of_its_area(width_mm, height_mm):
    """Square to 4:1, to 0.1 %: what is left is the corners, between two of the lines. It was
    1 % off for 14 x 12 mm, and 2.3 % for 3 x 3 mm."""
    result = bench_with_aperture(rectangle_mm=(width_mm, height_mm)).compute_f_number()
    expected_mm = equal_area_diameter(width_mm * height_mm)
    assert result.beam_is_clipped
    assert result.transmitted_beam_diameter == pytest.approx(expected_mm, rel=1e-3)


@pytest.mark.parametrize("turn_deg", [0.0, 37.0])
def test_a_round_mirror_at_45_degrees_passes_its_ellipse(turn_deg):
    """A round mirror 14 mm across, seen at 45 degrees: 14 by 9.90 mm."""
    bench = bench_with_mirror(shape="round", diameter_mm=14.0, turn_deg=turn_deg)
    result = bench.compute_f_number()
    expected_mm = 14.0 * math.sqrt(math.cos(math.pi / 4.0))
    assert result.beam_is_clipped
    assert result.transmitted_beam_diameter == pytest.approx(expected_mm, rel=1e-4)


def test_a_mirror_cutting_two_sides_of_the_beam_leaves_what_is_between_the_chords():
    """A mirror 100 mm wide and 15 mm long at 45 degrees leaves the part of the 20 mm beam
    between two chords, 15 cos 45 mm apart."""
    result = bench_with_mirror(shape="rectangle", width_mm=100.0, length_mm=15.0).compute_f_number()
    radius_mm, half_mm = BEAM_DIAMETER_MM / 2.0, 7.5 * math.cos(math.pi / 4.0)
    area_mm2 = 2.0 * half_mm * math.sqrt(radius_mm**2 - half_mm**2)
    area_mm2 += 2.0 * radius_mm**2 * math.asin(half_mm / radius_mm)
    assert result.beam_is_clipped
    assert result.transmitted_beam_diameter == pytest.approx(
        equal_area_diameter(area_mm2), rel=1e-3
    )


@pytest.mark.parametrize("opening", [{}, {"diameter_mm": 9.983}, {"rectangle_mm": (12.0, 6.0)}])
def test_an_obstruction_in_the_middle_is_not_counted(opening):
    bench = bench_with_aperture(**opening)
    without = bench.compute_f_number()
    bench.insert_element(bench.make_obstruction(30.0, shape="round", diameter_mm=4.0))
    assert bench.compute_f_number() == without


def test_a_beam_nothing_cuts_is_measured_with_one_trace(traces):
    """It is as wide as launched, exactly, and nothing more is traced."""
    result = lens_bench().compute_f_number()
    assert not result.beam_is_clipped
    assert result.transmitted_beam_diameter == BEAM_DIAMETER_MM
    assert traces == [transmitted_beam.PUPIL_PROBE_RAYS]


def test_the_edge_of_a_cut_beam_takes_few_rays(traces):
    """The f-number is worked out after every edit: the edge must not cost another fan."""
    bench_with_aperture(9.983).compute_f_number()
    assert traces[0] == transmitted_beam.PUPIL_PROBE_RAYS
    assert len(traces) > 1 and sum(traces[1:]) < traces[0]


@pytest.mark.parametrize(
    "opening, count", [({"diameter_mm": 4.0}, 1), ({"rectangle_mm": (4.0, 3.0)}, 3)]
)
def test_no_light_at_all_has_no_f_number(opening, count, traces):
    """The lens moved right out of the light: nothing gets through, and no edge is looked for."""
    bench = bench_with_aperture(**opening)
    state = perturbed(bench.state, {1: ElementErrors(decentre_y_mm=60.0)})
    result = compute_f_number(state)
    assert result.transmitted_beam_diameter == 0.0 and math.isnan(result.f_number)
    assert result.beam_is_clipped
    assert len(traces) == count
