"""Tests of the width and area of the part of a beam that gets through (``transmitted_beam``),
against closed forms: the f-number is only as good as the edge of the light is known."""

import math

import numpy as np
import pytest

from raycrafter.core import OpticalModel, transmitted_beam
from raycrafter.core.analysis import compute_f_number, stop_clipped_by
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
    trace = transmitted_beam.trace_to_image

    def counted(optic, rays, wavelength_um):
        counts.append(np.size(rays.x))
        return trace(optic, rays, wavelength_um)

    monkeypatch.setattr(transmitted_beam, "trace_to_image", counted)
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


@pytest.mark.parametrize("round_mm, side_mm", [(15.0, 14.802), (3.0, 2.85), (1.0, 0.82)])
def test_a_square_just_inside_a_round_rim_is_not_missed(round_mm, side_mm):
    """Its edges are between the same two rays as the rim on every line, so it stops none that the
    rim lets through. The beam was then taken to be round, and as wide as the square."""
    bench = bench_with_aperture(round_mm)
    bench.insert_element(bench.make_aperture(70.0, rectangle_mm=(side_mm, side_mm)))
    radius_mm, half_mm = round_mm / 2.0, side_mm / 2.0
    half_angle = math.acos(half_mm / radius_mm)
    beyond_one_side_mm2 = radius_mm**2 * (half_angle - math.sin(half_angle) * math.cos(half_angle))
    area_mm2 = math.pi * radius_mm**2 - 4.0 * beyond_one_side_mm2
    result = bench.compute_f_number()
    assert result.transmitted_beam_diameter == pytest.approx(
        equal_area_diameter(area_mm2), rel=2e-4
    )


@pytest.mark.parametrize("tilt_deg", [(60.0, 0.0), (0.0, 60.0)])
def test_a_tilted_window_that_keeps_light_from_the_stop_is_named(tilt_deg):
    """Seen as 16 by 8 mm in front of a filled 12 mm stop: turned about y it cuts the light in x
    alone, which went unsaid."""
    bench = lens_bench()
    bench.insert_element(bench.make_window(16.0, thickness_mm=0.01, z=50.0))
    bench.insert_element(bench.make_aperture(80.0, 12.0))
    bench.set_plate_tilt(0, *tilt_deg)
    set_stop(bench.state, 1)
    bench.state.fields_fill_stop = True
    assert stop_clipped_by(bench.state) == 0


def test_a_mirror_just_inside_a_round_rim_is_not_missed():
    """As for the square: a round mirror at 45 degrees, seen as 4.0 by 2.84 mm, in the light of a
    3 mm rim; and one so large that it cuts nothing."""
    rim_mm, long_mm, short_mm = 1.5, 1.42 / math.cos(math.pi / 4.0), 1.42
    angle = np.linspace(0.0, 2.0 * np.pi, 3600, endpoint=False)
    ellipse_mm = 1.0 / np.hypot(np.cos(angle) / long_mm, np.sin(angle) / short_mm)
    expected_mm = 2.0 * np.sqrt(np.mean(np.minimum(ellipse_mm, rim_mm) ** 2))
    for mirror_mm, passed_mm in ((2.0 * long_mm, expected_mm), (25.0, 2.0 * rim_mm)):
        bench = bench_with_mirror(shape="round", diameter_mm=mirror_mm)
        bench.insert_element(bench.make_aperture(30.0, 2.0 * rim_mm))
        result = bench.compute_f_number()
        assert result.transmitted_beam_diameter == pytest.approx(passed_mm, rel=2e-4)


@pytest.mark.parametrize("tilt_deg", [(60.0, 0.0), (0.0, 60.0)])
def test_a_tilted_window_gives_the_same_whichever_way_it_is_turned(tilt_deg):
    """A thin round window, 16 mm across, seen at 60 degrees: 16 by 8 mm. It read 8 mm, or
    16 mm turned the other way."""
    bench = lens_bench()
    bench.insert_element(bench.make_window(16.0, thickness_mm=0.01, z=50.0))
    clear_mm = bench.state.elements[0].semi_aperture * 2.0
    bench.set_plate_tilt(0, *tilt_deg)
    result = bench.compute_f_number()
    assert result.beam_is_clipped
    expected_mm = clear_mm * math.sqrt(math.cos(math.radians(60.0)))
    assert result.transmitted_beam_diameter == pytest.approx(expected_mm, rel=2e-3)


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
