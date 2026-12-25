"""Tests of rectangular apertures (#23): the light through one against closed forms, the rules for
its size, its place in the analyses, how it is drawn, and files."""

import json
import math
from pathlib import Path

import numpy as np
import pytest
from scipy.special import erf

from raycrafter.core import OpticalModel
from raycrafter.core.analysis import stop_clipped_by, transmitted_beam_diameter
from raycrafter.core.back_aperture import clear_radius_mm, clear_rectangle_half_sides_mm
from raycrafter.core.element_drawing import aperture_radius_mm
from raycrafter.core.field_launch import pupil_points
from raycrafter.core.project_file import ProjectFileError, load_project
from raycrafter.core.scene import build_scene
from raycrafter.core.section_view import X_SECTION, drawn_state
from raycrafter.core.state import BeamProfile, state_from_dict, state_to_dict
from raycrafter.core.tolerance_analyses import is_round
from raycrafter.core.tolerancing import field_grid

FOCAL_LENGTH_MM = 100.0
BEAM_RADIUS_MM = 10.0


def bench_with(
    rectangle_mm: tuple[float, float] | None = None, diameter_mm: float | None = None
) -> OpticalModel:
    """A 20 mm uniform beam on the axis, an aperture at z = 60 mm, and a perfect lens of
    f = 100 mm behind it, the image plane at its focus."""
    bench = OpticalModel(empty=True)
    lens = bench.make_paraxial_lens(FOCAL_LENGTH_MM, diameter_mm=40.0)
    lens.z = 100.0
    bench.insert_element(lens)
    bench.state.image_z = 100.0 + FOCAL_LENGTH_MM
    bench.state.fields[0].diameter_mm = 2.0 * BEAM_RADIUS_MM
    bench.insert_element(bench.make_aperture(60.0, diameter_mm, rectangle_mm))
    return bench


def area_in_circle(width_mm: float, height_mm: float, radius_mm: float) -> float:
    """The area of a centred rectangle that lies inside a centred circle, in closed form."""
    a, b = min(width_mm / 2, radius_mm), min(height_mm / 2, radius_mm)
    if math.hypot(a, b) <= radius_mm:
        return 4 * a * b

    def under_circle(x: float) -> float:
        return 0.5 * (x * math.sqrt(radius_mm**2 - x**2) + radius_mm**2 * math.asin(x / radius_mm))

    # One quadrant: under the rectangle's top as far as the circle is above it, then under the
    # circle.
    meets_top = math.sqrt(radius_mm**2 - b**2)
    return 4 * (b * meets_top + under_circle(a) - under_circle(meets_top))


# ------------------------------------------------------------------ the light through


@pytest.mark.parametrize(
    "rectangle_mm",
    [(12.0, 6.0), (6.0, 12.0), (18.0, 12.0), (30.0, 5.0)],  # the beam's edge cuts the last two
)
def test_the_share_of_a_uniform_beam_through_a_rectangle_is_its_area(rectangle_mm):
    share = bench_with(rectangle_mm).compute_vignetting(1.0, 2).transmitted[0]
    expected = area_in_circle(*rectangle_mm, BEAM_RADIUS_MM) / (math.pi * BEAM_RADIUS_MM**2)
    assert share == pytest.approx(expected, abs=0.005)


def test_the_share_of_a_gaussian_beam_through_a_rectangle():
    """exp(-2 r^2 / w^2) with w the beam's radius (fill factor 1), cut off at that radius: the
    rectangle lies inside the circle, so its share is a product of two error functions."""
    bench = bench_with((12.0, 6.0))
    bench.state.beam_profile = BeamProfile.GAUSSIAN
    share = bench.compute_vignetting(1.0, 2).transmitted[0]
    root = math.sqrt(2.0) / BEAM_RADIUS_MM
    expected = erf(6.0 * root) * erf(3.0 * root) / (1.0 - math.exp(-2.0))
    assert share == pytest.approx(expected, abs=0.005)


def test_the_mtf_of_a_rectangular_pupil_is_a_triangle_each_way():
    """The diffraction-limited MTF of a rectangular pupil is 1 - v / cutoff, the cutoff in each
    direction the opening's size that way over (wavelength x f)."""
    width_mm, height_mm = 8.0, 4.0
    bench = bench_with((width_mm, height_mm))
    result = bench.compute_mtf()
    wavelength_mm = bench.state.selected_field.wavelength_nm * 1e-6
    for mtf, size_mm in ((result.tangential, height_mm), (result.sagittal, width_mm)):
        cutoff = size_mm / (wavelength_mm * FOCAL_LENGTH_MM)
        expected = np.clip(1.0 - np.asarray(result.frequency) / cutoff, 0.0, None)
        np.testing.assert_allclose(mtf, expected, atol=0.01)


@pytest.mark.parametrize("height_mm", [3.108, 3.428, 4.0])
def test_the_mtf_of_a_rectangular_pupil_counts_each_cell_its_edge_cuts_by_its_share(height_mm):
    """The pupil is resampled on a grid, 200 cells across the wider side and here 155.4 or
    171.4 across the other. With each cell on the edge counted whole or not at all, by where its
    centre lay, the triangle was 0.0046 off (0.0021 for the square)."""
    width_mm = 4.0
    bench = bench_with((width_mm, height_mm))
    result = bench.compute_mtf()
    wavelength_mm = bench.state.selected_field.wavelength_nm * 1e-6
    for mtf, size_mm in ((result.tangential, height_mm), (result.sagittal, width_mm)):
        # The perfect lens brings the ray at the side of the opening in at atan(h / f).
        sine = math.sin(math.atan(0.5 * size_mm / FOCAL_LENGTH_MM))
        cutoff = 2.0 * sine / wavelength_mm
        expected = np.clip(1.0 - np.asarray(result.frequency) / cutoff, 0.0, None)
        np.testing.assert_allclose(mtf, expected, atol=0.0005)

    # Past the cutoff nothing of the pupil lies over itself, though the grid's two outer rows of
    # cells each count a share.
    beyond = 2.0 * math.sin(math.atan(0.5 * height_mm / FOCAL_LENGTH_MM)) / wavelength_mm * 1.002
    assert bench.compute_mtf(frequencies=[beyond]).tangential[0] == 0.0


def test_the_fast_trace_blocks_exactly_the_rays_outside_the_rectangle():
    pupil_x, pupil_y = pupil_points("hexapolar", 6)
    inside = (np.abs(pupil_x) * BEAM_RADIUS_MM <= 6.0 + 1e-9) & (
        np.abs(pupil_y) * BEAM_RADIUS_MM <= 3.0 + 1e-9
    )
    assert bench_with((12.0, 6.0)).trace_fast().spot.pattern_rays_through == inside.sum()


def test_the_spot_has_the_na_of_each_side():
    spot = bench_with((12.0, 6.0)).trace_fast().spot
    assert spot.numerical_aperture_x == pytest.approx(math.sin(math.atan(0.06)), rel=0.01)
    assert spot.numerical_aperture_y == pytest.approx(math.sin(math.atan(0.03)), rel=0.01)


def test_a_rectangle_wider_than_the_light_changes_nothing():
    wide, round_one = bench_with((60.0, 60.0)), bench_with(diameter_mm=60.0)
    for name in ("position_x", "position_y"):
        np.testing.assert_array_equal(
            getattr(wide.trace_fast().spot, name), getattr(round_one.trace_fast().spot, name)
        )
    np.testing.assert_array_equal(wide.compute_mtf().tangential, round_one.compute_mtf().tangential)


def test_the_wavefront_is_that_over_the_rectangle():
    """Defocus W = c (x^2 + y^2) over a rectangle of half sides a, b has the variance
    4 c^2 (a^4 + b^4) / 45: the cut-pupil quadrature follows the straight edges."""
    bench = bench_with((12.0, 6.0))
    wavelength_mm = bench.state.selected_field.wavelength_nm * 1e-6
    shift_mm = 0.05
    bench.state.image_z += shift_mm
    result = bench.compute_wavefront_vs_field(max_angle_deg=0.5, points=2)
    waves_per_mm2 = shift_mm / (2.0 * FOCAL_LENGTH_MM**2) / wavelength_mm
    expected = waves_per_mm2 * math.sqrt(4.0 * (6.0**4 + 3.0**4) / 45.0)
    assert result.rms_waves[0, 0] == pytest.approx(expected, rel=0.01)


# ------------------------------------------------------------------ the f-number


def cut_by(kind: str, width_mm: float, height_mm: float) -> OpticalModel:
    """The bench with its 20 mm beam cut by a rectangular aperture or by a rectangular window."""
    if kind == "aperture":
        return bench_with((width_mm, height_mm))
    bench = bench_with()
    window = bench.make_window(diameter_mm=40.0, thickness_mm=2.0)
    window.z, window.rectangle_mm = 30.0, (width_mm, height_mm)
    window.semi_aperture = height_mm / 2
    bench.insert_element(window)
    return bench


@pytest.mark.parametrize("kind", ["aperture", "window"])
def test_the_f_number_is_that_of_the_circle_of_the_rectangles_area(kind):
    """A 12 x 6 mm opening wholly inside the beam: f / (2 sqrt(W H / pi)), whichever way round
    it is. The fans of rays end short of the edges by up to a ray's step (0.1 mm), so the
    diameter comes out about 1 % small."""
    wide, tall = (cut_by(kind, *sides).compute_f_number() for sides in ((12.0, 6.0), (6.0, 12.0)))
    expected_mm = 2.0 * math.sqrt(12.0 * 6.0 / math.pi)
    assert wide.beam_is_clipped and tall.beam_is_clipped
    assert wide.transmitted_beam_diameter == pytest.approx(expected_mm, rel=0.012)
    assert wide.f_number == pytest.approx(FOCAL_LENGTH_MM / expected_mm, rel=0.012)
    assert tall.transmitted_beam_diameter == pytest.approx(wide.transmitted_beam_diameter, rel=1e-9)


def test_the_widest_ray_through_a_rectangle_is_at_its_corner():
    widest = transmitted_beam_diameter(bench_with((12.0, 6.0)).state)
    assert widest == pytest.approx(math.hypot(12.0, 6.0), rel=0.02)


def test_a_rectangle_that_cuts_nothing_leaves_the_f_number_as_it_was():
    beside_an_iris = bench_with((9.0, 9.0))
    beside_an_iris.insert_element(beside_an_iris.make_aperture(20.0, 6.0))
    alone = bench_with(diameter_mm=6.0)
    assert beside_an_iris.compute_f_number() == alone.compute_f_number()
    assert bench_with((30.0, 30.0)).compute_f_number() == bench_with().compute_f_number()


@pytest.mark.parametrize(
    "rectangle_mm, clips",
    [((9.0, 4.0), True), ((4.0, 9.0), True), ((9.0, 9.0), False)],  # the stop is 8 mm
)
def test_a_rectangle_in_front_of_the_stop_is_said_to_cut_the_light(rectangle_mm, clips):
    bench = bench_with(rectangle_mm)
    bench.insert_element(bench.make_aperture(80.0, 8.0))
    bench.set_stop(1)
    bench.set_fields_fill_stop(True)
    assert stop_clipped_by(bench.state) == (0 if clips else None)


# ------------------------------------------------------------------ rules


def test_at_most_one_size_is_set():
    bench = bench_with(diameter_mm=8.0)
    iris = bench.state.elements[0]
    assert (iris.is_open, iris.size_text) == (False, "\u00d88 mm")
    bench.set_aperture_rectangle(0, 12.0, 6.0)
    assert (iris.diameter_mm, iris.rectangle_mm, iris.is_open) == (None, (12.0, 6.0), False)
    assert iris.usual_name == "Aperture 12 \u00d7 6 mm" and iris.surface_count == 1
    bench.set_aperture_rectangle(0, height_mm=4.0)  # the other side is kept
    assert iris.rectangle_mm == (12.0, 4.0)
    bench.set_aperture_diameter(0, 5.0)
    assert (iris.diameter_mm, iris.rectangle_mm) == (5.0, None)
    bench.set_aperture_rectangle(0, 12.0, 6.0)
    bench.set_aperture_diameter(0, None)
    assert iris.is_open and iris.rectangle_mm is None


@pytest.mark.parametrize("sides", [(0.0, 5.0), (5.0, -1.0), (math.nan, 5.0), (5.0, math.inf)])
def test_a_side_must_be_above_zero(sides):
    bench = bench_with(diameter_mm=8.0)
    with pytest.raises(ValueError, match="must be more than 0 mm"):
        bench.set_aperture_rectangle(0, *sides)
    assert bench.state.elements[0].diameter_mm == 8.0


def test_what_is_refused():
    bench = bench_with(diameter_mm=8.0)
    with pytest.raises(ValueError, match="both a width and a height"):
        bench.set_aperture_rectangle(0, width_mm=5.0)
    with pytest.raises(ValueError, match="not both"):
        bench.make_aperture(0.0, 5.0, (5.0, 5.0))
    with pytest.raises(ValueError, match="is not an aperture"):
        bench.set_aperture_rectangle(1, 5.0, 5.0)


def test_a_rectangular_aperture_and_the_stop_refuse_each_other():
    bench = bench_with((12.0, 6.0))
    with pytest.raises(ValueError, match="rectangular aperture cannot be the aperture stop"):
        bench.set_stop(0)
    assert not bench.state.elements[0].is_stop
    bench.set_aperture_diameter(0, 8.0)
    bench.set_stop(0)
    with pytest.raises(ValueError, match="must be round"):
        bench.set_aperture_rectangle(0, 12.0, 6.0)
    assert bench.state.elements[0].diameter_mm == 8.0


def test_a_rectangular_aperture_parts_two_media():
    """A set aperture is a surface, so a medium may begin there: it does not join its gaps."""
    bench = bench_with((12.0, 6.0))
    bench.set_gap_medium(0, "N-BK7")
    assert bench.state.elements[0].medium_after == "N-BK7"
    assert bench.state.source_medium == "air"
    with pytest.raises(ValueError, match="cannot be opened"):
        bench.set_aperture_diameter(0, None)


# ------------------------------------------------------------------ other analyses


def test_the_opening_the_footprints_use():
    bench = bench_with((12.0, 6.0))
    iris = bench.state.elements[0]
    assert clear_rectangle_half_sides_mm(iris) == (6.0, 3.0)
    assert clear_radius_mm(iris) == 3.0  # the circle inside
    bench.set_back_aperture(0)
    result = bench.compute_back_aperture()
    assert result.rectangle_half_sides_mm == (6.0, 3.0)
    share = result.field_footprints[0].fraction_inside
    assert share == pytest.approx(72.0 / (math.pi * BEAM_RADIUS_MM**2), abs=0.01)


def test_a_design_with_one_is_not_round_for_the_tolerances():
    for bench, expected in ((bench_with((12.0, 6.0)), False), (bench_with(None, 6.0), True)):
        bench.state.fields[0].angle_deg = 2.0  # so that the grid of fields is a symmetric one
        assert is_round(bench.state, field_grid(bench.state)) is expected


# ------------------------------------------------------------------ drawing


def test_the_3d_view_draws_a_frame_about_the_opening():
    scene = build_scene(bench_with((12.0, 6.0)).state)
    (frame,) = [each for each in scene.objects if each.name.startswith("Aperture")]
    inner, outer = frame.lines
    assert np.abs(inner[:, :2]).max(axis=0) == pytest.approx([6.0, 3.0])
    assert (np.abs(outer[:, :2]).max(axis=0) > [6.0, 3.0]).all()
    # Nothing of the frame covers the opening
    x, y = np.abs(frame.meshes[0].vertices[:, :2]).T
    assert ((x >= 6.0 - 1e-9) | (y >= 3.0 - 1e-9)).all()


def test_the_side_view_draws_the_height_and_from_above_the_width():
    state = bench_with((12.0, 6.0)).state
    assert aperture_radius_mm(state.elements[0], 25.4) == 3.0
    assert aperture_radius_mm(drawn_state(state, X_SECTION).elements[0], 25.4) == 6.0
    assert state.elements[0].rectangle_mm == (12.0, 6.0)  # the design itself is not turned


# ------------------------------------------------------------------ files


def test_a_project_file_and_a_script_copy_keep_it(tmp_path):
    bench = bench_with((12.0, 6.0))
    path = tmp_path / "slit.raycrafter"
    bench.save_project(path)
    assert load_project(path).elements[0].rectangle_mm == (12.0, 6.0)
    through_json = json.loads(json.dumps(state_to_dict(bench.state)))
    assert state_from_dict(through_json).elements[0].rectangle_mm == (12.0, 6.0)


def edited(tmp_path: Path, bench: OpticalModel, change) -> Path:
    """A saved design whose aperture's JSON ``change`` has edited."""
    path = tmp_path / "edited.raycrafter"
    bench.save_project(path)
    data = json.loads(path.read_text(encoding="utf-8"))

    def visit(value) -> None:
        if isinstance(value, dict):
            if value.get("type") == "aperture":
                change(value)
            value = list(value.values())
        if isinstance(value, list):
            for each in value:
                visit(each)

    visit(data)
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def test_a_round_aperture_or_window_is_written_as_before_the_rectangle(tmp_path):
    """RayCrafter 0.1.7 refuses a key it does not know, so a round one is written without it,
    and a file without it, or with null, is a round one."""
    bench = bench_with(diameter_mm=8.0)
    bench.insert_element(bench.make_window(25.0, z=70.0))
    path = tmp_path / "round.raycrafter"
    bench.save_project(path)
    assert "rectangle_mm" not in path.read_text(encoding="utf-8")
    for same in (path, edited(tmp_path, bench, lambda data: data.update(rectangle_mm=None))):
        iris, window = load_project(same).elements[:2]
        assert (iris.diameter_mm, iris.rectangle_mm) == (8.0, None)
        assert (window.semi_aperture, window.rectangle_mm) == (12.5, None)


@pytest.mark.parametrize(
    "change, message",
    [
        ({"rectangle_mm": [12.0]}, "must be \\[width, height\\]"),
        ({"rectangle_mm": [12.0, 0.0]}, "more than 0 mm"),
        ({"diameter_mm": 5.0}, "not both"),
        ({"is_stop": True}, "a stop is round"),
    ],
)
def test_a_file_with_a_bad_rectangle_is_refused(tmp_path, change, message):
    path = edited(tmp_path, bench_with((12.0, 6.0)), lambda data: data.update(change))
    with pytest.raises(ProjectFileError, match=message):
        load_project(path)
