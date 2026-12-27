"""The image of a picture (#125), against the optics it must follow."""

from dataclasses import replace

import numpy as np
import pytest
from scipy.ndimage import gaussian_filter

from raycrafter.api import Bench
from raycrafter.core.analysis import trace_spot, transmitted
from raycrafter.core.detector import pupil_points
from raycrafter.core.evaluation_plane import evaluated_state
from raycrafter.core.image_simulation import (
    BUILT_IN_PICTURES,
    ONE_SIDED_REASON,
    WHITE_WAVELENGTHS_NM,
    ImageSimulationResult,
    _trace_radii,
    as_picture,
    chessboard,
    compute_image_simulation,
    default_picture_width,
    default_wavelengths_nm,
    design_wavelengths_nm,
    load_picture,
    prepare_image_simulation,
    render_image,
    scene_lighting,
    to_light,
)
from raycrafter.core.optic_builder import build_optic
from raycrafter.core.ray_launch import (
    launch_fields,
    trace_rays,
)
from raycrafter.report.image_figures import draw_image_simulation
from tests.act508 import act508_bench

PIXELS = 200
ONE_WAVELENGTH = (587.6,)


def paraxial_camera(
    finite_distance_mm: float | None = None, diameter_mm: float | None = None
) -> Bench:
    """An ideal 50 mm lens with a narrow beam, focused on a distant scene, or on an object
    this far in front of it."""
    bench = Bench(empty=True)
    bench.add_paraxial_lens(50.0, 200.0, diameter_mm=diameter_mm)
    bench.set_field(0, diameter_mm=2.0, wavelength_nm=ONE_WAVELENGTH[0])
    if finite_distance_mm is None:
        bench.set_image_z(250.0)
    else:
        bench.set_finite_object()
        bench.set_source_z(200.0 - finite_distance_mm)
        bench.set_field(0, height_y_mm=0.0, numerical_aperture=0.01)
        image_distance = 1.0 / (1.0 / 50.0 - 1.0 / finite_distance_mm)
        bench.set_image_z(200.0 + image_distance)
    return bench


def square_picture(centre_x: float, centre_y: float, half: float = 0.05) -> np.ndarray:
    """Black with a white square; places run from -1 to 1 across and up the picture."""
    line = (np.arange(1001) + 0.5) / 1001 * 2.0 - 1.0  # the pixels' centres
    x, y = np.meshgrid(line, -line)  # the first row is the top
    return ((np.abs(x - centre_x) <= half) & (np.abs(y - centre_y) <= half)).astype(float)


def landed(result) -> np.ndarray:
    """The image as it lands on the image plane: first row at +y, first column at -x."""
    return result.image[::-1, ::-1] if result.turned_upright else result.image


def centroid_mm(result, channel: int = 0) -> tuple[float, float]:
    """Where the light of one channel of a rendered image is centred, from the axis."""
    light = landed(result)[:, :, channel]
    rows, columns = light.shape
    pixel = 2.0 * result.half_width_mm / columns
    x = (np.arange(columns) - 0.5 * (columns - 1)) * pixel
    y = (0.5 * (rows - 1) - np.arange(rows)) * pixel
    return (
        float((light.sum(axis=0) * x).sum() / light.sum()),
        float((light.sum(axis=1) * y).sum() / light.sum()),
    )


def value_at(result, x_mm: float, y_mm: float, channel: int = 0) -> float:
    """The mean brightness of a few pixels about a point of the image plane."""
    rows, columns, _channels = result.image.shape
    pixel = 2.0 * result.half_width_mm / columns
    column = int(round(x_mm / pixel + 0.5 * (columns - 1)))
    row = int(round(0.5 * (rows - 1) - y_mm / pixel))
    return float(landed(result)[row - 2 : row + 3, column - 2 : column + 3, channel].mean())


@pytest.mark.parametrize("object_distance_mm", [100.0, 150.0])  # magnification -1 and -0.5
def test_a_paraxial_lens_gives_the_picture_scaled_by_the_magnification_and_inverted(
    object_distance_mm,
):
    state = paraxial_camera(object_distance_mm).state()
    width_mm = 4.0
    magnification = -50.0 / (object_distance_mm - 50.0)

    result = compute_image_simulation(
        state, square_picture(0.5, 0.3), width_mm, ONE_WAVELENGTH, PIXELS
    )

    pixel = 2.0 * result.half_width_mm / PIXELS
    expected = (magnification * 0.5 * 2.0, magnification * 0.3 * 2.0)
    assert centroid_mm(result) == pytest.approx(expected, abs=pixel)
    assert result.width_unit == "mm"
    # The square keeps its size, scaled: it is 5% of the picture's width across.
    bright = np.flatnonzero(result.image[:, :, 0].max(axis=0) > 0.5)
    assert bright.size * pixel == pytest.approx(abs(magnification) * 0.05 * width_mm, abs=3 * pixel)
    assert result.turned_upright


def test_an_inverted_image_is_shown_upright_and_framed_without_a_border():
    state = paraxial_camera(150.0).state()  # magnification -0.5
    result = compute_image_simulation(state, np.ones((300, 400)), 4.0, ONE_WAVELENGTH, PIXELS)
    assert result.turned_upright
    assert result.half_width_mm == pytest.approx(0.5 * 0.5 * 4.0, rel=0.01)
    assert result.half_height_mm == pytest.approx(0.5 * 0.5 * 3.0, rel=0.02)
    lit = result.image[:, :, 0] > 0.5
    assert lit[0].all() and lit[-1].all() and lit[:, 0].all() and lit[:, -1].all()

    # A square at the picture's top right is at the image's top right as shown.
    result = compute_image_simulation(state, square_picture(0.5, 0.3), 4.0, ONE_WAVELENGTH, PIXELS)
    rows, columns = np.nonzero(result.image[:, :, 0] > 0.5)
    assert rows.mean() < 0.5 * result.image.shape[0]
    assert columns.mean() > 0.5 * result.image.shape[1]


def test_a_white_picture_dims_as_cos_to_the_fourth():
    state = paraxial_camera().state()

    result = compute_image_simulation(state, np.ones((8, 8)), 50.0, ONE_WAVELENGTH, PIXELS)

    assert value_at(result, 0.0, 0.0) == pytest.approx(1.0, abs=0.01)
    for angle_deg in (10.0, 20.0):
        image_mm = 50.0 * np.tan(np.radians(angle_deg))
        assert value_at(result, 0.0, image_mm) == pytest.approx(
            np.cos(np.radians(angle_deg)) ** 4, abs=0.01
        )


def test_a_finite_white_object_dims_as_cos_to_the_fourth_too():
    state = paraxial_camera(150.0).state()
    width_mm = 100.0

    result = compute_image_simulation(state, np.ones((8, 8)), width_mm, ONE_WAVELENGTH, PIXELS)

    height_mm = 40.0
    angle = np.arctan(height_mm / 150.0)
    assert value_at(result, 0.0, -0.5 * height_mm) == pytest.approx(np.cos(angle) ** 4, abs=0.01)


def test_shading_follows_the_relative_illumination_of_a_vignetting_design():
    bench = act508_bench()
    bench.set_stop(0)
    bench.set_fields_fill_stop()  # as the relative illumination takes it
    bench.add_aperture(front_z_mm=200.0, diameter_mm=30.0)  # cuts the light off the axis
    bench.set_field(0, wavelength_nm=ONE_WAVELENGTH[0])
    bench.autofocus()
    state = bench.state()
    angle_deg = 4.0
    expected = bench.vignetting(max_angle_deg=angle_deg, points=2)
    assert expected.transmitted[1] < 0.9

    result = compute_image_simulation(state, np.ones((8, 8)), 10.0, ONE_WAVELENGTH, PIXELS)

    landing = mean_landing_mm(state, angle_deg, ONE_WAVELENGTH[0])
    shading = value_at(result, 0.0, landing) / value_at(result, 0.0, 0.0)
    assert shading == pytest.approx(expected.relative_illumination[1], rel=0.05)


def mean_landing_mm(state, angle_deg: float, wavelength_nm: float) -> float:
    """Where a distant point this far above the axis lands: the mean height of its rays,
    spread evenly over the beam or the stop. Its light travels downwards, at minus the
    angle."""
    beam = replace(state.selected_field, angle_deg=-angle_deg, wavelength_nm=wavelength_nm)
    optic = build_optic(state)
    (rays,) = launch_fields(state, [beam], optic, *pupil_points(2000))
    trace_rays(optic, rays)
    through = transmitted(rays)
    return float(np.asarray(rays.y)[through].mean())


def test_colours_land_apart_by_the_traced_lateral_colour():
    bench = Bench(empty=True)
    bench.add_lens("LA1509-A", 100.0)
    bench.add_aperture(front_z_mm=40.0, diameter_mm=5.0)  # a stop in front gives lateral colour
    bench.set_stop(0)
    bench.set_fields_fill_stop()
    bench.autofocus()
    state = bench.state()
    angle_deg = 8.0  # as far out as nothing is cut off
    width_deg = 30.0
    height_on_picture = np.tan(np.radians(angle_deg)) / np.tan(np.radians(width_deg / 2))

    result = compute_image_simulation(
        state, square_picture(0.0, height_on_picture, 0.03), width_deg, pixels=800
    )

    assert result.wavelengths_nm == WHITE_WAVELENGTHS_NM
    traced = [mean_landing_mm(state, angle_deg, nm) for nm in WHITE_WAVELENGTHS_NM]
    rendered = [centroid_mm(result, channel)[1] for channel in range(3)]
    pixel = 2.0 * result.half_width_mm / 800
    assert rendered == pytest.approx(traced, abs=pixel)
    assert abs(traced[0] - traced[2]) > pixel  # red and blue are visibly apart
    assert rendered[0] - rendered[2] == pytest.approx(traced[0] - traced[2], abs=0.3 * pixel)


def test_far_from_focus_an_even_picture_stays_even():
    """With the same pupil places turned from cell to cell, their pattern showed as rings and
    swirls about the axis."""
    bench = Bench(empty=True)
    bench.add_lens("AC254-030-A", 100.0)
    bench.set_image_z(185.0)  # the focus is near 135 mm

    result = compute_image_simulation(bench.state(), np.ones((8, 8)), None, ONE_WAVELENGTH, 200)

    middle = result.image[50:150, 50:150, 0]
    ripple = middle - gaussian_filter(middle, 3)
    ripple = ripple[10:-10, 10:-10]  # the filter's edges aside
    assert ripple.std() < 0.005 * middle.mean()
    assert np.abs(ripple).max() < 0.03 * middle.mean()


def test_the_wavelengths_are_white_light_or_the_designs_own():
    bench = act508_bench()
    assert default_wavelengths_nm(bench.state()) == WHITE_WAVELENGTHS_NM
    bench.set_field(0, wavelength_nm=920.0)
    assert default_wavelengths_nm(bench.state()) == (920.0,)
    bench.add_field(wavelength_nm=1064.0)
    assert design_wavelengths_nm(bench.state()) == (1064.0, 992.0, 920.0)
    for wavelength in (800.0, 1000.0):
        bench.add_field(wavelength_nm=wavelength)
    assert default_wavelengths_nm(bench.state()) == (1064.0, 920.0, 800.0)


def test_one_wavelength_is_shown_in_grey():
    picture = np.zeros((40, 60, 3))
    picture[:20, :, 0] = 1.0  # red above black

    result = compute_image_simulation(paraxial_camera().state(), picture, 10.0, ONE_WAVELENGTH, 100)

    assert np.array_equal(result.image[:, :, 0], result.image[:, :, 2])
    # Red's share of the light of white, as a screen value.
    assert result.source[0, 0] == pytest.approx([1.055 * 0.2126 ** (1 / 2.4) - 0.055] * 3)
    assert result.image.shape[0] < result.image.shape[1]  # the picture's shape is kept
    assert result.height < result.width


def test_the_default_width_reaches_the_farthest_field():
    bench = act508_bench()
    bench.set_field(0, angle_deg=5.0)
    width = default_picture_width(bench.state())
    corner = np.hypot(*[np.tan(np.radians(width / 2))] * 2)
    assert np.degrees(np.arctan(corner)) == pytest.approx(5.0, abs=0.01)

    microscope = paraxial_camera(150.0)
    microscope.set_field(0, height_y_mm=2.0)
    assert default_picture_width(microscope.state()) == pytest.approx(4.0 / np.sqrt(2), abs=0.01)


def test_a_beams_offset_is_set_aside_and_said():
    bench = paraxial_camera()
    bench.set_field(0, offset_mm=5.0)

    result = compute_image_simulation(bench.state(), pixels=60)

    assert "offset" in result.notes[0]
    assert centroid_mm(result) == pytest.approx((0.0, 0.0), abs=0.3)


def test_what_makes_no_image_says_why():
    empty = compute_image_simulation(Bench(empty=True).state())
    assert empty.unavailable_reason == "No lens on the bench" and empty.image.size == 0

    telescope = Bench(empty=True)
    telescope.add_paraxial_lens(100.0, 100.0)
    telescope.add_paraxial_lens(50.0, 250.0)
    telescope.set_image_z(400.0)
    assert "collimated" in compute_image_simulation(telescope.state()).unavailable_reason


@pytest.mark.parametrize(
    "arguments",
    [
        dict(width=0.0),
        dict(width=170.0),
        dict(pixels=10),
        dict(wavelengths_nm=(500.0, 600.0)),
        dict(picture=np.zeros(10)),
    ],
)
def test_impossible_settings_are_refused(arguments):
    with pytest.raises(ValueError):
        prepare_image_simulation(act508_bench().state(), **arguments)


def test_rendering_reports_its_progress_and_can_be_stopped():
    plan = prepare_image_simulation(act508_bench().state(), pixels=60)
    shares: list[float] = []

    assert render_image(plan, lambda share: shares.append(share) or True) is not None
    assert shares == sorted(shares) and shares[-1] == 1.0
    assert render_image(plan, lambda share: False) is None


def test_it_is_light_that_adds_up_not_the_files_values():
    """A mid grey (0.5 in the file) is 21% of the light of white."""
    state = paraxial_camera().state()
    mid_grey = np.full((8, 8), 0.5)

    result = compute_image_simulation(state, mid_grey, 20.0, ONE_WAVELENGTH, 100)

    assert value_at(result, 0.0, 0.0) == pytest.approx(0.214, abs=0.003)
    assert result.shown[50, 50] == pytest.approx([0.5] * 3, abs=0.005)


def test_pictures_are_read_from_files(tmp_path):
    from matplotlib.image import imsave

    path = tmp_path / "picture.png"
    imsave(path, chessboard(pixels=64))
    assert np.allclose(load_picture(path), chessboard(pixels=64), atol=0.01)

    see_through = np.zeros((4, 4, 4), dtype=np.uint8)  # black, wholly see-through
    assert np.all(as_picture(see_through) == 1.0)

    broken = tmp_path / "broken.png"
    broken.write_text("not a picture")
    with pytest.raises(ValueError, match="Cannot read"):
        load_picture(broken)


@pytest.mark.parametrize("numerical_aperture", [0.06, 0.1])  # the lens takes 0.05
def test_a_field_wider_than_the_aperture_still_dims_as_cos_to_the_fourth(numerical_aperture):
    """The aperture's own dimming must not be counted twice."""
    bench = paraxial_camera(100.0, diameter_mm=10.0)
    bench.set_field(0, numerical_aperture=numerical_aperture)

    result = compute_image_simulation(bench.state(), np.ones((8, 8)), 90.0, ONE_WAVELENGTH, PIXELS)

    height_mm = 100.0 * np.tan(np.radians(20.0))
    assert value_at(result, 0.0, -height_mm) == pytest.approx(
        np.cos(np.radians(20.0)) ** 4, abs=0.01
    )
    assert "aperture filled" in " ".join(result.notes)


@pytest.mark.parametrize("iris_mm", [6.0, 3.5, 2.2, 1.8])
def test_white_next_to_the_axis_is_one_however_far_the_aperture_is_stopped_down(iris_mm):
    bench = paraxial_camera(diameter_mm=10.0)
    bench.set_field(0, diameter_mm=10.0)
    bench.add_aperture(front_z_mm=199.0, diameter_mm=iris_mm)
    bench.set_image_z(250.0)

    result = compute_image_simulation(bench.state(), np.ones((8, 8)), 10.0, ONE_WAVELENGTH, 100)

    assert result.unavailable_reason == ""
    assert value_at(result, 0.0, 0.0) == pytest.approx(1.0, abs=0.01)


def test_a_slow_beam_brought_to_a_focus_is_not_taken_for_collimated():
    bench = Bench(empty=True)
    bench.add_paraxial_lens(500.0, 100.0)
    bench.set_field(0, diameter_mm=1.0)
    bench.set_image_z(600.0)

    assert compute_image_simulation(bench.state(), pixels=60).unavailable_reason == ""


@pytest.mark.parametrize("vergence_dioptres", [-10.0, 3.0])
def test_a_distant_scene_is_lit_alike_whatever_the_beams_vergence(vergence_dioptres):
    bench = paraxial_camera(diameter_mm=10.0)
    expected = compute_image_simulation(bench.state(), np.ones((8, 8)), 30.0, ONE_WAVELENGTH, 100)

    bench.set_field(0, vergence_dioptres=vergence_dioptres)
    result = compute_image_simulation(bench.state(), np.ones((8, 8)), 30.0, ONE_WAVELENGTH, 100)

    assert result.image == pytest.approx(expected.image, abs=1e-6)


RELAY_FOCAL_MM = 50.0
RELAYED_Z_MM = 50.0  # the plane the relay images onto the small lens


def relay_onto_small_lens(source_z_mm: float = RELAYED_Z_MM) -> Bench:
    """A 4f relay of ideal 50 mm lenses (50 mm across) that images the plane z = 50 mm
    onto a third, 4 mm across, which focuses a 2 mm beam on the image plane: a scan pivot
    relayed into an objective's pupil, as on cousa_with_paraxial_scan_engine (#582). Beams
    that pivot on that plane get through whole at any angle up to 7 degrees; beams that
    pivot on the first lens miss the small lens from 3.4 degrees out. The source plane is at
    ``source_z_mm``."""
    bench = Bench(empty=True)
    for distance_mm, diameter_mm in ((50.0, 50.0), (150.0, 50.0), (200.0, 4.0)):
        bench.add_paraxial_lens(RELAY_FOCAL_MM, RELAYED_Z_MM + distance_mm, diameter_mm)
    bench.lock_source_gap(False)
    bench.set_source_z(source_z_mm)
    bench.set_field(0, diameter_mm=2.0, wavelength_nm=ONE_WAVELENGTH[0])
    bench.set_image_z(RELAYED_Z_MM + 200.0 + RELAY_FOCAL_MM)
    return bench


@pytest.mark.parametrize("chosen_stop", [None, 0])  # none, or the first lens, not filled
def test_a_scene_pivots_where_the_designs_beams_do_not_on_the_first_lens(chosen_stop):
    """#582: the scene's beams used to pivot on the first lens (or on a chosen stop the fields
    do not fill), so they walked off the small lens the relay images the source plane onto,
    and the picture's edge went black. Pivoting on the source plane, as the design's own beams
    and the exported Zemax file do, nothing is clipped and a white picture dims as cos^4."""
    bench = relay_onto_small_lens()
    if chosen_stop is not None:
        bench.set_stop(chosen_stop)
    state = bench.state()

    lit, _notes = scene_lighting(state)
    result = compute_image_simulation(state, np.ones((8, 8)), 12.0, ONE_WAVELENGTH, PIXELS)

    assert lit.source_z == state.source_z
    assert value_at(result, 0.0, 0.0) == pytest.approx(1.0, abs=0.01)
    for angle_deg in (2.0, 4.0):
        image_mm = RELAY_FOCAL_MM * np.tan(np.radians(angle_deg))
        for x_mm, y_mm in ((0.0, image_mm), (0.0, -image_mm), (image_mm, 0.0)):
            assert value_at(result, x_mm, y_mm) == pytest.approx(
                np.cos(np.radians(angle_deg)) ** 4, abs=0.01
            )


def test_with_a_filled_stop_the_scene_pivots_there_wherever_the_source_plane_is():
    """Beams that fill the stop are aimed through it, so the source plane makes no difference
    (unchanged by #582)."""
    pictures = []
    for source_z_mm in (RELAYED_Z_MM, RELAYED_Z_MM - 40.0):
        bench = relay_onto_small_lens(source_z_mm)
        bench.set_stop(2)
        bench.set_fields_fill_stop()
        state = bench.state()
        lit, _notes = scene_lighting(state)
        assert lit.source_z == state.elements[2].z
        pictures.append(
            compute_image_simulation(state, np.ones((8, 8)), 12.0, ONE_WAVELENGTH, PIXELS)
        )

    assert pictures[1].image == pytest.approx(pictures[0].image, abs=1e-6)
    image_mm = RELAY_FOCAL_MM * np.tan(np.radians(4.0))
    assert value_at(pictures[0], 0.0, image_mm) == pytest.approx(
        np.cos(np.radians(4.0)) ** 4, abs=0.01
    )


def test_the_built_in_photographs_are_read_by_name():
    for name in BUILT_IN_PICTURES:
        picture = load_picture(name)
        assert picture.shape == (1350, 1800, 3)
        assert 0.1 < picture.mean() < 0.9  # a photograph, neither black nor white


def test_a_very_tall_picture_is_bounded_or_refused():
    state = paraxial_camera().state()

    plan = prepare_image_simulation(state, np.ones((600, 100)), pixels=400)

    assert max(plan.shape) < 500
    with pytest.raises(ValueError, match="times as tall"):
        prepare_image_simulation(state, np.ones((3000, 60)))


def test_a_large_picture_is_shrunk():
    assert as_picture(np.ones((3000, 6000), dtype=np.uint8) * 255).shape == (1000, 2000, 3)


def test_an_empty_bench_with_object_points_says_there_is_no_lens():
    bench = Bench(empty=True)
    bench.set_finite_object()

    result = compute_image_simulation(bench.state())

    assert result.unavailable_reason == "No lens on the bench"


@pytest.mark.parametrize("extension", ["jpg", "png", "tif"])
@pytest.mark.parametrize("orientation", range(1, 9))
def test_a_photograph_is_shown_as_a_picture_viewer_shows_it(tmp_path, extension, orientation):
    from PIL import Image, ImageOps

    quarters = np.zeros((32, 32, 3), np.uint8)  # four colours, so every turn can be told
    quarters[:16, :16], quarters[:16, 16:] = (255, 0, 0), (0, 255, 0)
    quarters[16:, :16] = (0, 0, 255)
    path = tmp_path / f"photo.{extension}"
    stored = Image.fromarray(quarters)
    exif = stored.getexif()
    exif[274] = orientation
    stored.save(path, exif=exif)
    with Image.open(path) as opened:
        as_viewed = np.asarray(ImageOps.exif_transpose(opened).convert("RGB")) / 255

    assert load_picture(path) == pytest.approx(as_viewed, abs=0.1)


# ------------------------------------------------------- the evaluation plane (#249)


def two_lens_camera() -> Bench:
    """Two ideal lenses (f = 50 mm at z = 200 and f = 100 mm at z = 300), a distant scene, the
    image plane at the pair's focus."""
    bench = Bench(empty=True)
    bench.add_paraxial_lens(50.0, 200.0, diameter_mm=20.0)
    bench.add_paraxial_lens(100.0, 300.0, diameter_mm=20.0)
    bench.set_field(0, diameter_mm=2.0, wavelength_nm=ONE_WAVELENGTH[0])
    bench.set_image_z(380.0)
    return bench


def picture_of(bench: Bench) -> ImageSimulationResult:
    return bench.image_simulation(np.ones((8, 8)), 40.0, ONE_WAVELENGTH, 100)


def test_the_picture_is_imaged_at_the_evaluation_plane_behind_the_lens():
    bench = paraxial_camera()
    in_focus = picture_of(bench)
    bench.evaluation_plane = 262.0  # 12 mm behind the focus: every point is a blur
    at_plane = picture_of(bench)

    reference = paraxial_camera()
    reference.set_image_z(262.0)
    assert at_plane.image == pytest.approx(picture_of(reference).image, abs=1e-9)
    assert at_plane.half_width_mm == pytest.approx(picture_of(reference).half_width_mm)
    assert at_plane.half_width_mm != pytest.approx(in_focus.half_width_mm, rel=1e-3)
    assert at_plane.evaluation_plane == "at the evaluation plane, z = 262.0 mm"
    assert in_focus.evaluation_plane == ""


def test_the_picture_at_a_plane_between_lenses_is_that_of_the_lenses_in_front():
    bench = two_lens_camera()
    bench.evaluation_plane = 240.0  # between the lenses, 40 mm behind the first
    at_plane = picture_of(bench)

    reference = Bench(empty=True)
    reference.add_paraxial_lens(50.0, 200.0, diameter_mm=20.0)
    reference.set_field(0, diameter_mm=2.0, wavelength_nm=ONE_WAVELENGTH[0])
    reference.set_image_z(240.0)
    expected = picture_of(reference)
    assert at_plane.image == pytest.approx(expected.image, abs=1e-9)
    assert at_plane.half_width_mm == pytest.approx(expected.half_width_mm)


def test_a_stop_behind_the_evaluation_plane_still_sets_the_blur():
    """The iris behind the plane is not in the cut-off design, but it sets the pupil: its radius
    sets the size of the on-axis blur at the plane. (The picture's frame is no measure of it:
    it holds the picture's image and only a small margin for the blur.)"""

    def blur_mm_and_picture(iris_radius_mm: float):
        bench = Bench(empty=True)
        bench.add_paraxial_lens(200.0, 50.0, diameter_mm=25.4)
        bench.add_aperture(160.0, diameter_mm=2.0 * iris_radius_mm)
        bench.add_paraxial_lens(80.0, 400.0, diameter_mm=25.4)
        bench.set_field(0, diameter_mm=8.0, wavelength_nm=ONE_WAVELENGTH[0])
        bench.set_stop(1)
        bench.set_fields_fill_stop(True)
        bench.set_image_z(600.0)
        bench.evaluation_plane = 140.0  # in front of the iris; the light is converging
        lit, _notes = scene_lighting(evaluated_state(bench.state()))
        # The copy that is imaged and the design that aims it are the same design.
        assert lit.whole_design.fields[0] == lit.fields[0]
        assert lit.whole_design.source_z == lit.source_z
        traced = _trace_radii(lit, build_optic(lit), np.zeros(1), ONE_WAVELENGTH, pupil_points(200))
        got = traced.arrived[0, 0] > 0
        assert got.all()
        return float(np.std(traced.y_mm[0, 0])), picture_of(bench)

    wide, picture = blur_mm_and_picture(4.0)
    narrow, _ = blur_mm_and_picture(2.0)
    assert wide / narrow == pytest.approx(2.0, rel=0.02)
    assert not picture.unavailable_reason and picture.evaluation_plane


def test_the_figure_says_where_the_image_is():
    bench = paraxial_camera()
    bench.evaluation_plane = 262.0
    figure = draw_image_simulation(picture_of(bench))
    assert any("evaluation plane" in text.get_text() for text in figure.texts)


def test_a_plate_tilted_in_converging_light_has_no_picture_and_one_in_parallel_light_has():
    """A 6 mm plate at 45 degrees behind the lens moves the image 2 mm to one side; the picture,
    worked out along one radius and turned round the axis, showed its middle as a ring of 2 mm.
    In front of the lens the plate moves the beams, not where they focus."""
    pictures = {}
    for where, front_z_mm in (("behind", 215.0), ("in front", 170.0)):
        bench = paraxial_camera(diameter_mm=30.0)
        plate = bench.add_window(front_z_mm, diameter_mm=12.0, thickness_mm=6.0)
        middle = square_picture(0.0, 0.0)
        straight = bench.image_simulation(middle, 8.0, ONE_WAVELENGTH, PIXELS)
        assert not straight.unavailable_reason
        bench.set_plate_tilt(plate.index, 45.0)
        pictures[where] = bench.image_simulation(middle, 8.0, ONE_WAVELENGTH, PIXELS)
    assert pictures["behind"].unavailable_reason == ONE_SIDED_REASON
    assert not pictures["in front"].unavailable_reason
    assert centroid_mm(pictures["in front"]) == pytest.approx((0.0, 0.0), abs=0.02)


def test_the_picture_is_shown_on_as_many_pixels_as_the_image():
    """#538: a picture with all its pixels beside an image of 200 made any lens look soft."""
    picture = np.random.default_rng(1).random((900, 1800))
    result = compute_image_simulation(
        paraxial_camera()._state(), picture, 10.0, ONE_WAVELENGTH, pixels=PIXELS
    )
    shown = result.shown_source
    assert shown.shape == (PIXELS // 2, PIXELS, 3)
    assert to_light(shown).mean() == pytest.approx(to_light(result.source).mean(), rel=1e-3)
    assert result.source.shape == (900, 1800, 3)  # still the picture as in its file


def test_a_picture_with_fewer_pixels_than_the_image_is_shown_as_it_is():
    picture = np.random.default_rng(1).random((20, 30))
    result = compute_image_simulation(paraxial_camera()._state(), picture, 10.0, pixels=PIXELS)
    assert result.shown_source is result.source


@pytest.mark.parametrize(
    "half_width_mm, pixel", [(20.0, "200"), (0.9, "9.0"), (1.2, "12"), (0.003, "0.03")]
)
def test_the_title_gives_the_pixels_size(half_width_mm, pixel):
    result = ImageSimulationResult(
        image=np.zeros((10, 200, 3)),
        half_width_mm=half_width_mm,
        half_height_mm=1.0,
        wavelengths_nm=ONE_WAVELENGTH,
    )
    assert result.image_title() == (
        f"Image: {2 * half_width_mm:.3g} x 2 mm, pixels of {pixel} µm at 587.6 nm"
    )


def test_spots_are_compared_with_the_pixel_by_the_status_bars_rms():
    bench = paraxial_camera()  # an ideal lens on the axis: a spot of next to nothing
    result = bench.image_simulation(width=10.0, pixels=PIXELS)
    assert result.pixel_um == pytest.approx(2000.0 * result.half_width_mm / PIXELS)
    assert result.rms_spot_radius_um == pytest.approx(1000.0 * bench.spots()[0].rms_radius)
    assert result.spots_smaller_than_pixel is True

    bench.set_image_z(240.0)  # 10 mm from focus
    assert bench.image_simulation(width=10.0, pixels=PIXELS).spots_smaller_than_pixel is False
    nothing = ImageSimulationResult()
    assert nothing.pixel_um is None and nothing.spots_smaller_than_pixel is None


def test_measuring_the_spot_does_not_change_the_rendered_image(monkeypatch):
    bench = paraxial_camera()
    with_it = bench.image_simulation(width=10.0, pixels=PIXELS)
    shown = with_it.shown_source
    dark = replace(trace_spot(bench._state()), x=np.empty(0), y=np.empty(0))
    monkeypatch.setattr("raycrafter.core.image_simulation.trace_spot", lambda _state: replace(dark))
    without = bench.image_simulation(width=10.0, pixels=PIXELS)
    np.testing.assert_array_equal(with_it.image, without.image)
    np.testing.assert_array_equal(with_it.source, without.source)
    assert shown.shape[1] == PIXELS


def test_sharp_on_the_axis_and_blurred_at_the_edge_is_not_called_the_pixels_blur():
    """The note speaks of the whole picture: a selected axis field alone cannot answer for it."""
    bench = Bench(empty=True)
    bench.add_lens("LA1509-A")
    bench.set_field(0, diameter_mm=20.0)
    bench.add_field(angle_deg=12.0)
    bench.select_field(0)
    bench.autofocus()
    result = bench.image_simulation(pixels=PIXELS)
    axis, edge = (1000.0 * spot.rms_radius for spot in bench.spots())
    assert result.rms_spot_radius_um == pytest.approx(axis)
    assert axis < result.pixel_um < edge
    assert result.widest_rms_spot_um == pytest.approx(edge, rel=0.1)  # white light, not one colour
    assert result.spots_smaller_than_pixel is False


def test_colour_fringes_count_as_the_lenss_blur():
    bench = Bench(empty=True)
    bench.add_lens("LA1509-A")
    bench.set_field(0, diameter_mm=5.0)
    bench.autofocus()
    one_colour = bench.image_simulation(width=1.0, wavelengths_nm=ONE_WAVELENGTH, pixels=PIXELS)
    white = bench.image_simulation(width=1.0, wavelengths_nm=(610.0, 550.0, 465.0), pixels=PIXELS)
    assert white.widest_rms_spot_um > 2.0 * one_colour.widest_rms_spot_um


def test_the_spot_is_that_of_the_evaluation_plane_while_it_is_set():
    bench = Bench(empty=True)
    bench.set_field(0, diameter_mm=10.0)
    bench.add_lens("AC254-100-A")
    bench.autofocus()
    at_focus = bench.image_simulation(width=5.0, pixels=PIXELS)
    bench.evaluation_plane = bench.image_z_mm - 10.0  # an f/10 cone, 10 mm from its focus
    at_plane = bench.image_simulation(width=5.0, pixels=PIXELS)
    assert at_plane.rms_spot_radius_um == pytest.approx(1000.0 * bench.spots()[0].rms_radius)
    assert at_plane.rms_spot_radius_um > 300.0 > at_focus.rms_spot_radius_um
    assert at_focus.spots_smaller_than_pixel and not at_plane.spots_smaller_than_pixel
