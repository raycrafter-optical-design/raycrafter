"""Pictures through what is not the same all round the axis (#392): a spider's vanes, a body off
the axis or not round, and a fold mirror or a rectangular opening (#23) that cuts some of the
light.

The simulation traces one radius of the scene and turns it, with the light stopped after the
turn. Here it is checked against rays traced from each place of the scene by itself, through the
obstructions and mirrors as they are (``star_field.trace_stars``), which assume no symmetry.
"""

from __future__ import annotations

import copy
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from scipy.ndimage import gaussian_filter

from raycrafter.core import image_shadows, image_simulation, obstructions, star_field
from raycrafter.core.model import OpticalModel
from raycrafter.core.optic_builder import build_optic
from raycrafter.core.ray_launch import launch_rays, trace_rays
from raycrafter.core.spots import transmitted
from raycrafter.core.state import BeamField, ObjectPoint, OpticalState, PlacedAperture
from raycrafter.core.windows import make_window

sys.path.insert(0, str(Path(__file__).parent))
from test_fold_mirror_analyses import beam_bench  # noqa: E402
from test_obstruction_analyses import perfect_lens  # noqa: E402

WAVELENGTH_NM = 550.0
PIXELS = 100
WHITE = np.ones((8, 8))
HEXAGON = [(6.0, 0.0), (3.0, 7.0), (-3.0, 7.0), (-7.0, 0.0), (-3.0, -5.0), (3.0, -5.0)]


def newtonian() -> OpticalState:
    """The live Newtonian as it is put on the bench: 200 mm f/5, four vanes, an offset diagonal."""
    model = OpticalModel(empty=True)
    model.add_instrument("newtonian", {})
    return copy.deepcopy(model.state)


def landed(result) -> np.ndarray:
    """One channel of the image as it lands: first row at +y, first column at -x."""
    image = result.image[:, :, 0]
    return image[::-1, ::-1] if result.turned_upright else image


def star_rays(state: OpticalState, places: np.ndarray, width_deg: float, rays: int):
    """The rays of stars at places (n x 2, x and y from -1 to 1 across the picture), and one on
    the axis before them, each traced by itself."""
    half = np.tan(np.radians(0.5 * width_deg))
    angles = np.degrees(np.arctan(np.vstack([[0.0, 0.0], places]) * half))
    stars = star_field.Stars(angles[:, 0], angles[:, 1], np.ones(len(angles)))
    lit, _notes = image_simulation.scene_lighting(state)
    return star_field.trace_stars(lit, build_optic(lit), stars, (WAVELENGTH_NM,), rays)


# ---------------------------------------------------------------- the share of a patch


@pytest.mark.parametrize(
    "settings",
    [
        {"diameter_mm": 9.0, "vane_count": 3, "vane_width_mm": 0.5, "vane_angle_deg": 20.0},
        {"shape": "ellipse", "width_mm": 12.0, "height_mm": 7.0, "vane_count": 0},
        {"shape": "rectangle", "width_mm": 5.0, "height_mm": 9.0, "vane_count": 4},
    ],
)
def test_the_share_left_open_is_that_of_the_obstructions_area(settings):
    """Over a plane the patches add up to the area blocked, though each is wider than a vane; and
    a patch of no size is open or shut as the obstruction blocks its point."""
    obstruction = obstructions.make_obstruction(
        0.0, centre_x_mm=1.003, centre_y_mm=-2.007, **settings
    )
    line = (np.arange(1000) + 0.5) * 0.04 - 20.0
    x, y = (each.ravel() for each in np.meshgrid(line, line))
    blocked = obstructions.blocked(obstruction, x, y)
    shadow = image_shadows.ObstructionShadow([(x, y)], obstruction)

    assert 1.0 - shadow.open_share([(x, y)], 1.5).mean() == pytest.approx(blocked.mean(), rel=0.02)
    np.testing.assert_array_equal(shadow.open_share([(x, y)], 1e-9) < 0.5, blocked)


# ------------------------------------------------------------- an even picture's light


def far_obstruction() -> OpticalState:
    """An offset body with vanes 100 mm in front of the lens, where the light of each place of the
    scene crosses elsewhere: it shades one side of the picture more than the other."""
    state = perfect_lens()
    state.elements.insert(
        0,
        obstructions.make_obstruction(
            -80.0, diameter_mm=8.0, centre_x_mm=3.0, centre_y_mm=5.0, vane_count=3
        ),
    )
    state.source_z = -100.0
    return state


def rectangular(rectangle_mm: tuple[float, float], tilt_deg: float = 0.0) -> OpticalState:
    """A rectangular window 80 mm in front of the ideal lens, in a 20 mm beam."""
    state = perfect_lens()
    state.fields[0].diameter_mm = 20.0
    window = make_window(diameter_mm=40.0, thickness_mm=3.0, z=-60.0)
    window.rectangle_mm, window.semi_aperture = rectangle_mm, 0.5 * rectangle_mm[1]
    window.tilt_x_deg = tilt_deg
    if tilt_deg:
        # The plate moves the light aside, which the picture does not count at a round rim. And
        # the light of each place is weighed by that filling the first lens, which goes wrong
        # for a tilted one: here that is an untilted window.
        state.elements[0].semi_aperture = 40.0
        state.elements.insert(0, make_window(diameter_mm=60.0, z=-75.0))
    state.elements.insert(-1, window)
    state.source_z = -100.0
    return state


def slit(rectangle_mm: tuple[float, float]) -> OpticalState:
    """A rectangular aperture 80 mm in front of the lens."""
    state = rectangular(rectangle_mm)
    state.elements[0] = PlacedAperture(z=-80.0, rectangle_mm=rectangle_mm)
    return state


def folded(z: float, **mirror) -> OpticalState:
    return beam_bench([(z, mirror)], BeamField(diameter_mm=20.0))


@pytest.mark.parametrize(
    "make_state, width_deg",
    [
        (newtonian, 1.2),
        (far_obstruction, 8.0),
        (lambda: folded(20.0, shape="rectangle", width_mm=17.0, length_mm=26.0), 8.0),
        (
            lambda: folded(
                250.0, shape="ellipse_free", width_mm=11.0, length_mm=14.0, turn_deg=30.0
            ),
            3.0,
        ),
        (lambda: folded(160.0, shape="polygon", outline_mm=HEXAGON), 6.0),
        (lambda: rectangular((13.0, 24.0)), 8.0),
        (lambda: rectangular((24.0, 15.0), tilt_deg=45.0), 8.0),
        (lambda: rectangular((24.0, 15.0), tilt_deg=-45.0), 8.0),
        (lambda: slit((12.0, 16.0)), 8.0),
    ],
    ids=[
        "newtonian",
        "obstruction",
        "rectangle",
        "turned ellipse",
        "polygon",
        "window",
        "tilted window",
        "window tilted back",
        "aperture",
    ],
)
def test_each_place_of_an_even_picture_has_the_light_that_gets_through_from_there(
    make_state, width_deg
):
    state = make_state()
    places = np.array([[x, y] for x in (-0.7, 0.0, 0.7) for y in (-0.7, 0.0, 0.7)])
    rays = star_rays(state, places, width_deg, 20_000)
    through = rays.arrived[0].mean(axis=1) * rays.launched_area
    expected = through[1:] / through[0]
    # A flat chart's even brightness (``image_simulation``) falls by cos^3 of its angle.
    slope_squared = np.sum((places * np.tan(np.radians(width_deg / 2.0))) ** 2, axis=1)
    expected *= (1.0 + slope_squared) ** -1.5

    result = image_simulation.compute_image_simulation(
        state, WHITE, width_deg, (WAVELENGTH_NM,), PIXELS
    )

    assert not result.unavailable_reason
    image = landed(result)
    rows, columns = image.shape
    pixel_mm = 2.0 * result.half_width_mm / columns
    found = []
    for number in range(1, len(expected) + 1):
        arrived = rays.arrived[0, number]
        column = rays.x_mm[0, number][arrived].mean() / pixel_mm + 0.5 * (columns - 1)
        row = 0.5 * (rows - 1) - rays.y_mm[0, number][arrived].mean() / pixel_mm
        row, column = int(round(row)), int(round(column))
        found.append(image[row - 2 : row + 3, column - 2 : column + 3].mean())
    assert np.ptp(expected) > 0.05  # the light is not the same everywhere
    np.testing.assert_allclose(found, expected, atol=0.03)  # 100 rays a cell


def test_an_even_picture_stays_even_across_vanes_narrower_than_the_rays_are_apart():
    """The beam of the Newtonian moves over 1 mm vanes from place to place: a ray at a time
    stopped (of 100) would ripple the picture by 1 %."""
    result = image_simulation.compute_image_simulation(
        newtonian(), WHITE, 0.3, (WAVELENGTH_NM,), PIXELS
    )

    middle = result.image[10:-10, 10:-10, 0]
    assert middle.std() < 0.002
    assert middle.mean() == pytest.approx(1.0, abs=0.003)


# -------------------------------------------------------------------- the shape of a blur


def point_picture(x: float, y: float, half: float = 0.012) -> np.ndarray:
    """Black with a small white square; places run from -1 to 1 across and up the picture."""
    line = (np.arange(301) + 0.5) / 301 * 2.0 - 1.0
    across, up = np.meshgrid(line, -line)
    return ((np.abs(across - x) < half) & (np.abs(up - y) < half)).astype(float)


@pytest.mark.parametrize("place", [(0.6, 0.4), (-0.5, 0.6)])
def test_a_point_out_of_focus_shows_the_shadow_as_the_traced_rays_do(place):
    """The blur of a point off the axis: a disc with the diagonal's offset shadow and the
    spider's cross, which turn neither with the point nor with the picture. Turned by a half or
    a quarter turn, or mirrored, it does not fit the traced one as well."""
    state = newtonian()
    state.elements[0].vane_width_mm = 12.0  # wide enough to be seen by 400 rays
    state.elements[0].vane_count = 3
    state.elements[0].centre_y_mm = -25.0
    state.image_z += 6.0
    width_deg, pixels = 0.3, 300

    result = image_simulation.compute_image_simulation(
        state, point_picture(*place), width_deg, (WAVELENGTH_NM,), pixels
    )
    image = landed(result)
    rays = star_rays(state, np.array([place]), width_deg, 40_000)
    arrived = rays.arrived[0, 1]
    traced = np.zeros((pixels, pixels))
    image_simulation.add_light(
        traced,
        rays.x_mm[0, 1][arrived],
        rays.y_mm[0, 1][arrived],
        np.ones(arrived.sum()),
        2.0 * result.half_width_mm / pixels,
    )

    def centre(light: np.ndarray) -> tuple[float, float]:
        rows, columns = np.indices(light.shape)
        return np.average(rows, weights=light), np.average(columns, weights=light)

    np.testing.assert_allclose(centre(image), centre(traced), atol=0.5)  # pixels
    row, column = (int(round(each)) for each in centre(traced))
    box = np.s_[row - 40 : row + 41, column - 40 : column + 41]
    simulated, expected = (gaussian_filter(each, 3.0)[box] for each in (image, traced))

    def likeness(light: np.ndarray) -> float:
        return float(np.corrcoef(light.ravel(), expected.ravel())[0, 1])

    assert likeness(simulated) > 0.98
    for turned in (simulated[::-1], simulated[:, ::-1], simulated[::-1, ::-1], simulated.T):
        assert likeness(turned) < likeness(simulated) - 0.03


@pytest.mark.parametrize("kind", ["aperture", "window"])
@pytest.mark.parametrize("sides", [(12.0, 6.0), (6.0, 12.0)])
def test_a_point_out_of_focus_through_a_rectangle_is_that_rectangle(kind, sides):
    """5 mm behind the focus of an f = 100 mm lens the blur is the opening, 1/20 of its size:
    an evenly lit rectangle, whose light has an RMS width of its side / sqrt(12) each way."""
    state = slit(sides) if kind == "aperture" else rectangular(sides)
    state.image_z += 5.0
    result = image_simulation.compute_image_simulation(
        state, point_picture(0.0, 0.0), 1.0, (WAVELENGTH_NM,), 300
    )
    assert not result.unavailable_reason
    light = result.image[:, :, 0]
    pixel_mm = 2.0 * result.half_width_mm / light.shape[1]
    rows, columns = np.indices(light.shape)
    square_mm = 0.012 * 2.0 * result.half_width_mm  # of the picture's own white square
    for places, side_mm in ((columns, sides[0]), (rows, sides[1])):
        spread = np.sqrt(np.cov(places.ravel(), aweights=light.ravel()) * pixel_mm**2)
        expected = np.sqrt(((side_mm / 20.0) ** 2 + square_mm**2) / 12.0)
        # The edges are blurred by a patch of the beam (``image_shadows``).
        assert spread == pytest.approx(expected, rel=0.06)


def test_rectangles_that_cut_nothing_leave_the_picture_as_it_was():
    wide = image_simulation.compute_image_simulation(rectangular((30.0, 30.0)), pixels=PIXELS)
    state = rectangular((30.0, 30.0))
    state.elements[0].rectangle_mm, state.elements[0].semi_aperture = None, 20.0
    round_one = image_simulation.compute_image_simulation(state, pixels=PIXELS)
    np.testing.assert_allclose(wide.image, round_one.image, atol=1e-12)


# ------------------------------------------------------------- other ways to the same picture


def test_a_centred_disc_gives_the_same_picture_traced_or_laid_over(monkeypatch):
    """A design that is the same all round the axis keeps its trace; laying its shadow over the
    rays afterwards gives the same picture to the sharpness of the shadow's edge."""
    state = perfect_lens(0.4)
    state.image_z += 3.0
    traced = image_simulation.compute_image_simulation(state, pixels=PIXELS)
    monkeypatch.setattr(obstructions, "all_round_about_axis", lambda _state: False)
    laid_over = image_simulation.compute_image_simulation(state, pixels=PIXELS)

    assert not traced.unavailable_reason
    np.testing.assert_allclose(laid_over.image, traced.image, atol=0.05)
    assert np.std(laid_over.image - traced.image) < 0.01


def test_an_object_at_a_finite_distance_is_shaded_as_its_own_rays_are():
    """An off-axis body between an object and the lens: the light of four object points against
    that of rays traced from each."""
    state = perfect_lens()
    lens_z = state.elements[0].z
    state.source_z = lens_z - 200.0
    state.fields = [ObjectPoint(numerical_aperture=0.02, wavelength_nm=WAVELENGTH_NM)]
    state.image_z = lens_z + 200.0  # f = 100 mm: twice f on both sides
    state.elements.insert(
        0,
        obstructions.make_obstruction(
            lens_z - 100.0, diameter_mm=3.0, centre_x_mm=2.0, centre_y_mm=1.0, vane_count=0
        ),
    )
    result = image_simulation.compute_image_simulation(state, WHITE, 6.0, (WAVELENGTH_NM,), PIXELS)
    image = landed(result)
    pixel_mm = 2.0 * result.half_width_mm / PIXELS

    def share(x_mm: float, y_mm: float) -> float:
        point = replace(state.fields[0], height_x_mm=x_mm, height_y_mm=y_mm)
        optic = build_optic(state)
        pupil_x, pupil_y = image_simulation.pupil_points(20_000)
        rays = launch_rays(state, point, optic, pupil_x, pupil_y)
        return float(transmitted(trace_rays(optic, rays)).mean())

    assert not result.unavailable_reason
    shares = []
    for x_mm, y_mm in [(2.0, 2.0), (-2.0, 2.0), (2.0, -2.0), (-2.0, -2.0)]:
        # The magnification is -1.
        column = int(round(-x_mm / pixel_mm + 0.5 * (PIXELS - 1)))
        row = int(round(0.5 * (PIXELS - 1) + y_mm / pixel_mm))
        found = image[row - 2 : row + 3, column - 2 : column + 3].mean()
        shares.append(share(x_mm, y_mm))
        assert found == pytest.approx(shares[-1] / share(0.0, 0.0), abs=0.03)
    assert np.ptp(shares) > 0.05


def test_the_picture_at_an_evaluation_plane_has_the_shadow_too():
    """The bench is cut off at the plane; the obstruction is in front of it."""
    state = far_obstruction()
    at_image = image_simulation.compute_image_simulation(
        state, WHITE, 8.0, (WAVELENGTH_NM,), PIXELS
    )
    state.evaluation_plane_separate, state.evaluation_z = True, state.image_z
    state.image_z += 50.0
    at_plane = image_simulation.compute_image_simulation(
        state, WHITE, 8.0, (WAVELENGTH_NM,), PIXELS
    )

    assert at_plane.evaluation_plane
    np.testing.assert_allclose(at_plane.image, at_image.image, atol=1e-6)


def test_an_obstruction_over_the_whole_beam_leaves_no_picture_and_says_so():
    state = perfect_lens(diameter_mm=30.0, vane_count=4)
    result = image_simulation.compute_image_simulation(state, pixels=PIXELS)
    assert result.unavailable_reason == image_simulation.NO_LIGHT_IN_THE_MIDDLE


def test_the_live_newtonian_gives_a_picture_at_its_own_field():
    result = image_simulation.compute_image_simulation(newtonian(), pixels=PIXELS)
    assert not result.unavailable_reason
    assert result.image.max() > 0.9
