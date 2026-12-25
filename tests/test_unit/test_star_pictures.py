"""The star pictures (#379): the star field (``core.star_field``) and the star test
(``core.star_test``), against known results.

- A perfect lens images every star to a point at f tan(angle), with the same light where nothing
  vignettes it.
- A paraboloid's star off the axis shows third-order coma (#373, #369): its sagittal rays land
  S = theta f / (16 N^2) from the chief ray, its flare reaches 3 S from it, and the figure is
  2 S wide.
- Far out of focus, an obstructed pupil's star is a disc with a hole whose radius is the
  obstruction ratio of the disc's (geometric optics).
- In focus, a perfect obstructed lens gives the annular Airy pattern,
  [2 J1(v) / v - eps^2 2 J1(eps v) / (eps v)]^2 / (1 - eps^2)^2 with v = 2 pi NA r / lambda,
  its peak 1 (the Strehl ratio).
- Inside and outside focus are the same for a perfect lens, and differ with spherical
  aberration: undercorrected (W040 > 0), the bright rim is inside focus; spider vanes put
  spikes at right angles to themselves.
"""

from __future__ import annotations

import math
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from scipy.special import j1

from raycrafter.core import image_simulation, star_field, star_test
from raycrafter.core.model import OpticalModel
from raycrafter.core.optic_builder import build_optic
from raycrafter.core.state import BeamField, LensAberrations, ObjectPoint

sys.path.insert(0, str(Path(__file__).parent))
from test_image_simulation import RELAYED_Z_MM, relay_onto_small_lens  # noqa: E402
from test_obstruction_analyses import (  # noqa: E402
    BEAM_MM,
    FOCAL_MM,
    WAVELENGTH_NM,
    perfect_lens,
)

NEWTONIAN_FOCAL_MM, NEWTONIAN_RATIO = 1000.0, 5.0  # the default: 200 mm f/5


def newtonian(**inputs) -> OpticalModel:
    """An empty bench with the default Newtonian on it, at 550 nm."""
    model = OpticalModel(empty=True)
    model.add_instrument("newtonian", inputs)
    for light in model.state.fields:
        light.wavelength_nm = 550.0
    return model


def corner_angle_deg(result: star_field.StarFieldResult) -> float:
    """The angle to the axis (degrees) of a corner of a star field."""
    return math.degrees(math.atan(math.tan(math.radians(result.width_deg / 2)) * math.sqrt(2)))


def ring_average(
    frame: star_test.StarTestFrame, largest_um: float
) -> tuple[np.ndarray, np.ndarray]:
    """The frame's intensity averaged round rings a pixel wide about its centre, out to
    ``largest_um``: the rings' radii and the averages."""
    x, y = np.meshgrid(frame.x_um, frame.y_um)
    distance = np.hypot(x, y)
    pixel_um = frame.x_um[1] - frame.x_um[0]
    radii_um = np.arange(pixel_um, largest_um, pixel_um)
    averages = [
        frame.intensity[np.abs(distance - radius) < 0.5 * pixel_um].mean() for radius in radii_um
    ]
    return radii_um, np.array(averages)


# ----------------------------------------------------------------------------- star field


def test_a_perfect_lens_images_every_star_to_a_point_where_it_should():
    state = perfect_lens()
    stars = star_field.synthetic_stars(2.0, count=12)
    result = star_field.compute_star_field(state, width_deg=4.0, stars=stars, magnification=1.0)
    assert not result.unavailable_reason
    assert np.all(result.blur_um < 1e-3)
    # The image is upside down and turned round: a star at +y sends light downwards.
    expected_x = -FOCAL_MM * np.tan(np.radians(stars.angle_x_deg))
    expected_y = -FOCAL_MM * np.tan(np.radians(stars.angle_y_deg))
    np.testing.assert_allclose(result.centres_mm[:, 0], expected_x, atol=1e-6)
    np.testing.assert_allclose(result.centres_mm[:, 1], expected_y, atol=1e-6)
    # Nothing vignettes it: each beam's light is its area across its direction, the beams
    # being as wide as the field's beam across the axis (cos of the angle to it).
    tangent = np.hypot(
        *(np.tan(np.radians(each)) for each in (stars.angle_x_deg, stars.angle_y_deg))
    )
    np.testing.assert_allclose(result.light, 1.0 / np.sqrt(1.0 + tangent**2), rtol=2e-3)


def test_the_stars_beams_pivot_where_the_designs_beams_do():
    """#582: beams that pivot (``pivot_z_mm``) on the plane a relay images onto a small lens,
    as on virtual_stop_US08964096-2, get through whole at every star. The stars' beams used to
    be swung about the first lens, ignoring the pivot, and those far out missed the lens."""
    state = relay_onto_small_lens(source_z_mm=RELAYED_Z_MM - 30.0).state()
    state.fields = [replace(state.fields[0], pivot_z_mm=RELAYED_Z_MM)]
    stars = star_field.synthetic_stars(4.0, count=12)

    result = star_field.compute_star_field(state, width_deg=8.0, stars=stars, magnification=1.0)

    assert not result.unavailable_reason
    tangent = np.hypot(
        *(np.tan(np.radians(each)) for each in (stars.angle_x_deg, stars.angle_y_deg))
    )
    assert tangent.max() > np.tan(np.radians(5.0))  # the corners: they missed the lens
    np.testing.assert_allclose(result.light, 1.0 / np.sqrt(1.0 + tangent**2), rtol=2e-3)


def test_a_perfect_lens_draws_every_star_the_same():
    """Each star's patch of the picture is its brightness times one and the same dot."""
    state = perfect_lens()
    stars = star_field.Stars(
        angle_x_deg=np.array([0.0, 1.5, -1.0]),
        angle_y_deg=np.array([0.0, -1.0, 1.5]),
        brightness=np.array([1.0, 0.5, 0.25]),
    )
    result = star_field.compute_star_field(state, width_deg=4.0, stars=stars, pixels=301)
    image = result.image[:, :, 1]
    pixel_mm = 2.0 * result.half_width_mm / image.shape[0]
    patches = []
    for (x_mm, y_mm), brightness, light in zip(result.centres_mm, stars.brightness, result.light):
        column = int(round(x_mm / pixel_mm + 0.5 * (image.shape[1] - 1)))
        row = int(round(0.5 * (image.shape[0] - 1) - y_mm / pixel_mm))
        patches.append(image[row - 3 : row + 4, column - 3 : column + 4] / (brightness * light))
    for patch in patches[1:]:
        # The same light; spread over the pixels as the dot falls between them.
        assert patch.sum() == pytest.approx(patches[0].sum(), rel=1e-3)


@pytest.mark.parametrize("angle_deg", [0.25, 0.35])
def test_a_paraboloids_star_off_the_axis_shows_its_coma(angle_deg):
    """Third order (#373): the sagittal rays at the rim land S from the chief ray, the
    tangential ones 3 S (on average: the image plane's astigmatism and curvature push the two
    a micron or two either way), and the figure is 2 S wide."""
    model = newtonian()
    model.state.elements[0].vane_count = 0
    lit, _notes = image_simulation.scene_lighting(model.state)
    stars = star_field.Stars(np.zeros(1), np.array([angle_deg]), np.ones(1))
    # The rim of the pupil: tangential (+-y) and sagittal (+-x) rays.
    pupil = (np.array([0.0, 0.0, 1.0, -1.0]), np.array([1.0, -1.0, 0.0, 0.0]))
    traced = star_field.trace_stars(lit, build_optic(lit), stars, (550.0,), 0, pupil)
    landed_mm = np.abs(traced.y_mm[0, 0])
    sagittal_mm = math.radians(angle_deg) * NEWTONIAN_FOCAL_MM / (16 * NEWTONIAN_RATIO**2)
    chief_mm = NEWTONIAN_FOCAL_MM * math.tan(math.radians(angle_deg))
    assert landed_mm[2:].mean() - chief_mm == pytest.approx(sagittal_mm, rel=2e-3)
    assert landed_mm[:2].mean() - chief_mm == pytest.approx(3 * sagittal_mm, rel=5e-3)
    # The whole figure, from rays spread over the pupil, is 2 S wide.
    traced = star_field.trace_stars(lit, build_optic(lit), stars, (550.0,), 20000)
    x_mm = traced.x_mm[0, 0]
    assert np.nanmax(np.abs(x_mm)) == pytest.approx(sagittal_mm, rel=1e-2)
    # The star field shows that blur (95 % of the rays within 1.5 S of their centre, which is
    # about S from the chief ray), drawn enlarged.
    result = star_field.compute_star_field(model.state, stars=stars, width_deg=1.0)
    assert 1e3 * sagittal_mm < result.blur_um[0] < 2e3 * sagittal_mm
    assert result.magnification > 1


def test_the_newtonian_has_a_star_field_with_its_spider_and_offset():
    """Each star is traced: nothing about the design's symmetry is assumed, so the vanes and
    the offset diagonal are no reason to refuse."""
    model = newtonian()
    # The telescope's own fields (#459): the star field's corner is at the edge field.
    result = star_field.compute_star_field(model.state)
    edge_deg = max(light.angle_deg for light in model.state.fields)
    assert corner_angle_deg(result) == pytest.approx(edge_deg, rel=0.02)

    model.remove_fields(
        [index for index, light in enumerate(model.state.fields) if light.angle_deg]
    )
    result = star_field.compute_star_field(model.state)
    assert not result.unavailable_reason
    # With every field on the axis, the field reaches where half the light is vignetted.
    corner_deg = corner_angle_deg(result)
    lit, _notes = image_simulation.scene_lighting(model.state)
    assert corner_deg == pytest.approx(star_field.half_light_angle_deg(lit), rel=0.02)
    assert result.light.min() == pytest.approx(0.5, abs=0.12)
    # The vanes and the shadow take their share of the light on the axis.
    assert result.light[0] == pytest.approx(lit_share_on_axis(model), abs=0.01)
    assert result.image.shape == (star_field.DEFAULT_PIXELS, star_field.DEFAULT_PIXELS, 3)
    assert result.image.max() == pytest.approx(1.0)


def lit_share_on_axis(model: OpticalModel) -> float:
    lit, _notes = image_simulation.scene_lighting(model.state)
    stars = star_field.Stars(np.zeros(1), np.zeros(1), np.ones(1))
    traced = star_field.trace_stars(lit, build_optic(lit), stars, (550.0,), 20000)
    return float(traced.arrived.mean())


def test_an_obstructions_shadow_is_not_taken_for_a_field_wider_than_the_aperture():
    """Before #379 the scene's lighting took the light the obstruction stops for light the
    aperture stops, said "The field is wider than the aperture" and filled another one."""
    _lit, notes = image_simulation.scene_lighting(newtonian().state)
    assert notes == []
    _lit, notes = image_simulation.scene_lighting(perfect_lens(0.3))
    assert notes == []


def test_the_star_pictures_refuse_what_they_cannot_show():
    state = perfect_lens()
    state.fields = [ObjectPoint(height_y_mm=0.0, numerical_aperture=0.05, wavelength_nm=500.0)]
    state.source_z = -50.0
    assert star_field.compute_star_field(state).unavailable_reason == (
        star_field.NOT_AT_INFINITY_REASON
    )
    assert star_test.compute_star_test(state).unavailable_reason == star_test.NOT_AT_INFINITY_REASON
    with pytest.raises(ValueError):
        star_field.compute_star_field(perfect_lens(), width_deg=0.0)
    with pytest.raises(ValueError):
        star_test.compute_star_test(perfect_lens(), largest_defocus_waves=100.0)


# ----------------------------------------------------------------------------- star test


def test_a_perfect_obstructed_lens_in_focus_is_the_annular_airy_pattern():
    eps = 0.3
    result = star_test.compute_star_test(perfect_lens(eps))
    assert not result.unavailable_reason
    focus = result.rows[0][len(result.rows[0]) // 2]
    assert focus.defocus_waves == 0.0
    assert focus.intensity.max() == pytest.approx(1.0, abs=2e-3)  # the Strehl ratio
    numerical_aperture = BEAM_MM / (2 * FOCAL_MM)
    # The pixels along x and y through the peak, which is in the middle pixel.
    middle = len(focus.x_um) // 2
    near = slice(middle + 1, middle + 16)
    radii_um = focus.x_um[near]
    v = 2 * np.pi * numerical_aperture * radii_um / (WAVELENGTH_NM * 1e-3)
    annular = ((2 * j1(v) / v - eps**2 * 2 * j1(eps * v) / (eps * v)) / (1 - eps**2)) ** 2
    np.testing.assert_allclose(focus.intensity[middle, near], annular, atol=3e-3)
    np.testing.assert_allclose(focus.intensity[near, middle], annular, atol=3e-3)


def test_far_out_of_focus_the_hole_is_the_obstruction_ratio():
    eps = 0.3
    result = star_test.compute_star_test(perfect_lens(eps), largest_defocus_waves=25.0)
    frame = result.rows[0][-1]
    assert frame.defocus_waves == 25.0
    numerical_aperture = BEAM_MM / (2 * FOCAL_MM)
    # The geometric disc: radius t NA / sqrt(1 - NA^2), t = W lambda / (1 - sqrt(1 - NA^2)).
    disc_um = 1e3 * frame.defocus_mm * numerical_aperture / math.sqrt(1 - numerical_aperture**2)
    radii_um, profile = ring_average(frame, 1.2 * disc_um)
    plateau = np.median(profile[(radii_um > 0.45 * disc_um) & (radii_um < 0.85 * disc_um)])
    # Diffraction at an edge leaves a quarter of the light at the geometric shadow's edge
    # (Fresnel's straight edge), whichever way the light falls off.
    lit = profile > 0.25 * plateau
    outer_um = radii_um[np.flatnonzero(lit)[-1]]
    # The inner edge, past the bright Arago spot in the middle of the shadow.
    beyond_spot = radii_um > 0.1 * disc_um
    inner_um = radii_um[np.flatnonzero(lit & beyond_spot)[0]]
    assert outer_um == pytest.approx(disc_um, rel=0.03)
    assert inner_um / outer_um == pytest.approx(eps, abs=0.02)


def test_a_perfect_lens_looks_the_same_inside_and_outside_focus():
    result = star_test.compute_star_test(perfect_lens(0.3))
    row = result.rows[0]
    for inside, outside in zip(row[:2], row[::-1][:2]):
        assert inside.defocus_waves == -outside.defocus_waves
        np.testing.assert_allclose(inside.x_um, outside.x_um)
        difference = np.abs(inside.intensity - outside.intensity).max()
        assert difference < 1e-3 * inside.intensity.max()


def test_spherical_aberration_makes_inside_and_outside_focus_differ():
    """Two waves of W040: about the best focus the discs differ (a bright rim on one side of
    focus, a bright middle on the other), as a star tester sees."""
    wavelength_um = WAVELENGTH_NM * 1e-3
    state = perfect_lens(0.0, LensAberrations(w040_um=2 * wavelength_um))
    result = star_test.compute_star_test(state, largest_defocus_waves=6.0)
    row = result.rows[0]
    for inside, outside in zip(row[:2], row[::-1][:2]):
        difference = np.abs(inside.intensity - outside.intensity).max()
        assert difference > 0.3 * max(inside.intensity.max(), outside.intensity.max())
    # The steps are about the best focus, which W040 moves off the paraxial image plane.
    assert abs(result.best_focus_mm) > 0.01


def test_a_rim_bright_inside_focus_is_undercorrected_spherical_aberration():
    """Which side of focus has the bright rim, with a positive W040.

    A positive W040 is undercorrected spherical aberration (the signs of ``aberrated_lens``,
    Welford's and Zemax's): the rim of the pupil focuses short, nearer the lens. Take a ray
    from pupil height rho, crossing the axis at z_f(rho) = -k rho^2 from the paraxial focus
    (k > 0, z along the light). At a plane z its height is about u rho (z - z_f(rho)) =
    u rho (z + k rho^2), u the marginal slope. Inside focus (z = -Z, Z large) |y| =
    u rho (Z - k rho^2): d|y|/d rho = u (Z - 3 k rho^2) falls towards the rim, so the outer rays
    crowd together and the disc has a bright rim. Outside focus (z = +Z) |y| = u rho (Z + k rho^2)
    spreads them out: a soft edge, the light in the middle. A negative W040 swaps the two, and
    the best focus lies on the side the rim focuses (short for W040 > 0)."""
    wavelength_um = WAVELENGTH_NM * 1e-3

    def rim_over_middle(frame: star_test.StarTestFrame) -> float:
        """The brightest ring in the disc's outer quarter, over the mean inside half its
        radius (the disc's edge where the rings fall below 5 % of the brightest)."""
        radii_um, profile = ring_average(frame, frame.x_um.max())
        disc_um = radii_um[np.flatnonzero(profile > 0.05 * profile.max())[-1]]
        rim = profile[(radii_um > 0.75 * disc_um) & (radii_um <= disc_um)].max()
        return rim / profile[radii_um < 0.5 * disc_um].mean()

    for sign in (1.0, -1.0):
        state = perfect_lens(0.0, LensAberrations(w040_um=sign * 3 * wavelength_um))
        result = star_test.compute_star_test(state, largest_defocus_waves=12.0)
        inside, outside = result.rows[0][0], result.rows[0][-1]
        assert inside.defocus_waves < 0.0 < outside.defocus_waves
        bright_rim, soft_edge = (inside, outside) if sign > 0 else (outside, inside)
        assert rim_over_middle(bright_rim) > 3.0
        assert rim_over_middle(soft_edge) < 1.0
        assert np.sign(result.best_focus_mm) == -sign


def test_the_in_focus_frame_keeps_the_core_brighter_than_the_first_ring():
    """In focus the frame is shown on a log scale from its peak: the core is white and the
    first bright ring (0.0175 of the peak for a clear pupil) is as far below it on the log
    scale as it should be, not clipped white too."""
    result = star_test.compute_star_test(perfect_lens(0.0))
    focus = result.rows[0][2]
    shown = focus.shown
    middle = len(focus.x_um) // 2
    assert shown[middle, middle] == pytest.approx(1.0)
    numerical_aperture = BEAM_MM / (2 * FOCAL_MM)
    # The first bright ring of the Airy pattern is at v = 5.14 (r = 0.818 lambda / NA).
    ring_um = 5.1356 * WAVELENGTH_NM * 1e-3 / (2 * np.pi * numerical_aperture)
    radii_um, profile = ring_average(focus, 1.5 * ring_um)
    near = np.abs(radii_um - ring_um) < 0.3 * ring_um
    ring = radii_um[near][np.argmax(profile[near])]
    on_ring = np.abs(np.hypot(*np.meshgrid(focus.x_um, focus.y_um)) - ring) < 0.5 * (
        focus.x_um[1] - focus.x_um[0]
    )
    expected = 1.0 + np.log10(0.0175) / star_test.LOG_DECADES
    assert shown[on_ring].max() < 0.9
    assert shown[on_ring].mean() == pytest.approx(expected, abs=0.05)
    assert star_test.frame_title(focus) == "in focus"
    assert star_test.frame_width_text(focus).endswith(", log 5 decades")


def test_a_frame_too_wide_for_the_pupil_grid_says_it_is_cropped(monkeypatch):
    """A defocused disc wider than the grid of rays can sum without aliasing is cut to that
    width, and the result says so; with the usual grid it fits."""
    assert star_test.CROPPED_NOTE not in star_test.compute_star_test(perfect_lens(0.3)).notes
    monkeypatch.setattr(star_test, "PUPIL_SAMPLES", 41)
    result = star_test.compute_star_test(perfect_lens(0.3))
    assert star_test.CROPPED_NOTE in result.notes
    outside = result.rows[0][-1]
    disc_um = 1e3 * outside.defocus_mm * BEAM_MM / (2 * FOCAL_MM)
    assert outside.x_um.max() < disc_um


def test_spider_vanes_put_spikes_at_right_angles_to_them():
    """Two vanes along x (one strip across the pupil) diffract light along y, in focus; the
    star test's fine pupil resolves them (#379; the PSF tab weighs them into its grid, #413)."""
    state = perfect_lens(0.3, vane_count=2, vane_width_mm=0.2, vane_angle_deg=0.0)
    result = star_test.compute_star_test(state)
    focus = result.rows[0][len(result.rows[0]) // 2]
    middle = len(focus.x_um) // 2
    far = np.abs(focus.x_um) > 0.6 * focus.x_um.max()
    along_y = focus.intensity[far, middle].mean()
    along_x = focus.intensity[middle, far].mean()
    assert along_y > 3 * along_x
    without = star_test.compute_star_test(perfect_lens(0.3)).rows[0][2]
    assert without.intensity[far, middle].mean() == pytest.approx(
        without.intensity[middle, far].mean(), rel=0.05
    )


def test_an_off_axis_star_gets_its_own_row():
    model = newtonian()
    model.state.fields[0] = replace(model.state.fields[0], angle_deg=0.3)
    result = star_test.compute_star_test(model.state)
    assert len(result.rows) == 2
    assert result.star_angles_deg == [(0.0, 0.0), (0.0, 0.3)]
    on_axis, off_axis = (row[2].intensity.max() for row in result.rows)
    assert on_axis == pytest.approx(1.0, abs=2e-3)
    assert off_axis < 0.95  # coma


def test_the_star_off_the_axis_pivots_where_the_beams_do(monkeypatch):
    # #490: a beam that pivots 20 mm in front of the lens keeps that pivot when the star test
    # turns it to its angle, as the image simulation's beams do; it used to keep offset 0.
    model = OpticalModel(empty=True)
    model.add_lens("AC254-100-A")
    lens_z = model.state.elements[0].z
    model.state.source_z = lens_z - 50.0
    model.state.image_z = lens_z + 97.1
    model.state.fields = [
        BeamField(diameter_mm=5.0, angle_deg=3.0, offset_mm=0.0, pivot_z_mm=lens_z - 20.0)
    ]
    traced = []
    original = star_test.trace_wavefronts

    def recording(lit, stars, samples):
        traced.append((lit, stars))
        return original(lit, stars, samples)

    monkeypatch.setattr(star_test, "trace_wavefronts", recording)
    star_test.compute_star_test(model.state)

    lit, stars = traced[0]
    off_axis = stars[1]
    assert off_axis.angle_deg == 3.0
    reach_mm = (lens_z - 20.0) - lit.source_z
    assert off_axis.offset_mm == pytest.approx(-reach_mm * math.tan(math.radians(3.0)), abs=1e-8)
