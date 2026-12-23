"""The Airy radius of a cut beam, beside the spots and the PSF's (#546).

Both are 0.61 lambda / NA, the NA being n' times half the widest spread of the direction cosines
of the light that gets through (its larger section). Where a scanner's face or an aperture cut
the beam, the spots measured it from the largest angle to the mean direction, which is larger
where the light is lopsided (a polygonal face, an opening off-centre), and from rays short of the
light's corners: up to 7 % from the PSF's. Spider vanes along x and y stop the rays that set the
spread, though the light reaches the rim beside them. Each is checked here against the edge of the
light worked out by hand.
"""

import math
from pathlib import Path

import numpy as np
import pytest

from raycrafter.api import Bench
from raycrafter.core import scanners
from raycrafter.core.analysis import trace_fast
from raycrafter.core.beam_profile import equivalent_airy_ratio
from raycrafter.core.polychromatic import _design_wavelengths, compute_polychromatic_spot
from raycrafter.core.spot_pupil import spot_pupil

FOCAL_LENGTH_MM = 100.0
SCANNER_Z_MM = 800.0
LENS_Z_MM = 900.0
APERTURE_Z_MM = 815.0
APERTURE_DIAMETER_MM = 3.0


def scanned_bench(beam_mm: float, profile: str = "uniform", aperture: bool = False) -> Bench:
    """A collimated beam on a GVS001 scanned to -5, 0 and +5 degrees, focused by an ideal lens
    100 mm on, at whose focus the image is; with ``aperture``, a 3 mm opening 15 mm behind the
    scanner, which the beam crosses off its middle away from the rest position."""
    bench = Bench(empty=True)
    bench.add_scanner("GVS001", z_mm=SCANNER_Z_MM)
    bench.add_paraxial_lens(FOCAL_LENGTH_MM, front_z_mm=LENS_Z_MM)
    if aperture:
        bench.add_aperture(front_z_mm=APERTURE_Z_MM, diameter_mm=APERTURE_DIAMETER_MM)
        # Turned about its face, so that the beam leaves from the face's middle at every angle.
        bench.set_mirror_scan(0, pivot_depth_mm=0.0)
    bench.set_source_z(SCANNER_Z_MM - 100.0)
    bench.set_image_z(LENS_Z_MM + FOCAL_LENGTH_MM)
    bench.set_beam_profile(profile)
    for index in range(len(bench.fields)):
        bench.set_field(index, diameter_mm=beam_mm)
    return bench


def airy_radii_um(bench: Bench) -> tuple[list[float], list[float]]:
    """Every field's Airy radius beside its spot, and its PSF's (um)."""
    spots = bench.summary().airy_radius_um
    psfs = [bench.psf(index).airy_radius_um for index in range(len(bench.fields))]
    return spots, psfs


def ideal_lens_aperture(heights_x_mm: np.ndarray, heights_y_mm: np.ndarray, tilt_rad: float):
    """The NA (the larger section's half spread of the direction cosines) of parallel rays at
    a tilt ``tilt_rad`` in y that meet the ideal lens at these heights: each leaves it with its
    slope less its height over the focal length."""
    slope_x = -heights_x_mm / FOCAL_LENGTH_MM
    slope_y = math.tan(tilt_rad) - heights_y_mm / FOCAL_LENGTH_MM
    norm = np.sqrt(1.0 + slope_x**2 + slope_y**2)
    return 0.5 * max(np.ptp(slope_x / norm), np.ptp(slope_y / norm))


def test_a_beam_overfilling_the_face_has_the_airy_radius_of_the_face_seen():
    """A 20 mm beam on the GVS001's face (8 mm across, 10 mm long seen at 45 degrees): at rest the
    light's widest section is the face's width, so NA = 4 / sqrt(4^2 + f^2). The spots gave 4.7 %
    less (from the mean direction of a face cut lopsided by its corners)."""
    bench = scanned_bench(20.0)
    state = bench.state()
    rest = next(n for n, light in enumerate(state.fields) if light.scan_angles_deg == (0.0,))
    half_across_mm = scanners.face_seen(state, state.fields[rest]).half_across_mm
    wavelength_um = 1e-3 * state.fields[rest].wavelength_nm
    aperture = half_across_mm / math.hypot(half_across_mm, FOCAL_LENGTH_MM)

    spots, psfs = airy_radii_um(bench)

    assert spots[rest] == pytest.approx(0.61 * wavelength_um / aperture, rel=2e-3)
    assert psfs[rest] == pytest.approx(0.61 * wavelength_um / aperture, rel=2e-3)
    assert spots == pytest.approx(psfs, rel=2e-3)


def test_a_gaussian_beam_cut_by_the_face_has_one_equivalent_airy_radius():
    """A 5 mm Gaussian beam, whose rays reach 1.5 times its 1/e^2 radius, is cut by the face
    along its tilt (3.54 mm at rest), not across it (4 mm): the light's widest section is the
    beam's own 3.75 mm across, 1.5 1/e^2 radii, so its fill factor is 1 / 1.5. The spots'
    equivalent Airy radius was 3 to 4 % from the PSF's."""
    bench = scanned_bench(5.0, "gaussian")
    state = bench.state()
    rest = next(n for n, light in enumerate(state.fields) if light.scan_angles_deg == (0.0,))
    light = state.fields[rest]
    face = scanners.face_seen(state, light)
    reach_mm = scanners.GAUSSIAN_CUTOFF_RADII * 0.5 * light.diameter_mm
    assert face.half_along_mm < reach_mm < face.half_across_mm  # cut along, not across
    aperture = reach_mm / math.hypot(reach_mm, FOCAL_LENGTH_MM)
    expected_um = (0.61 * 1e-3 * light.wavelength_nm / aperture) * equivalent_airy_ratio(
        1.0 / scanners.GAUSSIAN_CUTOFF_RADII
    )

    spots, psfs = airy_radii_um(bench)

    assert spots[rest] == pytest.approx(expected_um, rel=2e-3)
    assert psfs[rest] == pytest.approx(expected_um, rel=2e-3)
    assert spots == pytest.approx(psfs, rel=3e-3)


NEWTONIAN = (
    Path(__file__).parents[1] / "data/spider_vanes/newtonian_200mm_f5_spider_0deg.raycrafter"
)


@pytest.mark.parametrize("exact", [True, False])
def test_spider_vanes_along_x_and_y_leave_the_whole_mirrors_airy_radius(exact):
    """A 200 mm f/5 Newtonian with four 1 mm vanes at 0 degrees, on the axis: the vanes stop the
    outermost spot rays at 0, 90, 180 and 270 degrees, whose next are 10 degrees round, but the
    light reaches the rim beside them. Its NA is the parabola's marginal ray's,
    h / (f + h^2 / 4f), at h = 100 mm, f = 1000 mm. The spots gave 1.5 % less (3.4153 um), the
    PSF 0.5 % less (its light box), while dragging too."""
    bench = Bench.from_project(NEWTONIAN)
    state = bench.state()
    height_mm, focal_mm = 100.0, 1000.0
    aperture = height_mm / (focal_mm + height_mm**2 / (4.0 * focal_mm))
    expected_um = 0.61 * 1e-3 * state.fields[0].wavelength_nm / aperture

    spot = trace_fast(state, exact_lit_pupil=exact).spots[0]

    assert spot.pattern_rays_through < int(spot_pupil().drawn.sum())  # the vanes stop drawn rays
    assert 0.61 * spot.wavelength_um / spot.numerical_aperture == pytest.approx(
        expected_um, rel=5e-4
    )
    assert bench.psf(0).airy_radius_um == pytest.approx(expected_um, rel=5e-4)


def parabola_cosine(height_mm: float, focal_mm: float = 1000.0) -> float:
    """The direction cosine across of the ray a parabola of focal length ``focal_mm`` sends from
    ``height_mm`` off its axis to its focus, along that height's own section (the other zero):
    the height over the distance to the focus, f + h^2 / 4f."""
    return height_mm / (focal_mm + height_mm**2 / (4.0 * focal_mm))


@pytest.mark.parametrize(
    ("plates", "lowest_mm", "highest_mm"),
    [
        # Two plates over x > 50 mm and y > 50 mm: the light spans -100 to 50 mm either way.
        (((100.0, 0.0, 100.0, 400.0), (0.0, 100.0, 400.0, 100.0)), -100.0, 50.0),
        # Four plates leaving a 100 mm square: it spans -50 to 50 mm.
        (
            (
                (100.0, 0.0, 100.0, 400.0),
                (-100.0, 0.0, 100.0, 400.0),
                (0.0, 100.0, 400.0, 100.0),
                (0.0, -100.0, 400.0, 100.0),
            ),
            -50.0,
            50.0,
        ),
    ],
)
@pytest.mark.parametrize("exact", [True, False])
def test_plates_that_keep_the_light_off_the_rim_set_the_airy_radius(
    plates, lowest_mm, highest_mm, exact
):
    """Obstructions alone cut the Newtonian's light, but unlike vanes they keep it off the rim:
    its NA is half the spread of the cosines between its edges, along x (or y) through the
    middle, where the other cosine is zero. Taking the light to reach the rim, as for vanes,
    gave 3.36 um for 4.48 and 6.71 (#546 review)."""
    bench = Bench.from_project(NEWTONIAN)
    for number, (centre_x_mm, centre_y_mm, width_mm, height_mm) in enumerate(plates):
        bench.insert_obstruction(
            120.0 + 10.0 * number,
            shape="rectangle",
            width_mm=width_mm,
            height_mm=height_mm,
            centre_x_mm=centre_x_mm,
            centre_y_mm=centre_y_mm,
            vane_count=0,
        )
    state = bench.state()
    aperture = 0.5 * (parabola_cosine(highest_mm) - parabola_cosine(lowest_mm))
    expected_um = 0.61 * 1e-3 * state.fields[0].wavelength_nm / aperture

    spot = trace_fast(state, exact_lit_pupil=exact).spots[0]
    spot_um = 0.61 * spot.wavelength_um / spot.numerical_aperture

    if exact:
        assert spot_um == pytest.approx(expected_um, rel=2e-3)
    else:
        # While dragging nothing is searched: the edge is taken at the outermost ray through,
        # up to a ring short, so the radius can only come out a little large.
        assert expected_um * (1.0 - 2e-3) <= spot_um <= expected_um * 1.03
    assert bench.psf(0).airy_radius_um == pytest.approx(expected_um, rel=2e-3)


@pytest.mark.parametrize("plates", [(), ((100.0, 0.0, 100.0, 400.0), (0.0, 100.0, 400.0, 100.0))])
def test_the_colour_spot_has_the_spot_diagrams_airy_radius(plates):
    """The colour spot traces its own pattern, but its Airy radius is the spot diagram's, by the
    same rule, on the Newtonian with its vanes and with two plates over it: the mirror's NA is
    the same at every wavelength. Unscaled to the light's edge, it was 1.5 % larger (#546
    review)."""
    bench = Bench.from_project(NEWTONIAN)
    for number, (centre_x_mm, centre_y_mm, width_mm, height_mm) in enumerate(plates):
        bench.insert_obstruction(
            120.0 + 10.0 * number,
            shape="rectangle",
            width_mm=width_mm,
            height_mm=height_mm,
            centre_x_mm=centre_x_mm,
            centre_y_mm=centre_y_mm,
            vane_count=0,
        )
    state = bench.state()
    spot = trace_fast(state).spots[0]
    wavelengths_um = np.array(_design_wavelengths(state)) * 1e-3
    expected_um = float(np.mean(0.61 * wavelengths_um / spot.numerical_aperture))

    assert compute_polychromatic_spot(state, 0).airy_radius_um == pytest.approx(
        expected_um, rel=1e-3
    )


def test_a_beam_an_aperture_cuts_off_its_middle_has_the_airy_radius_of_the_light_through():
    """A 5 mm beam tilted 5 degrees crosses the 3 mm opening 1.3 mm off its middle: the light is
    the part of the opening inside the beam, a lens shape. Its edge, carried through the ideal lens
    by hand, sets the NA. The spots' pattern, fitted into an ellipse inside it, missed its
    corners: 6 % from the PSF's."""
    bench = scanned_bench(5.0, aperture=True)
    state = bench.state()
    spots, psfs = airy_radii_um(bench)
    for number, light in enumerate(state.fields):
        tilt_rad = math.radians(abs(light.scan_angles_deg[0]))
        # The edge of the light on the opening's plane: the opening's rim inside the beam, and
        # the beam's (a cylinder about its tilted axis through the scanner's centre) inside the
        # opening.
        angle = np.linspace(0.0, 2.0 * np.pi, 20000, endpoint=False)
        aperture_radius_mm = 0.5 * APERTURE_DIAMETER_MM
        beam_radius_mm = 0.5 * light.diameter_mm
        to_aperture_mm = APERTURE_Z_MM - SCANNER_Z_MM
        middle_y_mm = to_aperture_mm * math.tan(tilt_rad)
        rim_x, rim_y = aperture_radius_mm * np.cos(angle), aperture_radius_mm * np.sin(angle)
        beam_x = beam_radius_mm * np.cos(angle)
        beam_y = middle_y_mm + beam_radius_mm * np.sin(angle) / math.cos(tilt_rad)

        def in_beam(x, y):
            return np.hypot(x, (y - middle_y_mm) * math.cos(tilt_rad)) <= beam_radius_mm

        edge_x = np.concatenate([rim_x[in_beam(rim_x, rim_y)], beam_x])
        edge_y = np.concatenate([rim_y[in_beam(rim_x, rim_y)], beam_y])
        inside = np.hypot(edge_x, edge_y) <= aperture_radius_mm + 1e-12
        edge_x, edge_y = edge_x[inside], edge_y[inside]
        # Parallel rays carry the edge on to the lens.
        heights_y = edge_y + (LENS_Z_MM - APERTURE_Z_MM) * math.tan(tilt_rad)
        aperture = ideal_lens_aperture(edge_x, heights_y, tilt_rad)
        expected_um = 0.61 * 1e-3 * light.wavelength_nm / aperture

        # Within the light box's placing (``pupil_fit.find_light_box``): here its sides are
        # 0.25 % short of the round opening's, whose widest point falls between its rows.
        assert spots[number] == pytest.approx(expected_um, rel=3e-3)
        assert psfs[number] == pytest.approx(expected_um, rel=3e-3)
        assert spots[number] == pytest.approx(psfs[number], rel=1e-3)
