"""The RMS spot of a pupil that obstructions shadow or rims cut (#410, #412,
``shadow_quadrature``).

The spot's Gauss-Legendre rings (``spot_pupil``) are exact for a whole pupil, but a shadow's
edge falls between two of them: the Newtonian's RMS spot read 0.84 % low. A rim's cut was
measured by the pattern fitted to the light (``pupil_fit``), up to 1 % off. These check the
rays laid out over the lit part of the pupil instead, against closed forms, integrals and
dense traces.

Defocus over an obstructed pupil, in closed form. A perfect (ideal) lens of focal length f
takes a collimated beam of radius a; the image plane is delta behind the focus. A ray through
the pupil at (x, y) (normalised to a) heads for the focus, so it lands at -(a delta / f) (x, y):
the spot is the lit pupil, scaled by s = a delta / f. Over a uniformly lit unit disc with a
round hole of radius b centred at (0, d), with area A = pi (1 - b^2):

- the centroid is at y_c = -(pi b^2 d) / A = -b^2 d / (1 - b^2) (the hole's moment taken off);
- the mean of r^2 is [pi / 2 - (pi b^4 / 2 + pi b^2 d^2)] / A (the hole's second moment about
  the origin is that about its centre, pi b^4 / 2, plus pi b^2 d^2);
- so RMS^2 / s^2 = [1/2 - b^4 / 2 - b^2 d^2] / (1 - b^2) - y_c^2, which for a centred hole
  (d = 0) is (1 + b^2) / 2.
"""

from __future__ import annotations

import math
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from raycrafter import Bench
from raycrafter.core import (
    grid_trace,
    obstructions,
    pupil_grid_map,
    pupil_light,
    shadow_quadrature,
)
from raycrafter.core import spots as spot_module
from raycrafter.core.analysis import trace_fast
from raycrafter.core.apertures import make_aperture
from raycrafter.core.beam_profile import ray_weights
from raycrafter.core.field_launch import (
    transmitted,
)
from raycrafter.core.optic_builder import build_optic
from raycrafter.core.placement import make_lens, make_paraxial_lens
from raycrafter.core.pupil_quadrature import polar_nodes
from raycrafter.core.ray_launch import (
    launch_rays,
    trace_rays,
)
from raycrafter.core.spot_pupil import spot_pupil
from raycrafter.core.spots import (
    FITTED_PATTERN,
    LIT_PUPIL,
    PATTERN,
    PLAIN_GRID,
    POLAR_GRID,
    rms_through_focus,
)
from raycrafter.core.state import BeamField, OpticalState
from raycrafter.lenscatalog import vendors
from tests.vane_references import vaned_bench

BEAM_MM, FOCAL_MM, DEFOCUS_MM = 10.0, 100.0, 2.0


def defocused_lens(hole_radius: float, hole_centre: float, **settings) -> OpticalState:
    """A perfect lens at z = 20 mm with the image plane ``DEFOCUS_MM`` behind its focus, and
    an obstruction at z = 10 mm whose body is a disc of ``hole_radius`` of the beam's radius,
    centred ``hole_centre`` of it above the axis; no vanes unless given."""
    state = OpticalState(elements=[], fields=[BeamField(diameter_mm=BEAM_MM, wavelength_nm=500.0)])
    state.source_gap_locked = False
    state.elements.append(make_paraxial_lens(FOCAL_MM, 20.0, 25.4))
    obstruction = {
        "diameter_mm": hole_radius * BEAM_MM,
        "centre_y_mm": hole_centre * BEAM_MM / 2.0,
        "vane_count": 0,
        **settings,
    }
    state.elements.insert(0, obstructions.make_obstruction(10.0, **obstruction))
    state.image_z = 20.0 + FOCAL_MM + DEFOCUS_MM
    return state


def defocus_rms_mm(hole_radius: float, hole_centre: float) -> float:
    """The closed form of the module docstring."""
    b, d = hole_radius, hole_centre
    centroid = -(b**2) * d / (1.0 - b**2)
    mean_square = (0.5 - b**4 / 2.0 - b**2 * d**2) / (1.0 - b**2) - centroid**2
    scale_mm = BEAM_MM / 2.0 * DEFOCUS_MM / FOCAL_MM
    return scale_mm * math.sqrt(mean_square)


def dense_rms_mm(state: OpticalState, field_index: int = 0, rings: int = 150) -> float:
    """The RMS spot radius (mm) from equal-area rays: ``rings`` rings evenly spaced in r^2,
    2 ``rings`` rays round each, each ring turned a little against the last so that no line of
    rays follows a vane. Every ray stands for the same area; those blocked are left out."""
    optic = build_optic(state)
    light = state.fields[field_index]
    radius = np.sqrt((np.arange(rings) + 0.5) / rings)
    turn = (np.arange(rings) * 0.618034) % 1.0
    angle = 2.0 * np.pi * (np.arange(2 * rings)[None, :] + turn[:, None]) / (2 * rings)
    pupil_x = (radius[:, None] * np.cos(angle)).ravel()
    pupil_y = (radius[:, None] * np.sin(angle)).ravel()
    rays = trace_rays(optic, launch_rays(state, light, optic, pupil_x, pupil_y))
    through = transmitted(rays)
    x, y = np.asarray(rays.x)[through], np.asarray(rays.y)[through]
    weight = ray_weights(state, light, pupil_x, pupil_y)[through]
    centre_x, centre_y = np.average(x, weights=weight), np.average(y, weights=weight)
    return float(np.sqrt(np.average((x - centre_x) ** 2 + (y - centre_y) ** 2, weights=weight)))


def newtonian(angle_deg: float, **inputs) -> Bench:
    """The Newtonian instrument (#369), 200 mm F/5 with its diagonal's offset off unless given,
    under a 200 mm beam at 550 nm and ``angle_deg``, at prime focus."""
    bench = Bench(empty=True)
    bench.add_instrument("newtonian", **{"offset": "off", **inputs})
    bench.set_field(0, diameter_mm=200.0, angle_deg=angle_deg, wavelength_nm=550.0)
    return bench


# ------------------------------------------------------------------------ closed forms


def test_the_closed_form_is_right_for_an_open_pupil():
    """With no hole the defocused spot is the pupil scaled: RMS s / sqrt(2) (no obstruction
    traced, so the plain quadrature of ``spot_pupil`` gives it)."""
    state = defocused_lens(0.0, 0.0)
    spot = trace_fast(state).spots[0]
    assert spot.rms_radius == pytest.approx(defocus_rms_mm(0.0, 0.0), rel=1e-6)


@pytest.mark.parametrize(
    "hole_radius, hole_centre",
    [
        # What ``spot_pupil``'s rings alone gave (#410):
        (0.25, 0.0),  # 1.2 % high: the innermost ring, in the shadow, counted as all of it
        (0.17, 0.0),  # 1.4 % low: a shadow inside the innermost ring, which saw none of it
        (0.25, 0.3),  # 0.7 % low: a hole off the axis
    ],
)
def test_a_defocused_spot_through_a_holed_pupil_matches_the_closed_form(hole_radius, hole_centre):
    state = defocused_lens(hole_radius, hole_centre)
    spot = trace_fast(state).spots[0]
    assert spot.rms_radius == pytest.approx(defocus_rms_mm(hole_radius, hole_centre), rel=2e-4)
    # The measuring rays stand for the lit part of the pupil: 1 - b^2 of it. Less exactly for
    # a hole off the middle, which the spokes that graze its sides sample coarsely.
    assert spot.weight.sum() == pytest.approx(1.0 - hole_radius**2, rel=1e-3)


def test_a_vane_takes_its_strip_of_the_light():
    """Four vanes 0.5 mm wide across the annulus from 0.25 to 1 of a 5 mm radius: each takes
    a strip of 0.5 x (5 - 1.25) mm of the pupil (its ends' slight curve aside)."""
    state = defocused_lens(0.25, 0.0, vane_count=4, vane_width_mm=0.5, vane_angle_deg=45.0)
    spot = trace_fast(state).spots[0]
    beam_area_mm2 = math.pi * (BEAM_MM / 2.0) ** 2
    strips_mm2 = 4 * 0.5 * (BEAM_MM / 2.0) * (1.0 - 0.25)
    expected = 1.0 - 0.25**2 - strips_mm2 / beam_area_mm2
    assert spot.weight.sum() == pytest.approx(expected, rel=2e-3)
    assert spot.rms_radius == pytest.approx(dense_rms_mm(state), rel=1e-3)


# ---------------------------------------------------------------------- the Newtonian


def test_the_newtonian_rms_spot_matches_a_dense_trace():
    """#410: the Newtonian (200 mm F/5, defaults, offset off, 550 nm) at 0.25 degrees read
    8.812 um, 0.84 % below the 8.886 um that dense traces converge to (8.884 um from 400 rings
    of 800 equal-area rays; #369 gave 8.88). At 0.5 degrees, 18.044 against 18.085 um."""
    spots = [newtonian(angle).spots()[0] for angle in (0.25, 0.5)]
    assert spots[0].rms_radius * 1e3 == pytest.approx(8.886, rel=2e-3)
    assert spots[1].rms_radius * 1e3 == pytest.approx(18.085, rel=2e-3)


def test_a_newtonian_with_its_diagonal_offset_matches_a_dense_trace():
    """With the offset on, the shadow is off the axis, and at 0.5 degrees off the pupil's
    middle too; against a dense trace of equal-area rays, live."""
    bench = newtonian(0.5, offset="on")
    state = bench._evaluated()
    assert bench.spots()[0].rms_radius == pytest.approx(dense_rms_mm(state, rings=200), rel=1e-3)


def test_an_obstruction_that_misses_the_beam_changes_nothing():
    """The rays laid out round a shadow that falls outside the beam are a whole pupil's, so
    the RMS spot is that of the plain quadrature (``spot_pupil``) to within its exactness."""
    clear = newtonian(0.25)
    clear.detach_instrument(0)
    clear.delete_element(0)  # the diagonal's shadow
    missed = newtonian(0.25)
    missed.detach_instrument(0)
    missed.set_obstruction(0, diameter_mm=1.0, centre_y_mm=100.0, vane_count=0)
    expected = clear.spots()[0].rms_radius
    assert missed.spots()[0].rms_radius == pytest.approx(expected, rel=1e-5)
    assert missed.spots()[0].measuring_ray_count == pupil_grid_map.SPOKES * (pupil_light.RINGS)


# ------------------------------------------------------------------ spider vanes (#414)


@pytest.mark.parametrize(
    "case, reference_um, lit_share",
    [
        # The RMS spot and the share of the pupil lit, from the dense traces of
        # ``tests/vane_references.py`` (n = 2000; run it to make them again). When each point
        # of the spokes lost the share of its step of angle that a vane covered, sampled at
        # only 6 distances, the RMS spot read -0.73 %, +0.67 %, -0.02 %, -0.01 % and +0.20 %,
        # and the lit share +1.2 %, -1.2 %, +0.03 %, +0.03 % and -0.35 %.
        ("off-centre hub", 108.5382, 0.78327),
        ("off-centre hub, rim", 183.6805, 0.86029),
        ("centred hub", 117.4915, 0.73967),
        ("three vanes turned, rim", 185.2609, 0.87183),
        ("three vanes alone", 109.7743, 0.90608),
    ],
)
def test_spider_vanes_match_a_dense_trace(case, reference_um, lit_share):
    """Vanes crossing the spokes slantwise (a hub off the middle of the light), along them (a
    centred hub), across the lens's rim, and meeting with no body between them."""
    spot = vaned_bench(case).spots()[0]
    assert spot.measured_by == LIT_PUPIL
    assert spot.rms_radius * 1e3 == pytest.approx(reference_um, rel=5e-4)
    assert spot.weight.sum() == pytest.approx(lit_share, rel=3e-4)


def test_vanes_whose_pupil_points_cannot_be_found_leave_the_pattern(monkeypatch):
    """If Newton's method does not find where on the pupil the rays that meet a vane come
    from, the lit pupil's rays are not laid out (``shadow_rays`` returns None): the spot,
    cut by obstructions only, keeps the pattern of ``spot_pupil``."""
    monkeypatch.setattr(pupil_light, "_pupil_points", lambda *arguments: None)
    spot = vaned_bench("off-centre hub").spots()[0]
    assert spot.measured_by == PATTERN


# ------------------------------------------------------------------------- rims (#412)

RIM_DESIGNS = Path(__file__).parent.parent / "data" / "rim_vignetting"


@pytest.mark.parametrize(
    "design, field_index, reference_um",
    [
        # Copies of the evaluation repo's designs. The references are the RMS spot of an
        # n x n Cartesian grid of rays over the pupil (n = 3000), which converges where the
        # equal-area rings of ``dense_rms_mm`` do not quite (the edge of a rim's cut falls
        # erratically between them); that of the clipped lens is the exact integral along
        # chords of its lit pupil. What the pupil fit gave (#412): -0.73, -0.76, -0.32 and
        # +1.17 %.
        ("curved_mirror_parabola_f5", 1, 8.98515),
        ("curved_mirror_parabola_f5", 2, 18.27364),
        ("clipped_negative_lens", 0, 45135.513),
        ("fold_clipping_mirror", 1, 33.57144),
    ],
)
def test_a_beam_cut_by_a_rim_matches_a_dense_trace(design, field_index, reference_um):
    bench = Bench.from_project(RIM_DESIGNS / f"{design}.raycrafter")
    spot = bench.spots()[field_index]
    assert spot.measured_by == LIT_PUPIL
    assert spot.rms_radius * 1e3 == pytest.approx(reference_um, rel=3e-4)


@pytest.mark.parametrize("rim", [0.99, 0.995])
@pytest.mark.parametrize("hole_radius", [0.0, 0.25])
def test_a_rim_just_inside_the_beam_is_seen(rim, hole_radius):
    """A rim between the outermost ring of ``spot_pupil`` (r = 0.983) and the beam's edge.
    Alone, no drawn ray saw it, and the spot read 0.20 % low; with an obstruction too, the
    pupil fit read +0.95 % (rim 0.99) and +0.47 % (0.995). The spot is the lit annulus
    scaled: RMS s sqrt((rim^2 + b^2) / 2)."""
    state = defocused_lens(hole_radius, 0.0)
    state.elements.insert(1, make_aperture(15.0, rim * BEAM_MM))
    spot = trace_fast(state).spots[0]
    scale_mm = BEAM_MM / 2.0 * DEFOCUS_MM / FOCAL_MM
    expected = scale_mm * math.sqrt((rim**2 + hole_radius**2) / 2.0)
    assert spot.measured_by == LIT_PUPIL
    assert spot.rms_radius == pytest.approx(expected, rel=1e-4)
    assert spot.weight.sum() == pytest.approx(rim**2 - hole_radius**2, rel=1e-4)


def off_axis_stop(angle_deg: float, stop_diameter_mm: float) -> OpticalState:
    """A beam ``BEAM_MM`` wide at ``angle_deg`` through a round stop at z = 50 mm, then a
    perfect lens at z = 100 mm, the image plane ``DEFOCUS_MM`` behind its focus. The stop cuts
    the beam off its middle: the lit pupil is where two circles overlap."""
    light = BeamField(diameter_mm=BEAM_MM, wavelength_nm=500.0, angle_deg=angle_deg)
    state = OpticalState(elements=[], fields=[light])
    state.source_gap_locked = False
    state.elements.append(make_aperture(50.0, stop_diameter_mm))
    state.elements.append(make_paraxial_lens(FOCAL_MM, 100.0, 25.4))
    state.image_z = 100.0 + FOCAL_MM + DEFOCUS_MM
    return state


def overlap_rms_mm(state: OpticalState, stop_radius_mm: float) -> tuple[float, float]:
    """The RMS spot radius (mm) and the lit share of the pupil of ``off_axis_stop``, by direct
    integration over the lit pupil.

    Through a perfect lens, where a ray meets the stop and where it meets the image are affine
    in its pupil coordinates; three traced rays give both maps. The stop is then a circle in
    the pupil, and the lit pupil the overlap of two circles. Its moments are integrated
    exactly along chords in x, and by the midpoint rule in y."""
    optic = build_optic(state)
    pupil_x, pupil_y = np.array([0.0, 1.0, 0.0]), np.array([0.0, 0.0, 1.0])
    rays = launch_rays(state, state.fields[0], optic, pupil_x, pupil_y)
    with grid_trace.apertures_seen_through(optic) as crossings:
        trace_rays(optic, rays)
    stop = crossings[0]
    stop_scale = stop.x[1] - stop.x[0]  # mm of the stop per unit of pupil (no shear here)
    assert stop.y[2] - stop.y[0] == pytest.approx(stop_scale, rel=1e-9)
    centre_x, centre_y = -stop.x[0] / stop_scale, -stop.y[0] / stop_scale
    radius = stop_radius_mm / stop_scale
    image_x, image_y = np.asarray(rays.x), np.asarray(rays.y)
    image_map = np.array(
        [
            [image_x[1] - image_x[0], image_x[2] - image_x[0]],
            [image_y[1] - image_y[0], image_y[2] - image_y[0]],
        ]
    )

    count = 200_000
    step = 2.0 / count
    y = -1.0 + (np.arange(count) + 0.5) * step
    beam_half = np.sqrt(np.clip(1.0 - y**2, 0.0, None))
    stop_half = np.sqrt(np.clip(radius**2 - (y - centre_y) ** 2, 0.0, None))
    low = np.maximum(-beam_half, centre_x - stop_half)
    high = np.maximum(np.minimum(beam_half, centre_x + stop_half), low)
    area = np.sum(high - low) * step
    mean = np.array([np.sum(high**2 - low**2) / 2.0, np.sum((high - low) * y)]) * step / area
    second_xx = np.sum(high**3 - low**3) / 3.0 * step / area
    second_xy = np.sum((high**2 - low**2) / 2.0 * y) * step / area
    second_yy = np.sum((high - low) * y**2) * step / area
    covariance = np.array([[second_xx, second_xy], [second_xy, second_yy]]) - np.outer(mean, mean)
    return math.sqrt(np.trace(image_map @ covariance @ image_map.T)), area / math.pi


@pytest.mark.parametrize(
    "angle_deg, stop_diameter_mm",
    [
        (3.0, 9.0),  # the pupil fit read +1.0 %
        (1.0, 6.0),
        (6.0, 4.0),  # 6 % of the pupil lit
    ],
)
def test_a_stop_cutting_the_beam_off_its_middle_matches_the_integral(angle_deg, stop_diameter_mm):
    state = off_axis_stop(angle_deg, stop_diameter_mm)
    spot = trace_fast(state).spots[0]
    expected, share = overlap_rms_mm(state, stop_diameter_mm / 2.0)
    assert 0.0 < share < 1.0
    assert spot.measured_by == LIT_PUPIL
    assert spot.rms_radius == pytest.approx(expected, rel=1e-4)
    assert spot.weight.sum() == pytest.approx(share, rel=1e-4)


def test_a_small_obstruction_in_an_aberrated_beam():
    """A 2 mm obstruction centred on the chief ray of a 45 mm beam at 15 degrees through a
    plano-convex lens (LA1050-A), 70 mm behind it: the shadow is small in a strongly aberrated
    beam, so the cubic map of #410 failed its tolerance and the pupil fit read -0.60 %. The
    reference is a 2000 x 2000 Cartesian grid of rays over the pupil."""
    bench = Bench(empty=True)
    bench.add_lens("LA1050-A", front_z_mm=100.0)
    bench.set_field(0, diameter_mm=45.0, angle_deg=15.0, wavelength_nm=550.0)
    bench.autofocus()
    bench.add_obstruction(diameter_mm=2.0, vane_count=0)
    bench.move_element(1, 170.0)
    bench.set_obstruction(1, centre_x_mm=0.0, centre_y_mm=17.836)
    spot = bench.spots()[0]
    assert spot.measured_by == LIT_PUPIL
    assert spot.rms_radius * 1e3 == pytest.approx(631.4897, rel=3e-4)


def test_a_plain_grid_measures_a_spot_the_rays_cannot_be_laid_out_for(monkeypatch):
    """Where the lit pupil's rays cannot be laid out, the spot is measured by a plain grid over
    the light (#474; the pattern fitted to it, ``pupil_fit``, before); and a beam nothing cuts
    keeps the pattern of ``spot_pupil``. With no plain grid either, the fitted pattern."""
    bench = Bench.from_project(RIM_DESIGNS / "curved_mirror_parabola_f5.raycrafter")
    spots = bench.spots()
    assert spots[0].measured_by == PATTERN
    monkeypatch.setattr(shadow_quadrature, "shadow_rays", lambda *arguments: None)
    # Its rim cuts only a sliver of the pupil (7e-5 of it, no quadrature ray stopped): a polar
    # rule measures it (#568), as the lit pupil's rays do.
    polar = Bench.from_project(RIM_DESIGNS / "curved_mirror_parabola_f5.raycrafter").spots()
    assert polar[1].measured_by == POLAR_GRID
    assert polar[1].rms_radius == pytest.approx(spots[1].rms_radius, rel=3e-4)
    monkeypatch.setattr(spot_module, "_polar_grid_spot", lambda *arguments: None)
    gridded = Bench.from_project(RIM_DESIGNS / "curved_mirror_parabola_f5.raycrafter").spots()
    assert gridded[1].measured_by == PLAIN_GRID
    assert gridded[1].rms_radius == pytest.approx(spots[1].rms_radius, rel=1.5e-2)
    monkeypatch.setattr(spot_module, "_plain_grid_spot", lambda *arguments: None)
    fitted = Bench.from_project(RIM_DESIGNS / "curved_mirror_parabola_f5.raycrafter").spots()
    assert fitted[1].measured_by == FITTED_PATTERN
    assert fitted[1].rms_radius == pytest.approx(spots[1].rms_radius, rel=1.5e-2)


def test_an_incomplete_grid_is_not_laid_out():
    """A grid with a ray that did not get through cannot be interpolated."""
    grid_x, _grid_y = grid_trace.grid_pupil()
    through = np.ones(grid_x.size, dtype=bool)
    through[3] = False
    grid = grid_trace.GridTrace(crossings=(), through=through)
    assert not grid.complete
    # It is refused before anything is traced: no design is needed.
    shadow = shadow_quadrature.shadow_rays(None, None, None, grid, np.zeros(1), np.zeros(1), 1)
    assert shadow is None


def test_a_rim_cut_spot_is_measured_where_its_rays_really_land():
    """Grid rays that go on past a rim meet the next lens beyond its edge, where an asphere
    bends them far astray; interpolated through them, the lit rays' landing points were off
    too: up to 1.2 mm on a spot of 0.32 mm RMS, which read 25 % large (#430, a design that
    cannot be shared). The rays laid out are now traced. Here a stock achromat's rim cuts a
    beam just before a stock aspheric condenser: interpolated, the RMS spot read 0.19 % small;
    traced, it agrees with a dense trace to its own precision."""
    catalog = vendors.load_catalog()
    achromat = make_lens(catalog["AC254-050-A"], 100.0)
    condenser = make_lens(catalog["ACL25416U-A"], achromat.back_z + 6.0)
    beam = BeamField(diameter_mm=26.0, angle_deg=2.0, wavelength_nm=550.0)
    state = OpticalState(
        elements=[achromat, condenser], image_z=condenser.back_z + 3.0, fields=[beam]
    )
    (spot,) = trace_fast(state).spots
    assert spot.measured_by == LIT_PUPIL

    samples = 301
    across = (np.arange(samples) + 0.5) / samples * 2.0 - 1.0
    pupil_x, pupil_y = (each.ravel() for each in np.meshgrid(across, across))
    inside = np.hypot(pupil_x, pupil_y) <= 1.0
    optic = build_optic(state)
    rays = trace_rays(optic, launch_rays(state, beam, optic, pupil_x[inside], pupil_y[inside]))
    through = transmitted(rays)
    assert 0.75 < through.mean() < 0.85  # the rim cuts about a fifth of the light
    x, y = np.asarray(rays.x)[through], np.asarray(rays.y)[through]
    dense_rms = math.sqrt(np.mean((x - x.mean()) ** 2 + (y - y.mean()) ** 2))
    assert spot.rms_radius == pytest.approx(dense_rms, rel=5e-4)


# ------------------------------------------------------------ while dragged, and settled


def count_grids(monkeypatch) -> list[int]:
    """Count the grids of ``grid_trace`` laid out: in ``trace_fast``'s own trace, or
    traced by ``refit_sparse_spots``."""
    laid_out: list[int] = []
    for name in ("grid_pupil", "trace_grids"):
        original = getattr(grid_trace, name)

        def counted(*arguments, original=original, **settings):
            laid_out.append(1)
            return original(*arguments, **settings)

        monkeypatch.setattr(grid_trace, name, counted)
    return laid_out


def cut_design(design: str) -> OpticalState:
    """The parabolic mirror whose rim clips its beam (``"rim"``), or the Newtonian at 0.25
    degrees (``"obstruction"``)."""
    if design == "rim":
        bench = Bench.from_project(RIM_DESIGNS / "curved_mirror_parabola_f5.raycrafter")
    else:
        bench = newtonian(0.25)
    return bench._evaluated()


@pytest.mark.parametrize("design", ["rim", "obstruction"])
def test_while_dragged_no_grid_is_traced(monkeypatch, design):
    """While something is dragged (``exact_lit_pupil`` False) a cut spot is measured the
    quicker way, by the fitted pattern or the rings of ``spot_pupil`` (#412)."""
    state = cut_design(design)
    state.selected_field_index = len(state.fields) - 1
    laid_out = count_grids(monkeypatch)
    spots = trace_fast(state, exact_lit_pupil=False).spots
    assert not laid_out
    expected = FITTED_PATTERN if design == "rim" else PATTERN
    assert spots[-1].measured_by == expected


def test_while_dragged_only_the_selected_fields_cut_spot_is_fitted():
    """Fitting every cut spot took most of a drag's time (nine scan points through black boxes:
    290 ms a frame); the numbers shown are the selected field's."""
    state = cut_design("rim")
    state.fields = [state.fields[-1], replace(state.fields[-1])]
    for selected in (0, 1):
        state.selected_field_index = selected
        spots = trace_fast(state, exact_lit_pupil=False).spots
        assert spots[selected].measured_by == FITTED_PATTERN
        assert spots[1 - selected].measured_by == PATTERN


@pytest.mark.parametrize("design", ["rim", "obstruction"])
def test_once_settled_the_lit_pupil_measures_the_spot(monkeypatch, design):
    state = cut_design(design)
    laid_out = count_grids(monkeypatch)
    spots = trace_fast(state).spots
    assert laid_out
    assert spots[-1].measured_by == LIT_PUPIL


# ----------------------------------------------------- a spot that is nearly a point (#423)

SPIDER_DESIGNS = Path(__file__).parents[1] / "data" / "spider_vanes"


def test_a_point_spot_through_vanes_has_an_rms_of_nearly_nothing():
    """An ideal f/5 lens behind a 2-vane bar of 1 mm centred at (1, 1) mm (evaluation's
    ``spider_bar_off_centre_ideal_f5``): at 0.5 deg the spot is a point, and the vanes' negative
    weights made its weighted mean square a little below zero, so its RMS was NaN."""
    bench = Bench.from_project(SPIDER_DESIGNS / "spider_bar_off_centre_ideal_f5.raycrafter")
    spot = bench.spots()[1]
    assert spot.measured_by == LIT_PUPIL
    assert (spot.weight < 0.0).any()  # the vanes are taken off
    assert math.isfinite(spot.rms_radius)
    reference_mm = dense_rms_mm(bench._tools.model.state, field_index=1)
    assert spot.rms_radius == pytest.approx(reference_mm, abs=1e-9)  # 1 pm: both rounding
    assert np.isfinite(rms_through_focus(spot, np.linspace(-0.01, 0.01, 5))).all()


def wide_bar(cap_mm: float, angle_deg: float) -> Bench:
    """AC254-100-A under a 20 mm beam at ``angle_deg``, behind a bar of two vanes (no body)
    that leaves only a cap of the beam ``cap_mm`` high open (#423 review)."""
    bench = Bench(empty=True)
    bench.add_lens("AC254-100-A", front_z_mm=100.0)
    bench.add_obstruction(
        diameter_mm=0.0,
        centre_y_mm=-0.5 * cap_mm - 0.2,
        vane_count=2,
        vane_width_mm=20.0 - cap_mm,
        vane_angle_deg=0.0,
    )
    bench.move_element(1, 90.0)
    bench.set_field(0, diameter_mm=20.0, wavelength_nm=550.0, angle_deg=angle_deg)
    bench.set_image_z(197.0)
    return bench


@pytest.mark.parametrize("angle_deg", [0.0, 0.5])
@pytest.mark.parametrize("cap_mm", [2.2, 1.2, 0.5])
def test_a_wide_bar_is_measured_by_a_plain_grid(cap_mm, angle_deg):
    """Vanes this wide are taken off by shares that do not add up (#414's quadrature: 0.0553
    of the pupil for 0.0599 lit at a 2 mm cap), and the weighted mean square went far below
    zero: an error, or NaN. Such rays are not kept: a plain grid over the light measures the
    spot instead, within 0.4 % of a dense trace here (the grid's staircase at the cap's edges)."""
    bench = wide_bar(cap_mm, angle_deg)
    spot = bench.spots()[0]
    assert spot.measured_by == PLAIN_GRID
    assert (spot.weight >= 0.0).all()
    reference_mm = dense_rms_mm(bench._tools.model.state, rings=500)
    assert spot.rms_radius == pytest.approx(reference_mm, rel=0.005)
    assert np.isfinite(rms_through_focus(spot, np.linspace(-2.0, 2.0, 5))).all()


# ------------------------------------------------------------ a sliver of the pupil (#568)


def lens_under_a_slot(depth: float) -> OpticalState:
    """A 100 mm singlet (spherical aberration) under a 10 mm beam, with a slot in front of it:
    wide, but 10 (1 - ``depth``) mm high, so that it cuts a sliver of ``depth`` of the beam's
    radius off the top and the bottom. The drawn rays at the top and the bottom of the pupil
    are stopped; the lit pupil's grid (``grid_trace``) has none out there."""
    lens = make_lens(vendors.load_catalog()["LA1509-A"], 40.0)
    beam = BeamField(diameter_mm=10.0, wavelength_nm=550.0)
    state = OpticalState(elements=[lens], image_z=lens.back_z + 99.0, fields=[beam])
    state.elements.insert(0, make_aperture(20.0, rectangle_mm=(20.0, 10.0 * (1.0 - depth))))
    return state


def converged_rms_mm(state: OpticalState) -> tuple[float, float]:
    """The RMS spot radius (mm) of the first field, and the share of the pupil that is lit, by a
    polar Gauss-Legendre rule of 96 x 288 rays with every rim applied (converged: 24 x 72 and
    48 x 144 agree with it to 1e-5 of the RMS radius on this design)."""
    optic = build_optic(state)
    light = state.fields[0]
    pupil_x, pupil_y, share = polar_nodes(96, 288)
    rays = trace_rays(optic, launch_rays(state, light, optic, pupil_x, pupil_y))
    through = transmitted(rays)
    weight = (share * ray_weights(state, light, pupil_x, pupil_y))[through]
    x, y = np.asarray(rays.x)[through], np.asarray(rays.y)[through]
    centre_x, centre_y = np.average(x, weights=weight), np.average(y, weights=weight)
    squared = (x - centre_x) ** 2 + (y - centre_y) ** 2
    return float(np.sqrt(np.average(squared, weights=weight))), float(weight.sum())


@pytest.mark.parametrize("depth", [1e-6, 1e-3])
def test_a_sliver_cut_off_the_pupil_is_measured_to_a_converged_sum(depth):
    """A rim cutting only a sliver of the pupil stops its drawn ray at the rim, but the lit
    pupil's grid has no ray out there and sees no cut: its check against the drawn rays fails
    (``Light.agrees_with_drawn``). The spot was then measured by the plain grid, whose staircase
    loses 0.16 % of the pupil's area and read the RMS 0.1 % low here, 0.36 % on the evaluation's
    US08964096-2 at 10.35 deg. Now a polar rule over the whole pupil measures it, to 0.01 %."""
    state = lens_under_a_slot(depth)
    (spot,) = trace_fast(state).spots
    assert spot.pattern_rays_through < int(spot_pupil(6).drawn.sum())  # it stops a drawn ray
    assert spot.measured_by == POLAR_GRID
    reference_mm, lit_share = converged_rms_mm(state)
    assert spot.rms_radius == pytest.approx(reference_mm, rel=1e-4)
    assert spot.weight.sum() == pytest.approx(lit_share, abs=3e-4)


def test_a_cut_deeper_than_a_sliver_is_still_laid_out_over_the_lit_pupil():
    """A cut that the lit pupil's grid does see (1 % of the radius) is not the sliver's case:
    its rays measure it, as they did."""
    state = lens_under_a_slot(1e-2)
    (spot,) = trace_fast(state).spots
    assert spot.measured_by == LIT_PUPIL
    assert spot.rms_radius == pytest.approx(converged_rms_mm(state)[0], rel=1e-4)


def test_a_sliver_and_an_obstruction_leave_the_plain_grid_to_measure(monkeypatch):
    """With an obstruction in the beam the quadrature's rays may miss a vane that is narrower
    than they are apart, so the polar rule is not tried."""
    called = []
    monkeypatch.setattr(spot_module, "_polar_grid_spot", lambda *arguments: called.append(1))
    state = lens_under_a_slot(1e-6)
    state.elements.insert(0, obstructions.make_obstruction(10.0, diameter_mm=1.0, vane_count=0))
    trace_fast(state)
    assert not called


@pytest.mark.parametrize("sides_mm", [(8.0, 4.0), (8.0, 8.0), (3.0, 9.0)])
def test_a_dragged_spot_through_a_rectangle_is_measured_with_its_corners(sides_mm):
    """The pattern fitted while dragging is an ellipse in the light's box: it left out the corners
    of a rectangular aperture's light (#23), and the RMS radius jumped by 12 to 19 % on release."""
    bench = Bench(empty=True)
    bench.add_lens("AC254-100-A", front_z_mm=100.0)
    bench.set_field(0, diameter_mm=10.0, wavelength_nm=587.6)
    bench.autofocus()
    bench.set_field(0, angle_deg=5.0)
    bench.add_aperture(95.0, width_mm=sides_mm[0], height_mm=sides_mm[1])
    state = bench.state()
    dragged = trace_fast(state, exact_lit_pupil=False).spot
    assert dragged.rms_radius == pytest.approx(trace_fast(state).spot.rms_radius, rel=0.015)
