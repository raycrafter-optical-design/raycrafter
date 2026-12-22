"""Spider vanes weighed into the cells of the pupil grid (#413): the PSF, MTF and encircled
energy count vanes far narrower than the grid's step. An obstruction's body is weighed into the
cells its edge cuts the same way (#395).

The bench is a perfect (ideal) lens of f = 1000 mm taking a 200 mm beam at 550 nm (f/5, as the
default Newtonian), behind an obstruction of a quarter of the beam across held by 4 vanes of
1 mm at 45 degrees: the PSF's grid of 65 rays across is 3.1 mm a step, the MTF's of 129 is 1.6.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest

from raycrafter import Bench
from raycrafter.core import (
    encircled_energy,
    mtf,
    obstructions,
    vane_shares,
    wavefront,
    wavefront_results,
)
from raycrafter.core.placement import make_paraxial_lens
from raycrafter.core.state import BeamField, OpticalState

sys.path.insert(0, str(Path(__file__).parent))
from test_obstruction_analyses import perfect_lens, strip_area  # noqa: E402
from test_star_pictures import newtonian  # noqa: E402

SPIDER_DESIGNS = Path(__file__).parents[1] / "data" / "spider_vanes"  # from evaluation#204
BEAM_MM, FOCAL_MM, WAVELENGTH_NM, EPS = 200.0, 1000.0, 550.0, 0.25
VANES, VANE_WIDTH_MM, VANE_ANGLE_DEG = 4, 1.0, 45.0


def telescope(vanes: int = VANES) -> OpticalState:
    """The perfect lens at z = 20 mm with the obstruction at z = 10 mm, focused on the image."""
    state = OpticalState(
        elements=[], fields=[BeamField(diameter_mm=BEAM_MM, wavelength_nm=WAVELENGTH_NM)]
    )
    state.source_gap_locked = False
    state.elements.append(make_paraxial_lens(FOCAL_MM, 20.0, 254.0))
    obstruction = obstructions.make_obstruction(
        10.0,
        diameter_mm=EPS * BEAM_MM,
        vane_count=vanes,
        vane_width_mm=VANE_WIDTH_MM,
        vane_angle_deg=VANE_ANGLE_DEG,
    )
    state.elements.insert(0, obstruction)
    state.image_z = 20.0 + FOCAL_MM
    return state


def lit_share(vanes: int = VANES) -> float:
    """The share of the beam that gets through: the annulus less the vanes' strips."""
    radius, inner, half = 0.5 * BEAM_MM, 0.5 * EPS * BEAM_MM, 0.5 * VANE_WIDTH_MM
    blocked = math.pi * inner**2 + vanes * (strip_area(radius, half) - strip_area(inner, half))
    return 1.0 - blocked / (math.pi * radius**2)


def exact_mtf(frequency: np.ndarray, vanes: int = VANES, samples: int = 2401) -> np.ndarray:
    """The MTF along x of the telescope's true pupil, laid over itself on a fine grid of
    direction cosines (``samples`` across: a vane is 12 of them): the reference.

    The ideal lens follows the tangent law, so a ray at height h in the pupil leaves at sin
    theta = sin(atan(h / f)), and its amplitude per unit area of direction cosine is J^-1/2
    (``pupil_density``)."""
    edge = math.sin(math.atan(0.5 * BEAM_MM / FOCAL_MM))
    line = np.linspace(-edge, edge, samples)
    cosine_l, cosine_m = np.meshgrid(line, line)
    sine = np.hypot(cosine_l, cosine_m)
    angle = np.arcsin(sine)
    height = FOCAL_MM * np.tan(angle)
    to_pupil = np.where(sine > 0.0, height / np.maximum(sine, 1e-30), FOCAL_MM)
    # J = d(l, m) / d(x, y) = (d sin / dh) (sin / h), with d sin / dh = cos^3 / f.
    jacobian = np.cos(angle) ** 3 / FOCAL_MM / to_pupil
    obstruction = telescope(vanes).elements[0]
    blocked = obstructions.blocked(obstruction, cosine_l * to_pupil, cosine_m * to_pupil)
    pupil = np.where((height <= 0.5 * BEAM_MM) & ~blocked, jacobian**-0.5, 0.0)

    def overlap(shift: int) -> float:
        return float(np.sum(pupil[:, shift:] * pupil[:, : samples - shift]))

    shifts = WAVELENGTH_NM * 1e-6 * frequency / (line[1] - line[0])
    below = np.floor(shifts).astype(int)
    values = [
        (1.0 - (shift - low)) * overlap(low) + (shift - low) * overlap(low + 1)
        for shift, low in zip(shifts, below)
    ]
    return np.array(values) / overlap(0)


# ---------------------------------------------------------------- the open share of a cell


def test_the_open_share_of_a_cell_is_the_part_the_vane_leaves():
    """A vane along +x over cells of 1 mm mapped straight onto its plane."""
    column, row = (each.ravel() for each in np.meshgrid(np.arange(9), np.arange(9)))
    x, y = column - 4.0, row - 4.0

    def shares(width_mm: float) -> np.ndarray:
        vane = obstructions.make_obstruction(
            0.0, diameter_mm=0.0, vane_count=1, vane_width_mm=width_mm, vane_angle_deg=0.0
        )
        return vane_shares._open_share(vane, x, y, row, column).reshape(9, 9)

    narrow, wide = shares(0.5), shares(1.5)
    assert narrow[4, 6] == pytest.approx(0.5)  # on the vane's line
    assert narrow[4, 4] == pytest.approx(0.75)  # at its start: half the cell along it
    assert narrow[5, 6] == 1.0  # beside it
    assert narrow[4, 2] == 1.0  # behind its start
    assert wide[4, 6] == 0.0  # wider than the cell
    assert wide[5, 6] == pytest.approx(0.75)  # a quarter of the cell beside it


@pytest.mark.parametrize("shape", ["round", "ellipse", "rectangle"])
def test_the_cells_a_body_cuts_have_the_share_it_leaves_open(shape):
    """A body over cells of 0.5 mm mapped straight onto its plane: the closed shares add up to
    its area, cells inside it are closed and those beyond its edge open."""
    column, row = (each.ravel() for each in np.meshgrid(np.arange(41), np.arange(41)))
    x, y = 0.5 * (column - 20.0), 0.5 * (row - 20.0)
    body = obstructions.make_obstruction(
        0.0, shape=shape, diameter_mm=6.2, width_mm=7.3, height_mm=4.1, vane_count=0
    )
    shares = vane_shares._open_share(body, x, y, row, column)
    if shape == "round":
        area = math.pi * 3.1**2
    elif shape == "ellipse":
        area = math.pi * 7.3 * 4.1 / 4.0
    else:
        area = 7.3 * 4.1
    # A side along the grid falls on the same SUBSAMPLES points in every cell it cuts, so the
    # rectangle's area is counted to 1/32 of a cell along each side, not on average.
    tolerance = 1e-2 if shape == "rectangle" else 2e-3
    assert np.sum(1.0 - shares) * 0.25 == pytest.approx(area, rel=tolerance)
    assert shares[(row == 20) & (column == 20)] == 0.0
    assert shares[(row == 20) & (column == 40)] == 1.0
    assert ((shares > 0.0) & (shares < 1.0)).any()


# ------------------------------------------------------------------------- against a fine grid


def test_the_mtf_counts_thin_vanes_as_a_fine_pupil_does():
    with_vanes, without = mtf.compute_mtf(telescope()), mtf.compute_mtf(telescope(0))
    exact, exact_without = (
        exact_mtf(with_vanes.frequency),
        exact_mtf(with_vanes.frequency, vanes=0),
    )
    # The grid's own steps at the rims (the body and the pupil's) are about 0.0027 off, vanes
    # or not.
    assert with_vanes.sagittal == pytest.approx(exact, abs=0.003)
    assert with_vanes.tangential == pytest.approx(exact, abs=0.003)
    # What the vanes take away (up to 0.010) is right to 0.002: a little more at the first
    # frequency step, a shift less than a cell, where the vanes spread over a cell overlap.
    vanes_effect = with_vanes.sagittal - without.sagittal
    exact_effect = exact - exact_without
    assert vanes_effect == pytest.approx(exact_effect, abs=0.0025)
    assert vanes_effect[2:] == pytest.approx(exact_effect[2:], abs=0.001)
    # The vanes stopping the rays they meet left them 0.002 short all along.
    assert np.mean(np.abs(vanes_effect - exact_effect)) < 0.0005


def test_the_light_through_is_the_annulus_less_the_thin_vanes():
    """On the PSF's grid and the MTF's alike: the cells at the pupil's rim count only their part
    inside it (#424; the grid's staircase there put the PSF's 0.5 % off)."""
    state = telescope()
    for samples in (wavefront.PSF_PUPIL_SAMPLES, mtf.MTF_PUPIL_SAMPLES):
        (wave,) = wavefront.trace_wavefronts(
            state, state.fields, samples, vane_shares=True, exact_light=True
        )
        assert wave.fraction_through == pytest.approx(lit_share(), abs=1e-4)


def disc_lit_share(radius_mm: float, obstruction) -> float:
    """The share of a beam of ``radius_mm`` that a centred round body and its vanes (meeting
    within it) leave: exact."""
    inner, half = 0.5 * obstruction.diameter_mm, 0.5 * obstruction.vane_width_mm
    vane_mm2 = strip_area(radius_mm, half) - strip_area(inner, half)
    blocked_mm2 = math.pi * inner**2 + obstruction.vane_count * vane_mm2
    return 1.0 - blocked_mm2 / (math.pi * radius_mm**2)


def bar_lit_share() -> float:
    """``spider_bar_off_centre_ideal_f5``: a 20 mm beam less a bar 1 mm wide along x, from
    y = 0.5 to 1.5 mm (two vanes from (1, 1) mm, no body): exact."""
    strip_mm2 = strip_area(10.0, 1.5) - strip_area(10.0, 0.5)  # both sides of the disc's middle
    return 1.0 - strip_mm2 / (math.pi * 10.0**2)


@pytest.mark.parametrize(
    "design, before",
    [
        ("spider_bar_off_centre_ideal_f5", 0.940723),
        ("newtonian_200mm_f5_spider_0deg", 0.935252),
        ("default Newtonian", None),  # vanes at 45 deg
    ],
)
def test_the_psfs_light_through_is_the_exact_lit_area(design, before):
    """``psf().fraction_through`` is the lit area to 1e-4 (#424; ``before`` is what it read:
    the grid fitted to the light had the staircase of the pupil's rim, the cells at a vane's
    end there had no slope across it, and a vane along the grid fell a 32nd of a cell out)."""
    if design == "default Newtonian":
        bench = Bench(empty=True)
        bench.add_instrument("newtonian", offset="off")
        bench.set_field(0, diameter_mm=200.0, wavelength_nm=550.0)
    else:
        bench = Bench.from_project(SPIDER_DESIGNS / f"{design}.raycrafter")
    state = bench._tools.model.state
    obstruction = state.elements[0]
    exact = (
        bar_lit_share() if design.startswith("spider_bar") else disc_lit_share(100.0, obstruction)
    )
    assert obstruction.vane_angle_deg == (45.0 if design == "default Newtonian" else 0.0)
    assert bench.psf(0).fraction_through == pytest.approx(exact, abs=1e-4)
    if before is not None:
        assert abs(before - exact) > 9e-4


def test_encircled_energy_counts_thin_vanes_as_a_fine_pupil_does():
    """Against the sum over 401 rays across (a vane 2 of them; within 0.001 of 801)."""
    curves = []
    for state in (telescope(), telescope(0)):
        result = encircled_energy.compute_encircled_energy(state)
        (fine,) = wavefront.trace_wavefronts(state, state.fields, 401, vane_shares=True)
        reference = encircled_energy._from_psf(fine, result.radius_um * 1e-3)
        curves.append((result, reference))
    (with_vanes, reference), (without, reference_without) = curves
    # The grid's own steps at the rims are 0.003 off near the core, vanes or not.
    assert with_vanes.diffraction == pytest.approx(reference, abs=0.0035)  # 0.012 before #413
    # What the vanes take away (up to 0.008) is right to 0.001.
    vanes_effect = with_vanes.diffraction - without.diffraction
    assert vanes_effect == pytest.approx(reference - reference_without, abs=0.0012)
    # The limit is the same pupil, unaberrated: the vanes in it too.
    assert with_vanes.limit == pytest.approx(with_vanes.diffraction, abs=1e-9)


def test_the_newtonians_psf_has_its_vanes_spikes_on_the_diagonals():
    """The default Newtonian's vanes (an "x") put spikes along the diagonals: 35 to 65 um from
    the image, they carry twice the light of the axes (3.2 times on the star test's fine
    grid; the axes' light comes from the rims' staircase as much as from the rings). Without
    the vanes weighed into the cells they carried less."""
    state = newtonian().state
    (wave,) = wavefront.trace_wavefronts(
        state, state.fields[:1], wavefront.PSF_PUPIL_SAMPLES, vane_shares=True
    )
    centre_x, centre_y = wave.psf_centre_mm()
    distance_mm = np.linspace(0.035, 0.065, 31)
    diagonal = [
        wave.intensity(np.array([centre_x + each]), np.array([centre_y + each]))[0, 0]
        for each in distance_mm / math.sqrt(2.0)
    ]
    axis = [
        wave.intensity(np.array([centre_x + each]), np.array([centre_y]))[0, 0]
        for each in distance_mm
    ]
    assert np.mean(diagonal) > 1.6 * np.mean(axis)
    psf = wavefront_results.compute_psf(state)
    assert wavefront.VANES_PSF_NOTE in psf.notes
    assert psf.strehl == pytest.approx(1.0, abs=1e-3)  # a perfect paraboloid on the axis


# ----------------------------------------------------------------------- nothing else changes


@pytest.mark.parametrize("obstruction", [{}, {"diameter_mm": 0.0}])
def test_designs_without_obstructions_are_traced_as_before(obstruction):
    """Without an obstruction (or with one that blocks nothing) nothing is weighed: the same
    rays, weights and PSF to the bit."""
    state = perfect_lens(0.0, **obstruction)
    (before,) = wavefront.trace_wavefronts(state, state.fields, 65)
    (after,) = wavefront.trace_wavefronts(state, state.fields, 65, vane_shares=True)
    assert after.open_share.size == 0
    assert after.psf_ray_weights.tobytes() == before.psf_ray_weights.tobytes()
    assert after.psf_total_over_peak_mm2 == before.psf_total_over_peak_mm2
    offsets = np.linspace(-0.01, 0.01, 9)
    assert (
        after.intensity(offsets, offsets).tobytes() == before.intensity(offsets, offsets).tobytes()
    )
    assert wavefront.VANES_PSF_NOTE not in wavefront_results.compute_psf(state).notes


def test_the_vanes_stop_rays_again_after_the_weighed_trace():
    """The weighing is for that trace only: the next trace's vanes stop rays as before."""
    state = perfect_lens(0.3, vane_count=4, vane_width_mm=0.5)
    (first,) = wavefront.trace_wavefronts(state, state.fields, 65)
    wavefront.trace_wavefronts(state, state.fields, 65, vane_shares=True)
    (again,) = wavefront.trace_wavefronts(state, state.fields, 65)
    assert again.phase_mm.size == first.phase_mm.size
    assert again.fraction_through == first.fraction_through


def test_obstructions_seen_through_are_not_recorded():
    """Within ``obstructions_seen_through`` an obstruction is not there: no crossing is kept,
    so nothing would be weighed."""
    from raycrafter.core.optic_apertures import obstructions_seen_through
    from raycrafter.core.optic_builder import build_optic
    from raycrafter.core.ray_launch import (
        launch_rays,
        trace_rays,
    )

    state = perfect_lens(0.3, vane_count=4, vane_width_mm=0.5)
    optic = build_optic(state)
    pupil = np.linspace(-1.0, 1.0, 11)
    with obstructions_seen_through(optic), vane_shares.obstructions_recorded(optic) as crossings:
        trace_rays(optic, launch_rays(state, state.fields[0], optic, 0.0 * pupil, pupil))
    assert crossings == []
    with vane_shares.obstructions_recorded(optic) as crossings:
        trace_rays(optic, launch_rays(state, state.fields[0], optic, 0.0 * pupil, pupil))
    assert len(crossings) == 1
