"""The analyses of an obstructed pupil (#374), against the annular pupil's known results.

A perfect (ideal) lens of f = 100 mm takes a 10 mm beam at 500 nm (f/10); an obstruction stands
in front of it, its body a disc of eps times the beam's diameter (the obstruction ratio), and
perhaps vanes. The analytic results are for a uniformly lit annulus of radii eps and 1:

- MTF (O'Neill 1956; Mahajan, "Optical Imaging and Aberrations" II, 2.4): at frequency nu (of
  the cutoff), [A(nu) + B(nu) + C(nu)] / (1 - eps^2), see ``annular_mtf``.
- Encircled energy (Mahajan, JOSA 1981): within v = 2 pi NA r / lambda,
  [1 - J0(v)^2 - J1(v)^2 + eps^2 (1 - J0(eps v)^2 - J1(eps v)^2)
  - 4 eps int_0^v J1(t) J1(eps t) / t dt] / (1 - eps^2).
- The light through: 1 - eps^2 of the beam, less each vane's strip across the annulus.
- The PSF's peak: normalised as RayCrafter's PSF is, to the peak of a perfect wavefront through
  the same pupil, the Strehl ratio of a perfect lens is 1 with or without the obstruction. In
  absolute terms, with the same beam (the same irradiance over the pupil) the peak is the
  light through squared over lambda^2 f^2 times the pupil's area, so (1 - eps^2)^2 of the
  unobstructed peak; per watt that gets through it is (1 - eps^2) of it. RayCrafter's peak
  per watt launched is ``fraction_through / psf_total_over_peak_mm2``.
- RMS wavefront of spherical aberration W = W040 rho^4 over the annulus (piston removed):
  <W^2> - <W>^2 with <rho^n> = 2 (1 - eps^(n+2)) / ((n + 2)(1 - eps^2)).
"""

from __future__ import annotations

import copy
import math
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.optimize import brentq
from scipy.special import j0, j1

from raycrafter import Bench
from raycrafter.control.tool_names import READ_ONLY_TOOL_NAMES
from raycrafter.core import (
    encircled_energy,
    image_simulation,
    mtf,
    obstructions,
    sct,
    vignetting,
    wavefront,
    wavefront_results,
)
from raycrafter.core.analysis import compute_f_number, trace_fast
from raycrafter.core.distortion import compute_distortion
from raycrafter.core.focus_curves import compute_field_curvature
from raycrafter.core.objective_design import D_LINE_NM
from raycrafter.core.placement import make_paraxial_lens
from raycrafter.core.state import BeamField, LensAberrations, OpticalState

sys.path.insert(0, str(Path(__file__).parent))
from test_fold_mirror_analyses import (  # noqa: E402
    NOT_COMPARED,
    design,
    differences,
    run,
    tools_for,
    without_additions,
)

BEAM_MM, FOCAL_MM, WAVELENGTH_NM = 10.0, 100.0, 500.0
CUTOFF_PER_MM = BEAM_MM / (WAVELENGTH_NM * 1e-6 * FOCAL_MM)  # 1 / (lambda F#)


def perfect_lens(
    eps: float = 0.0,
    aberrations: LensAberrations | None = None,
    lens_diameter_mm: float | None = None,
    **obstruction,
) -> OpticalState:
    """The ideal lens at z = 20 mm, its focus on the image plane, an obstruction at z = 10 mm
    with a body eps of the beam across (and no vanes unless given)."""
    state = OpticalState(
        elements=[], fields=[BeamField(diameter_mm=BEAM_MM, wavelength_nm=WAVELENGTH_NM)]
    )
    state.source_gap_locked = False
    # Wider than the beam, unless it has aberrations, which are given at its rim.
    diameter_mm = BEAM_MM * 1.0001 if aberrations else 25.4
    diameter_mm = lens_diameter_mm or diameter_mm
    state.elements.append(make_paraxial_lens(FOCAL_MM, 20.0, diameter_mm, aberrations))
    if eps or obstruction:
        settings = {"diameter_mm": eps * BEAM_MM, "vane_count": 0, **obstruction}
        state.elements.insert(0, obstructions.make_obstruction(10.0, **settings))
    state.image_z = 20.0 + FOCAL_MM
    return state


def annular_mtf(nu: np.ndarray, eps: float) -> np.ndarray:
    """The MTF of a perfect lens with an annular pupil (radii eps and 1), at nu of the cutoff."""
    nu = np.clip(np.asarray(nu, dtype=float), 0.0, 1.0)

    def disc(x):
        x = np.clip(x, 0.0, 1.0)
        return 2.0 / np.pi * (np.arccos(x) - x * np.sqrt(1.0 - x * x))

    if eps == 0.0:
        return disc(nu)
    inner = np.where(nu <= eps, eps**2 * disc(nu / eps), 0.0)
    phi = np.arccos(np.clip((1.0 + eps**2 - 4.0 * nu**2) / (2.0 * eps), -1.0, 1.0))
    between = (
        2.0 * eps / np.pi * np.sin(phi)
        + (1.0 + eps**2) / np.pi * phi
        - 2.0 * (1.0 - eps**2) / np.pi * np.arctan((1.0 + eps) / (1.0 - eps) * np.tan(phi / 2.0))
        - 2.0 * eps**2
    )
    overlap = np.where(nu <= (1.0 - eps) / 2.0, -2.0 * eps**2, 0.0)
    overlap = np.where((nu > (1.0 - eps) / 2.0) & (nu < (1.0 + eps) / 2.0), between, overlap)
    return (disc(nu) + inner + overlap) / (1.0 - eps**2)


def annular_encircled_energy(v: np.ndarray, eps: float) -> np.ndarray:
    """The encircled energy of a perfect lens with an annular pupil, within v = 2 pi NA r / l."""
    values = []
    for x in np.atleast_1d(v):
        cross = quad(lambda t: j1(t) * j1(eps * t) / t, 0.0, x, limit=200)[0] if x > 0 else 0.0
        inner = 1.0 - j0(eps * x) ** 2 - j1(eps * x) ** 2
        values.append(
            (1.0 - j0(x) ** 2 - j1(x) ** 2 + eps**2 * inner - 4.0 * eps * cross) / (1.0 - eps**2)
        )
    return np.array(values)


def strip_area(radius: float, half_width: float) -> float:
    """The area of a disc of ``radius`` within ``half_width`` of a line through its centre,
    on one side of the centre."""
    return half_width * math.sqrt(radius**2 - half_width**2) + radius**2 * math.asin(
        half_width / radius
    )


# ----------------------------------------------------------- the analytic annular pupil


def test_the_analytic_mtf_is_the_annulus_laid_over_itself():
    """The closed form against a direct count of the overlap of two annuli."""
    nu = np.linspace(0.0, 1.0, 21)
    side = np.linspace(-1.0, 1.0, 1201)
    x, y = np.meshgrid(side, side)
    for eps in (0.3, 0.5):
        annulus = (np.hypot(x, y) <= 1.0) & (np.hypot(x, y) >= eps)
        counted = [
            (
                annulus & (np.hypot(x - 2 * each, y) <= 1.0) & (np.hypot(x - 2 * each, y) >= eps)
            ).sum()
            / annulus.sum()
            for each in nu
        ]
        assert annular_mtf(nu, eps) == pytest.approx(counted, abs=4e-3)


@pytest.mark.parametrize("eps", [0.3, 0.5, 0.66])
def test_mtf_of_a_perfect_lens_is_the_annular_pupils(eps):
    result = mtf.compute_mtf(perfect_lens(eps))
    expected = annular_mtf(result.frequency / CUTOFF_PER_MM, eps)
    # The unobstructed lens is 0.0010 off its curve at most, with rays on the pupil's edge (#480;
    # 0.0028 without). The cells the body's edge cuts are weighed by their open share (#395): the
    # hole adds at most 0.0015 (it added 0.004 when it was a staircase of whole cells, 0.007 off
    # in all at eps 0.5). A thin ring is traced on a finer grid (#480): at 129 samples eps 0.66
    # was 0.0034 off.
    unobstructed = mtf.compute_mtf(perfect_lens(0.0))
    floor = np.max(
        np.abs(unobstructed.tangential - annular_mtf(unobstructed.frequency / CUTOFF_PER_MM, 0.0))
    )
    assert floor < 0.0015
    for curve in (result.tangential, result.sagittal, result.limit_tangential):
        assert curve == pytest.approx(expected, abs=floor + 0.0015)
    # Not the unobstructed curve: the obstruction lowers the middle frequencies.
    middle = np.abs(result.frequency / CUTOFF_PER_MM - 0.3).argmin()
    assert result.tangential[middle] < annular_mtf(np.array([0.3]), 0.0)[0] - 0.05


@pytest.mark.parametrize("eps", [0.0, 0.66])
def test_the_mtf_does_not_depend_on_where_the_pupils_edge_falls_among_the_rays(eps, monkeypatch):
    """With rays traced on the pupil's edge the interpolated pupil reaches it, whatever the grid
    (#480). Without, it stopped at the grid's outer rays and lost a strip of light whose width
    depended on where the circle fell among them: at eps 0.66, 0.0056 off at 129 rays across,
    0.0076 at 167, 0.0027 at 191 (0.0028, 0.0027, 0.0015 with no obstruction)."""
    monkeypatch.setattr(mtf, "FEWEST_SAMPLES_ACROSS_LIGHT", 0)  # the grid as given
    state = perfect_lens(eps)
    worst = []
    for samples in (129, 167, 191):
        monkeypatch.setattr(mtf, "MTF_PUPIL_SAMPLES", samples)
        result = mtf.compute_mtf(state)
        expected = annular_mtf(result.frequency / CUTOFF_PER_MM, eps)
        worst.append(np.max(np.abs(result.tangential - expected)))
    assert max(worst) < (0.0015 if eps == 0.0 else 0.0035)
    assert max(worst) - min(worst) < 0.001


def test_a_pupil_no_rim_cuts_is_given_rays_round_its_edge():
    """#480: the uncut pupil's edge rays lie on the pupil's own edge, ``EDGE_RAYS_PER_SAMPLE``
    for each ray across."""
    state = perfect_lens(0.3)
    (wave,) = wavefront.trace_wavefronts(state, state.fields, 65, vane_shares=True)
    mtf.with_pupil_edge(state, state.fields, [wave], 65)
    assert wave.edge is not None and wave.edge.phase_mm.size == mtf.EDGE_RAYS_PER_SAMPLE * 65
    assert np.hypot(wave.edge.pupil_x, wave.edge.pupil_y) == pytest.approx(1.0, abs=1e-6)


RIM_MM = 8.0  # the lens's diameter where its rim cuts the 10 mm beam


@pytest.mark.parametrize("eps, worst", [(0.0, 0.0005), (0.3, 0.002)])
def test_a_pupil_a_rim_cuts_is_given_rays_on_the_rim_not_on_the_obstruction(eps, worst):
    """#579: the lens's rim cuts the beam to 8 mm, so the pupil is an annulus of radii 1.5 and
    4 mm (eps 0.375). Its edge rays lie on the rim (0.8 of the beam's pupil), where the light is
    stopped, and none on the obstruction's edge: the cells it covers are weighed in already
    (#395). The MTF is the annulus's to 0.0002 (eps 0) and 0.0015 (0.3); with the pupil ending
    at the grid's outer rays it was 0.0027 and 0.0028 off."""
    state = perfect_lens(eps, lens_diameter_mm=RIM_MM)
    (wave,) = mtf.trace_mtf_waves(state, state.fields)
    assert wave.rays_stopped and wave.edge is not None
    rim = RIM_MM / BEAM_MM
    assert np.hypot(wave.edge.pupil_x, wave.edge.pupil_y) == pytest.approx(rim, abs=5e-4)

    result = mtf.compute_mtf(state)
    sine = 0.5 * RIM_MM / math.hypot(0.5 * RIM_MM, FOCAL_MM)  # the ideal lens's marginal ray
    expected = annular_mtf(result.frequency / (2.0 * sine / (WAVELENGTH_NM * 1e-6)), eps / rim)
    for curve in (result.tangential, result.sagittal, result.limit_tangential):
        assert curve == pytest.approx(expected, abs=worst)


def test_an_scts_rim_rays_are_on_its_rim_not_on_the_secondarys_shadow():
    """#579: off axis the SCT's mirrors cut the beam, and the edge of its light is found on the
    lattice of its grid. That lattice also meets the secondary's shadow (an obstruction, about
    0.3 of the pupil), whose cells the MTF weighs in (#395): no edge ray goes there."""
    bench = Bench(empty=True)
    bench.add_instrument(sct.KIND.name)
    bench.set_field_wavelengths([D_LINE_NM])
    bench.set_field(0, angle_deg=0.25)
    state = bench.state()
    assert obstructions.has_obstructions(state)
    (wave,) = mtf.trace_mtf_waves(state, [state.fields[0]])
    assert wave.rays_stopped and wave.edge is not None
    assert np.hypot(wave.edge.pupil_x, wave.edge.pupil_y).min() > 0.99


def test_the_light_width_is_a_discs_radius_and_an_annulus_width():
    """Twice the area over the perimeter, from the grid places of the rays (#480)."""
    x, y, row, column = wavefront.pupil_grid(129)
    assert mtf.light_width_samples(row, column) == pytest.approx(64, rel=0.02)
    ring = np.hypot(x, y) >= 0.6
    assert mtf.light_width_samples(row[ring], column[ring]) == pytest.approx(0.4 * 64, rel=0.03)


@pytest.mark.parametrize("eps, finer", [(0.0, False), (0.3, False), (0.66, True)])
def test_only_a_thin_ring_of_light_is_traced_on_a_finer_grid(eps, finer):
    """The MTF's grid is made finer only where an obstruction leaves the light fewer than
    ``FEWEST_SAMPLES_ACROSS_LIGHT`` samples wide (#480), so other designs cost no more."""
    state = perfect_lens(eps)
    (wave,) = mtf.trace_mtf_waves(state, state.fields)
    samples = int(wave.row.max()) + 1
    if finer:
        assert mtf.MTF_PUPIL_SAMPLES < samples <= mtf.MOST_MTF_PUPIL_SAMPLES
        # Within the staircase's rounding of the width measured on the coarse grid.
        width = mtf.light_width_samples(wave.row, wave.column)
        assert width >= 0.95 * mtf.FEWEST_SAMPLES_ACROSS_LIGHT
    else:
        assert samples == mtf.MTF_PUPIL_SAMPLES


@pytest.mark.parametrize("eps", [0.3, 0.5])
def test_encircled_energy_of_a_perfect_lens_is_the_annular_pupils(eps):
    result = encircled_energy.compute_encircled_energy(perfect_lens(eps))
    numerical_aperture = math.sin(math.atan(0.5 * BEAM_MM / FOCAL_MM))
    v = 2.0 * math.pi * numerical_aperture * result.radius_um * 1e-3 / (WAVELENGTH_NM * 1e-6)
    expected = annular_encircled_energy(v, eps)
    assert result.diffraction == pytest.approx(expected, abs=0.01)
    assert result.limit == pytest.approx(expected, abs=0.01)  # the same pupil, perfect


def test_the_obstructed_perfect_lens_radii_are_right_when_the_spot_is_wide():
    """#472: with 2 um of spherical aberration the spot is about 10 Airy radii across; the
    perfect lens's curve, from the PSF of the same annulus without aberrations, was worked out
    on pixels and radii that coarse (its 80 % radius 5 % small). Against the annulus's closed
    form at the NA of the traced cone (the result's own Airy radius, v = 3.8317 there); the
    PSF's own sum is within 1 % of it even with no aberrations."""
    eps = 0.3
    result = encircled_energy.compute_encircled_energy(
        perfect_lens(eps, LensAberrations(w040_um=2.0))
    )
    assert result.radius_for_share_um(0.5, "geometric") > 10.0 * result.airy_radius_um
    um_per_v = result.airy_radius_um / 3.8317059702
    for share in (0.5, 0.8):
        v = brentq(
            lambda value, share=share: annular_encircled_energy(value, eps)[0] - share, 0.1, 8
        )
        assert result.radius_for_share_um(share, "limit") == pytest.approx(v * um_per_v, rel=0.03)


def test_holes_in_the_light_are_kept_only_with_an_obstruction(monkeypatch):
    """Rays lost inside the pupil for another reason (total internal reflection, a cut that is
    not convex) are filled in as before #374: here an obstruction's own holes, with the design
    said to have none, give the unobstructed curves."""
    state = perfect_lens(0.5)
    monkeypatch.setattr(obstructions, "has_obstructions", lambda _state: False)
    monkeypatch.setattr(wavefront, "has_obstruction_surfaces", lambda _optic: False)  # not weighed
    filled = mtf.compute_mtf(state)
    unobstructed = annular_mtf(filled.frequency / CUTOFF_PER_MM, 0.0)
    assert filled.limit_tangential == pytest.approx(unobstructed, abs=0.01)
    energy = encircled_energy.compute_encircled_energy(state)
    numerical_aperture = math.sin(math.atan(0.5 * BEAM_MM / FOCAL_MM))
    v = 2.0 * math.pi * numerical_aperture * energy.radius_um * 1e-3 / (WAVELENGTH_NM * 1e-6)
    assert energy.limit == pytest.approx(annular_encircled_energy(v, 0.0), abs=0.003)  # Airy


@pytest.mark.parametrize("eps", [0.3, 0.5])
def test_the_perfect_obstructed_lens_has_a_strehl_ratio_of_one_and_the_right_peak(eps):
    psf = wavefront_results.compute_psf(perfect_lens(eps))
    assert psf.strehl == pytest.approx(1.0, abs=1e-6)
    assert psf.rms_wavefront_waves == pytest.approx(0.0, abs=1e-6)
    # Peak per watt launched, with and without the obstruction (see the module docstring).
    (clear,) = wavefront.trace_wavefronts(perfect_lens(), [perfect_lens().fields[0]], 65)
    state = perfect_lens(eps)
    (obstructed,) = wavefront.trace_wavefronts(state, [state.fields[0]], 65)
    peak = obstructed.fraction_through / obstructed.psf_total_over_peak_mm2
    clear_peak = clear.fraction_through / clear.psf_total_over_peak_mm2
    assert peak / clear_peak == pytest.approx((1.0 - eps**2) ** 2, rel=0.02)
    assert obstructed.fraction_through == pytest.approx(1.0 - eps**2, abs=0.01)


@pytest.mark.parametrize(
    "eps, vanes, width_mm", [(0.3, 0, 0.0), (0.5, 0, 0.0), (0.3, 4, 0.5), (0.5, 3, 1.0)]
)
def test_the_light_through_is_the_annulus_less_the_vanes(eps, vanes, width_mm):
    radius, inner, half = 0.5 * BEAM_MM, 0.5 * eps * BEAM_MM, 0.5 * width_mm
    blocked = math.pi * inner**2
    if vanes:
        blocked += vanes * (strip_area(radius, half) - strip_area(inner, half))
    expected = 1.0 - blocked / (math.pi * radius**2)
    state = perfect_lens(eps, vane_count=vanes, vane_width_mm=width_mm, vane_angle_deg=10.0)
    result = vignetting.compute_vignetting(state, max_angle_deg=1.0, points=2)
    assert result.transmitted[0] == pytest.approx(expected, abs=0.002 if not vanes else 0.008)
    (blocker,) = result.blockers
    assert blocker.element_index == 0


def test_the_rms_wavefront_of_spherical_aberration_over_the_annulus():
    eps, w040_um = 0.5, 0.25
    state = perfect_lens(eps, LensAberrations(w040_um=w040_um))
    edge_waves = w040_um / 1.0001**4 / (WAVELENGTH_NM * 1e-3)  # the beam's rim, in waves

    def mean_power(n: int) -> float:
        return 2.0 * (1.0 - eps ** (n + 2)) / ((n + 2) * (1.0 - eps**2))

    expected = edge_waves * math.sqrt(mean_power(8) - mean_power(4) ** 2)
    assert wavefront_results.compute_psf(state).rms_wavefront_waves == pytest.approx(
        expected, rel=0.003
    )


# ------------------------------------------------------------------ nothing blocked


CLEAR_OBSTRUCTIONS = {
    "no body, no vanes": {"diameter_mm": 0.0, "vane_count": 0},
    "far off the axis": {"diameter_mm": 2.0, "centre_y_mm": 90.0, "vane_count": 0},
}


@pytest.mark.parametrize("name", CLEAR_OBSTRUCTIONS)
def test_every_tool_gives_the_same_with_an_obstruction_that_blocks_nothing(name):
    plain = design("stop")
    blocked = copy.deepcopy(plain)
    blocked.elements.insert(0, obstructions.make_obstruction(50.0, **CLEAR_OBSTRUCTIONS[name]))
    plain_tools, obstructed_tools = tools_for(plain), tools_for(blocked)
    wrong = []
    for tool in READ_ONLY_TOOL_NAMES:
        if tool in NOT_COMPARED:
            continue
        plain_result, obstructed_result = run(plain_tools, tool), run(obstructed_tools, tool)
        if tool == "get_footprint_diagram":  # one with a surface may be chosen: one more choice
            for result in (plain_result, obstructed_result):
                result.pop("surfaces")
        found = differences(without_additions(plain_result), without_additions(obstructed_result))
        wrong += [f"{tool}{each}" for each in found]
    assert not wrong, "\n".join(wrong)


# ------------------------------------------------------ reference rays see through it


@pytest.mark.parametrize("kind", ["beam", "stop", "object"])
def test_reference_rays_are_not_stopped_by_a_central_obstruction(kind):
    """Field curvature, distortion, the f-number and the chief rays' image points come from
    reference rays, which a central obstruction does not stop (as in Zemax)."""
    plain = design(kind)
    blocked = copy.deepcopy(plain)
    z = 600.0 if kind == "object" else 50.0
    blocked.elements.append(obstructions.make_obstruction(z, diameter_mm=3.0, vane_angle_deg=0.0))
    blocked.elements.sort(key=lambda element: element.z)
    for compute in (compute_field_curvature, compute_distortion):
        assert not differences(run_dataclass(compute(plain)), run_dataclass(compute(blocked)))
    assert np.array(trace_fast(blocked).chief_ray_image_points) == pytest.approx(
        np.array(trace_fast(plain).chief_ray_image_points)
    )
    if kind != "object":
        assert compute_f_number(blocked) == compute_f_number(plain)
    # The light itself is stopped: the drawn middle ray of each field ends at the obstruction.
    assert trace_fast(blocked).spots[0].x.size < trace_fast(plain).spots[0].x.size


def run_dataclass(result) -> dict:
    """A result's arrays and numbers, as lists, for ``differences``."""
    return {
        key: np.asarray(value, dtype=float).tolist()
        for key, value in vars(result).items()
        if isinstance(value, (np.ndarray, float))
    }


# -------------------------------------------------------------------- image simulation
# (Vanes and bodies off the axis: ``test_image_shadows``.)


def test_image_simulation_takes_a_centred_disc():
    result = image_simulation.compute_image_simulation(perfect_lens(0.3), pixels=64)
    assert not result.unavailable_reason
