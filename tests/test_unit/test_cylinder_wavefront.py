"""The wavefront, PSF, MTF and encircled energy with cylindrical lenses (#400): physics checks.

Three designs, all in N-BK7 at 587.56 nm:

- ``cylinder_pcx`` of the evaluation: a plano-convex cylinder (R 25.84 mm, 5 mm) 20 mm behind
  the source plane, a 10 mm beam, the image plane on its line focus. Zemax's numbers (OpticStudio
  24.1.3, the evaluation's ``Zemax_reference_output``) and an independent trace of its y-z section
  by Snell's law.
- ``cylinder_crossed_pair`` of the evaluation: the same lens twice, 10 mm apart, the second
  turned 90 degrees; the image plane on the y focus, 13 mm in front of the x focus.
- ``cylinder_pcx`` moved until its y section is telecentric (its exit pupil at infinity): no
  diffraction image, and the same MTF either side.
- Crossed cylinders whose two sections focus together, against closed forms: the pupil on the
  reference sphere is an ellipse, so the PSF is an Airy pattern stretched and the MTF along each
  axis is that of a round pupil of that section's NA.
"""

import math
from dataclasses import replace

import numpy as np
import pytest
from scipy import special
from scipy.optimize import brentq

from raycrafter.core import cylinder_wavefront, focusing, optic_builder, wavefront
from raycrafter.core.cylinder_focus import section_summaries
from raycrafter.core.encircled_energy import compute_encircled_energy
from raycrafter.core.mtf import MTF_FREQUENCIES, compute_mtf
from raycrafter.core.polychromatic import compute_polychromatic_mtf
from raycrafter.core.prescription import LensSurface
from raycrafter.core.replacement import lenses_alone
from raycrafter.core.state import BeamField, PlacedLens
from raycrafter.core.wavefront_results import compute_psf, compute_wavefront_vs_field

WAVELENGTH_NM = 587.56
RADIUS_MM = 25.84
THICKNESS_MM = 5.0
LINE_FOCUS_Z_MM = 71.7036  # the y section's paraxial focus of ``cylinder_pcx``
# Zemax's RMS wavefront (centroid) at 0, 0.25, 0.5, 0.75 and 1 degree (rms_wavefront_vs_field.txt).
ZEMAX_PCX_RMS_WAVES = [64.0146, 64.0163, 64.0213, 64.0297, 64.0415]
ZEMAX_CROSSED_RMS_WAVES = [32.8397, 32.8411, 32.8454, 32.8526, 32.8626]
# Zemax's FFT MTF of ``cylinder_pcx`` on axis, tangential, at 20, 30 and 50 cycles/mm (it warns
# "Sampling too low" for the sagittal's sake; the tangential does not need it).
ZEMAX_PCX_TANGENTIAL = {20.0: 0.4975, 30.0: 0.4508, 50.0: 0.3455}


def plano_convex(z_mm: float, rotation_deg: float = 0.0, radius_mm: float = RADIUS_MM):
    """A plano-convex N-BK7 cylinder, curved side first, power in y (x when turned 90 deg)."""
    surfaces = [
        LensSurface(radius_mm, THICKNESS_MM, "N-BK7", is_cylinder=True),
        LensSurface(math.inf, 0.0, "air"),
    ]
    return PlacedLens("PCX", surfaces, 12.7, z_mm, rotation_deg=rotation_deg)


def bench(lenses, image_z_mm: float, diameter_mm: float = 10.0, angle_deg: float = 0.0):
    """The lenses alone, a collimated beam from the source plane at z = 0."""
    state = lenses_alone(list(lenses), WAVELENGTH_NM)
    state.image_z = image_z_mm
    state.fields = [
        BeamField(diameter_mm=diameter_mm, wavelength_nm=WAVELENGTH_NM, angle_deg=angle_deg)
    ]
    return state


def cylinder_pcx(angle_deg: float = 0.0):
    return bench([plano_convex(20.0)], LINE_FOCUS_Z_MM, angle_deg=angle_deg)


def cylinder_crossed_pair():
    first = plano_convex(20.0)
    return bench([first, plano_convex(first.back_z + 10.0, 90.0)], 73.4072)


# ------------------------------------------------- against Zemax: the reference sphere


@pytest.mark.parametrize(
    ("make", "zemax"),
    [(cylinder_pcx, ZEMAX_PCX_RMS_WAVES), (cylinder_crossed_pair, ZEMAX_CROSSED_RMS_WAVES)],
)
def test_the_rms_wavefront_is_zemaxs_against_the_y_sections_exit_pupil(make, zemax):
    """Zemax's reference: a sphere centred on the chief ray's image, its radius the y-z
    section's exit pupil distance (83.33 mm here; the x section's pupil, the stop itself, is
    71.70 mm away). The line focus's x defocus against it is 255 waves at the rim."""
    state = make()
    assert wavefront.exit_pupil_distance_mm(state) == pytest.approx(83.3333, abs=1e-3)
    result = compute_wavefront_vs_field(state, 1.0, 5)
    assert not result.unavailable_reason
    assert result.rms_waves[0] == pytest.approx(zemax, rel=2e-5)


# ------------------------------------------------------- the line focus of one cylinder


def _snell_y_section_phase_waves(pupil_y_mm: np.ndarray, radius_mm: float):
    """The phase (waves) of rays parallel to the axis at ``pupil_y_mm`` through the y-z section
    of ``cylinder_pcx`` by Snell's law, to the sphere of ``radius_mm`` centred on the line focus,
    and the cosine along y of the line from there to its centre. Independent of RayCrafter's
    and Optiland's tracing."""
    index = float(optic_builder.glass("N-BK7").n(WAVELENGTH_NM / 1000.0)[0])
    front_z, centre_z = 20.0, 20.0 + RADIUS_MM
    phases, cosines = [], []
    for height in pupil_y_mm:
        z = centre_z - math.sqrt(RADIUS_MM**2 - height**2)
        normal = np.array([z - centre_z, height]) / RADIUS_MM  # (z, y), facing the light
        incoming = np.array([1.0, 0.0])
        cosine_in = -incoming @ normal
        ratio = 1.0 / index
        inside = (
            ratio * incoming
            + (ratio * cosine_in - math.sqrt(1.0 - ratio**2 * (1.0 - cosine_in**2))) * normal
        )
        path = z + index * (front_z + THICKNESS_MM - z) / inside[0]
        back = np.array(
            [front_z + THICKNESS_MM, height + (front_z + THICKNESS_MM - z) * inside[1] / inside[0]]
        )
        sine_out = index * inside[1]
        out = np.array([math.sqrt(1.0 - sine_out**2), sine_out])
        offset = back - np.array([LINE_FOCUS_Z_MM, 0.0])
        along = offset @ out
        to_sphere = -along - math.sqrt(along**2 - offset @ offset + radius_mm**2)
        crossing = back + to_sphere * out
        phases.append((path + to_sphere) / (WAVELENGTH_NM * 1e-6))
        cosines.append(-crossing[1] / radius_mm)
    return np.array(phases), np.array(cosines)


def _independent_tangential_mtf(frequencies: np.ndarray) -> np.ndarray:
    """The tangential MTF of ``cylinder_pcx`` from ``_snell_y_section_phase_waves``: the pupil
    laid out in the cosine m along y (its amplitude over sqrt(dm/dy), its width along x that of
    the round beam at that height), laid on itself shifted along m. The x section's defocus
    cancels in a shift along m, so it is left out."""
    radius_mm = wavefront.exit_pupil_distance_mm(cylinder_pcx())
    heights = np.linspace(-5.0, 5.0, 2001)
    phases, cosines = _snell_y_section_phase_waves(heights, radius_mm)
    spread = np.abs(np.gradient(cosines, heights))  # dm/dy
    order = np.argsort(cosines)
    cosines, heights, phases, spread = (
        values[order] for values in (cosines, heights, phases, spread)
    )
    along_m = np.linspace(cosines.min(), cosines.max(), 4001)
    height = np.interp(along_m, cosines, heights)
    phase = np.interp(along_m, cosines, phases)
    amplitude = 1.0 / np.sqrt(np.interp(along_m, cosines, spread))
    width = 2.0 * np.sqrt(np.maximum(25.0 - height**2, 0.0))
    pupil = amplitude * np.exp(2j * np.pi * phase)
    step = along_m[1] - along_m[0]

    def transfer(shift: int) -> complex:
        count = along_m.size - shift
        overlap = np.minimum(width[shift:], width[:count])
        return np.sum(overlap * pupil[shift:] * np.conj(pupil[:count]))

    shifts = np.rint(frequencies * WAVELENGTH_NM * 1e-6 / step).astype(int)
    return np.array([abs(transfer(shift) / transfer(0)) for shift in shifts])


def test_a_line_focus_is_an_image_whose_tangential_mtf_is_its_y_sections():
    """At the line focus the tangential MTF is that of the y section alone (2.37 waves of
    spherical aberration at the rim), as an independent trace by Snell's law gives it, and as
    Zemax gives it; the sagittal is near 0 at the first step and stops there."""
    state = cylinder_pcx()
    (wave,) = wavefront.trace_wavefronts(state, [state.fields[0]], 33)
    assert wave.has_image and wave.laid_on_sphere

    result = compute_mtf(state)
    assert not result.unavailable_reason
    lit = (result.frequency > 0.0) & (result.frequency < 0.9 * result.frequency[-1])
    expected = _independent_tangential_mtf(result.frequency[lit])
    assert np.max(np.abs(result.tangential[lit] - expected)) < 0.005
    for frequency, zemax in ZEMAX_PCX_TANGENTIAL.items():
        assert np.interp(frequency, result.frequency, result.tangential) == pytest.approx(
            zemax, abs=0.01
        )

    # Across the line: the line's own transform, 2 J1(u) / u with u = 2 pi f 5 mm, is under
    # 0.002 at the first usual step; beyond it the product's phase is not resolved.
    step = result.frequency[-1] / (MTF_FREQUENCIES - 1)
    assert np.interp(step, result.frequency, result.sagittal) < 0.01
    assert np.isnan(result.sagittal[result.frequency > 1.001 * step]).all()
    assert result.notes == [result.notes[0]] and result.notes[0].startswith("Sagittal MTF")


def test_a_line_focus_has_no_psf_but_a_geometric_encircled_energy():
    """Its wavefront changes by 8 waves from ray to ray even at 129 rays across: the PSF and
    Strehl ratio are refused as far below the limit (Zemax's Huygens Strehl ratio: 0.005)."""
    state = cylinder_pcx()
    assert compute_psf(state).unavailable_reason == wavefront.TOO_ABERRATED_PSF_REASON
    energy = compute_encircled_energy(state)
    assert not energy.unavailable_reason and energy.diffraction.size == 0
    assert energy.geometric[-1] == pytest.approx(1.0)


def test_the_colour_mtf_passes_the_notes_on():
    result = compute_polychromatic_mtf(cylinder_pcx())
    assert not result.unavailable_reason
    assert any(note.startswith("Sagittal MTF") for note in result.notes)


# ------------------------------------- a line focus with its exit pupil at infinity (telecentric)

TELECENTRIC_Z_MM = 50.0  # the lens's front focus on the source plane, which is the stop


def pcx_on_its_line_focus(lens_z_mm: float):
    """``cylinder_pcx`` with the lens at ``lens_z_mm`` and the image plane on its line focus."""
    lens = plano_convex(lens_z_mm)
    state = bench([lens], 300.0)
    state.image_z = lens.back_z + section_summaries(state).y.back_focal_length
    return state


@pytest.mark.parametrize("lens_z_mm", [49.9, TELECENTRIC_Z_MM, 50.1])
def test_a_line_focus_with_its_exit_pupil_at_infinity_has_no_diffraction_image(lens_z_mm):
    """With the stop at the cylinder's front focus, the y section is telecentric: its exit
    pupil, so the reference sphere's radius, is infinite (or, beside it, 25 m away). The x
    section's light reaches the image parallel; the sum over the pupil would focus it to a
    diffraction-limited line many times narrower than the beam (Fresnel number about 0 or
    1.7). So the PSF, MTF and Strehl ratio are refused, and the encircled energy is geometric
    alone. The RMS wavefront is still given."""
    state = pcx_on_its_line_focus(lens_z_mm)
    (wave,) = wavefront.trace_wavefronts(state, [state.fields[0]], 33)
    assert wave.fresnel_number < cylinder_wavefront.MIN_FRESNEL_NUMBER
    if lens_z_mm == TELECENTRIC_Z_MM:  # no sphere: laid out in the rays' directions
        assert wavefront.exit_pupil_distance_mm(state) is None
        assert not wave.laid_on_sphere

    reason = cylinder_wavefront.NOT_FOCUSED_REASON
    assert compute_mtf(state).unavailable_reason == reason
    assert compute_polychromatic_mtf(state).unavailable_reason == reason
    psf = compute_psf(state)
    assert psf.unavailable_reason == reason and 0.4 < psf.rms_wavefront_waves < 0.6
    energy = compute_encircled_energy(state)
    assert not energy.unavailable_reason
    assert energy.diffraction.size == 0 and energy.limit.size == 0
    assert energy.geometric[-1] == pytest.approx(1.0)
    sweep = compute_wavefront_vs_field(state, 1.0, 3)
    assert np.isfinite(sweep.rms_waves).all() and np.isnan(sweep.strehl).all()
    assert any("No diffraction image" in note for note in sweep.notes)


def test_the_mtf_is_the_same_either_side_of_the_telecentric_point():
    """1 mm either side the exit pupil is 2.5 m in front or behind: the Fresnel number (17) is
    large enough, and the two give the same MTF (their y sections are mirror images in
    the pupil's place)."""
    before, after = (pcx_on_its_line_focus(TELECENTRIC_Z_MM + step) for step in (-1.0, 1.0))
    waves = [wavefront.trace_wavefronts(s, [s.fields[0]], 33)[0] for s in (before, after)]
    assert all(wave.laid_on_sphere for wave in waves)
    assert waves[0].fresnel_number == pytest.approx(waves[1].fresnel_number, rel=1e-3)
    assert waves[0].fresnel_number > cylinder_wavefront.MIN_FRESNEL_NUMBER
    first, second = compute_mtf(before), compute_mtf(after)
    assert not first.unavailable_reason and not second.unavailable_reason
    lit = first.frequency < 0.9 * first.frequency[-1]
    assert np.allclose(first.tangential[lit], second.tangential[lit], atol=0.01)
    assert np.interp(50.0, first.frequency, first.tangential) > 0.25  # a curve, not noise


@pytest.mark.parametrize("lens_z_mm", [48.0, 49.0, 49.4, 50.6])
def test_the_tangential_mtf_holds_where_the_pupil_is_narrow(lens_z_mm):
    """Near the telecentric place the pupil seen from the image is 40 to 100 times narrower in
    x than in y: the grid is made finer across it (``mtf_pupil.FEWEST_SAMPLES_ACROSS``). The
    tangential MTF, the y section's, is the same wherever the lens is."""
    frequencies = np.array([10.0, 25.0, 50.0, 75.0])
    reference = compute_mtf(pcx_on_its_line_focus(20.0))
    result = compute_mtf(pcx_on_its_line_focus(lens_z_mm))
    expected = np.interp(frequencies, reference.frequency, reference.tangential)
    got = np.interp(frequencies, result.frequency, result.tangential)
    assert got == pytest.approx(expected, abs=0.005)


def _strehl_by_snells_law(lens_z_mm: float, image_z_mm: float, radius_mm: float) -> float:
    """The Strehl ratio of ``pcx_on_its_line_focus`` by a trace of its own: each ray stays in
    its plane x = constant through the cylinder (Snell's law there as in the y-z section), then
    runs to the reference sphere of ``radius_mm`` centred on the axis on the image plane. The
    Debye sum at the centre, each ray weighted by the square root of its patch of the sphere
    (equal light in each), over the same sum with no aberration."""
    index = float(optic_builder.glass("N-BK7").n(WAVELENGTH_NM / 1000.0)[0])

    def y_section(heights):
        centre_z = lens_z_mm + RADIUS_MM
        z = centre_z - np.sqrt(RADIUS_MM**2 - heights**2)
        normal_z, normal_y = (z - centre_z) / RADIUS_MM, heights / RADIUS_MM
        ratio = 1.0 / index
        bend = ratio * -normal_z - np.sqrt(1.0 - ratio**2 * (1.0 - normal_z**2))
        inside_z, inside_y = ratio + bend * normal_z, bend * normal_y
        length = (lens_z_mm + THICKNESS_MM - z) / inside_z
        back_y = heights + length * inside_y
        sine = index * inside_y
        # Out of the flat back: (z, y) of the point, its direction, the optical path so far.
        return back_y, np.sqrt(1.0 - sine**2), sine, z + index * length

    def to_sphere(x, heights):
        back_y, cosine, sine, path = y_section(heights)
        offset_y, offset_z = -back_y, image_z_mm - (lens_z_mm + THICKNESS_MM)
        along = offset_y * sine + offset_z * cosine
        sideways = x**2 + offset_y**2 + offset_z**2 - along**2
        distance = along - np.sign(radius_mm) * np.sqrt(radius_mm**2 - sideways)
        return path + distance, back_y + distance * sine

    grid = np.linspace(-5.0, 5.0, 801)
    x, y = np.meshgrid(grid, grid)
    lit = x**2 + y**2 <= 25.0
    path, _ = to_sphere(x[lit], y[lit])
    heights = np.linspace(-5.0, 5.0, 4001)
    _, on_sphere_y = to_sphere(0.0 * heights, heights)
    weight = np.sqrt(np.interp(y[lit], heights, np.abs(np.gradient(on_sphere_y, heights))))
    phase = 2.0 * np.pi * (path - path.mean()) / (WAVELENGTH_NM * 1e-6)
    return float(abs(np.sum(weight * np.exp(1j * phase))) ** 2 / np.sum(weight) ** 2)


@pytest.mark.parametrize("lens_z_mm", [49.0, 49.4, 50.6])
def test_the_psf_near_the_telecentric_place_has_an_independent_strehl_ratio(lens_z_mm):
    """0.0058, 0.0086 and 0.0099: the x section's defocus against the sphere (5 to 8 waves)
    with the y section's spherical aberration, whose signs differ either side."""
    state = pcx_on_its_line_focus(lens_z_mm)
    radius_mm = wavefront.exit_pupil_distance_mm(state)
    psf = compute_psf(state)
    assert not psf.unavailable_reason
    expected = _strehl_by_snells_law(lens_z_mm, state.image_z, radius_mm)
    assert psf.strehl == pytest.approx(expected, rel=0.05)


def test_the_encircled_energy_limit_near_the_telecentric_place_is_a_stretched_airy_pattern():
    """The pupil seen from the image is an ellipse of half-angles 5 mm / R (x, 1.2 mrad) and the
    lens's NA (y): the limit is the stretched Airy pattern's share within each circle. Its x
    width (0.5 mm) is far beyond the largest radius the rays resolve, so it ends near 0.5."""
    state = pcx_on_its_line_focus(49.4)
    (wave,) = wavefront.trace_wavefronts(state, [state.fields[0]], 65)
    energy = compute_encircled_energy(state)
    wavelength_mm = WAVELENGTH_NM * 1e-6
    across_x = 5.0 / abs(wavefront.exit_pupil_distance_mm(state))
    across_y = np.ptp(wave.cosine_m) / 2.0
    for radius_um in (energy.radius_um[len(energy.radius_um) // 2], energy.radius_um[-1]):
        grid = np.linspace(-radius_um, radius_um, 1201) / 1000.0
        x, y = np.meshgrid(grid, grid)
        v = 2.0 * np.pi / wavelength_mm * np.hypot(across_x * x, across_y * y)
        airy = (2.0 * special.j1(np.maximum(v, 1e-12)) / np.maximum(v, 1e-12)) ** 2
        within = np.hypot(x, y) <= radius_um / 1000.0
        total = wavelength_mm**2 / (np.pi * across_x * across_y)  # the whole pattern's
        share = airy[within].sum() * (grid[1] - grid[0]) ** 2 / total
        limit = np.interp(radius_um, energy.radius_um, energy.limit)
        assert limit == pytest.approx(share, abs=0.01)


def test_the_note_says_when_no_frequency_is_resolved():
    """At 1.7 m (lens at 48.3 mm) the sagittal MTF is resolved at 0 alone."""
    result = compute_mtf(pcx_on_its_line_focus(48.3))
    assert np.isnan(result.sagittal[1:]).all()
    assert result.notes[0].startswith("Sagittal MTF not shown:")


# --------------------------------------------- two sections focusing together: closed forms


def crossed_focused(second_z_mm: float, diameter_mm: float = 4.0):
    """A plano-convex cylinder (f 100 mm) at z = 10 mm with power in y, and one turned 90 deg
    at ``second_z_mm`` whose radius puts its x focus on the y focus; the image plane there."""
    first = plano_convex(10.0, radius_mm=51.68)

    def lenses(radius_mm: float):
        return [first, plano_convex(second_z_mm, 90.0, radius_mm)]

    def mismatch(radius_mm: float) -> float:
        both = section_summaries(bench(lenses(radius_mm), 300.0))
        return both.x.back_focal_length - both.y.back_focal_length

    chosen = lenses(brentq(mismatch, 10.0, 80.0))
    both = section_summaries(bench(chosen, 300.0))
    return bench(chosen, chosen[-1].back_z + both.y.back_focal_length, diameter_mm)


def _round_pupil_mtf(frequency: np.ndarray, numerical_aperture: float) -> np.ndarray:
    v = np.clip(frequency * WAVELENGTH_NM * 1e-6 / (2.0 * numerical_aperture), 0.0, 1.0)
    return 2.0 / np.pi * (np.arccos(v) - v * np.sqrt(1.0 - v**2))


def test_an_anamorphic_pair_has_a_stretched_airy_pattern_and_each_axis_its_own_mtf():
    """x cylinder (f ~ 50 mm) 50 mm behind the y one (f 100 mm): NA 0.039 in x, 0.020 in y."""
    state = crossed_focused(60.0)
    (wave,) = wavefront.trace_wavefronts(state, [state.fields[0]], 129)
    na_x, na_y = np.ptp(wave.cosine_l) / 2.0, np.ptp(wave.cosine_m) / 2.0
    assert na_x == pytest.approx(2.0 * na_y, rel=0.05)

    psf = compute_psf(state)
    assert psf.strehl > 0.99
    row, column = np.unravel_index(np.argmax(psf.intensity), psf.intensity.shape)
    wavelength_um = WAVELENGTH_NM / 1000.0
    for profile, offsets, numerical_aperture in (
        (psf.intensity[row, :], psf.x_um, na_x),
        (psf.intensity[:, column], psf.y_um, na_y),
    ):
        first_zero_um = 0.61 * wavelength_um / numerical_aperture
        step_um = offsets[1] - offsets[0]
        at_zero = np.interp(first_zero_um, offsets - offsets[np.argmax(profile)], profile)
        assert at_zero < 0.01, step_um  # dark at the first zero of the stretched Airy pattern
        half = np.interp(0.5 * first_zero_um, offsets - offsets[np.argmax(profile)], profile)
        assert 0.3 < half < 0.6

    mtf = compute_mtf(state)
    assert not mtf.notes
    assert np.max(np.abs(mtf.tangential - _round_pupil_mtf(mtf.frequency, na_y))) < 0.01
    assert np.max(np.abs(mtf.sagittal - _round_pupil_mtf(mtf.frequency, na_x))) < 0.01

    # The limit of the encircled energy is that of the same elliptical pupil, not the Airy curve
    # of the larger NA (which would be 32 % tighter at 50 %).
    energy = compute_encircled_energy(state)
    assert energy.radius_for_share_um(0.5, "limit") == pytest.approx(
        energy.radius_for_share_um(0.5), rel=0.02
    )


def test_crossed_cylinders_focusing_together_match_the_spherical_lens_in_y():
    """In y, the pair is the spherical lens of the first cylinder's surfaces with a plate for
    the second; with a slow beam the wavefront, Strehl ratio and tangential MTF are the same."""
    crossed = crossed_focused(10.0 + THICKNESS_MM)
    first, second = crossed.lenses
    sphere = replace(
        first, surfaces=[replace(first.surfaces[0], is_cylinder=False), first.surfaces[1]]
    )
    plate = replace(
        second,
        surfaces=[LensSurface(math.inf, THICKNESS_MM, "N-BK7"), LensSurface(math.inf, 0.0, "air")],
        rotation_deg=0.0,
    )
    spherical = bench([sphere, plate], crossed.image_z, 4.0)

    (pair_wave,) = wavefront.trace_wavefronts(crossed, [crossed.fields[0]], 129, quadrature=True)
    (sphere_wave,) = wavefront.trace_wavefronts(
        spherical, [spherical.fields[0]], 129, quadrature=True
    )
    assert pair_wave.rms_waves == pytest.approx(sphere_wave.rms_waves, abs=2e-4)
    assert compute_psf(crossed).strehl == pytest.approx(compute_psf(spherical).strehl, abs=1e-3)
    pair, round_lens = compute_mtf(crossed), compute_mtf(spherical)
    tangential = np.interp(pair.frequency, round_lens.frequency, round_lens.tangential)
    assert np.max(np.abs(pair.tangential - tangential)) < 0.002


# ------------------------------------------------------------------------ autofocus


def test_autofocus_on_the_wavefront_finds_its_smallest_rms_between_the_line_foci():
    """Zemax's Quick Focus on the wavefront: the plane of the smallest RMS against the
    y section's exit pupil sphere, which moves with the plane (here 8.8 mm behind the y focus,
    4.5 mm in front of the x focus)."""
    state = cylinder_crossed_pair()
    best_z = focusing.focus_z(state, focusing.FOCUS_ON_WAVEFRONT)
    assert 73.4072 < best_z < 73.4072 + 13.3

    def rms_at(z_mm: float) -> float:
        (wave,) = wavefront.trace_wavefronts(
            replace(state, image_z=z_mm), [state.fields[0]], 33, quadrature=True
        )
        return wave.rms_waves

    at_best = rms_at(best_z)
    assert at_best < rms_at(best_z - 0.2) and at_best < rms_at(best_z + 0.2)
