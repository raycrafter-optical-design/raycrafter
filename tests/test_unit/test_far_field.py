"""The PSF and Strehl ratio of light that leaves the design parallel, as an angle (#596): checked
against closed forms, the same design with an ideal lens behind it, the field sweep and Zemax."""

import math
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from scipy import integrate, optimize, special

from raycrafter.api import Bench
from raycrafter.control.tools import DesignTools
from raycrafter.core import OpticalModel, examples, far_field, wavefront
from raycrafter.core.aberrated_lens import from_waves
from raycrafter.core.media import set_gap_medium
from raycrafter.core.placement import make_paraxial_lens
from raycrafter.core.plot_geometry import psf_text
from raycrafter.core.prescription import LensSurface
from raycrafter.core.replacement import lenses_alone
from raycrafter.core.state import BeamField, BeamProfile, OpticalState, PlacedLens
from raycrafter.core.wavefront_results import compute_psf, compute_wavefront_vs_field
from raycrafter.report.wavefront_figures import draw_psf

DATA = Path(__file__).parents[1] / "data"
WAVELENGTH_NM = 632.8
WAVELENGTH_MM = WAVELENGTH_NM * 1e-6
FIRST_MM, SECOND_MM = 50.0, 100.0  # focal lengths of the ideal expander
BEAM_IN_MM, BEAM_OUT_MM = 4.0, 8.0
AIRY_FWHM = 1.02899  # of an evenly lit circle, in wavelength over diameter


def ideal_expander(gap_error_mm: float = 0.0, aberrations=None, angle_deg: float = 0.0):
    """Two ideal lenses that double a 4 mm beam; the beam is defined on the first of them."""
    first = make_paraxial_lens(FIRST_MM, 10.0, diameter_mm=BEAM_IN_MM, aberrations=aberrations)
    second = make_paraxial_lens(
        SECOND_MM, 10.0 + FIRST_MM + SECOND_MM + gap_error_mm, diameter_mm=50.0
    )
    return OpticalState(
        elements=[first, second],
        fields=[
            BeamField(diameter_mm=BEAM_IN_MM, wavelength_nm=WAVELENGTH_NM, angle_deg=angle_deg)
        ],
        source_z=10.0,
        image_z=second.z + 300.0,
        source_gap_locked=False,
    )


def with_ideal_lens(state: OpticalState, focal_length_mm: float) -> OpticalState:
    """The design with an ideal lens on its image plane, and the image plane in its focus."""
    lens = make_paraxial_lens(focal_length_mm, state.image_z, diameter_mm=80.0)
    return replace(state, elements=[*state.elements, lens], image_z=state.image_z + focal_length_mm)


def telescope_without_its_eye() -> OpticalState:
    state = examples.keplerian_telescope()
    state.elements = state.elements[:-1]
    state.image_z = state.last_back_z() + 200.0
    return state


# ------------------------------------------------------------------------- closed forms


def test_an_evenly_lit_circle_gives_the_airy_pattern():
    result = compute_psf(ideal_expander())
    far = result.far_field
    assert not result.unavailable_reason and far is not None
    assert result.strehl == pytest.approx(1.0, abs=1e-6)
    assert result.rms_wavefront_waves == pytest.approx(0.0, abs=1e-5)
    per_diameter_urad = 1e6 * WAVELENGTH_MM / BEAM_OUT_MM
    assert far.airy_radius_urad == pytest.approx(1.22 * per_diameter_urad, rel=1e-4)
    assert far.fwhm_x_urad == pytest.approx(AIRY_FWHM * per_diameter_urad, rel=3e-3)
    assert far.fwhm_y_urad == pytest.approx(far.fwhm_x_urad, rel=1e-6)
    x, y = np.meshgrid(far.x_urad, far.y_urad)
    argument = np.pi * np.hypot(x, y) / per_diameter_urad
    airy = (2.0 * special.j1(argument) / argument) ** 2
    assert np.abs(result.intensity - airy).max() < 0.005


def test_a_gaussian_beam_spreads_as_its_own_transform():
    """The beam is launched out to its 1/e^2 radius, so its far field is the Hankel transform of a
    Gaussian cut there; worked out here on its own."""
    state = ideal_expander()
    state.beam_profile = BeamProfile.GAUSSIAN
    result = compute_psf(state)
    far = result.far_field

    def intensity(angle_urad: float) -> float:
        wave_number = np.pi * BEAM_OUT_MM / WAVELENGTH_MM * angle_urad * 1e-6
        amplitude = integrate.quad(
            lambda r: math.exp(-(r**2)) * special.j0(wave_number * r) * r, 0.0, 1.0
        )[0]
        return (amplitude / (0.5 * (1.0 - math.exp(-1.0)))) ** 2

    half_width = optimize.brentq(lambda angle: intensity(angle) - 0.5, 1.0, 100.0)
    assert result.strehl == pytest.approx(1.0, abs=1e-6)
    assert far.fwhm_y_urad == pytest.approx(2.0 * half_width, rel=3e-3)
    middle = result.intensity[len(far.y_urad) // 2]
    expected = [intensity(math.hypot(x, far.y_urad[len(far.y_urad) // 2])) for x in far.x_urad]
    assert np.abs(middle - expected).max() < 0.004
    assert "Equivalent Airy angle" in psf_text(result)


@pytest.mark.parametrize("gap_error_mm", [0.3, -0.5])
def test_a_known_divergence_stays_in_and_refocusing_takes_it_out(gap_error_mm):
    """W waves of defocus at the rim give a Strehl ratio of (sin(pi W) / (pi W))^2, W being the
    vergence times half the beam's radius squared, both where the pupil's image is sharp."""
    result = compute_psf(ideal_expander(gap_error_mm))
    far = result.far_field
    vergence_per_mm = 1.0 / SECOND_MM - 1.0 / (SECOND_MM + gap_error_mm)
    radius_mm = 0.5 * BEAM_IN_MM * (SECOND_MM + gap_error_mm) / FIRST_MM
    # On to the first lens's image: the light has narrowed, and its vergence grown.
    onwards_mm = 1.0 / (1.0 / SECOND_MM - 1.0 / (FIRST_MM + SECOND_MM + gap_error_mm))
    shrink = 1.0 - onwards_mm * vergence_per_mm
    radius_mm, vergence_per_mm = radius_mm * shrink, vergence_per_mm / shrink
    waves = 0.5 * vergence_per_mm * radius_mm**2 / WAVELENGTH_MM
    assert result.strehl == pytest.approx(float(np.sinc(waves)) ** 2, abs=5e-4)
    assert result.rms_wavefront_waves == pytest.approx(abs(waves) / math.sqrt(12.0), rel=1e-3)
    assert far.strehl_refocused == pytest.approx(1.0, abs=1e-3)
    assert far.vergence_x_dioptres == pytest.approx(1000.0 * vergence_per_mm, rel=1e-3)
    assert far.vergence_y_dioptres == far.vergence_x_dioptres
    assert far.differs_refocused(result.strehl)
    assert "refocused)" in psf_text(result)
    assert any("if refocused" in note for note in result.notes)


def test_a_known_coma_gives_its_strehl_ratio():
    """W131 of 0.5 waves at the first lens: the peak of the transform of exp(2 pi i W r^3 cos t)
    over the disc, found here by a sum over polar Gauss points."""
    waves, angle_deg = 0.5, 2.0
    coma = from_waves({"W131": waves}, angle_deg, WAVELENGTH_NM)
    result = compute_psf(ideal_expander(aberrations=coma, angle_deg=angle_deg))
    nodes, weights = np.polynomial.legendre.leggauss(40)
    radius = np.sqrt(0.5 * (nodes + 1.0))
    turn = 2.0 * np.pi * np.arange(80) / 80
    r, t = np.meshgrid(radius, turn)

    def dark(tilt_waves: float) -> float:
        phase = 2.0 * np.pi * (waves * r**3 - tilt_waves * r) * np.cos(t)
        return -(abs((np.exp(1j * phase) @ (0.5 * weights)).mean()) ** 2)

    expected = -optimize.minimize_scalar(dark, bounds=(0.0, 1.0), method="bounded").fun
    assert 0.6 < expected < 0.9
    assert result.strehl == pytest.approx(expected, abs=0.003)
    assert not result.far_field.differs_refocused(result.strehl)


@pytest.mark.parametrize("waves", [1.0, 2.0, 3.0])
def test_refocused_is_the_brightest_focus_not_the_smallest_rms_error(waves):
    """W040 of spherical aberration: on the axis the PSF is the square of the integral of
    exp(2 pi i (W040 r^4 + W020 r^2)) over the disc, here at its largest over all W020. From 2.3
    waves that is not at W020 = -W040, where the RMS error is smallest (0.12 of 0.26 at 3)."""
    aberrations = from_waves({"W040": waves}, 1.0, WAVELENGTH_NM)
    result = compute_psf(ideal_expander(aberrations=aberrations))
    nodes, weights = np.polynomial.legendre.leggauss(200)
    square = 0.5 * (nodes + 1.0)  # r^2, over which the disc's area is even

    def peak(defocus_waves: float) -> float:
        phase = 2.0 * np.pi * (waves * square**2 + defocus_waves * square)
        return float(abs(np.exp(1j * phase) @ (0.5 * weights)) ** 2)

    brightest = max(peak(-waves + each) for each in np.linspace(-3.0, 3.0, 1201))
    far = result.far_field
    assert far.strehl_refocused == pytest.approx(brightest, abs=0.002)
    if waves == 3.0:
        assert brightest > 2.0 * peak(-waves)
        # Of its two equal foci, the one nearer the light as it is (whose W020 is 0).
        rim_waves = 0.5e-3 * far.vergence_x_dioptres * (0.5 * BEAM_OUT_MM) ** 2 / WAVELENGTH_MM
        assert abs(rim_waves) == pytest.approx(waves - 1.0, abs=0.1)


def test_light_broken_into_rings_has_no_width():
    """The width of the brightest lobe says nothing of light spread over many."""
    result = compute_psf(ideal_expander(1.0))
    assert result.strehl < far_field.SMALLEST_STREHL_WITH_WIDTH
    assert math.isnan(result.far_field.fwhm_x_urad)
    assert "FWHM" not in psf_text(result) and "nan" not in psf_text(result)


def test_light_that_ends_in_water_has_the_angles_it_would_have_in_air():
    """Snell: through a flat window its sines grow by the index, to those of the wave in air."""
    state = ideal_expander(0.3)
    in_air = compute_psf(state)
    set_gap_medium(state, 1, "water")
    in_water = compute_psf(state)
    assert in_water.strehl == pytest.approx(in_air.strehl, abs=0.02)
    assert in_water.far_field.airy_radius_urad == pytest.approx(
        in_air.far_field.airy_radius_urad, rel=0.005
    )
    assert in_water.far_field.vergence_x_dioptres == pytest.approx(
        in_air.far_field.vergence_x_dioptres, rel=0.02
    )
    sweep = compute_wavefront_vs_field(state, 0.5, 2)
    assert sweep.strehl[0][0] == pytest.approx(in_water.strehl, abs=1e-4)


def test_light_that_is_not_quite_parallel_is_told_of_the_limit():
    """Past 1 mrad RMS the PSF is one on the image plane again, here far from any focus."""
    just_parallel, past_it = compute_psf(ideal_expander(3.0)), compute_psf(ideal_expander(4.0))
    assert just_parallel.far_field is not None and past_it.far_field is None
    assert "to 1 mrad RMS, has a PSF as an angle" in past_it.unavailable_reason


# --------------------------------------------------- the same design focused, and the sweep


@pytest.mark.parametrize(
    ("make", "field_index"),
    [
        (examples.galilean_beam_expander, 0),
        (telescope_without_its_eye, 0),
        (examples.scan_relay, 0),
        (examples.scan_relay, 2),
    ],
)
def test_an_ideal_lens_behind_the_design_shows_the_same(make, field_index):
    """The relay's third field is a scanned beam, which meets that lens at an angle."""
    state = make()
    state.selected_field_index = field_index
    focal_length_mm = 200.0
    parallel = compute_psf(state, focal_length_mm=focal_length_mm)
    focused = compute_psf(with_ideal_lens(state, focal_length_mm))
    assert parallel.far_field is not None and focused.far_field is None
    assert parallel.strehl == pytest.approx(focused.strehl, abs=0.002)
    assert parallel.airy_radius_um == pytest.approx(focused.airy_radius_um, rel=0.01)


@pytest.mark.parametrize(
    "make", [examples.galilean_beam_expander, telescope_without_its_eye, examples.scan_relay]
)
def test_the_strehl_ratio_is_the_field_sweeps(make):
    state = make()
    sweep = compute_wavefront_vs_field(state, points=3)
    assert sweep.collimated
    result = compute_psf(state)
    assert result.strehl == pytest.approx(sweep.strehl[0][0], abs=1e-4)
    assert result.rms_wavefront_waves == pytest.approx(sweep.rms_waves[0][0], rel=1e-3)


def cylindrical_expander(gap_error_mm: float = 0.0, times: float = 2.0) -> OpticalState:
    """N-BK7 cylinders that widen a 4 mm beam in y alone."""
    index = 1.51509  # N-BK7 at 632.8 nm
    first_radius, thickness = 25.84, 5.0
    first = PlacedLens(
        "F",
        [
            LensSurface(first_radius, thickness, "N-BK7", is_cylinder=True),
            LensSurface(math.inf, 0.0, "air"),
        ],
        12.7,
        10.0,
    )
    second = PlacedLens(
        "S",
        [
            LensSurface(math.inf, thickness, "N-BK7"),
            LensSurface(-times * first_radius, 0.0, "air", is_cylinder=True),
        ],
        25.0,
        0.0,
    )
    focal_mm = first_radius / (index - 1.0)
    second.z = first.back_z + (1.0 + times) * focal_mm - 2.0 * thickness / index + gap_error_mm
    state = lenses_alone([first, second], WAVELENGTH_NM)
    state.image_z = second.back_z + 200.0
    state.fields = [BeamField(diameter_mm=BEAM_IN_MM, wavelength_nm=WAVELENGTH_NM)]
    return state


def test_a_cylindrical_expander_is_narrow_only_where_it_widened_the_beam():
    """The beam doubled in y alone is an evenly lit ellipse, whose far field is an Airy pattern
    stretched in x: so is the dashed ring."""
    state = cylindrical_expander()
    result = compute_psf(state)
    far = result.far_field
    assert not result.unavailable_reason
    assert result.strehl > 0.95  # what spherical aberration leaves
    assert far.fwhm_x_urad == pytest.approx(AIRY_FWHM * 1e6 * WAVELENGTH_MM / 4.0, rel=0.01)
    assert far.fwhm_y_urad == pytest.approx(AIRY_FWHM * 1e6 * WAVELENGTH_MM / 8.0, rel=0.03)
    ring = far_field.picture_scale(result).airy_half_widths
    assert ring[0] == pytest.approx(1.22 * 1e6 * WAVELENGTH_MM / 4.0, rel=0.01)
    assert ring[1] == pytest.approx(1.22 * 1e6 * WAVELENGTH_MM / 8.0, rel=0.03)
    assert ring[1] == pytest.approx(far.airy_radius_urad)
    (drawn,) = draw_psf(result).axes[0].lines
    assert np.ptp(drawn.get_xdata()) == pytest.approx(2.0 * ring[0], rel=1e-3)
    assert np.ptp(drawn.get_ydata()) == pytest.approx(2.0 * ring[1], rel=1e-3)
    text = psf_text(result)
    assert text.count("(x)") == 2 and "\u2033" not in text
    assert not wavefront.psf_unavailable_reason(state)
    sweep = compute_wavefront_vs_field(state, 0.5, 2)
    assert sweep.strehl[0][0] == pytest.approx(result.strehl, abs=1e-4)


def test_the_picture_of_a_very_elliptical_beam_reaches_past_its_wide_ring():
    """Widened five times in y: five Airy radii of y alone would cut the pattern off in x."""
    far = compute_psf(cylindrical_expander(times=5.0)).far_field
    assert far.airy_half_widths_urad[0] > 4.5 * far.airy_half_widths_urad[1]
    assert far.x_urad[-1] > 4.0 * far.airy_half_widths_urad[0]
    assert math.isfinite(far.fwhm_x_urad) and math.isfinite(far.fwhm_y_urad)


def test_divergence_in_one_direction_alone_is_taken_out_there():
    """A cylinder out of place: a focus moved for x and y together would leave most of it."""
    good, off = compute_psf(cylindrical_expander()), compute_psf(cylindrical_expander(0.8))
    far = off.far_field
    assert off.strehl < 0.6
    assert far.strehl_refocused == pytest.approx(good.far_field.strehl_refocused, abs=0.005)
    assert abs(far.vergence_x_dioptres) < 0.01 * far.vergence_y_dioptres
    second_focal_mm = 2.0 * 25.84 / 0.51509
    # Beyond what already makes the best of the lenses' own spherical aberration.
    added = far.vergence_y_dioptres - good.far_field.vergence_y_dioptres
    assert added == pytest.approx(1000.0 * 0.8 / second_focal_mm**2, rel=0.05)
    assert "along x and y apart: along x the light" in far_field.refocused_note(far)


# ------------------------------------------------------------------------------- Zemax


# Every fourth pixel from the middle of Zemax's Huygens PSF of evaluation's
# ``keplerian_telescope_no_eye`` on the axis (``Zemax_reference_output/as_exported``: "Afocal Image
# Space", 256 pixels over 2.510 mrad), as shares of a perfect peak.
ZEMAX_PIXEL_URAD = 2510.0 / 256
ZEMAX_ROW = [0.20867, 0.12056, 0.00817, 0.02324, 0.06099, 0.03525, 0.01988, 0.03803]
ZEMAX_ROW += [0.03369, 0.01094, 0.00436, 0.00647, 0.00364, 0.0005, 0.00006, 0.00064]


def test_the_far_field_is_what_zemax_gives_in_afocal_image_space():
    """Its light leaves with 0.27 waves RMS, part of it a slight divergence, which Zemax leaves in:
    0.209, against 0.54 with it taken out."""
    bench = Bench(empty=True)
    bench.load_project(DATA / "keplerian_telescope_no_eye.raycrafter")
    # A perfect lens of 1 m shows 1 µrad as 1 µm: Zemax's pixels in µm.
    result = bench.psf(0, pixel_um=ZEMAX_PIXEL_URAD, focal_length_mm=1000.0)
    middle = result.intensity.shape[0] // 2
    row = result.intensity[middle, middle::4]
    column = result.intensity[middle::4, middle]
    assert row == pytest.approx(ZEMAX_ROW, abs=0.002)
    assert column == pytest.approx(ZEMAX_ROW, abs=0.002)
    assert result.strehl_on_grid == pytest.approx(ZEMAX_ROW[0], abs=0.002)
    assert result.far_field.strehl_refocused > 0.5


# --------------------------------------------------------------- what is shown, and refused


def test_sizes_behind_a_perfect_lens_only_on_request():
    state = examples.galilean_beam_expander()
    plain = compute_psf(state)
    assert not plain.x_um.size and math.isnan(plain.airy_radius_um)
    sized = compute_psf(state, focal_length_mm=250.0)
    assert sized.x_um == pytest.approx(sized.far_field.x_urad * 0.25)
    assert sized.airy_radius_um == pytest.approx(sized.far_field.airy_radius_urad * 0.25)
    assert sized.strehl == plain.strehl
    # Zemax's grid needs a size: without a focal length it is left aside.
    assert math.isnan(compute_psf(state, pixel_um=2.0).strehl_on_grid)
    for wrong in (0.0, -10.0, math.nan):
        with pytest.raises(ValueError, match="positive"):
            compute_psf(state, focal_length_mm=wrong)


def test_a_design_with_an_image_takes_no_focal_length_and_has_no_angle():
    bench = Bench()
    bench.autofocus()
    assert bench.psf().far_field is None
    with pytest.raises(ValueError, match="image plane of its own"):
        bench.psf(focal_length_mm=100.0)


def test_light_far_from_parallel_says_why_there_is_no_picture():
    """An off-axis field of a Galilean telescope, 3 waves RMS even when refocused."""
    state = examples.galilean_telescope()
    state.elements = state.elements[:-1]
    state.image_z = state.last_back_z() + 200.0
    state.selected_field_index = 1
    result = compute_psf(state)
    assert result.unavailable_reason == far_field.TOO_FAR_FROM_PARALLEL_REASON
    assert not result.intensity.size and math.isnan(result.strehl)
    assert result.rms_wavefront_waves > 1.0
    assert psf_text(result) == result.unavailable_reason
    draw_psf(result)


def test_a_wide_beam_that_only_diverges_too_much_is_told_so():
    """40 mm of light that spreads by just under the 1 mrad that still counts as parallel: 20
    waves of defocus, too steep for 129 rays across."""
    state = ideal_expander(0.65)
    state.elements[0] = make_paraxial_lens(FIRST_MM, 10.0)
    state.fields[0].diameter_mm = 20.0
    result = compute_psf(state)
    assert result.unavailable_reason.startswith(far_field.TOO_FAR_FROM_PARALLEL_REASON)
    assert "if refocused" in result.unavailable_reason
    assert result.far_field.strehl_refocused > 0.9


def test_a_wide_far_field_is_in_milliradians():
    state = examples.galilean_beam_expander()
    assert far_field.picture_scale(compute_psf(state)).x_label == "x angle (µrad)"
    state.fields[0].diameter_mm = 0.3
    result = compute_psf(state)
    scale = far_field.picture_scale(result)
    assert scale.x_label == "x angle (mrad)"
    assert scale.airy_half_widths[0] == pytest.approx(result.far_field.airy_radius_urad / 1000.0)
    assert "mrad" in psf_text(result)
    axes = draw_psf(result).axes[0]
    assert axes.get_xlabel() == "x angle (mrad)"


def test_the_agent_tool_gives_the_angles():
    model = OpticalModel(empty=True)
    model.state = examples.galilean_beam_expander()
    tools = DesignTools(model)
    numbers = tools.get_psf()
    assert numbers["note"] == "" and numbers["airy_radius_um"] is None
    assert numbers["far_field"]["airy_radius_urad"] == pytest.approx(
        84.7, abs=0.1
    )  # Gaussian; 77.1 evenly lit
    assert numbers["far_field"]["strehl_refocused"] >= numbers["strehl"]
    assert far_field.FAR_FIELD_NOTE in numbers["notes"]
    assert tools.get_psf(focal_length_mm=100.0)["airy_radius_um"] == pytest.approx(8.47, abs=0.01)
