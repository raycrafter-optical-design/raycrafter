"""The spot of two-photon excitation (#595), against published fits, closed forms and direct sums."""

from pathlib import Path

import numpy as np
import pytest
from scipy.special import jv

from raycrafter.api import Bench
from raycrafter.control.tools import DesignTools
from raycrafter.core import focusing, two_photon, two_photon_light
from raycrafter.core.examples import EXAMPLES
from raycrafter.core.model import OpticalModel
from raycrafter.core.placement import make_paraxial_lens
from raycrafter.core.polarisation import set_source
from raycrafter.core.project_file import load_project
from raycrafter.core.state import BeamField, BeamProfile, OpticalState
from raycrafter.core.two_photon import (
    TwoPhotonSpot,
    compute_two_photon_scan,
    compute_two_photon_spot,
    fill_text,
    light_text,
    missing_text,
)
from raycrafter.core.wavefront_results import compute_psf
from raycrafter.core.windows import is_window
from raycrafter.lenscatalog import thorlabs
from raycrafter.lenscatalog.vendors import load_catalog

WAVELENGTH_NM = 920.0
WATER = 1.33
GAUSS_FWHM = 2.0 * np.sqrt(np.log(2.0))  # full width at half maximum over the 1/e radius
COUSA_BENCH = Path(__file__).parents[1] / "data" / "cousa_with_achromat_scan_engine.raycrafter"


def ideal_bench(focal_length_mm: float, diameter_mm: float, **settings) -> OpticalState:
    """A beam into an ideal lens, the image plane at its focus."""
    beam = BeamField(diameter_mm=diameter_mm, wavelength_nm=WAVELENGTH_NM)
    return OpticalState(
        elements=[make_paraxial_lens(focal_length_mm, z=20.0)],
        fields=[beam],
        image_z=20.0 + focal_length_mm,
        source_z=10.0,
        **settings,
    )


def objective_light(numerical_aperture: float, polarisation=("unpolarised",)):
    """The light of an evenly filled water immersion objective that obeys the sine condition."""
    state = ideal_bench(10.0, 5.0)
    set_source(state, *polarisation)
    return two_photon_light.evenly_filled_light(state, state.fields[0], numerical_aperture, WATER)


def widths_um(light) -> np.ndarray:
    return 1000.0 * two_photon._widths_mm(light, *two_photon._brightest_point(light))


def published_widths_um(numerical_aperture: float) -> tuple[float, float]:
    """Zipfel, Williams and Webb 2003 (Nat. Biotechnol. 21, 1369): full widths at half maximum of
    the squared intensity across and along the light, from their 1/e radii."""
    wavelength = 1e-3 * WAVELENGTH_NM / np.sqrt(2.0)
    if numerical_aperture <= 0.7:
        across = 0.320 * wavelength / numerical_aperture
    else:
        across = 0.325 * wavelength / numerical_aperture**0.91
    along = 0.532 * wavelength / (WATER - np.sqrt(WATER**2 - numerical_aperture**2))
    return GAUSS_FWHM * across, GAUSS_FWHM * along


def richards_wolf_widths_um(numerical_aperture: float, linear: bool) -> list[float]:
    """The widths in x, y and z of an evenly filled objective in water, from the integrals I0, I1
    and I2 of Richards and Wolf (1959), for light polarised along x or unpolarised."""
    wavelength_um = 1e-3 * WAVELENGTH_NM
    wave_number = 2.0 * np.pi * WATER / wavelength_um
    edge = np.arcsin(numerical_aperture / WATER)
    nodes, weights = np.polynomial.legendre.leggauss(200)
    angle = 0.5 * edge * (nodes + 1.0)
    sine, cosine = np.sin(angle), np.cos(angle)

    def intensity(across_um, along_um, azimuth):
        waves = weights * np.sqrt(cosine) * sine
        waves = waves * np.exp(1j * wave_number * np.outer(along_um, cosine))
        order_0, order_1, order_2 = (
            np.sum(waves * jv(order, wave_number * np.outer(across_um, sine)) * share, axis=1)
            for order, share in ((0, 1.0 + cosine), (1, sine), (2, 1.0 - cosine))
        )
        mean = abs(order_0) ** 2 + 2.0 * abs(order_1) ** 2 + abs(order_2) ** 2
        if not linear:
            return mean
        cross = 2.0 * abs(order_1) ** 2 + 2.0 * np.real(np.conj(order_0) * order_2)
        return mean + np.cos(2.0 * azimuth) * cross

    across = np.linspace(0.0, 0.5, 1501) * wavelength_um / numerical_aperture
    along = np.linspace(0.0, 2.0, 1501) * wavelength_um / numerical_aperture**2
    lines = (
        (across, intensity(across, np.zeros(1), 0.0)),
        (across, intensity(across, np.zeros(1), 0.5 * np.pi)),
        (along, intensity(np.zeros(1), along, 0.0)),
    )
    # The squares fall all the way along these lines, so where they are a half can be looked up
    return [
        2.0 * float(np.interp(0.5, (values[::-1] / values[0]) ** 2, offsets[::-1]))
        for offsets, values in lines
    ]


@pytest.mark.parametrize("linear", [False, True])
@pytest.mark.parametrize("numerical_aperture", [0.8, 1.05])
def test_the_widths_are_those_of_richards_and_wolfs_integrals(numerical_aperture, linear):
    light = ("linear", 0.0) if linear else ("unpolarised",)
    expected = richards_wolf_widths_um(numerical_aperture, linear)
    assert widths_um(objective_light(numerical_aperture, light)) == pytest.approx(
        expected, rel=1e-3
    )


@pytest.mark.parametrize("numerical_aperture", [0.3, 0.5, 0.8, 1.05])
def test_an_evenly_filled_objective_has_the_published_widths(numerical_aperture):
    across_x, across_y, along = widths_um(objective_light(numerical_aperture))
    across, published_along = published_widths_um(numerical_aperture)

    assert across_x == pytest.approx(across_y, rel=1e-6)
    assert across_x == pytest.approx(across, rel=0.03)
    assert along == pytest.approx(published_along, rel=0.03)


def test_the_spot_is_longer_along_linear_polarisation():
    """The sizes of the vector effect the module's docstring gives."""
    round_spot = widths_um(objective_light(1.05))
    along_x = widths_um(objective_light(1.05, ("linear", 0.0)))
    along_y = widths_um(objective_light(1.05, ("linear", 90.0)))

    assert along_x[0] / along_x[1] == pytest.approx(0.3799 / 0.3118, rel=1e-3)
    assert along_x[[1, 0, 2]] == pytest.approx(along_y, rel=1e-6)
    assert along_x[1] < round_spot[0] < along_x[0]
    assert widths_um(objective_light(1.05, ("right_circular",))) == pytest.approx(round_spot)


def test_the_light_adds_up_the_same_in_every_plane():
    light = objective_light(0.8)
    step = 0.1e-3
    points = step * np.arange(-150, 151)
    sums = [
        step**2 * light.intensity(0, 1, points, points, np.array([0.0, 0.0, z_mm])).sum()
        for z_mm in (0.0, 1e-3, 3e-3)
    ]
    assert sums == pytest.approx([sums[0]] * 3, rel=0.01)


def test_the_sum_over_the_volume_does_not_depend_on_how_far_it_goes(monkeypatch):
    light = objective_light(0.8)
    signal = two_photon._whole_signal(light)
    monkeypatch.setattr(two_photon_light, "VOLUME_WIDTHS", 3.5)
    assert two_photon._whole_signal(light) == pytest.approx(signal, rel=0.005)


@pytest.mark.parametrize("fill_factor", [0.1, 0.2, 0.35])
def test_the_signal_of_a_gaussian_beam_has_its_closed_form(fill_factor):
    """Its squared intensity over all space is n pi / wavelength for power 1, however wide it is.
    With too few points of the pupil false light adds up to 20 % to it."""
    state = ideal_bench(
        100.0, 20.0, beam_profile=BeamProfile.GAUSSIAN, gaussian_fill_factor=fill_factor
    )
    (light,) = two_photon_light.lights_at_focus(state, state.fields)
    # The light's intensities are in units of 1 / wavelength^2
    signal = two_photon._whole_signal(light) / light.wavelength_mm**4
    assert signal == pytest.approx(np.pi / light.wavelength_mm, rel=0.012)


def test_the_signal_of_an_aberrated_spot_needs_no_more_points(monkeypatch):
    state = load_project(COUSA_BENCH)
    (light,) = two_photon_light.lights_at_focus(state, state.fields[:1])
    signal = two_photon._whole_signal(light)
    monkeypatch.setattr(two_photon_light, "PUPIL_POINTS_MARGIN", 60.0)
    (finer,) = two_photon_light.lights_at_focus(state, state.fields[:1])
    assert finer.phase_mm.size > 1.5 * light.phase_mm.size
    assert signal == pytest.approx(two_photon._whole_signal(finer), rel=0.003)


def test_a_narrow_gaussian_beam_has_its_closed_form():
    state = ideal_bench(20.0, 4.0, beam_profile=BeamProfile.GAUSSIAN, gaussian_fill_factor=0.4)
    spot = compute_two_photon_spot(state)

    wavelength_um = 1e-3 * WAVELENGTH_NM
    waist_um = wavelength_um * 20.0 / (np.pi * 0.4 * 2.0)  # 1/e^2 radius
    range_um = np.pi * waist_um**2 / wavelength_um
    assert spot.width_um[0] == pytest.approx(waist_um * np.sqrt(np.log(2.0)), rel=0.015)
    assert spot.width_um[1] == pytest.approx(spot.width_um[0], rel=1e-6)
    assert spot.width_um[2] == pytest.approx(2.0 * range_um * np.sqrt(np.sqrt(2.0) - 1.0), rel=0.02)


def test_an_ideal_lens_gives_its_own_best_spot_wherever_the_image_plane_is():
    at_focus = compute_two_photon_spot(ideal_bench(10.0, 10.0))
    moved = ideal_bench(10.0, 10.0)
    moved.image_z += 0.4
    away = compute_two_photon_spot(moved)

    assert at_focus.width_um == pytest.approx(at_focus.best_width_um, rel=1e-6)
    assert at_focus.focus_offset_um == pytest.approx(0.0, abs=1e-3)
    assert at_focus.peak_share == pytest.approx(1.0)
    assert away.width_um == pytest.approx(at_focus.width_um, rel=1e-4)
    assert away.focus_offset_um == pytest.approx(-400.0, abs=0.05)


def test_the_picture_is_the_square_of_the_psf():
    """At an NA where the direction of the field does not matter."""
    state = ideal_bench(10.0, 4.0)
    psf, spot = compute_psf(state), compute_two_photon_spot(state)

    middle = psf.intensity.shape[0] // 2
    row = np.maximum(psf.intensity[middle - 1 : middle + 1].mean(axis=0), 0.0) / psf.strehl
    shown = np.abs(psf.x_um) < 0.9 * spot.across_um[-1]
    own_row = spot.face_on[spot.across_um.size // 2]
    drawn = np.interp(psf.x_um[shown], spot.across_um, own_row)
    assert drawn == pytest.approx(row[shown] ** 2, abs=0.02)
    assert spot.face_on.max() == pytest.approx(1.0) and spot.side_on.max() == pytest.approx(1.0)


def test_a_focus_in_water_is_longer_than_in_air():
    in_air = compute_two_photon_spot(ideal_bench(10.0, 10.0))
    state = ideal_bench(10.0, 10.0)
    state.elements[0].medium_after = "WATER"
    in_water = compute_two_photon_spot(state)
    assert in_water.index == pytest.approx(1.327, abs=0.005)
    assert in_water.width_um[2] > 1.33 * in_air.width_um[2]


@pytest.mark.parametrize(
    ("change", "words"),
    [
        (lambda state: setattr(state.fields[0], "wavelength_nm", 550.0), "more than 700 nm"),
        (lambda state: state.elements.clear(), "No lens"),
        (
            lambda state: setattr(state, "elements", [make_paraxial_lens(-50.0, z=20.0)]),
            "no focus",
        ),
    ],
)
def test_where_there_is_no_spot_a_sentence_says_why(change, words):
    state = ideal_bench(10.0, 5.0)
    change(state)
    for result in (compute_two_photon_spot(state), compute_two_photon_scan(state)):
        assert words in result.unavailable_reason


def test_across_the_scan_an_ideal_lens_changes_nothing():
    scan = compute_two_photon_scan(ideal_bench(10.0, 6.0), max_angle_deg=5.0, points=3)
    assert scan.angles_deg == pytest.approx([0.0, 2.5, 5.0])
    assert scan.width_um == pytest.approx(np.repeat(scan.width_um[:, :1], 3, axis=1), rel=1e-3)
    assert scan.signal == pytest.approx(1.0, rel=1e-3)
    assert scan.peak_signal == pytest.approx(1.0, rel=1e-3)
    assert scan.light_through == pytest.approx(1.0)


def test_light_cut_off_lowers_the_signal_as_its_square():
    """An iris at the lens that lets through a quarter of an even beam: the light of a beam of half
    the diameter, at a quarter of its power."""
    whole = two_photon_light.lights_at_focus(
        ideal_bench(10.0, 5.0), [ideal_bench(10.0, 5.0).fields[0]]
    )[0]
    bench = Bench(empty=True)
    bench.set_field(0, diameter_mm=10.0, wavelength_nm=WAVELENGTH_NM)
    bench.add_aperture(5.0, 5.0)
    bench.add_paraxial_lens(10.0, 15.0)
    bench.autofocus()
    cut_state = bench.state()
    (cut,) = two_photon_light.lights_at_focus(cut_state, [cut_state.fields[0]])

    assert cut.power == pytest.approx(0.25, rel=0.005)
    assert widths_um(cut) == pytest.approx(widths_um(whole), rel=0.002)
    assert two_photon._whole_signal(cut) == pytest.approx(
        two_photon._whole_signal(whole) / 16.0, rel=0.01
    )


def test_a_real_scan_system_shows_what_its_lenses_cost():
    """The Cousa behind a scan engine, in air with no coverslip: aberrated, so its spot is much
    longer than the best the same light could make."""
    state = load_project(COUSA_BENCH)
    spot = compute_two_photon_spot(state)
    assert spot.best_width_um[2] < 0.6 * spot.width_um[2]
    assert spot.peak_share < 0.5


def test_a_cylindrical_lens_makes_a_line_and_the_reason_says_so():
    model = OpticalModel(empty=True)
    model.add_lens("LJ1567L1-A", thorlabs.VENDOR_NAME)  # f = +100 mm
    model.set_field_wavelengths([920.0])
    model.set_field_value(0, "diameter_mm", 8.0)
    model.state.image_z = model.state.elements[0].back_z + 98.0
    assert "a line, not a spot" in compute_two_photon_spot(model.state).unavailable_reason


def test_a_fold_mirror_changes_nothing():
    model = OpticalModel(empty=True)
    model.insert_element(model.make_paraxial_lens(100.0))
    model.set_field_wavelengths([920.0])
    model.set_field_value(0, "diameter_mm", 20.0)
    model.autofocus()
    straight = compute_two_photon_spot(model.state)
    DesignTools(model).insert_mirror(model.state.elements[0].z + 50.0)
    folded = compute_two_photon_spot(model.state)
    assert sorted(folded.width_um) == pytest.approx(sorted(straight.width_um), rel=1e-4)


def test_an_ideal_lens_is_taken_as_an_objective():
    """A beam that fills NA 0.8: the ideal lens itself makes NA 0.69 of it."""
    state = ideal_bench(12.5, 20.0)
    state.elements[0].medium_after = "WATER"
    spot = compute_two_photon_spot(state)

    assert spot.numerical_aperture == pytest.approx(0.8, abs=1e-6)
    assert spot.width_um == pytest.approx(richards_wolf_widths_um(0.8, linear=False), rel=0.005)
    assert "NA 0.80 of this beam (the other plots: NA 0.69)" in spot.included
    assert spot.notes == []

    state.fields[0].diameter_mm = 34.0
    too_wide = compute_two_photon_spot(state)
    assert "No objective of this focal length" in too_wide.notes[0]
    assert too_wide.numerical_aperture == pytest.approx(0.95, abs=0.01)


def cousa_over(glass_mm: float, water_mm: float) -> OpticalModel:
    """The Cousa behind its scan engine, focusing through a cover glass into water."""
    model = OpticalModel()
    model.load_project(COUSA_BENCH)
    tools = DesignTools(model)
    objective = model.state.elements[-1]
    glass_z = objective.back_z + 20.34 - water_mm / 1.33 - glass_mm / 1.51
    tools.add_window(glass_z, thickness_mm=glass_mm, material="N-BK7")
    tools.set_gap_medium(len(model.state.elements) - 1, "water")
    tools.autofocus("wavefront")
    return model


def test_an_objective_made_for_a_cover_glass_needs_it_and_the_panel_says_so():
    """The Cousa's makers measured 5.97 um along the light, its pupil filled (Yu et al. 2024)."""
    bare = compute_two_photon_spot(load_project(COUSA_BENCH))
    covered = compute_two_photon_spot(cousa_over(0.17, 0.35).state)

    assert bare.width_um[2] > 10.0 and bare.peak_share < 0.25
    assert "through a cover glass into water" in bare.notes[0]
    assert covered.width_um == pytest.approx((0.761, 0.761, 6.36), rel=0.01)
    assert covered.peak_share > 0.95 and covered.notes == []


def test_the_panel_says_that_the_models_correction_collar_is_fixed():
    """The Cousa's collar takes 0 to 1 mm of glass; its black box is fixed at 0.17 mm."""
    right = compute_two_photon_spot(cousa_over(0.17, 0.35).state)
    thick = compute_two_photon_spot(cousa_over(0.5, 0.35).state)
    bare = compute_two_photon_spot(load_project(COUSA_BENCH))

    assert "corrected for 0.17 mm of cover glass and 0.35 mm of water" in right.included
    assert right.notes == []
    assert "you would turn the collar" in thick.notes[0]
    assert thick.width_um[2] > 1.1 * right.width_um[2]
    assert "collar" not in bare.included


def test_the_stated_na_evenly_filled_gives_the_makers_figure():
    """Yu et al. 2024 (Nature Methods 21, 132) measured the Cousa, its pupil filled, at 910 nm:
    0.69 +- 0.02 and 5.97 +- 0.13 um."""
    model = cousa_over(0.17, 0.35)
    model.set_field_wavelengths([910.0])
    spot = compute_two_photon_spot(model.state)
    across, _across_y, along = spot.filled_width_um

    assert spot.stated_numerical_aperture == 0.5
    assert across == pytest.approx(0.69, abs=0.02) and along == pytest.approx(5.97, abs=0.13)
    assert (across, along) == pytest.approx((0.679, 5.94), rel=0.005)


def test_only_an_objective_that_focuses_the_light_has_a_stated_na():
    model = OpticalModel(empty=True)
    model.insert_element(model.make_paraxial_lens(10.0))
    assert np.isnan(two_photon_light.stated_numerical_aperture(model.state))

    state = load_project(COUSA_BENCH)
    assert two_photon_light.stated_numerical_aperture(state) == 0.5
    state.elements[-1].flipped = True  # the light goes in by its sample side
    assert np.isnan(two_photon_light.stated_numerical_aperture(state))

    entry = next(each for each in load_catalog().values() if each.numerical_aperture is not None)
    model = OpticalModel(empty=True)
    model.add_lens(entry.part_number, entry.vendor)
    for flipped, expected in ((True, entry.numerical_aperture), (False, np.nan)):
        model.state.elements[0].flipped = flipped
        stated = two_photon_light.stated_numerical_aperture(model.state)
        assert stated == pytest.approx(expected, nan_ok=True)


def test_a_focus_just_behind_a_cover_glass_is_found_at_every_angle():
    """It is nearer the glass than the image plane may be put (1 mm), and off the image plane."""
    model = cousa_over(0.17, 0.35)
    model.state.image_z += 0.02
    scan = compute_two_photon_scan(model.state)
    assert np.isfinite(scan.width_um).all() and missing_text(scan) == ""


def test_a_lens_far_from_sharp_off_the_axis_has_no_spot_there():
    model = OpticalModel()
    model.set_field_wavelengths([WAVELENGTH_NM])
    model.autofocus()
    scan = compute_two_photon_scan(model.state, max_angle_deg=10.0, points=3)
    assert np.isfinite(scan.signal).tolist() == [True, False, False]
    assert missing_text(scan).startswith("Past 0°: the light is too far from a sharp focus")


def test_from_the_evaluation_plane_its_distance_is_said_to_be_from_there():
    model = OpticalModel(empty=True)
    model.insert_element(model.make_paraxial_lens(50.0))
    model.set_field_wavelengths([WAVELENGTH_NM])
    model.autofocus()
    DesignTools(model).set_evaluation_plane(model.state.image_z - 5.0)
    assert "5.00 mm behind the evaluation plane" in light_text(model.compute_two_photon_spot())


def test_a_leaning_beam_no_objective_could_pass_leaves_the_ideal_lens_ideal():
    """A 3 mm beam 6 mm off the axis of an ideal lens of f 7.2 mm: its own cone is narrow, but its
    steepest ray would need a sine of 7.5 / 7.2 behind an objective. Taken as one all the same, it
    gave spots several times too wide (the authors' file of the Twinkle microscope)."""
    spots = []
    for offset_mm in (0.0, 6.0):
        lens = make_paraxial_lens(7.2, 30.0, diameter_mm=20.0)
        light = BeamField(diameter_mm=3.0, wavelength_nm=920.0, offset_mm=offset_mm)
        state = OpticalState(elements=[lens], fields=[light], image_z=37.2)
        spots.append(two_photon.compute_two_photon_spot(state))
    on_axis, leaning = spots
    assert on_axis.numerical_aperture == pytest.approx(1.5 / 7.2, rel=0.01)
    assert on_axis.notes == []
    assert leaning.notes == [two_photon.LEANING_NOTE]  # the beam is not too wide
    # Tilted by 40 degrees and farther from the lens, its cone is narrower and its spot longer
    assert leaning.numerical_aperture < on_axis.numerical_aperture
    assert all(
        0.5 < after / before < 4.0 for before, after in zip(on_axis.width_um, leaning.width_um)
    )


def test_a_scan_does_not_go_on_with_an_ideal_lens_where_no_objective_takes_the_beam():
    """The lens is taken as an objective up to the steepest angle one takes. Beyond, the ideal lens's
    spot, several times longer, stood in the same curve."""
    lens = make_paraxial_lens(7.2, 50.0, diameter_mm=40.0)
    light = BeamField(diameter_mm=3.0, wavelength_nm=920.0)
    state = OpticalState(elements=[lens], fields=[light], source_z=25.0, image_z=57.2)
    result = two_photon.compute_two_photon_scan(state, 30.0, 5)
    seen = np.isfinite(result.signal)
    assert seen.tolist() == sorted(seen, reverse=True) and seen[0] and not seen[-1]
    assert (np.abs(np.diff(np.log(result.width_um[2, seen]))) < 0.7).all()
    assert "objective of this focal length does not take" in two_photon.missing_text(result)


def avocado_over(water_mm: float, diameter_mm: float) -> OpticalModel:
    """The Avocado over 0.17 mm of cover glass and water, its light in focus there."""
    model = OpticalModel(empty=True)
    model.add_lens("Pacific Optica Avocado", "Whitebox")
    tools = DesignTools(model)
    tools.add_window(
        front_z_mm=model.state.last_back_z() + 9.7, thickness_mm=0.17, diameter_mm=25.4
    )
    tools.set_gap_medium(1, "WATER")
    tools.set_field(0, diameter_mm=diameter_mm, wavelength_nm=920.0)
    tools.set_gap(1, water_mm)
    tools.lock_gap(1)
    tools.autofocus()
    return model


def test_it_says_how_full_the_objective_is():
    """Its opening is 20 mm across. A beam 16 mm wide gave 6.9 um along the light, for 4.3 filled, and
    nothing said why."""
    narrow = compute_two_photon_spot(avocado_over(0.30, 16.0).state)
    full = compute_two_photon_spot(avocado_over(0.30, 20.0).state)
    wide = compute_two_photon_spot(avocado_over(0.30, 24.0).state)

    assert fill_text(narrow).startswith("Beam fills 79 % of NA 0.6: underfilled")
    assert fill_text(full) == "Beam fills the objective; almost no light is clipped"
    assert "Beam fills the objective; " in fill_text(wide) and "is clipped" in fill_text(wide)
    assert wide.light_through < 0.9
    assert fill_text(TwoPhotonSpot(0, 920.0)) == ""


def test_focus_moves_the_glass_and_keeps_the_water_where_its_gap_is_locked():
    model = avocado_over(0.30, 20.0)
    glass = model.state.elements[1]

    assert model.state.image_z - glass.back_z == pytest.approx(0.30)
    assert focusing.focus_z(model.state) == pytest.approx(model.state.image_z, abs=1e-4)
    assert glass.z - model.state.elements[0].back_z == pytest.approx(9.69, abs=0.02)
    spot = compute_two_photon_spot(model.state)
    assert spot.peak_share > 0.95 and spot.notes == []


@pytest.mark.parametrize("start_mm", [1.0, 7.7, 9.0, 11.0, 30.0])
def test_focus_finds_the_sample_from_far_away(start_mm):
    """From 2 mm too near it said that the light comes to no focus, and moved nothing."""
    model = avocado_over(0.30, 20.0)
    model.set_gap(0, start_mm)
    model.autofocus()
    gap, water = model.air_gaps()

    assert gap.width_mm == pytest.approx(9.69, abs=0.02) and water.width_mm == pytest.approx(0.30)


@pytest.mark.parametrize("criterion", ["spot", "wavefront"])
@pytest.mark.parametrize(("glass_mm", "water_mm"), [(1.0, 1.0), (0.17, 0.3)])
def test_focus_finds_a_sample_in_water_at_a_high_na(glass_mm, water_mm, criterion):
    """Each step overshot by nearly half, so that twelve were too few."""
    model = OpticalModel(empty=True)
    model.add_lens("ACL12708U-A")
    tools = DesignTools(model)
    tools.set_field(0, diameter_mm=11.0)
    tools.add_window(
        front_z_mm=model.state.last_back_z() + 3.0, thickness_mm=glass_mm, diameter_mm=25.4
    )
    tools.set_gap_medium(1, "WATER")
    tools.set_gap(1, water_mm)
    tools.lock_gap(1)
    model.autofocus(criterion=criterion)

    image_z = model.state.image_z
    assert focusing.focus_z(model.state, criterion) == pytest.approx(image_z, abs=1e-4)
    assert model.air_gaps()[1].width_mm == pytest.approx(water_mm)


def test_focus_moves_no_sample_without_light():
    """It moved the glass by what it shifts a focus, at every press."""
    model = avocado_over(0.30, 20.0)
    DesignTools(model).add_aperture(front_z_mm=model.state.elements[0].z - 5.0, diameter_mm=0.0)
    places = [element.z for element in model.state.elements]
    model.autofocus()

    assert len(places) == 3 and [element.z for element in model.state.elements] == places


def test_focus_moves_no_glass_the_light_meets_twice():
    """One copy of the window moved and the other did not."""
    model = OpticalModel(empty=True)
    tools = DesignTools(model)
    tools.add_window(front_z_mm=0.0, thickness_mm=1.0, diameter_mm=25.4)
    model.add_lens("AC254-100-A")
    tools.add_mirror(incidence_deg=0.0)
    tools.send_light_back(2, 0)
    tools.lock_gap(len(model.state.elements) - 1)
    assert is_window(model.state.elements[-1])

    assert focusing.sample_gap_index(model.state) is None


def test_a_beam_cut_on_the_way_is_not_told_to_be_wider():
    """A 14 mm iris in front sets the spot, however wide the beam."""
    spot = TwoPhotonSpot(0, 920.0, stated_numerical_aperture=0.6, filled_share=0.69)
    spot.light_through = 0.22

    assert fill_text(spot) == "Beam fills 69 % of NA 0.6; 78 % of the light is clipped"


@pytest.mark.parametrize("diameter_mm", [2.5, 3.5, 4.5])
def test_a_scanned_gaussian_fills_as_much_as_an_even_beam_of_its_width(diameter_mm):
    """It is launched out to 1.5 times its width, and filled the objective by that."""
    model = OpticalModel(empty=True)
    (make,) = [make for name, make in EXAMPLES.items() if "Cousa" in name]
    model.state = make()
    tools = DesignTools(model)
    tools.set_field(0, diameter_mm=diameter_mm)
    shares = []
    for profile in ("uniform", "gaussian"):
        tools.set_beam_profile(profile)
        shares.append(compute_two_photon_spot(model.state).filled_share)

    assert shares[1] == pytest.approx(shares[0], abs=0.03)


def test_too_little_water_is_said_with_what_the_lens_is_corrected_for():
    spot = compute_two_photon_spot(avocado_over(0.158, 20.0).state)

    (note,) = spot.notes
    assert "0.17 mm of cover glass and 0.30 mm of water" in note and "0.17 and 0.16 mm" in note
    assert "turn the collar" not in note  # not known that it has one
