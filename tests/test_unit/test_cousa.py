"""The Cousa from its published lenses (``lenscatalog.cousa``), traced and compared with its paper (Yu
et al. 2024) and with the black box fitted to the maker's file."""

import copy

import numpy as np
import pytest

from raycrafter.core import (
    correction_collar,
    examples,
    fields,
    perturbation,
    tolerances,
    transmission,
    two_photon,
    wavefront,
    windows,
)
from raycrafter.core.back_aperture import clear_radius_mm
from raycrafter.core.box_shells import box_shell
from raycrafter.core.dispersion import compute_dispersion
from raycrafter.core.optic_apertures import input_stop_diameter_mm
from raycrafter.core.optic_builder import build_optic
from raycrafter.core.placement import make_lens
from raycrafter.core.ray_launch import join_rays, launch_fields_reporting
from raycrafter.core.state import BeamField, ObjectPoint, OpticalState, PlacedLens
from raycrafter.core.stop import stop_radius_mm
from raycrafter.core.zmx_export import save_zmx
from raycrafter.lenscatalog import cousa, vendors
from raycrafter.report.report_linked import element_kind, row_values

BOX = "Pacific Optica Cousa"
FRONT_Z_MM = 100.0
BOX_GAP_MM = 5.6205  # the collar's gap that the maker's file has, to 0.0005 mm
GLASS_AND_WATER_MM = (0.17, 0.35)


def objective(part_number: str, gap_mm: float | None = None) -> PlacedLens:
    lens = make_lens(vendors.load_catalog()[part_number], FRONT_Z_MM)
    if gap_mm is not None:
        correction_collar._give_gap(lens, gap_mm)
    return lens


def bench(
    part_number: str = cousa.PART_NUMBER,
    gap_mm: float | None = None,
    angles_deg: tuple[float, ...] = (0.0, 1.0, 2.0, 3.0),
    glass_mm: float = GLASS_AND_WATER_MM[0],
    water_mm: float = GLASS_AND_WATER_MM[1],
    working_distance_mm: float = 20.0058,
    wavelength_nm: float = 920.0,
) -> OpticalState:
    """The objective with 20 mm beams that turn about its stop, glass and water behind it."""
    lens = objective(part_number, gap_mm)
    glass = windows.make_window(12.0, glass_mm, "N-BK7", z=lens.back_z + working_distance_mm)
    glass.medium_after = "SEAWATER"
    beams = [
        BeamField(
            diameter_mm=20.0,
            angle_deg=angle,
            wavelength_nm=wavelength_nm,
            pivot_z_mm=FRONT_Z_MM + cousa.INPUT_STOP_BEHIND_MM,
        )
        for angle in angles_deg
    ]
    state = OpticalState(
        elements=[lens, glass],
        fields=beams,
        source_z=50.0,
        source_gap_locked=False,
        image_z=glass.back_z + water_mm,
    )
    state.fields = [fields.pivoted(state, beam) for beam in state.fields]
    return state


def rms_waves(state: OpticalState) -> list[float]:
    waves = wavefront.trace_wavefronts(state, state.fields, 65, quadrature=True)
    assert not any(wave.unavailable_reason for wave in waves)
    return [wave.rms_waves for wave in waves]


# ------------------------------------------------------------------ the paper


def test_the_collars_marks_are_the_papers_gaps():
    for glass_mm, gap_mm in cousa.COVER_GLASS_GAPS_MM:
        assert cousa.gap_for_cover_glass_mm(glass_mm) == pytest.approx(gap_mm, abs=0.0005)
        assert cousa.cover_glass_for_gap_mm(gap_mm) == pytest.approx(glass_mm, abs=0.001)


@pytest.mark.parametrize("glass_mm, paper_gap_mm", cousa.COVER_GLASS_GAPS_MM)
def test_the_best_gap_for_each_cover_glass_is_the_papers(glass_mm, paper_gap_mm):
    """Extended Data Fig. 7b: 0.35 mm of water at 920 nm, fields to 3 degrees."""
    state = bench(gap_mm=5.4, glass_mm=max(glass_mm, 0.001))

    setting = correction_collar.best_setting(state, 0)

    assert setting.gap_mm == pytest.approx(paper_gap_mm, abs=0.012)


@pytest.mark.parametrize(
    "glass_mm, paper_rms_at_0_deg, paper_rms_at_3_deg",
    [(0.17, 0.010, 0.012), (0.5, 0.007, 0.034), (1.0, 0.016, 0.082)],
)
def test_the_wavefront_error_with_the_collar_turned(
    glass_mm, paper_rms_at_0_deg, paper_rms_at_3_deg
):
    """Extended Data Fig. 7d, read off the plot."""
    state = bench(gap_mm=5.6, glass_mm=glass_mm)
    correction_collar.set_for_bench(state, 0)

    found = rms_waves(state)

    assert found[0] == pytest.approx(paper_rms_at_0_deg, abs=0.006)
    assert found[-1] == pytest.approx(paper_rms_at_3_deg, abs=0.006)


def test_the_wavefront_error_with_the_collar_left_at_017():
    """Extended Data Fig. 7c, read off the plot: 0.237 waves on the axis with 1 mm of glass."""
    state = bench(gap_mm=5.622, glass_mm=1.0, angles_deg=(0.0,))
    assert correction_collar.best_setting(state, 0).rms_before_waves == pytest.approx(
        0.237, abs=0.008
    )


def test_focal_length_and_dispersion():
    entry = vendors.load_catalog()[cousa.PART_NUMBER]
    assert entry.focal_length == pytest.approx(20.0, abs=0.02)
    lone = bench(angles_deg=(0.0,))
    lone.elements.pop()
    assert compute_dispersion(lone).gdd_fs2 == pytest.approx(4910.0, abs=5.0)


# ------------------------------------------------------------------ the black box


def traced(state: OpticalState) -> dict[str, np.ndarray]:
    """Where a grid of rays of each field is on the last surface before the glass, and its slopes."""
    optic = build_optic(state)
    axis = np.linspace(-0.98, 0.98, 15)
    x, y = (each.ravel() for each in np.meshgrid(axis, axis))
    inside = np.hypot(x, y) <= 0.98
    rays, _notes = launch_fields_reporting(state, state.fields, optic, x[inside], y[inside])
    optic.surfaces.trace(join_rays(rays))
    last = state.surface_range(0)[1]
    lit = np.asarray(optic.surfaces.intensity)[last] > 0.0
    return {
        name: np.where(lit, np.asarray(getattr(optic.surfaces, name))[last], np.nan)
        for name in "xyLM"
    }


@pytest.mark.parametrize("wavelength_nm", [800.0, 920.0, 1040.0, 1300.0])
def test_the_rays_are_those_of_the_black_box(wavelength_nm):
    angles = (0.0, 1.0, 3.0, 5.0)
    ours = traced(bench(gap_mm=BOX_GAP_MM, angles_deg=angles, wavelength_nm=wavelength_nm))
    box = traced(bench(BOX, angles_deg=angles, wavelength_nm=wavelength_nm))

    assert np.array_equal(np.isnan(ours["x"]), np.isnan(box["x"]))
    assert np.isfinite(ours["x"]).sum() > 400
    for name, leeway in (("x", 4e-4), ("y", 4e-4), ("L", 5e-5), ("M", 5e-5)):
        assert np.nanmax(np.abs(ours[name] - box[name])) < leeway, name


def test_the_wavefront_is_the_black_boxs():
    angles = (0.0, 1.0, 2.0, 3.0, 5.0)
    ours = bench(gap_mm=BOX_GAP_MM, angles_deg=angles, working_distance_mm=20.0042)
    box = bench(BOX, angles_deg=angles, working_distance_mm=20.0057)
    np.testing.assert_allclose(rms_waves(ours), rms_waves(box), atol=0.012)


# ------------------------------------------------------------------ its stop


def test_the_stop_inside_the_first_glass_stops_a_wide_beam():
    state = bench(angles_deg=(0.0, 3.0))
    lens = state.elements[0]
    assert input_stop_diameter_mm(lens) == 20.0
    assert stop_radius_mm(lens) == clear_radius_mm(lens) == 10.0
    for beam in state.fields:
        beam.diameter_mm = 24.0
    waves = wavefront.trace_wavefronts(state, state.fields, 65)
    assert waves[0].fraction_through == pytest.approx((20.0 / 24.0) ** 2, abs=0.01)
    assert waves[0].numerical_aperture == pytest.approx(0.5, abs=0.002)


@pytest.mark.parametrize("height_mm", [0.0, 1.0])
def test_turned_round_it_passes_what_the_black_box_passes(height_mm):
    """Light from the sample, wider than NA 0.5: the stop is then after the last glass."""
    passed = []
    for part_number, gap_mm in ((cousa.PART_NUMBER, BOX_GAP_MM), (BOX, None)):
        lens = objective(part_number, gap_mm)
        lens.flipped = True
        point = ObjectPoint(height_y_mm=height_mm, numerical_aperture=0.55, wavelength_nm=920.0)
        state = OpticalState(
            elements=[lens],
            fields=[point],
            source_z=FRONT_Z_MM - 20.09,
            source_gap_locked=False,
            image_z=lens.back_z + 50.0,
        )
        (wave,) = wavefront.trace_wavefronts(state, state.fields, 65)
        passed.append(wave.fraction_through)
    assert passed[0] == pytest.approx(passed[1], abs=0.002)
    assert passed[0] < 0.85


# ------------------------------------------------------------------ one bought objective


def test_its_insides_are_not_toleranced():
    state = bench()
    found = tolerances.lens_tolerances(state, 0)
    assert found.focal_length_percent == found.centre_thickness_mm == found.wedge_deg == 0.0
    assert found.tilt_deg > 0.0 and found.decentre_mm > 0.0
    with pytest.raises(ValueError, match="one bought objective"):
        tolerances.set_element_tolerances(state, 0, wedge_deg=0.1)
    errors = perturbation.ElementErrors(focal_length_percent=1.0)
    assert perturbation._changed_lens(state.elements[0], errors) is state.elements[0]


def test_it_is_left_out_of_the_transmission_as_the_objective():
    assert 3 in transmission.objective_elements(examples.two_photon_cousa())


def test_its_transmission_is_near_the_measured_one():
    """86 % at 910 nm, measured. The coating is an average, and the glass's absorption counts."""
    state = bench(angles_deg=(0.0,), wavelength_nm=910.0)
    state.elements.pop()
    assert transmission.compute_transmission(state).total == pytest.approx(0.86, abs=0.07)


def test_the_housing_grows_with_the_collar():
    lens = objective(cousa.PART_NUMBER)
    short, box = box_shell(lens), box_shell(objective(BOX))
    assert short.back_z - short.front_z == pytest.approx(box.back_z - box.front_z, abs=0.01)
    correction_collar._give_gap(lens, 6.0)
    grown = box_shell(lens)
    assert grown.front_z == pytest.approx(short.front_z, abs=1e-6)
    assert grown.back_z == pytest.approx(short.back_z + 6.0 - 5.621, abs=1e-6)


def test_zemax_gets_its_real_surfaces(tmp_path):
    path = tmp_path / "cousa.zmx"
    save_zmx(bench(), str(path))
    text = path.read_text()
    for glass in ("S-LAH58", "S-LAL21", "S-LAH59", "S-FPM2", "S-NPH3"):
        assert glass in text


# ------------------------------------------------------------------ the two-photon spot


def test_the_two_photon_spot_says_when_to_turn_the_collar():
    state = examples.two_photon_cousa()
    spot = two_photon.compute_two_photon_spot(state)
    assert spot.stated_numerical_aperture == 0.5
    assert spot.notes == []
    assert "Correction collar at 0.17 mm of cover glass" in spot.included
    assert spot.width_um[2] == pytest.approx(spot.best_width_um[2], rel=0.01)

    windows.set_window(state, 4, thickness_mm=1.0)
    assert state.image_z - state.elements[4].back_z == pytest.approx(0.35)  # its depth is kept
    spoiled = two_photon.compute_two_photon_spot(copy.deepcopy(state))
    assert spoiled.width_um[2] > 1.5 * spot.width_um[2]
    assert any(note.startswith("Turn the collar") for note in spoiled.notes)

    correction_collar.set_for_bench(state, 3)
    mended = two_photon.compute_two_photon_spot(state)
    assert mended.notes == []
    assert mended.width_um[2] == pytest.approx(spot.width_um[2], rel=0.02)
    assert abs(mended.focus_offset_um) < 6.0


def test_the_report_gives_the_setting_and_the_credit():
    notes = row_values(objective(cousa.PART_NUMBER), 920.0)["notes"]
    assert "collar at 0.17 mm of cover glass" in notes
    assert "CC BY 4.0" in notes
    assert element_kind(objective(cousa.PART_NUMBER)) == "objective"
