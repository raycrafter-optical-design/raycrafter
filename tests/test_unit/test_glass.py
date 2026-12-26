"""Transmission (#88) and pulse dispersion (#87) of the glass, against known values."""

import math

import numpy as np
import pytest

from raycrafter.api import Bench
from raycrafter.control.tools import DesignTools
from raycrafter.core.dispersion import broadened_pulse_fs, group_velocity_dispersion
from raycrafter.core.glass_path import (
    GlassPiece,
    absorption_range_nm,
    central_ray_path,
    dispersion_range_nm,
    has_dispersion_formula,
    refractive_index,
)
from raycrafter.core.model import OpticalModel
from raycrafter.core.state import PlacedAperture
from raycrafter.core.transmission import (
    CEMENTED,
    COATED,
    UNCOATED_SURFACE,
    compute_transmission,
    internal_transmission,
)
from raycrafter.lenscatalog import edmund_optics, thorlabs
from raycrafter.report import build_report_html


def bench_with(part_number: str, wavelength_nm: float = 587.6) -> Bench:
    bench = Bench(empty=True)
    bench.add_lens(part_number, 100.0)
    bench.set_field(0, diameter_mm=2.0, wavelength_nm=wavelength_nm)
    return bench


@pytest.mark.parametrize(
    "glass_name, gvd_fs2_per_mm",
    [("N-BK7", 44.7), ("SILICA", 36.2), ("N-SF11", 187.5)],
)
def test_the_group_velocity_dispersion_at_800_nm(glass_name, gvd_fs2_per_mm):
    assert group_velocity_dispersion(glass_name, 800.0)[0] == pytest.approx(
        gvd_fs2_per_mm, abs=0.05
    )


def test_a_pulse_whose_chirp_equals_its_length_grows_by_root_two():
    input_fs = 100.0
    gdd_fs2 = input_fs**2 / (4.0 * math.log(2.0))
    assert broadened_pulse_fs(input_fs, gdd_fs2) == pytest.approx(input_fs * math.sqrt(2.0))
    assert broadened_pulse_fs(input_fs, -gdd_fs2) == pytest.approx(input_fs * math.sqrt(2.0))
    assert broadened_pulse_fs(input_fs, 0.0) == input_fs
    with pytest.raises(ValueError, match="greater than 0"):
        broadened_pulse_fs(0.0, 100.0)


def test_the_gdd_of_a_lens_is_its_gvd_times_its_thickness_on_the_axis():
    bench = bench_with("LA1509", 800.0)  # N-BK7, plano-convex
    thickness_mm = bench.elements[0].thickness_mm

    result = bench.dispersion()

    assert result.pieces[0].length_mm == pytest.approx(thickness_mm)
    assert result.gdd_fs2 == pytest.approx(44.65 * thickness_mm, abs=0.1)
    spectrum = bench.dispersion_spectrum()
    at_800 = spectrum.gdd_fs2[spectrum.wavelengths_nm == 800.0]
    assert at_800 == pytest.approx(result.gdd_fs2)


def test_an_uncoated_surface_reflects_as_fresnel_says():
    result = bench_with("LA1509").transmission()
    index = refractive_index("N-BK7", 587.6)[0]
    expected = ((index - 1.0) / (index + 1.0)) ** 2

    assert index == pytest.approx(1.5168, abs=1e-4)
    assert [surface.kind for surface in result.surfaces] == [UNCOATED_SURFACE] * 2
    for surface in result.surfaces:
        assert surface.reflectance == pytest.approx(expected)
    absorbed = result.pieces[0].internal_transmission
    assert result.total == pytest.approx((1.0 - expected) ** 2 * absorbed)
    assert 0.995 < absorbed < 1.0


def test_absorption_follows_beer_lambert():
    result = bench_with("LA1509", 350.0).transmission()
    (piece,) = result.pieces
    from raycrafter.core.optic_builder import glass

    k = float(np.ravel(glass("N-BK7").k(0.35))[0])
    expected = math.exp(-4.0 * math.pi * k * piece.length_mm / 350e-6)

    assert piece.internal_transmission == pytest.approx(expected)
    assert expected < 0.999  # near the ultraviolet edge it is plainly there


def test_a_coated_lens_within_and_outside_its_coatings_range():
    inside = bench_with("AC254-100-A", 555.0).transmission()  # coated for 350 to 700 nm
    outside = bench_with("AC254-100-A", 920.0).transmission()

    assert [surface.kind for surface in inside.surfaces] == [COATED, CEMENTED, COATED]
    assert [surface.reflectance for surface in inside.surfaces][::2] == [0.005, 0.005]
    assert any("assumption" in note for note in inside.notes)
    assert [surface.kind for surface in outside.surfaces] == [
        UNCOATED_SURFACE,
        CEMENTED,
        UNCOATED_SURFACE,
    ]
    assert any("outside its coating's range" in note for note in outside.notes)
    assert outside.total < inside.total


@pytest.mark.parametrize(
    "coating, wavelength_nm, reflectance",
    [
        ("A: 350-700 nm", 700.0, 0.005),
        ("AB: 400-1100 nm", 800.0, 0.01),
        ("C: 1050-1700 nm", 1000.0, None),
        ("E1 coating", 3000.0, 0.0125),
        ("633 coating", 633.0, 0.0025),
        ("633 coating", 650.0, None),
        ("YAG coating", 1064.0, 0.0025),
        ("UV: 245-400 nm", 355.0, 0.005),
        ("1550 coating", 1550.0, 0.0025),
        ("Uncoated", 600.0, None),
    ],
)
def test_the_reflectance_assumed_for_each_coating(coating, wavelength_nm, reflectance):
    lenses = thorlabs.load_lenses().values()
    entry = next(entry for entry in lenses if entry.coating == coating)

    assert entry.coating_reflectance(wavelength_nm) == reflectance


def test_every_coating_in_the_catalogue_has_a_reflectance():
    coated = [entry for entry in thorlabs.load_lenses().values() if entry.coating != "Uncoated"]

    assert all(entry.reflectance_bands for entry in coated)


@pytest.mark.parametrize(
    "coating, wavelength_nm, reflectance",
    [
        ("VIS 0°: 425-675 nm", 555.0, 0.004),
        ("VIS 0°: 425-675 nm", 700.0, None),
        ("VIS-NIR: 400-1000 nm", 880.0, 0.0025),  # the tighter limit at its laser line
        ("VIS-NIR: 400-1000 nm", 700.0, 0.0125),
        ("YAG-BBAR: 500-1100 nm", 1064.0, 0.0025),
        ("YAG-BBAR: 500-1100 nm", 800.0, 0.01),
        ("MgF2: 400-700 nm", 550.0, 0.0175),
        ("532 nm V-coat", 532.0, 0.0025),
        ("532 nm V-coat", 550.0, None),
        ("RAR-SW coating", 550.0, None),
    ],
)
def test_the_reflectance_assumed_for_edmunds_coatings(coating, wavelength_nm, reflectance):
    lenses = edmund_optics.load_lenses().values()
    entry = next(entry for entry in lenses if entry.coating == coating)

    assert entry.coating_reflectance(wavelength_nm) == reflectance


@pytest.mark.parametrize(
    "coating, why",
    [("Not stated", "coating is not stated"), ("RAR-SW coating", "no reflectance value")],
)
def test_a_lens_without_a_coating_value_is_traced_as_uncoated_and_says_so(coating, why):
    lenses = edmund_optics.load_lenses()
    part_number = next(part for part, entry in lenses.items() if entry.coating == coating)

    result = bench_with(part_number).transmission()

    assert {surface.kind for surface in result.surfaces} <= {UNCOATED_SURFACE, CEMENTED}
    assert any(why in note for note in result.notes)


def test_each_lens_has_its_share_and_the_shares_multiply():
    bench = bench_with("AC254-100-A")
    bench.add_lens("LA1509")

    result = bench.transmission()

    assert [lens.lens_name for lens in result.lenses] == ["AC254-100-A", "LA1509"]
    assert result.total == pytest.approx(result.lenses[0].total * result.lenses[1].total)
    spectrum = bench.transmission_spectrum()
    at_field = spectrum.wavelengths_nm == 587.6
    assert spectrum.total[at_field] == pytest.approx(result.total)
    assert np.allclose(spectrum.total, spectrum.surfaces * spectrum.glass)


def test_turning_a_lens_round_changes_neither_number():
    bench = bench_with("AC254-100-A")
    before = bench.transmission().total, bench.dispersion().gdd_fs2
    bench.flip_lens(0)

    assert (bench.transmission().total, bench.dispersion().gdd_fs2) == pytest.approx(before)


def test_a_glass_without_absorption_data_is_said_to_absorb_nothing(capsys):
    result = bench_with("LA5010").transmission()  # a calcium fluoride lens

    assert not result.pieces[0].has_data
    assert result.pieces[0].internal_transmission == 1.0
    assert any("No absorption data" in note for note in result.notes)
    assert absorption_range_nm("CAF2") is None
    assert capsys.readouterr().out == ""  # nothing on the channel agents are spoken to on


def test_a_table_that_says_a_glass_absorbs_nothing_anywhere_is_no_data():
    """B270's in Zemax's catalogue is 1 at every wavelength, though the glass does absorb (#540)."""
    result = bench_with("ACL2520U").transmission()
    assert result.pieces[0].glass == "B270"
    assert not result.pieces[0].has_data
    assert any("No absorption data for B270" in note for note in result.notes)
    assert absorption_range_nm("B270") is None
    assert absorption_range_nm("N-BK7") is not None


def test_a_filled_gap_with_an_open_aperture_in_it_absorbs_once():
    """It counted twice: the aperture has no surface for the gap to end at."""
    bench = bench_with("LA1951")
    bench.add_lens("LA1951")
    state = bench.state()
    state.elements[1].z = state.elements[0].back_z + 10.0
    state.elements[0].medium_after = "WATER"
    state.image_z = state.elements[1].back_z + 40.0
    (whole,) = compute_transmission(state, 0).media
    assert whole.length_mm == pytest.approx(10.0)

    aperture = PlacedAperture(z=state.elements[0].back_z + 4.0, medium_after="WATER")
    state.elements.insert(1, aperture)
    parts = compute_transmission(state, 0).media
    assert [part.length_mm for part in parts] == pytest.approx([4.0, 6.0])


def test_tracing_a_glass_without_absorption_data_prints_nothing(capsys):
    """Optiland printed a warning there, on the MCP server's channel."""
    from raycrafter.core.optic_builder import _load_glass

    _load_glass.cache_clear()  # as in a new process
    bench_with("LA5010").summary()

    assert capsys.readouterr().out == ""


def test_paraxial_lenses_lose_and_disperse_nothing():
    bench = Bench(empty=True)
    bench.add_paraxial_lens(100.0)

    assert bench.transmission().total == 1.0
    assert bench.dispersion().gdd_fs2 == 0.0
    assert any("Paraxial" in note for note in bench.dispersion().notes)


def test_an_aperture_behind_the_lenses_does_not_hide_the_path():
    bench = bench_with("LA1509")
    bench.add_aperture(150.0, diameter_mm=0.0)

    assert not central_ray_path(bench.state()).unavailable_reason


def test_a_blocked_central_ray_gives_a_reason_not_a_number():
    bench = bench_with("LA1509")
    bench.set_field(0, offset_mm=100.0)

    transmission, dispersion = bench.transmission(), bench.dispersion()

    assert "blocked" in transmission.unavailable_reason and math.isnan(transmission.total)
    assert "blocked" in dispersion.unavailable_reason and math.isnan(dispersion.gdd_fs2)
    assert bench.transmission_spectrum().total.size == 0


def test_the_agent_tools_give_the_numbers():
    tools = DesignTools(OpticalModel())

    transmission = tools.get_transmission()
    dispersion = tools.get_dispersion(input_pulse_fs=100.0)

    assert 0.9 < transmission["total"] < 1.0 and len(transmission["surfaces"]) == 3
    assert dispersion["output_pulse_fs"] > 100.0
    assert dispersion["gdd_fs2"] == pytest.approx(
        sum(piece["gdd_fs2"] for piece in dispersion["glass"]), abs=0.1
    )


def test_the_report_lists_each_lens_once():
    page = build_report_html(OpticalModel())

    assert "Glass and coating transmission" in page and "Pulse dispersion" in page
    assert "<th>Reflected</th>" in page and "Glass GDD" in page
    assert "surface 3, coated" not in page  # one row per lens, not per surface


@pytest.mark.parametrize("material, wavelength_nm", [("BAF2", 800.0), ("SILICON", 1550.0)])
def test_absorption_data_far_from_the_wavelength_are_not_used(material, wavelength_nm):
    """Both are transparent there; their data are for other wavelengths."""
    piece = GlassPiece(0, "lens", material, 5.0)

    passed = internal_transmission(piece, np.array([wavelength_nm]))

    assert passed == pytest.approx(1.0)


def test_a_material_with_no_dispersion_formula_gives_no_gdd():
    assert np.isnan(group_velocity_dispersion("BOROFLOAT33", 800.0)[0])  # a table of measurements
    assert np.isfinite(group_velocity_dispersion("N-BK7", 800.0)[0])


@pytest.mark.parametrize(
    "material, dispersion_nm, absorption_nm",
    [
        ("CAF2", (230.0, 9700.0), None),  # a formula (Malitson 1963), no absorption data
        ("WATER", (182.0, 1129.0), (200.0, 200000.0)),  # its absorption is another data set's
        ("BOROFLOAT33", None, None),  # a table of measured points
        ("BD6", None, (2000.0, 14000.0)),  # a table with absorption data
    ],
)
def test_the_wavelengths_a_glasss_data_cover(material, dispersion_nm, absorption_nm):
    dispersion, absorption = dispersion_range_nm(material), absorption_range_nm(material)

    assert dispersion == (dispersion_nm and pytest.approx(dispersion_nm))
    assert absorption == (absorption_nm and pytest.approx(absorption_nm))
    assert has_dispersion_formula(material) == (dispersion_nm is not None)


def test_water_has_its_published_group_velocity_dispersion():
    """RayCrafter's water is Daimon and Masumura's formula (#186): about 25 fs^2/mm at 800 nm."""
    assert group_velocity_dispersion("WATER", 800.0)[0] == pytest.approx(24.9, abs=0.5)


def test_there_is_no_field_minus_one():
    with pytest.raises(IndexError):
        compute_transmission(Bench().state(), -1)


def test_a_closed_iris_blocks_the_ray_through_paraxial_lenses_too():
    bench = Bench(empty=True)
    bench.add_aperture(90.0, diameter_mm=0.0)
    bench.add_paraxial_lens(100.0, 100.0)

    assert "blocked" in bench.transmission().unavailable_reason


def test_a_wavelength_outside_a_glasss_formula_is_said():
    bench = bench_with("LA1509", 150.0)

    for result in (bench.polychromatic_spot(), bench.focal_shift()):
        assert any("outside the dispersion formula" in note for note in result.notes)
