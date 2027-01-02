"""A packaged black box as a part on the bench (#266): catalogue, build, checks and file."""

from __future__ import annotations

import numpy as np
import pytest

from raycrafter.core import project_file, zmx_export
from raycrafter.core.assemblies import flip_lens
from raycrafter.core.black_box_notes import (
    black_box_notes,
    black_box_warnings,
    past_vendor_field,
)
from raycrafter.core.element_drawing import lens_outline
from raycrafter.core.optic_builder import build_optic
from raycrafter.core.placement import make_lens
from raycrafter.core.project_file import ProjectFileError
from raycrafter.core.ray_launch import (
    launch_rays,
    trace_rays,
)
from raycrafter.core.seidel import BLACK_BOX_REASON, compute_seidel
from raycrafter.core.state import BeamField, OpticalState
from raycrafter.core.tolerances import BLACK_BOX_BASIS, lens_tolerances
from raycrafter.lenscatalog import vendors, whitebox
from raycrafter.lenscatalog.catalog import MICROSCOPE_OBJECTIVES, SCAN_LENSES, TUBE_LENSES
from tests.act508 import act508_model

PART = "Thorlabs LSM54-850"
INPUT_PLANE_Z_MM = 0.0  # where the bench puts the box's input plane (the scan mirror)


def bench(*angles_deg: float, wavelength_nm: float = 850.0) -> OpticalState:
    """The LSM54-850 with its input plane at z = 0, an 8 mm beam at each angle, and the image
    where the vendor's file has it."""
    surrogate = whitebox.surrogate(PART)
    box = make_lens(vendors.load_catalog()[PART], INPUT_PLANE_Z_MM + surrogate.lens_front_z_mm)
    beams = [
        BeamField(diameter_mm=8.0, angle_deg=angle, wavelength_nm=wavelength_nm)
        for angle in angles_deg
    ]
    return OpticalState(
        elements=[box], image_z=INPUT_PLANE_Z_MM + surrogate.image_z_mm, fields=beams
    )


def test_the_packaged_boxes_are_listed_under_whitebox_by_maker_and_part():
    entries = whitebox.load_lenses()
    assert set(entries) == {
        "Pacific Optica Avocado",
        "Pacific Optica Cousa",
        "Thorlabs FTH100-1064",
        "Thorlabs LSM04-BB",
        "Thorlabs LSM54-1050",
        "Thorlabs LSM54-850",
        "Thorlabs SL50-2P2",
        "Thorlabs TL200-2P2",
    }
    entry = vendors.load_catalog()[PART]
    assert entry.vendor == "Whitebox"
    assert entry.category == SCAN_LENSES
    assert entry.coating_range_nm == pytest.approx((750.0, 1070.0))
    assert entry.focal_length == pytest.approx(
        whitebox.surrogate(PART).paraxial(0.85)["effective_focal_length_mm"], rel=1e-3
    )


def test_the_tube_and_f_theta_lenses_have_the_vendors_focal_lengths():
    """Thorlabs' TL200-2P2 and FTH100-1064: Zemax's own EFFL of their files."""
    catalog = vendors.load_catalog()
    tube, scan = catalog["Thorlabs TL200-2P2"], catalog["Thorlabs FTH100-1064"]
    assert (tube.category, scan.category) == (TUBE_LENSES, SCAN_LENSES)
    assert tube.coating_range_nm == pytest.approx((680.0, 1600.0))
    assert scan.coating_range_nm == pytest.approx((1062.0, 1066.0))
    for part, um, zemax_mm in (
        ("Thorlabs TL200-2P2", 0.8, 200.034556),
        ("Thorlabs FTH100-1064", 1.064, 100.008015),
    ):
        fitted = whitebox.surrogate(part).paraxial(um)["effective_focal_length_mm"]
        assert fitted == pytest.approx(zemax_mm, rel=1e-6)
    assert whitebox.facing_text("Thorlabs TL200-2P2", False) == "objective side faces the light"


def test_the_cousa_objective_is_a_microscope_objective_with_the_vendors_focal_length():
    """Pacific Optica's Cousa (evaluation #26): its Zemax file gives EFL 20.0097 mm at 920 nm."""
    part = "Pacific Optica Cousa"
    entry = vendors.load_catalog()[part]
    assert (entry.vendor, entry.category) == ("Whitebox", MICROSCOPE_OBJECTIVES)
    assert entry.coating_range_nm == pytest.approx((405.0, 1300.0))
    # The listed focal length is at the file's middle wavelength (its 17th of 32, 0.80 um, since
    # the file now holds the visible too: 20.004 mm; before, 1.046 um of the infrared: 20.028)
    assert entry.focal_length == pytest.approx(20.004, abs=1e-3)
    surrogate = whitebox.surrogate(part)
    assert surrogate.paraxial(0.92)["effective_focal_length_mm"] == pytest.approx(20.0097, abs=1e-3)
    # Fitted at polynomial order 12 to a 13 mm beam and 8.5 degrees over 405 to 1300 nm, so that
    # its held-out path error is no larger than that of the earlier fit to 7 degrees (order 11)
    choice = surrogate.source["transfer_order"]
    assert choice["order"] == 12
    assert choice["path_max_waves_by_order"]["12"] <= choice["target_waves"] == 1e-3


def test_the_avocado_objective_has_the_focal_length_and_field_of_its_makers_file():
    """Pacific Optica's Avocado: OpticStudio gives its file an EFL of 16.860375 mm at 920 nm."""
    part = "Pacific Optica Avocado"
    entry = vendors.load_catalog()[part]
    assert (entry.vendor, entry.category) == ("Whitebox", MICROSCOPE_OBJECTIVES)
    assert entry.coating_range_nm == pytest.approx((405.0, 1300.0))
    surrogate = whitebox.surrogate(part)
    focal_length_mm = surrogate.paraxial(0.92)["effective_focal_length_mm"]
    assert focal_length_mm == pytest.approx(16.860375, abs=1e-4)
    # The NA its maker states fills the 20 mm beam of its file
    assert 2 * focal_length_mm * whitebox.numerical_aperture(part) == pytest.approx(20.0, rel=0.02)
    assert surrogate.vendor_field_deg == 4.0


def test_the_avocado_stops_light_at_the_stop_between_its_two_groups():
    """On axis the stop passes a beam of 10 mm radius at 920 nm, and nothing wider."""
    surrogate = whitebox.surrogate("Pacific Optica Avocado")
    rays = np.array([[0.0, height, 0.0, 0.0] for height in (9.95, 10.05, -9.95, -10.05)])
    assert surrogate.at(0.92).clipping.blocked(rays).tolist() == [False, True, False, True]


def test_the_avocado_sends_the_4_degree_chief_ray_where_opticstudio_does():
    """The ray through the middle of the stop inside: OpticStudio's heights where it enters and leaves."""
    surrogate = whitebox.surrogate("Pacific Optica Avocado")
    chief = np.array([[0.0, -0.6906472988, 0.0, np.sin(np.radians(4.0))]])
    out, _ = surrogate.at(0.92).transfer(chief)
    assert out[0, 1] == pytest.approx(1.1044836405, abs=1e-5)


def test_cousa_is_placed_on_a_bench_and_traces_a_beam_to_its_focus():
    part = "Pacific Optica Cousa"
    surrogate = whitebox.surrogate(part)
    box = make_lens(vendors.load_catalog()[part], INPUT_PLANE_Z_MM + surrogate.lens_front_z_mm)
    state = OpticalState(
        elements=[box],
        image_z=INPUT_PLANE_Z_MM + surrogate.image_z_mm,
        fields=[BeamField(diameter_mm=20.0, angle_deg=0.0, wavelength_nm=920.0)],
    )
    optic = build_optic(state)
    assert box.is_black_box
    assert float(optic.paraxial.f2()) == pytest.approx(20.0097, abs=1e-3)
    # A collimated beam of the file's own width reaches the image (about 20 mm behind the box)
    rays = trace_rays(
        optic, launch_rays(state, state.fields[0], optic, np.array([0.0, 0.9]), np.zeros(2))
    )
    assert np.all(np.isfinite(np.asarray(rays.y)))
    assert np.abs(np.asarray(rays.y)).max() < 0.05


def test_cousa_refuses_a_beam_outside_405_to_1300_nm_and_accepts_every_one_between():
    part = "Pacific Optica Cousa"
    model = act508_model()
    model.state.fields[0].wavelength_nm = 555.0
    model.add_lens(part)  # the default beam is in the visible band (#299)

    for outside_nm in (400.0, 1350.0):
        with pytest.raises(ValueError, match=f"a beam is at {outside_nm:g} nm"):
            model.set_field_value(0, "wavelength_nm", outside_nm)
    with pytest.raises(ValueError, match="known only from 405 to 1300 nm"):
        model.set_field_value(0, "wavelength_nm", 1350.0)
    assert model.state.fields[0].wavelength_nm == 555.0  # put back
    # Rob's wavelengths of #299, and the 780 to 800 nm that was once a gap between two bands
    for inside_nm in (450.0, 510.0, 650.0, 780.0, 785.0, 790.0, 795.0, 800.0, 920.0):
        model.set_field_value(0, "wavelength_nm", inside_nm)


def test_a_box_is_as_long_as_its_body():
    surrogate = whitebox.surrogate(PART)
    box = bench(0.0).elements[0]
    assert box.is_black_box
    assert box.thickness == pytest.approx(surrogate.body_length_mm)
    assert [surface.radius for surface in box.surfaces] == [np.inf, np.inf]


def test_the_bench_gives_the_surrogates_focal_length_and_rays():
    surrogate = whitebox.surrogate(PART)
    state = bench(0.0, 10.0)
    optic = build_optic(state)
    assert float(optic.paraxial.f2()) == pytest.approx(
        surrogate.paraxial(0.85)["effective_focal_length_mm"], rel=1e-9
    )

    # The chief ray at 10 degrees, through the surrogate by hand, to the image
    rays = trace_rays(optic, launch_rays(state, state.fields[1], optic, np.zeros(1), np.zeros(1)))
    sine = np.sin(np.radians(10.0))
    out, _ = surrogate.at(0.85).transfer(np.array([[0.0, 0.0, 0.0, sine]]))
    cos_z = np.sqrt(1.0 - out[0, 3] ** 2)
    expected_y = (
        out[0, 1] + (surrogate.image_z_mm - surrogate.output_plane_z_mm) * out[0, 3] / cos_z
    )
    assert float(np.asarray(rays.y)[0]) == pytest.approx(expected_y, abs=1e-9)


def test_a_box_and_a_beam_it_has_no_data_for_are_never_together():
    model = act508_model()
    model.state.fields[0].wavelength_nm = 555.0
    with pytest.raises(ValueError, match="known only from 750 to 1070 nm"):
        model.add_lens(PART)

    model.set_field_value(0, "wavelength_nm", 850.0)
    model.add_lens(PART)
    with pytest.raises(ValueError, match="a beam is at 600 nm"):
        model.set_field_value(0, "wavelength_nm", 600.0)
    assert model.state.fields[0].wavelength_nm == 850.0  # put back


def test_rays_outside_the_fit_are_said_to_be_lost():
    assert black_box_warnings(bench(0.0, 10.0)) == []
    warnings = black_box_warnings(bench(0.0, 25.0))  # sin 25 deg is beyond the fit's 0.30
    assert len(warnings) == 1
    assert warnings[0].startswith("Field 1: LSM54-850: field 25.0° beyond the fitted ")
    assert warnings[0].endswith("; 100 % of its light is outside the fit and not traced on")


def test_a_box_cannot_be_exported_or_given_seidel_sums():
    state = bench(0.0)
    flip_lens(state, 0)  # turned round (#299): still no ZMX file, and no Seidel sums
    with pytest.raises(ValueError, match="cannot be written to a ZMX file"):
        zmx_export.save_zmx(state, "never_written.zmx")
    assert compute_seidel(state).unavailable_reason == BLACK_BOX_REASON


def test_only_how_a_box_is_mounted_is_toleranced():
    tolerances = lens_tolerances(bench(0.0), 0)
    for name in ("focal_length_percent", "centre_thickness_mm", "wedge_deg"):
        assert getattr(tolerances, name) == 0.0
        assert tolerances.basis[name] == BLACK_BOX_BASIS


def test_a_file_with_a_box_this_raycrafter_lacks_is_refused(tmp_path):
    path = tmp_path / "box.raycrafter"
    project_file.save_project(bench(0.0), path)
    path.write_text(path.read_text().replace(PART, "Acme XYZ-1"))
    with pytest.raises(ProjectFileError, match="'Acme XYZ-1', which this RayCrafter does not have"):
        project_file.load_project(path)


def test_a_box_is_drawn_as_a_box_that_narrows_towards_its_output():
    box = bench(0.0).elements[0]
    ((body_z, body_y),) = lens_outline(box).bodies
    assert set(np.round(body_z, 9)) == {
        round(box.z, 9),
        round(box.z + 0.7 * box.thickness, 9),
        round(box.back_z, 9),
    }
    assert body_y.max() == pytest.approx(box.semi_aperture)  # full width at the input end
    assert body_y[body_z == body_z.max()].max() == pytest.approx(0.6 * box.semi_aperture)


def test_a_scripts_summary_says_which_rays_a_box_does_not_trace_on():
    """Release review: MCP get_summary and the window gave these warnings, Bench.summary did
    not, so a script read the lost rays' smaller spot as the lens's."""
    from raycrafter import Bench

    script_bench = Bench(empty=True)
    script_bench.set_field(0, wavelength_nm=850.0, diameter_mm=8.0)
    script_bench.add_lens(PART)
    assert script_bench.summary().warnings == []
    script_bench.add_field(angle_deg=25.0)  # sin 25 deg is beyond the fit's 0.30
    (warning,) = script_bench.summary().warnings
    assert warning.startswith("Field 1: LSM54-850: field 25.0° beyond the fitted ")
    assert "100 % of its light" in warning


SCAN_LENS = "Thorlabs SL50-2P2"  # fitted to 16.5 degrees, beyond the vendor file's 11.5


def scan_lens_bench(*angles_deg: float, diameter_mm: float = 8.0) -> OpticalState:
    surrogate = whitebox.surrogate(SCAN_LENS)
    box = make_lens(vendors.load_catalog()[SCAN_LENS], INPUT_PLANE_Z_MM + surrogate.lens_front_z_mm)
    beams = [
        BeamField(diameter_mm=diameter_mm, angle_deg=angle, wavelength_nm=920.0)
        for angle in angles_deg
    ]
    return OpticalState(
        elements=[box], image_z=INPUT_PLANE_Z_MM + surrogate.image_z_mm, fields=beams
    )


def test_a_box_used_inside_the_vendors_range_has_no_note():
    assert black_box_notes(scan_lens_bench(0.0, 11.0)) == []


def test_a_beam_beyond_the_fitted_field_names_the_box_the_limit_and_the_numbers():
    """#575: a beam beyond the fit was dark without a word the status line could show."""
    (note,) = black_box_notes(scan_lens_bench(17.0))
    assert note.short == "SL50-2P2 field 17.0° > fit 16.5°"
    assert note.full.startswith("Field 0: SL50-2P2: field 17.0° beyond the fitted 16.5°")
    assert "100 % of its light" in note.full
    assert len(note.short) < 40  # it must fit the status line


def test_the_corner_of_a_square_scan_of_ten_degrees_gets_through_the_scan_lens():
    """#575: at 14.11 degrees it was beyond the fit (13.8), and nothing of it was traced."""
    state = scan_lens_bench(14.11, diameter_mm=4.0)
    assert [note.short for note in black_box_notes(state)] == [
        "SL50-2P2 field 14.1° > vendor 11.5° (extrapolated)"
    ]
    optic = build_optic(state)
    axis = np.linspace(-1.0, 1.0, 41)
    pupil_x, pupil_y = (values.ravel() for values in np.meshgrid(axis, axis))
    inside = np.hypot(pupil_x, pupil_y) <= 1.0
    rays = trace_rays(
        optic, launch_rays(state, state.fields[0], optic, pupil_x[inside], pupil_y[inside])
    )
    passed = np.isfinite(np.asarray(rays.y)) & (np.asarray(rays.i) > 0)
    # Zemax passes 796 of 1289 rays of this beam, 62 %, at every wavelength near 0.92 um
    assert passed.mean() == pytest.approx(0.62, abs=0.02)


def lsm54_1050_bench(*angles_deg: float) -> OpticalState:
    """The LSM54-1050 with its input plane at z = 0, a 6 mm beam at each angle and 1050 nm, and
    the image where the vendor's file has it."""
    part = "Thorlabs LSM54-1050"
    surrogate = whitebox.surrogate(part)
    beams = [
        BeamField(diameter_mm=6.0, angle_deg=angle, wavelength_nm=1050.0) for angle in angles_deg
    ]
    box = make_lens(vendors.load_catalog()[part], surrogate.lens_front_z_mm)
    return OpticalState(elements=[box], image_z=surrogate.image_z_mm, fields=beams)


def test_the_lsm54_1050_focuses_as_in_zemax():
    """Zemax's own run of Thorlabs' file (evaluation, blackbox/LSM54-1050), at 1.05 um."""
    surrogate = whitebox.surrogate("Thorlabs LSM54-1050")
    assert surrogate.paraxial(1.05)["effective_focal_length_mm"] == pytest.approx(53.986766, 1e-6)
    assert surrogate.lens_front_z_mm == pytest.approx(17.8)  # scan mirror to body
    assert surrogate.image_z_mm - surrogate.output_plane_z_mm == pytest.approx(63.78843, abs=1e-5)

    state = lsm54_1050_bench(10.2530483272, 14.5)
    optic = build_optic(state)
    for beam, chief_mm in zip(state.fields, (9.649157862, 13.631641733), strict=True):
        rays = trace_rays(optic, launch_rays(state, beam, optic, np.zeros(1), np.zeros(1)))
        assert abs(float(np.asarray(rays.y)[0])) == pytest.approx(chief_mm, abs=1e-6)


def test_the_lsm54_1050_loses_its_beam_beyond_the_vendors_angles_and_says_so():
    """Zemax passes 786 of 1253 rays of a 6 mm beam at 20 degrees, 62.7 %."""
    assert black_box_notes(lsm54_1050_bench(14.0)) == []
    state = lsm54_1050_bench(14.5, 20.0, 23.0)
    optic = build_optic(state)
    axis = np.linspace(-1.0, 1.0, 41)
    pupil_x, pupil_y = (values.ravel() for values in np.meshgrid(axis, axis))
    inside = np.hypot(pupil_x, pupil_y) <= 1.0
    passed = []
    for beam in state.fields:
        rays = trace_rays(optic, launch_rays(state, beam, optic, pupil_x[inside], pupil_y[inside]))
        passed.append(float((np.isfinite(np.asarray(rays.y)) & (np.asarray(rays.i) > 0)).mean()))
    assert passed[0] == 1.0
    assert passed[1] == pytest.approx(0.627, abs=0.01)
    assert 0.0 < passed[2] < 0.2  # nearly out of sight, but inside the fit
    assert [note.short for note in black_box_notes(state) if note.short] == [
        "LSM54-1050 field 23.0° > vendor 14.5° (extrapolated)"
    ]
    entry = vendors.load_catalog()["Thorlabs LSM54-1050"]
    assert "35.4 mm" in entry.notes


def test_the_lsm54_1050_and_the_lsm54_850_have_the_same_optics():
    """Zemax's rays through Thorlabs' two files are identical; only the image plane is elsewhere."""
    longer, shorter = (whitebox.surrogate(f"Thorlabs LSM54-{band}") for band in (1050, 850))
    rays = np.array([[0.0, y, 0.0, m] for y in (-3.0, 0.0, 3.0) for m in (0.0, 0.12, 0.25)])
    for wavelength_um in (0.80, 0.92, 1.05):
        one, _ = longer.at(wavelength_um).transfer(rays)
        other, _ = shorter.at(wavelength_um).transfer(rays)
        np.testing.assert_allclose(one, other, rtol=0.0, atol=1e-9)
    assert shorter.image_z_mm - longer.image_z_mm == pytest.approx(0.12375, abs=1e-5)


# The largest angle (degrees) and beam radius (mm) of the rays each box was fitted to
FITTED_RANGE = {
    "Pacific Optica Avocado": (14.0, 13.0),
    "Pacific Optica Cousa": (8.5, 13.0),
    "Thorlabs FTH100-1064": (24.0, 9.0),
    "Thorlabs LSM04-BB": (16.0, 5.0),
    "Thorlabs LSM54-850": (21.0, 6.0),
    "Thorlabs LSM54-1050": (24.0, 6.0),
    "Thorlabs SL50-2P2": (16.5, 6.0),
    "Thorlabs TL200-2P2": (5.0, 16.0),
}


@pytest.mark.parametrize("part_number", sorted(whitebox.load_lenses()))
def test_each_box_reaches_its_range_and_is_drawn_wide_enough_for_its_light(part_number):
    surrogate = whitebox.surrogate(part_number)
    domain = surrogate.domain
    field_deg, radius_mm = FITTED_RANGE[part_number]
    assert np.degrees(np.arcsin(domain.sine)) == pytest.approx(field_deg)
    assert domain.radius_mm == pytest.approx(radius_mm)

    generator = np.random.default_rng(575)
    radius, sine = np.sqrt(generator.random((2, 50_000))) * [[domain.radius_mm], [domain.sine]]
    along, across = 2.0 * np.pi * generator.random((2, 50_000))
    rays = np.column_stack(
        [
            radius * np.cos(along),
            radius * np.sin(along),
            sine * np.cos(across),
            sine * np.sin(across),
        ]
    )
    middle = surrogate.wavelengths[len(surrogate.wavelengths) // 2]
    rays = rays[~middle.clipping.blocked(rays)]
    leaving, _ = middle.transfer(rays)
    _, drawn_mm = whitebox.body(part_number)
    assert np.hypot(leaving[:, 0], leaving[:, 1]).max() <= drawn_mm


def test_a_beam_between_the_vendors_range_and_the_fit_is_said_to_be_extrapolated():
    (note,) = black_box_notes(scan_lens_bench(12.6))
    assert note.short == "SL50-2P2 field 12.6° > vendor 11.5° (extrapolated)"
    assert "beyond the vendor file's 11.5°" in note.full and "fit" in note.full
    assert "not traced" not in note.full  # it is traced: only the fit is stretched


def test_light_at_the_vendors_own_largest_angle_is_within_its_data():
    assert black_box_notes(scan_lens_bench(11.5)) == []
    assert past_vendor_field(scan_lens_bench(0.0, 11.5)) is None
    assert past_vendor_field(scan_lens_bench(0.0, 11.6)) == ("SL50-2P2", 11.5)


def test_the_worst_field_is_the_one_the_status_line_shows():
    notes = black_box_notes(scan_lens_bench(17.0, 17.5))
    assert [bool(note.short) for note in notes] == [False, True]
    assert notes[1].short == "SL50-2P2 field 17.5° > fit 16.5°"


def test_the_share_is_of_the_beams_light_not_of_a_count_of_its_rays():
    """A beam 14.4 mm across into a pupil fitted to 12: the ring beyond the fit holds 1 - (5/6)^2
    = 31 % of the light, but most of a hexapolar pattern's rays are near the centre."""
    (note,) = black_box_notes(scan_lens_bench(0.0, diameter_mm=14.4))
    assert "beam radius 7.2 mm beyond the fitted 6.0 mm" in note.full
    share = float(note.full.split("; ")[1].split(" %")[0])
    assert share == pytest.approx(30.6, abs=1.5)
    assert note.short == "SL50-2P2 aperture 7.2 mm > fit 6.0 mm"
