"""The Seidel coefficients (#229) against paraxial formulas and the traced wavefront."""

import json
import re
from dataclasses import replace

import numpy as np
import pytest

from raycrafter.control.tool_names import READ_ONLY_TOOL_NAMES
from raycrafter.control.tools import DesignTools
from raycrafter.core import OpticalModel
from raycrafter.core.optic_builder import build_optic
from raycrafter.core.placement import make_lens
from raycrafter.core.seidel import BLACK_BOX_REASON, compute_seidel
from raycrafter.core.wavefront_map import compute_opd_fan

FRONT_RADIUS_MM = 51.51  # LA1509-A: plano-convex, f = 100 mm, convex side first


def singlet(beam_diameter_mm: float, field_angle_deg: float = 0.0) -> OpticalModel:
    """An LA1509-A with a collimated beam, and a second field at ``field_angle_deg``."""
    model = OpticalModel(empty=True)
    model.add_lens("LA1509-A")
    model.state.selected_field.diameter_mm = beam_diameter_mm
    if field_angle_deg:
        model.add_field().angle_deg = field_angle_deg
        model.select_field(0)
    model.autofocus()
    return model


def test_petzval_term_is_the_lagrange_invariant_squared_times_the_surface_power():
    # S4 = H^2 sum c (n' - n) / (n n'); the flat back adds nothing. With the stop at the lens
    # and a collimated beam of radius h at angle theta, H = h tan(theta).
    model = singlet(beam_diameter_mm=10.0, field_angle_deg=5.0)
    index = float(np.asarray(build_optic(model.state).surfaces.n(0.555))[1])
    invariant = 5.0 * np.tan(np.radians(5.0))
    expected = invariant**2 * (index - 1.0) / (index * FRONT_RADIUS_MM)

    result = compute_seidel(model.state)
    assert result.sums[3] == pytest.approx(expected, rel=1e-3)
    assert result.terms[1, 3] == pytest.approx(0.0, abs=1e-12)  # the flat face


def test_axial_colour_is_the_thin_lens_value():
    # Welford's C_L = h^2 phi / V for a thin lens; the 3.6 mm thick LA1509-A is within 1 %.
    # The sign is Zemax's, minus Welford's (#232): negative for a positive lens.
    model = singlet(beam_diameter_mm=10.0)
    for wavelength_nm in (486.13, 656.27):
        model.add_field().wavelength_nm = wavelength_nm
    model.select_field(0)
    abbe_number = 64.17  # N-BK7 across F and C
    result = compute_seidel(model.state)
    assert result.colour_wavelengths_nm == (486.13, 656.27)
    assert result.sums[5] == pytest.approx(-(5.0**2) / 100.0 / abbe_number, rel=0.01)


def test_spherical_term_is_the_traced_wavefront_at_paraxial_focus():
    # W040 = S1 / 8 is the wavefront error at the rim of the pupil, measured from the paraxial
    # focus. Our OPD has Zemax's sign, which is W's (#505: Zemax's own Seidel W040 and Zernike
    # Z11 have the same sign, +113 and +9.4 waves for 100mm_TL_biconvex in the evaluation).
    model = singlet(beam_diameter_mm=6.0)
    from raycrafter.core.optic_builder import build_optic_for_beam

    heights, slopes = build_optic_for_beam(
        model.state, model.state.selected_field
    ).paraxial.marginal_ray()
    last_height, last_slope = np.ravel(heights)[-2], np.ravel(slopes)[-2]
    model.state.image_z = model.state.last_back_z() - last_height / last_slope

    w040 = compute_seidel(model.state).wavefront_coefficients_waves["W040"]
    rim_opd = compute_opd_fan(model.state).tangential_waves[0, 0]
    assert w040 > 0.0  # undercorrected, as a simple positive lens is
    assert rim_opd == pytest.approx(w040, rel=0.01)


# ------------------------------------------------------- the evaluation plane (#249)


def two_singlets() -> OpticalModel:
    """An LA1509-A, then a second one 60 mm behind it, with a beam at 0 and 4 degrees."""
    model = OpticalModel(empty=True)
    model.add_lens("LA1509-A")
    model.state.selected_field.diameter_mm = 8.0
    model.add_field().angle_deg = 4.0
    model.select_field(0)
    model.insert_element(model.make_lens("LA1509-A", model.state.lenses[0].back_z + 60.0))
    model.autofocus()
    return model


def first_singlet_alone() -> OpticalModel:
    alone = OpticalModel(empty=True)
    alone.add_lens("LA1509-A")
    alone.state.selected_field.diameter_mm = 8.0
    alone.add_field().angle_deg = 4.0
    alone.select_field(0)
    return alone


def test_the_seidel_sums_at_a_plane_are_those_of_the_surfaces_in_front_of_it():
    model = two_singlets()
    whole = compute_seidel(model.state)
    first_lens_only = compute_seidel(first_singlet_alone().state)  # its own optic

    model.set_evaluation_plane(model.state.lenses[0].back_z + 30.0)  # in the gap
    at_plane = compute_seidel(model.evaluated_state())

    assert len(at_plane.surface_labels) == 2 and len(whole.surface_labels) == 4
    assert at_plane.terms == pytest.approx(whole.terms[:2], rel=1e-9, abs=1e-12)
    assert at_plane.terms == pytest.approx(first_lens_only.terms, rel=1e-6, abs=1e-12)
    assert at_plane.evaluation_plane.startswith("at the evaluation plane")
    assert whole.evaluation_plane == ""
    # Moving the plane along the gap changes nothing: the sums say nothing of where it is.
    model.set_evaluation_plane(model.state.lenses[0].back_z + 10.0)
    assert compute_seidel(model.evaluated_state()).terms == pytest.approx(at_plane.terms)


def test_a_plane_behind_the_last_lens_gives_the_whole_designs_sums():
    model = two_singlets()
    model.set_evaluation_plane(model.state.lenses[1].back_z + 20.0)
    at_plane = compute_seidel(model.evaluated_state())
    assert at_plane.terms == pytest.approx(compute_seidel(model.state).terms)
    assert at_plane.evaluation_plane


def test_the_stop_behind_the_plane_still_sets_the_pupil():
    model = two_singlets()
    plain = compute_seidel(model.state)  # the first lens's front is the stop
    gap_middle = model.state.lenses[0].back_z + 40.0
    model.insert_element(model.make_aperture(gap_middle, 6.0))
    stop = next(n for n, e in enumerate(model.state.elements) if e.z == gap_middle)
    model.set_stop(stop)
    model.set_fields_fill_stop(True)
    stopped = compute_seidel(model.state)
    model.set_evaluation_plane(model.state.lenses[0].back_z + 20.0)  # in front of the stop
    at_plane = compute_seidel(model.evaluated_state())
    assert len(at_plane.surface_labels) == 2
    assert at_plane.terms == pytest.approx(stopped.terms[:2], rel=1e-9, abs=1e-12)
    assert not np.allclose(stopped.terms[:2], plain.terms[:2])  # the stop matters to coma


def test_an_ideal_lens_behind_the_plane_does_not_matter_to_the_rows_in_front():
    model = two_singlets()
    first_back = model.state.lenses[0].back_z
    model.insert_element(model.make_paraxial_lens(80.0, model.state.lenses[1].back_z + 30.0, 25.4))
    whole = compute_seidel(model.state)
    assert whole.surface_labels[-1] == "Paraxial f=+80 mm"
    assert whole.terms[-1] == pytest.approx(np.zeros(7), abs=1e-15)
    model.set_evaluation_plane(first_back + 20.0)
    at_plane = compute_seidel(model.evaluated_state())
    assert at_plane.unavailable_reason == ""
    assert at_plane.terms == pytest.approx(
        compute_seidel(first_singlet_alone().state).terms, rel=1e-6, abs=1e-12
    )


def with_box_behind(wavelength_nm: float = 850.0):
    """``two_singlets`` at the box's wavelength, and the same with a black box (an LSM54-850)
    30 mm behind the second lens, the image after it. Returns (without, with) models."""
    from raycrafter.lenscatalog import vendors

    def at_wavelength(model: OpticalModel) -> OpticalModel:
        for light in model.state.fields:
            light.wavelength_nm = wavelength_nm
        return model

    plain = at_wavelength(two_singlets())
    boxed = at_wavelength(two_singlets())
    box = make_lens(
        vendors.load_catalog()["Thorlabs LSM54-850"], plain.state.lenses[1].back_z + 30.0
    )
    boxed.insert_element(box)
    boxed.state.image_z = box.back_z + 40.0  # the light is no use to autofocus here
    return plain, boxed


def test_a_black_box_behind_the_plane_does_not_matter_to_the_rows_in_front():
    plain, boxed = with_box_behind()
    assert compute_seidel(boxed.state).unavailable_reason == BLACK_BOX_REASON  # in the path
    boxed.set_evaluation_plane(boxed.state.lenses[1].back_z + 10.0)  # between lens and box
    plain.set_evaluation_plane(plain.state.lenses[1].back_z + 10.0)
    at_plane = compute_seidel(boxed.evaluated_state())
    assert at_plane.unavailable_reason == ""
    assert len(at_plane.surface_labels) == 4
    assert at_plane.terms == pytest.approx(
        compute_seidel(plain.evaluated_state()).terms, rel=1e-6, abs=1e-12
    )


def test_a_black_box_in_front_of_the_plane_is_still_refused():
    _plain, boxed = with_box_behind()
    boxed.set_evaluation_plane(boxed.state.lenses[2].back_z + 10.0)  # behind the box
    result = compute_seidel(boxed.evaluated_state())
    assert result.unavailable_reason == BLACK_BOX_REASON
    assert result.terms.size == 0


# ---------------------------------------------------------------- even asphere's r^4 term (#237)


def asphere_model(beam_diameter_mm: float, flipped: bool = False) -> OpticalModel:
    """A Thorlabs AL2550G-A (an even asphere, A4 = 3.04e-6 mm^-3) under a collimated beam at
    532 nm, with a second field at 1 degree: the setup of the evaluation's Zemax runs."""
    model = OpticalModel(empty=True)
    model.add_lens("AL2550G-A")
    light = model.state.selected_field
    light.diameter_mm = beam_diameter_mm
    light.wavelength_nm = 532.0
    model.add_field().angle_deg = 1.0
    model.select_field(0)
    if flipped:
        model.flip_lens(0)
    return model


# Zemax's Seidel table (OpticStudio, "Seidel Coefficients", S1, S2, S3, S4, S5 per surface) for
# the same designs, from the evaluation repo's asphere_AL2550G and asphere_AL2550G_flipped runs.
ZEMAX_AL2550G = [
    [-0.027542, 0.004244, 0.000214, 0.000325, 0.000027],
    [0.027483, -0.002665, 0.000258, 0.0, -0.000025],
]
ZEMAX_AL2550G_FLIPPED = [  # the stop is on the flat face, so the asphere is behind the stop
    [0.0, 0.0, 0.0, 0.0, 0.000018],
    [0.066625, -0.003671, 0.000130, 0.000144, -0.000011],
]


@pytest.mark.parametrize(
    ("flipped", "beam_diameter_mm", "zemax"),
    [(False, 18.0, ZEMAX_AL2550G), (True, 12.0, ZEMAX_AL2550G_FLIPPED)],
    ids=["aspheric face at the stop", "aspheric face behind the stop"],
)
def test_an_asphere_matches_zemaxs_seidel_table_surface_by_surface(
    flipped, beam_diameter_mm, zemax
):
    # Optiland counts only the conic constant, so S1 of the front surface was -0.110 instead of
    # Zemax's -0.0275 (the r^4 term is -0.0829); behind the stop the term also enters S2, S3, S5.
    model = asphere_model(beam_diameter_mm, flipped)
    result = compute_seidel(model.state)
    assert result.terms[:, :5] == pytest.approx(np.array(zemax), abs=1.5e-6)


def test_an_aspheric_r4_term_acts_as_the_conic_constant_that_has_the_same_sag():
    # To fourth order in r, A4 r^4 is the sag change of K -> K + 8 A4 / C^3, so the two lenses
    # have the same third-order sums, whichever side the stop is on (S1, S2, S3, S5 all differ
    # from the sphere's once the asphere is behind the stop).
    for flipped in (False, True):
        asphere = asphere_model(10.0, flipped)
        equivalent = asphere_model(10.0, flipped)
        lens = equivalent.state.lenses[0]
        for number, surface in enumerate(lens.surfaces):
            quartic = surface.aspheric_coefficients[1] if surface.aspheric_coefficients else 0.0
            if quartic:
                curvature = 1.0 / surface.radius
                lens.surfaces[number] = replace(
                    surface,
                    conic=surface.conic + 8.0 * quartic / curvature**3,
                    aspheric_coefficients=(),
                )
        assert compute_seidel(asphere.state).terms == pytest.approx(
            compute_seidel(equivalent.state).terms, rel=1e-9, abs=1e-12
        )


def test_a_flat_aspheric_face_adds_8_a4_dn_h4_spherical_aberration():
    # A plane has no spherical part and no curvature to put in the conic form, so its S1 is the
    # r^4 term alone: 8 A4 (n' - n) h^4, with h the marginal ray height (the stop is the face).
    quartic_per_mm3 = 2.0e-6
    model = asphere_model(10.0, flipped=True)  # the flat face first: it is the stop
    lens = model.state.lenses[0]
    # The prescription is the unflipped lens's; its back is the flat face once flipped, and a
    # coefficient given the other way round is the sag measured from the other side.
    lens.surfaces[1] = replace(lens.surfaces[1], aspheric_coefficients=(0.0, -quartic_per_mm3))
    index = float(np.asarray(build_optic(model.state).surfaces.n(0.532))[1])
    expected = 8.0 * quartic_per_mm3 * (index - 1.0) * 5.0**4

    assert compute_seidel(model.state).terms[0, 0] == pytest.approx(expected, rel=1e-3)


# ------------------------------------------------- a stop behind an intermediate image


# Zemax's Seidel sums (S1 to S5) of the evaluation's evaluation_plane_stop_behind: the stop is
# behind the first lens's focus, so it is an inverted image of the entrance pupil.
ZEMAX_STOP_BEHIND_FOCUS = [0.001617, 0.000814, 0.000443, 0.000009, 0.000271]


def test_a_stop_behind_an_intermediate_image_keeps_zemaxs_signs_of_coma_and_distortion():
    """Optiland's paraxial marginal ray is positive at the stop, so through a stop that images
    the entrance pupil inverted it starts below the axis; Welford's (and Zemax's) starts above
    it. S2, S5 and CT are odd in the marginal ray and came out with the wrong sign."""
    model = OpticalModel(empty=True)
    model.add_lens("AC254-200-A")
    model.move_element(0, 50.0)
    model.state.image_z = 575.0
    model.insert_element(model.make_lens("AC254-080-A", 400.0))
    model.insert_element(model.make_aperture(300.0, 3.0))
    stop = next(n for n, e in enumerate(model.state.elements) if e.z == 300.0)
    model.set_stop(stop)
    model.set_fields_fill_stop(True)
    model.state.selected_field.diameter_mm = 8.0
    model.state.selected_field.wavelength_nm = 550.0
    model.add_field().angle_deg = 0.25
    model.select_field(0)
    result = compute_seidel(model.state)
    assert result.sums[:5] == pytest.approx(ZEMAX_STOP_BEHIND_FOCUS, abs=1.5e-6)


def test_the_report_card_shows_only_the_sums_until_the_full_report_button_is_pressed():
    from raycrafter.report.aberration_report import seidel_card

    body = seidel_card(two_singlets().state)["body"]
    sums_part, full_part = body.split('<div class="seidel-full"')
    assert "<b>Sum</b>" in sums_part
    # No per-surface rows by default.
    assert "Surface (mm)" not in sums_part and "<th>(mm)</th>" in sums_part
    assert 'class="seidel-toggle" aria-expanded="false"' in sums_part
    assert "Full report" in sums_part
    # The per-surface table is in the page (saved and printed files work) but hidden.
    assert " hidden>" in full_part.split("<svg")[0]
    assert "Surface (mm)" in full_part


def test_bench_seidel_gives_each_surface_and_the_sums_in_mm_and_waves():
    from raycrafter import Bench

    result = Bench().seidel()
    assert result.surface_labels == ["ACT508-200-A s1", "ACT508-200-A s2", "ACT508-200-A s3"]
    assert result.terms.shape == (3, 7)
    # The waves of each surface add up to those of the sums, and are the sums' S over lambda.
    assert result.waves_by_surface.sum(axis=0) == pytest.approx(
        list(result.wavefront_coefficients_waves.values())
    )
    assert result.wavefront_coefficients_waves["W040"] == pytest.approx(
        result.sums[0] / 8.0 / (result.wavelength_nm * 1e-6)
    )
    as_dict = result.to_dict()
    assert as_dict["wavelength_nm"] == result.wavelength_nm
    assert [row["surface"] for row in as_dict["surfaces"]] == result.surface_labels
    assert as_dict["sums"]["S1"] == pytest.approx(result.sums[0])
    assert as_dict["sums"]["W220"] == pytest.approx(
        (result.sums[2] + result.sums[3]) / 4.0 / (result.wavelength_nm * 1e-6)
    )
    assert as_dict["note"] == "" and json.dumps(as_dict)


def test_seidel_getter_and_tool_give_a_plain_paraxial_lens_its_row_of_zeros():
    from raycrafter import Bench

    bench = Bench()
    bench.replace_lens(0, paraxial_focal_length_mm=100)
    result = bench.seidel()
    assert result.unavailable_reason == "" and result.terms == pytest.approx(np.zeros((1, 7)))
    tools = DesignTools(OpticalModel())
    tools.replace_lens(0, paraxial_focal_length_mm=100.0)
    reply = tools.get_seidel()
    assert reply["note"] == "" and reply["surfaces"][0]["surface"] == "Paraxial f=+100 mm"


def test_get_seidel_tool_matches_the_bench_and_is_offered_to_agents():
    tools = DesignTools(two_singlets())
    result = compute_seidel(tools.model.state)
    reply = tools.get_seidel()
    assert "get_seidel" in READ_ONLY_TOOL_NAMES
    assert reply["sums"]["S1"] == pytest.approx(result.sums[0])
    assert reply["sums"]["W040"] == pytest.approx(result.wavefront_coefficients_waves["W040"])
    assert len(reply["surfaces"]) == 4 and json.dumps(reply)


def test_the_report_card_is_in_one_unit_at_a_time_chart_and_table():
    from raycrafter.report.aberration_report import seidel_card

    body = seidel_card(two_singlets().state)["body"]
    assert body.count('class="seidel-units"') == 1  # one switch for the whole card
    sums_part, full_part = body.split('<div class="seidel-full"')
    for part in (sums_part, full_part):
        # A view in mm, shown, and one in waves, hidden (report.js swaps them), each a chart
        # and a table of its own unit only.
        in_mm, in_waves = part.split('<div class="seidel-view" data-units="waves" hidden>')
        in_mm = in_mm.split('<div class="seidel-view" data-units="mm">')[1]
        assert in_mm.count("<svg") == 1 and in_waves.count("<svg") == 1
        assert "(mm)</th>" in in_mm and "W040</th>" not in in_mm
        assert ">CL</th>" in in_mm
        assert "W040</th>" in in_waves and "S1</th>" not in in_waves and "(mm)" not in in_waves
        assert ">CL</th>" not in in_waves
    assert "waves at 550 nm" in sums_part or "(waves at " in sums_part
    assert "W040 spherical" in sums_part and "W311 distortion" in sums_part
    assert "Surface (waves at " in full_part


def test_the_report_cards_tables_are_in_even_columns_of_one_number_format():
    from raycrafter.report.aberration_report import _number_text, seidel_card

    body = seidel_card(two_singlets().state)["body"]
    assert body.count('class="data numbers full-row seidel-table"') == 4  # mm, waves; sums, full
    waves_table = body.split('data-units="waves" hidden>')[1].split("</table>")[0]
    numbers = [cell for cell in re.findall(r"<td>(?:<b>)?([^<]*)", waves_table)[1:] if cell]
    assert all(re.fullmatch(r"[+-]\d+\.\d{4}", number) for number in numbers), numbers
    # A value that rounds to zero reads +0 in either unit, never -0.
    assert _number_text(-1e-9, "+.4f") == "+0.0000"
    assert _number_text(-0.0, "+.3e") == "+0.000e+00"
    assert _number_text(-0.25, "+.4f") == "-0.2500"


@pytest.mark.parametrize("fraction", [0.5, 0.677])
def test_the_coefficients_follow_the_part_of_the_stop_the_fields_fill(fraction):
    # #573: the Seidel system took its pupil from the stop's whole radius, not the part the
    # fields fill (``stop_fill_fraction``), so S1 was 4.75 times too big at a fraction of 0.677
    # (evaluation #235). With the marginal ray's height h set by the fraction, S1 goes as h^4,
    # S2 as h^3, S3 and S4 as h^2 (the field angle is the same) and S5 as h.
    def sums(stop_fill_fraction: float) -> np.ndarray:
        model = singlet(beam_diameter_mm=10.0, field_angle_deg=5.0)
        model.set_stop(0)
        model.set_fields_fill_stop(True)
        model.set_stop_fill_fraction(stop_fill_fraction)
        model.select_field(1)
        return compute_seidel(model.state).sums

    whole, part = sums(1.0), sums(fraction)

    for term, power in enumerate((4, 3, 2, 2, 1)):
        assert part[term] == pytest.approx(whole[term] * fraction**power, rel=1e-3)
