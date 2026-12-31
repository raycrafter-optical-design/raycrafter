"""The top of the design report: key numbers and indicators that state their thresholds (stage 3)."""

import re
from types import SimpleNamespace

import numpy as np
import pytest

from raycrafter import Bench
from raycrafter.core import OpticalModel
from raycrafter.core.examples import parabolic_scan_engine
from raycrafter.core.placement import make_paraxial_lens
from raycrafter.report import build_report_html, report_header
from raycrafter.report.comparison_metrics import TRANSMISSION, design_metrics
from raycrafter.report.report_header import BEYOND, NEAR, UNASSESSED, WITHIN


def report_of_example(name: str) -> str:
    bench = Bench()
    bench.new_design(discard_unsaved=True, example=name)
    model = OpticalModel(catalog=bench._catalog, empty=True)
    model.state = bench._state()
    return build_report_html(model)


def sweep(strehl, angles=(0.0, 2.0), unavailable=""):
    return SimpleNamespace(
        strehl=np.array([strehl]), angles_deg=np.array(angles), unavailable_reason=unavailable
    )


def test_grading_uses_the_thresholds_in_the_right_direction():
    assert report_header.grade(0.5, (1.0, 3.0), False) == WITHIN
    assert report_header.grade(2.0, (1.0, 3.0), False) == NEAR
    assert report_header.grade(5.0, (1.0, 3.0), False) == BEYOND
    assert report_header.grade(0.85, (0.8, 0.5), True) == WITHIN
    assert report_header.grade(0.6, (0.8, 0.5), True) == NEAR
    assert report_header.grade(0.3, (0.8, 0.5), True) == BEYOND


def test_the_strehl_indicator_names_the_number_the_angle_and_the_rule():
    below = report_header.strehl_indicator(sweep([0.95, 0.62]))
    assert below.status == NEAR
    assert "0.62" in below.sentence and "2°" in below.sentence
    assert "below the 0.8 usually called diffraction-limited" in below.sentence
    assert report_header.strehl_indicator(sweep([0.95, 0.9])).status == WITHIN


def test_a_strehl_too_aberrated_to_compute_counts_as_the_worst_and_says_so():
    result = report_header.strehl_indicator(sweep([0.95, np.nan]))
    assert result.status == BEYOND and "too large" in result.sentence


def test_a_strehl_too_aberrated_to_compute_gives_the_rms_wavefront_error_there():
    swept = sweep([0.95, np.nan])
    swept.rms_waves = np.array([[0.1, 3.34]])
    result = report_header.strehl_indicator(swept)
    assert "cannot be computed at 2° (RMS wavefront error 3.3 waves)" in result.sentence


def test_a_field_only_bounded_above_counts_as_the_worst():
    """#551 review: a field too aberrated to work out whose bound (0.5) says little may be worse
    than a computed 0.3: it counts as the worst, as before #551. One known to be about 0 (strehl
    0) is below any computed value; of several, the lowest bound is the worst."""
    swept = sweep([0.3, np.nan, 0.0], (0.0, 1.0, 2.0))
    swept.strehl_bound = np.array([[np.nan, 0.5, 0.008]])
    assert report_header.worst_strehl(swept)[1] == 1.0
    swept = sweep([0.004, 0.0, 0.0], (0.0, 1.0, 2.0))
    swept.strehl_bound = np.array([[np.nan, 0.008, 0.002]])
    assert report_header.worst_strehl(swept) == (0.0, 2.0)
    assert (
        "Worst Strehl ratio ≈ 0 (< 0.01) (at 2°)" in report_header.strehl_indicator(swept).sentence
    )


def test_a_telescope_has_spot_and_strehl_of_the_same_worst_case():
    """#285: the Keplerian's axis is Strehl 0.3 with an RMS spot 1.7 times the Airy radius, but its
    1.5 degree beam has 8 waves RMS (Zemax: 8.26, Strehl 0.000): "cannot be computed" is right,
    where too aberrated to work out and not known to be below 0.01 (#551: 1.2 degrees, below
    0.02), and the spot indicator now judges that beam too (76 times)."""
    page = report_of_example("Keplerian telescope")
    whys = dict(
        re.findall(r'<b>(.*?)</b><span class="word">.*?<span class="why">(.*?)</span>', page)
    )
    assert re.search(
        r"cannot be computed at 1\.\d°? ?\(RMS wavefront error [2-9].*from the rays it is below 0\.0\d",
        whys["Wavefront"],
    )
    assert re.search(r"is \d\d × the Airy radius", whys["Spot size"])  # tens of times, not 1.7


def test_an_unavailable_sweep_is_grey_with_its_reason():
    result = report_header.strehl_indicator(sweep([], (), "No wavefront for a black box"))
    assert result.status == UNASSESSED
    assert result.sentence == "Strehl ratio not assessed: no wavefront for a black box."


def test_no_indicator_is_phrased_as_advice():
    page = build_report_html(OpticalModel())
    sentences = " ".join(re.findall(r'<span class="why">(.*?)</span>', page)).lower()
    for advice in ("should", "consider", "try ", "recommend", "you ", "increase", "reduce"):
        assert advice not in sentences, advice


@pytest.fixture
def good_page():
    model = OpticalModel()
    model.autofocus()
    return build_report_html(model)


def test_ideal_lenses_are_grey_where_there_is_nothing_to_compare():
    state_page = report_of_example("Basic microscope")
    statuses = {
        name: status
        for status, name in re.findall(
            r'data-status="(\w+)"><(?:a|div)[^>]*><span class="dot"[^>]*></span>'
            r'<span class="what"><b>([^<]+)</b>',
            state_page,
        )
    }
    assert statuses.get("Spot size") == UNASSESSED and statuses.get("Focus") == UNASSESSED
    assert statuses.get("Glass and coatings") == UNASSESSED  # no card for it: not a link either
    assert 'href="#card-transmission"' not in state_page
    assert "no aberrations, glass or coatings" in state_page
    assert "Worst Strehl" not in state_page  # no big number where it means nothing


def test_the_header_chips_stay_as_the_specification_under_a_fold(good_page):
    assert '<details class="spec"><summary>Specification</summary>' in good_page
    assert (
        "Image plane"
        in good_page.split("<summary>Specification</summary>")[1].split("</details>")[0]
    )


def fake_spot(rms_um, airy_um=10.0, depth_mm=1.0):
    wavelength_um = 0.5
    return SimpleNamespace(
        has_light=True,
        rms_radius=rms_um / 1000.0,
        numerical_aperture=0.61 * wavelength_um / airy_um,
        wavelength_um=wavelength_um,
        light_fill_factor=None,
        depth_of_focus_mm=depth_mm,
    )


def test_the_spot_indicator_compares_the_rms_radius_with_the_airy_radius():
    near = report_header.spot_indicator(fake_spot(20.0), "", True)
    assert near.status == NEAR and "2 × the Airy radius (10 µm)" in near.sentence
    assert report_header.spot_indicator(fake_spot(5.0), "", True).status == WITHIN
    assert (
        report_header.spot_indicator(fake_spot(50.0), " (at the evaluation plane)", True).status
        == BEYOND
    )
    assert report_header.spot_indicator(fake_spot(5.0), "", False).status == UNASSESSED


def test_with_a_cylinder_the_spot_is_judged_against_its_airy_rings_mean_radius():
    """#477: the ring of crossed cylinders is an ellipse; its half widths 5 and 20 um have the
    area of a circle of 10 um."""
    wavelength_um = 0.5
    spot = SimpleNamespace(
        has_light=True,
        rms_radius=0.02,
        numerical_aperture=0.61 * wavelength_um / 5.0,
        numerical_aperture_x=0.61 * wavelength_um / 5.0,
        numerical_aperture_y=0.61 * wavelength_um / 20.0,
        wavelength_um=wavelength_um,
        light_fill_factor=None,
    )
    indicator = report_header.spot_indicator(spot, "", True, cylinders=True)
    assert indicator.status == NEAR
    assert "2 × the Airy ring's mean radius (10 µm)" in indicator.sentence


def test_the_header_judges_the_worst_field_spot_not_the_selected_one():
    """Rob 261206 (#285): spot and Strehl ratio refer to the same worst case."""
    spots = [fake_spot(5.0), fake_spot(50.0), fake_spot(20.0)]
    names = ["Field 0 at +0.0 deg", "Field 1 at +1.5 deg", "Field 2 at +1.0 deg"]
    assert report_header.worst_spot(spots) == 1
    label = report_header.worst_spot_label(names, 1)
    assert label == "Field 1 at +1.5 deg, the worst of 3 fields"
    result = report_header.spot_indicator(spots[1], "", True, label)
    assert result.status == BEYOND and result.sentence.startswith(label)
    assert report_header.worst_spot_label(names[:1], 0) == names[0]
    blind = fake_spot(5.0)
    blind.has_light = False
    assert report_header.worst_spot([spots[1], blind]) == 1  # no light at all is the worst


def test_a_telescope_report_names_its_worst_field_in_the_spot_indicator_and_tile():
    page = report_of_example("Keplerian telescope")
    whys = dict(
        re.findall(r'<b>(.*?)</b><span class="word">.*?<span class="why">(.*?)</span>', page)
    )
    assert whys["Spot size"].startswith("Field 1 at +1.5 deg, the worst of 2 fields: RMS radius")
    tile = re.search(
        r'RMS spot radius</span><span class="v">(.*?)</span><span class="n">(.*?)</span>', page
    )
    assert tile and "the worst of 2 fields" in tile.group(2)


def test_the_focus_indicator_compares_the_offset_with_the_depth_of_focus():
    # Against half the depth, n' lambda / (2 NA^2): an offset to one side of focus as large as
    # the whole depth n' lambda / NA^2 is half a wave of defocus (Strehl 0.4), not "within".
    found = SimpleNamespace(best_offset=-1.0, unavailable_reason="")
    result = report_header.focus_indicator(found, fake_spot(5.0, depth_mm=1.0), True)
    assert result.status == NEAR and "2 × the depth of focus (±0.5 mm" in result.sentence
    quarter_wave = SimpleNamespace(best_offset=0.5, unavailable_reason="")
    assert report_header.focus_indicator(quarter_wave, fake_spot(5.0), True).status == WITHIN
    none = SimpleNamespace(
        best_offset=float("nan"), unavailable_reason="No focus: the output is collimated"
    )
    assert report_header.focus_indicator(none, fake_spot(5.0), True).status == UNASSESSED


def test_the_stop_indicator_quotes_the_first_warning_and_counts_the_rest():
    def facts(warnings, has_stop=True):
        return SimpleNamespace(stop_warnings=warnings, has_stop=has_stop)

    clipped = report_header.stop_indicator(facts(["Field 1 is clipped by the stop.", "Another."]))
    assert (
        clipped.status == NEAR
        and "Field 1 is clipped by the stop (and 1 more)." == clipped.sentence
    )
    assert report_header.stop_indicator(facts([])).status == WITHIN
    assert report_header.stop_indicator(facts([], has_stop=False)).status == UNASSESSED


def test_the_transmission_indicator_states_its_thresholds():
    low = SimpleNamespace(glass_and_coatings=0.6, wavelength_nm=920.0, unavailable_reason="")
    result = report_header.transmission_indicator(low)
    assert (
        result.status == BEYOND and "60.0%" in result.sentence and "90% or more" in result.sentence
    )


def test_the_field_of_view_tile_is_the_angle_over_one_image_field_size_when_x_and_y_agree():
    equal = SimpleNamespace(
        max_angle_deg=11.0, field_of_view_x_mm=28.3401, field_of_view_y_mm=28.3399
    )
    assert report_header.field_of_view_tile(equal) == ("±11°", "28.3 mm image field")
    unequal = SimpleNamespace(max_angle_deg=2.5, field_of_view_x_mm=3.4921, field_of_view_y_mm=1.0)
    assert report_header.field_of_view_tile(unequal) == ("±2.5°", "x 3.49 × y 1 mm image field")
    blocked = SimpleNamespace(
        max_angle_deg=2.0, field_of_view_x_mm=float("nan"), field_of_view_y_mm=float("nan")
    )
    assert report_header.field_of_view_tile(blocked)[1] == "chief ray blocked"


def test_numbers_in_sentences_are_readable_at_both_ends():
    assert report_header.ratio_text(3e-7) == "< 0.01"
    assert report_header.ratio_text(1.73) == "1.7"
    assert report_header.ratio_text(737.2) == "737"  # not "7.4e+02"
    assert report_header.radius_text(4e-12) == "< 0.01 µm"  # an ideal lens's spot
    assert report_header.radius_text(5144.8) == "5.14 mm"
    assert report_header.angle_text(0.143239) == "0.143°"


def test_a_separate_evaluation_plane_is_named_wherever_a_number_is_not_the_image_planes(
    focused_model,
):
    """#283: the spot follows the evaluation plane and links to its card there; the focus,
    Strehl ratio and light through are the image plane's, as their cards, and say so."""
    focused_model.state.evaluation_plane_separate = True
    focused_model.state.evaluation_z = focused_model.state.image_z - 2.0
    page = build_report_html(focused_model)
    whys = dict(
        re.findall(r'<b>(.*?)</b><span class="word">.*?<span class="why">(.*?)</span>', page)
    )
    assert "(at the evaluation plane)" in whys["Spot size"]
    assert "from the image plane" in whys["Focus"]
    assert "(at the image plane)" in whys["Wavefront"]
    assert '<a href="#card-ep-spot">' in page and 'id="card-ep-spot"' in page
    ids = re.findall(r' id="(card-[^"]+)"', page)
    assert len(ids) == len(set(ids)), sorted(each for each in ids if ids.count(each) > 1)


def test_a_design_with_every_field_on_the_axis_is_judged_on_the_axis_only():
    """Its sweeps go to a default 10° it does not use; that angle must not set the verdict."""
    swept = sweep([0.95, 0.1], angles=(0.0, 10.0))
    assert report_header.worst_strehl(swept, 0.0) == (0.95, 0.0)
    assert report_header.strehl_indicator(swept, field_angle_deg=0.0).status == WITHIN
    assert report_header.strehl_indicator(swept).status == BEYOND
    light = SimpleNamespace(
        transmitted=np.array([1.0, 0.5]), angles_deg=np.array([0.0, 10.0]), unavailable_reason=""
    )
    on_axis = report_header.vignetting_indicator(light, 0.0)
    assert on_axis.status == WITHIN and "on the axis" in on_axis.sentence
    assert report_header.vignetting_indicator(light).status == BEYOND


def test_parabolas_beside_an_ideal_lens_are_judged_but_no_glass_is():
    """Off-axis parabolas have aberrations, so the spot, focus and Strehl ratio mean something
    though the only lens is ideal; with no real glass the transmission does not."""
    state = parabolic_scan_engine()
    lens_z = state.elements[-1].z  # an ideal scan lens, where the example has an aperture
    state.elements[-1] = make_paraxial_lens(100.0, lens_z, diameter_mm=70.0)
    state.image_z = lens_z + 100.0
    assert state.lenses and all(lens.is_paraxial for lens in state.lenses)
    assert not report_header.ideal_lenses_only(state)
    assert report_header.lenses_without_glass(state)
    model = OpticalModel(empty=True)
    model.state = state
    page = build_report_html(model)
    statuses = dict(
        re.findall(r'<b>([^<]+)</b><span class="word">([^<]+)</span>', page.split("<details")[0])
    )
    assert all(statuses[name] != "Not assessed" for name in ("Spot size", "Focus", "Wavefront"))
    assert statuses[report_header.TRANSMISSION_NAME] == "Not assessed"
    assert "Worst Strehl ratio</span>" in page
    assert f"{report_header.TRANSMISSION_NAME}</span>" not in page.split("<details")[0]
    figures = design_metrics(model.state)
    assert "RMS spot radius (worst field)" in figures and TRANSMISSION not in figures
