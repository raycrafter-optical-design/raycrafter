"""The report's tissue phantom card, tiles and plots (``report.phantom_report``, #334 #336), on
the phantom relay example."""

import math
from dataclasses import replace

import numpy as np
import pytest

from raycrafter.core import availability, examples
from raycrafter.core.model import OpticalModel
from raycrafter.core.plot_geometry import percent_text, share_with_error_text
from raycrafter.core.scattered_collection import OBA, OFA
from raycrafter.report import phantom_report
from raycrafter.report.html_report import build_report_html
from raycrafter.report.ray_diagram_figures import fitted_z_range


@pytest.fixture(scope="module")
def relay_light():
    state = examples.phantom_relay()
    return state, phantom_report.phantom_result(state)


def test_ballistic_and_scattered_shares_add_to_one(relay_light):
    _state, result = relay_light
    kinds = result.depths[0].by_kind
    assert kinds["ballistic"].share_of_oba + kinds["scattered"].share_of_oba == pytest.approx(1.0)
    assert result.depths[0].escape["ballistic_of_oba"] == pytest.approx(
        kinds["ballistic"].share_of_oba
    )


def test_the_kinds_survival_weighted_by_share_is_the_all_collected_line(relay_light):
    _state, result = relay_light
    depth = result.depths[0]
    kinds = depth.by_kind
    for position, place in enumerate(depth.places):
        if place.place == OFA:
            continue
        combined = sum(kind.share_of_oba * kind.survival[position] for kind in kinds.values())
        assert combined == pytest.approx(
            place.fraction_of_oba, abs=1e-9
        )  # both pool the replicates


def test_no_share_of_the_collected_light_before_the_objective_back(relay_light):
    _state, result = relay_light
    places = {place.place: place for place in result.depths[0].places}
    assert math.isnan(places[OFA].fraction_of_oba)
    assert places[OBA].fraction_of_oba == pytest.approx(1.0)
    assert all(
        place.fraction_of_oba <= 1.0 + 1e-9
        for place in result.depths[0].places
        if math.isfinite(place.fraction_of_oba)
    )
    assert "%" in phantom_report.phantom_card(result)["body"]


def test_the_ballistic_share_has_a_standard_error(relay_light):
    _state, result = relay_light
    error = result.depths[0].escape["ballistic_of_oba_standard_error"]
    assert 0.0 < error < result.depths[0].escape["ballistic_of_oba"]


def test_a_best_focus_is_inside_the_planes_tried(relay_light):
    _state, result = relay_light
    for kind in result.depths[0].by_kind.values():
        if math.isfinite(kind.best_defocus_mm):
            assert kind.defocus_mm[0] < kind.best_defocus_mm < kind.defocus_mm[-1]


def test_the_report_has_the_phantom_cards(relay_light):
    state, _result = relay_light
    model = OpticalModel()
    model.state = state
    page = build_report_html(model)
    for key in (
        "phantom",
        "phantom-loss",
        "phantom-angle",
        "phantom-focus",
        "phantom-radius",
        "phantom-detector",
    ):
        assert f'data-card="{key}"' in page
    assert "Scattered light on the image plane" in page  # the relay has no detector


def test_a_phantom_the_design_cannot_follow_says_so():
    state = examples.phantom_relay()
    state = replace(state, elements=[])  # no lens: nothing to collect the light
    result = phantom_report.phantom_result(state)
    assert not phantom_report.usable(result)
    card = phantom_report.unavailable_card(result)
    assert "cannot be followed" in card["body"]


def test_no_phantom_no_phantom_light():
    assert phantom_report.phantom_result(examples.basic_microscope()) is None


@pytest.mark.parametrize("name", ["basic_microscope", "galilean_beam_expander"])
def test_the_fitted_range_starts_no_earlier_than_the_design_without_a_phantom(name):
    state = getattr(examples, name)()
    z_range = (min(state.source_z, 0.0) - 50.0, state.image_z + 50.0)
    start, end = fitted_z_range(state, z_range)
    first = min([state.source_z] + [element.z for element in state.elements])
    assert z_range[0] <= start < first
    assert end <= z_range[1]


def test_the_fitted_range_takes_in_the_phantoms_box(relay_light):
    state, _result = relay_light
    start, _end = fitted_z_range(state, (state.source_z, state.image_z))
    assert start < state.source_z - state.tissue_phantom.box_mm[2]
    assert np.isfinite(start)


def test_the_focus_card_says_what_it_measures_and_no_longer_the_emitters_size(relay_light):
    _state, result = relay_light
    cards = {card["key"]: card for card in phantom_report.comparison_cards(result)}
    subtitle = cards["phantom-focus"]["subtitle_html"]
    assert "ideal image of each photon" in subtitle and "includes the" not in subtitle
    assert "best focus: ballistic at" in subtitle
    assert (
        "of the photons the objective collects, from its back aperture on"
        in (cards["phantom-loss"]["subtitle_html"])
    )


def test_the_angle_histograms_are_shares_of_each_kind_on_shared_bins(relay_light):
    _state, result = relay_light
    kinds = result.depths[0].by_kind
    assert np.array_equal(kinds["ballistic"].angle_edges_deg, kinds["scattered"].angle_edges_deg)
    for kind in kinds.values():
        assert 0.9 < kind.angle_share.sum() <= 1.0 + 1e-9  # the 99th percentile edge cuts few
    assert kinds["ballistic"].angle_share.argmax() < kinds["scattered"].angle_share.size


def test_the_density_card_draws_the_photons_on_the_detector_and_gives_the_ballistic_share():
    from raycrafter.core.detector import set_detector

    state = examples.phantom_relay()
    set_detector(state, diameter_mm=6.0)
    result = phantom_report.phantom_result(state)
    cards = {card["key"]: card for card in phantom_report.comparison_cards(result, state)}
    card = cards["phantom-detector"]
    assert card["title"] == "Scattered light on the detector"
    assert "of emitted photons reach the detector" in card["subtitle_html"]
    assert "ballistic" in card["subtitle_html"] and "<svg" in card["body"]
    share = phantom_report.ballistic_share_at(result)
    assert 0.0 < share < 1.0
    # Without the design the other cards are there and this one is not
    assert "phantom-detector" not in {c["key"] for c in phantom_report.comparison_cards(result)}
    model = OpticalModel()
    model.state = state
    page = build_report_html(model)
    assert 'data-card="phantom-detector"' in page and 'data-card="detector"' not in page


def test_the_card_has_the_specification_and_where_the_light_goes(relay_light):
    _state, result = relay_light
    body = phantom_report.phantom_card(result)["body"]
    for text in (
        "Absorption length",
        "Emitter",
        "Leave the tissue top, of emitted",
        "Enter the objective (OFA), of emitted",
        "Ballistic, of the light reaching the image plane",
    ):
        assert text in body
    assert "OFA), of emitted / of collected" not in body  # no share of the collected light there


# ---------------------------------------------------------------- #334: header and ray diagram


def real_lens_model():
    from tests.test_unit.test_scattered_collection import real_lens_phantom_state

    model = OpticalModel()
    model.state = real_lens_phantom_state()
    return model


def test_the_header_verdicts_on_the_fields_rays_say_they_are_of_the_ballistic_light():
    page = build_report_html(real_lens_model())
    assert "RMS spot radius" in page
    assert page.count("This is of the ballistic light.") >= 2  # spot size and Strehl at least
    assert "of the ballistic light" in page.split("RMS spot radius")[1][:400]  # the tile's note
    assert page.count("Light delivered") >= 1 and "ballistic" in page  # the phantom's number
    plain = OpticalModel()
    plain.state = examples.basic_microscope()
    assert "of the ballistic light" not in build_report_html(plain)


def ray_diagram_svg(page: str) -> str:
    return page.split('data-card="rays"')[1].split('data-card="parts"')[0]


def test_the_ray_diagram_draws_the_scattered_light_as_the_window_does():
    from raycrafter import palette

    state = examples.phantom_relay()
    model = OpticalModel()
    model.state = state
    page = build_report_html(model)
    assert palette.SCATTERED_LIGHT.lstrip("#") in ray_diagram_svg(page).lower()
    paths = phantom_report.scattered_light_paths(state)
    assert paths is not None and paths.ray_y_mm.shape[1] == 100
    # a design with a fold mirror is drawn too, straight on; one without a phantom is not
    from raycrafter.core import fold_mirrors

    folded = examples.phantom_relay()
    folded.elements.append(fold_mirrors.make_mirror(120.0, diameter_mm=100.0, turn_deg=0.0))
    folded.elements.sort(key=lambda element: element.z)
    folded_paths = phantom_report.scattered_light_paths(folded)
    assert folded_paths is not None and folded_paths.collected == paths.collected
    plain = OpticalModel()
    plain.state = examples.basic_microscope()
    assert palette.SCATTERED_LIGHT.lstrip("#") not in ray_diagram_svg(build_report_html(plain))


def test_the_phantoms_label_keeps_off_the_lenses_when_the_objective_is_close():
    from raycrafter.core.analysis import trace_fast
    from raycrafter.report.ray_diagram_figures import _lens_boxes, draw_ray_diagram

    for objective_z in (50.0, 2.0):
        state = examples.phantom_relay()
        state.elements[0].z = objective_z
        figure = draw_ray_diagram(state, trace_fast(state))
        axes = figure.axes[0]
        renderer = figure.canvas.get_renderer() if hasattr(figure.canvas, "get_renderer") else None
        if renderer is None:
            from matplotlib.backends.backend_agg import FigureCanvasAgg

            renderer = FigureCanvasAgg(figure).get_renderer()
        labels = [t for t in axes.texts if t.get_text() == state.tissue_phantom.name]
        assert len(labels) <= 1
        for label in labels:  # drawn: then clear of every lens
            (z0, y0), (z1, y1) = axes.transData.inverted().transform(
                label.get_window_extent(renderer).get_points()
            )
            for start, end, half_height in _lens_boxes(state):
                assert not (start < z1 and z0 < end and y0 < half_height and y1 > -half_height)
        if objective_z == 50.0:
            assert len(labels) == 1  # room for it, so it is there


def test_the_fitted_range_follows_a_design_drawn_straight_through_fold_mirrors():
    from raycrafter.core import fold_mirrors

    state = examples.basic_microscope()
    for z in (state.elements[0].back_z + 5.0, state.elements[-1].back_z + 5.0):
        state.elements.append(fold_mirrors.make_mirror(z, diameter_mm=40.0, turn_deg=90.0))
    state.elements.sort(key=lambda element: element.z)
    state.image_z = max(state.image_z, state.elements[-1].back_z + 20.0)
    start, end = fitted_z_range(state, (state.source_z - 50.0, state.image_z + 500.0))
    assert start <= min(element.z for element in state.elements)
    assert end >= state.image_z and end <= state.image_z + 0.2 * (state.image_z - start)


def test_the_fitted_range_of_an_afocal_design_ends_at_the_detector_or_behind_the_last_lens():
    from raycrafter.core.detector import set_detector

    state = examples.galilean_beam_expander()
    state.image_z = state.last_back_z() + 900.0  # an image plane far behind a parallel beam
    wide = (state.source_z - 50.0, state.image_z + 50.0)
    _start, end = fitted_z_range(state, wide, collimated=True)
    assert end < state.last_back_z() + 0.5 * (state.last_back_z() - state.source_z) + 10.0
    set_detector(state, diameter_mm=10.0)  # a detector is drawn where it is
    _start, end = fitted_z_range(state, wide, collimated=True)
    assert end > state.image_z
    assert fitted_z_range(state, wide)[1] > state.image_z  # not collimated: the image plane


# ---------------------------------------------------------------- #335: the afocal phantom report


def afocal_phantom_model(detector: bool = True) -> OpticalModel:
    """A 10 / 100 / 10 mm telescope (afocal) collecting a phantom under water, a detector behind
    it: the source plane is put on the objective's front focal point (the water makes it 13.3 mm
    away), so the output is collimated."""
    from raycrafter.core import focal_links, phantom_settings
    from raycrafter.core.detector import set_detector
    from raycrafter.core.placement import make_paraxial_lens
    from raycrafter.core.state import ColourRule, ObjectPoint, OpticalState

    state = OpticalState(
        elements=[
            make_paraxial_lens(10.0, z=14.0, diameter_mm=20.0),
            make_paraxial_lens(100.0, z=124.0, diameter_mm=24.0),
            make_paraxial_lens(10.0, z=234.0, diameter_mm=20.0),
        ],
        fields=[ObjectPoint(numerical_aperture=0.1)],
        source_z=0.0,
        image_z=254.0,
        source_medium="WATER",
        colour_rule=ColourRule.ANGLE,
    )
    phantom_settings.set_tissue_phantom(state, "ZINTER_2011_LS100")
    phantom_settings.set_emitter(state, depth_um=300.0)
    state.source_gap_locked = False
    focal_links.put_source_on_focus(state)
    if detector:
        set_detector(state, diameter_mm=10.0)
    model = OpticalModel()
    model.state = state
    return model


LEFT_OUT_CARDS = phantom_report.AFOCAL_LEFT_OUT


def card_keys(page: str) -> list[str]:
    import re

    return re.findall(r'data-card="([^"]+)"', page)


def test_the_afocal_phantom_report_has_the_phantom_cards_and_none_of_the_left_out_ones():
    model = afocal_phantom_model()
    assert availability.is_afocal_phantom(model.state)
    page = build_report_html(model)
    keys = card_keys(page)
    for key in ("phantom", "phantom-loss", "phantom-detector", "phantom-angle"):
        assert key in keys
    assert not set(keys) & set(LEFT_OUT_CARDS)
    assert "afocal design imaging a tissue phantom" in page  # the grey indicators' reason
    assert page.count("not assessed: afocal design imaging a tissue phantom") == 3
    assert phantom_report.AFOCAL_NOTE in page.replace("&#x27;", "'")
    for tile in ("Worst Strehl ratio", "RMS spot radius"):
        assert f'<span class="l">{tile}</span>' not in page
    assert "Ballistic, of the light reaching the detector" in page  # the ballistic share
    assert "of the light collected, onto the detector" in page  # the phantom's number as the tile
    assert 'id="part-evaluation"' not in page


def test_without_a_detector_or_a_phantom_an_afocal_design_keeps_its_ordinary_report():
    from raycrafter.core import examples
    from raycrafter.core.detector import set_detector

    model = afocal_phantom_model(detector=False)  # a phantom, but nowhere to see the light
    assert not availability.is_afocal_phantom(model.state, True)
    assert "spot" in card_keys(build_report_html(model))
    plain = OpticalModel()
    plain.state = examples.galilean_beam_expander()
    set_detector(plain.state, diameter_mm=10.0)
    page = build_report_html(plain)
    assert phantom_report.AFOCAL_NOTE not in page and "afocal design imaging" not in page
    assert {"spot", "detector", "footprint_diagram"} <= set(card_keys(page))


def test_a_phantom_whose_light_cannot_be_followed_keeps_the_image_cards_and_tabs():
    """The report shows the ballistic cards when the phantom's light cannot be followed; the
    window greyed their tabs regardless (#345 review). One test now decides both."""
    from raycrafter.core.phantom_settings import design_phantom, phantom_medium

    model = afocal_phantom_model()
    state = model.state
    assert availability.is_afocal_phantom(state)
    state.source_medium = phantom_medium(design_phantom(state)[0])  # tissue, no coverslip
    state.source_gap_tissue = None
    assert not availability.is_afocal_phantom(state)
    assert "spot" in card_keys(build_report_html(model))
    reasons = availability.unavailable_reasons(state)  # what the window greys
    assert reasons.get("spot_diagram", "") != availability.AFOCAL_PHANTOM_REASON
    assert reasons.get("footprint", "") != availability.AFOCAL_PHANTOM_REASON


def test_with_a_phantom_light_through_is_not_judged_on_the_ballistic_rays():
    """The fields' rays all reaching the image would contradict the phantom's light delivered
    (e.g. 53 % of the collected light on the detector), so the verdict is grey (#334)."""
    from raycrafter.report.report_header import PHANTOM_LIGHT_THROUGH

    page = build_report_html(real_lens_model())
    assert PHANTOM_LIGHT_THROUGH.split(":")[0] in page
    assert "All the light reaches the image" not in page


def test_the_focus_card_gives_both_best_foci_of_the_scattered_light(relay_light):
    _state, result = relay_light
    focus = next(
        card for card in phantom_report.comparison_cards(result) if card["key"] == "phantom-focus"
    )
    scattered = result.depths[0].by_kind["scattered"]
    if math.isfinite(scattered.best_defocus_mm) and math.isfinite(scattered.best_ee50_defocus_mm):
        assert "(RMS) / " in focus["subtitle_html"] and "(EE50)" in focus["subtitle_html"]


def test_availability_is_the_single_source_of_the_afocal_phantom_rule():
    """The window greys (#348) what the report leaves out (#335): the same function decides."""
    model = afocal_phantom_model()
    reasons = availability.unavailable_reasons(model.state)
    for kind in availability.NOT_FOR_AFOCAL_PHANTOM:
        assert reasons[kind] == availability.AFOCAL_PHANTOM_REASON
    assert availability.is_afocal_phantom(model.state)
    no_detector = afocal_phantom_model(detector=False)
    assert not availability.is_afocal_phantom(no_detector.state)
    assert availability.unavailable_reasons(no_detector.state).get("spot_diagram", "") == ""


def test_each_place_a_phantoms_share_is_shown_says_what_it_is_of_and_whether_it_has_losses():
    """#540: the photons counted and the light less the losses stand beside one another."""
    from raycrafter.gui.phantom_results import (
        collected_rows,
        emitted_rows,
        headline_text,
    )
    from tests.test_unit.test_scattered_collection import real_lens_phantom_state

    model = OpticalModel()
    model.state = real_lens_phantom_state()
    result = model.compute_scattered_collection(photons=8192)
    last = result.depths[0].places[-1]
    assert last.with_losses.of_oba < last.fraction_of_oba - 0.01
    value, note = phantom_report.phantom_tile(result)
    assert value == percent_text(last.with_losses.of_oba)  # what the status bar shows
    assert note.startswith(
        f"of the light collected, onto the {last.place}, less glass and coating losses"
    )
    collected = dict(collected_rows(result))
    assert collected[
        "Reach the image plane, including transmission and reflection losses"
    ] == share_with_error_text(last.with_losses.of_oba, result.depths[0].last_share_error)
    assert collected["Reach the image plane, excluding those losses"] == share_with_error_text(
        last.fraction_of_oba, last.standard_error_of_oba
    )
    rays_only = percent_text(last.fraction_of_oba)
    assert headline_text(result) == (
        f"Image plane: {value} of collected light   {rays_only} excluding transmission losses"
    )
    rows = dict(emitted_rows(result))
    emitted = rows[f"Reach the {last.place}, including transmission and reflection losses"]
    flux = last.with_losses
    assert emitted == share_with_error_text(flux.of_emitted, flux.standard_error_of_emitted)
    counted = share_with_error_text(last.fraction_of_emitted, last.standard_error_of_emitted)
    assert rows[f"Reach the {last.place}"] == counted


def test_where_the_losses_are_not_known_the_footer_says_its_number_leaves_them_out():
    import dataclasses

    from raycrafter.core.scattered_flux import PlaceFlux
    from raycrafter.gui.phantom_results import collected_rows, headline_text

    model = OpticalModel()
    model.state = examples.phantom_relay()
    result = model.compute_scattered_collection(photons=8192)
    depth = result.depths[0]
    last = dataclasses.replace(depth.places[-1], with_losses=PlaceFlux())
    depth.places[-1] = last
    rays_only = percent_text(last.fraction_of_oba).replace("100.0%", "100%")
    assert headline_text(result) == (
        f"Image plane: {rays_only} of collected light, excluding transmission losses"
    )
    assert collected_rows(result)[0][1] == "unknown"
