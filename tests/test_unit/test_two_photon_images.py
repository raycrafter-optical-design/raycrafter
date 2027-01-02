"""What a scan does to a two-photon image: simulated samples (``core.two_photon_images``, #649)."""

from dataclasses import replace
from functools import cache

import numpy as np
import pytest

from raycrafter.core import all_fields, media, placement, scanners, two_photon_light
from raycrafter.core.examples import galvo_pair_scan_tube_catalogue
from raycrafter.core.scan_map import NO_MAP_REASON
from raycrafter.core.state import OpticalState
from raycrafter.core.two_photon import compute_two_photon_scan
from raycrafter.core.two_photon_images import (
    PreparedSample,
    SpotVolume,
    TwoPhotonImages,
    compute_two_photon_images,
    falling_line,
    images_fingerprint,
    steps_um,
    two_photon_images_reason,
    values_between,
)
from raycrafter.core.two_photon_light import PARALLEL_REASON, TwoPhotonStopped, lights_at_focus
from raycrafter.core.two_photon_samples import (
    AXONS,
    BLOCK_UNIT_UM,
    CELL_DIAMETER_UM,
    CELLS,
    DENDRITES,
    SAMPLES,
    Sample,
    SampleKind,
    make_sample,
    over_all_turns,
)
from raycrafter.report import two_photon_images_report
from raycrafter.report.late_panel import waiting_key
from raycrafter.report.report_cards import two_photon_cards
from raycrafter.report.report_sections import card_key
from raycrafter.report.two_photon_images_report import (
    CARD_KEY,
    contour_step,
    draw_brightness_map,
    images_html,
    late_key_of_state,
    map_dict,
)

from .test_field_names import without_second_scanner
from .test_scan_map import model_of

MIDDLE = 2  # of the 5 scan points each way
OBJECTIVE_MM = 12.0


def scan_bench(ideal: bool = False, diameter_mm: float = 4.0) -> OpticalState:
    """A galvo pair, a scan lens, a tube lens and an ideal objective over water, 920 nm. ``ideal``:
    the scan and tube lenses are ideal too."""
    state = galvo_pair_scan_tube_catalogue()
    all_fields.set_all_fields(state, "wavelength_nm", 920.0)
    all_fields.set_all_fields(state, "diameter_mm", diameter_mm)
    if ideal:
        # Each on the principal plane that faces the collimated side is near enough: 100 and 300 mm
        for index, focal_mm in ((2, 100.0), (3, 300.0)):
            z = state.elements[index].z
            state.elements[index] = placement.make_ideal_relay_lens(focal_mm, z, 50.0)
        state.elements[3].z = state.elements[2].z + 400.0
        state.elements[4].z = state.elements[3].z + 300.0
    aperture = state.elements[-1]
    objective = placement.make_ideal_objective(OBJECTIVE_MM, aperture.z + 2.0, 40.0)
    state.elements.append(objective)
    state.image_z = objective.z + 1.33 * OBJECTIVE_MM
    media.set_gap_medium(state, len(state.elements) - 1, "water")
    state.selected_field_index = next(
        index for index, light in enumerate(state.fields) if light.scan_angles_deg == (0.0, 0.0)
    )
    return state


@cache
def real_images() -> TwoPhotonImages:
    return compute_two_photon_images(scan_bench())


def lights_along_x(state: OpticalState) -> list:
    """The light at x = 0, half way and at the end of the scan, y at 0."""
    middle = state.selected_field
    fields = [scanners.with_scan_angle(middle, 0, angle) for angle in (0.0, 2.5, 5.0)]
    return lights_at_focus(state, fields)


def brightness_of(filled: np.ndarray, lights: list) -> np.ndarray:
    """A made-up sample's brightness under each light, over that under the first."""
    step_um, depth_step_um = steps_um(lights)
    found = []
    for light in lights:
        spot = SpotVolume(light, step_um, depth_step_um)
        sample = PreparedSample(Sample(filled, step_um, depth_step_um), 1, 10**6)
        found.append(sample.look(spot, list(spot.planes()))[0])
    return np.array(found) / found[0]


# --------------------------------------------------------------- against the two-photon spot


def test_a_tiny_bead_and_a_sample_everywhere_give_the_two_signals_of_the_spot():
    state = scan_bench()
    scan = compute_two_photon_scan(state, points=3)
    lights = lights_along_x(state)
    bead = np.zeros((96, 64, 64), np.float32)
    bead[5, 6, 7] = 1.0
    np.testing.assert_allclose(brightness_of(bead, lights), scan.peak_signal, rtol=0.02)
    everywhere = np.ones((96, 64, 64), np.float32)
    np.testing.assert_allclose(brightness_of(everywhere, lights), scan.signal, rtol=0.02)
    assert scan.peak_signal[-1] < 0.5 < 0.8 < scan.signal[-1]  # the two are far apart here


def test_large_structures_lose_least_and_a_bead_loses_most():
    """In the middle row of the map, whose points are those of the scan."""
    images, scan = real_images(), compute_two_photon_scan(scan_bench(), points=3)
    cells, dendrites, axons = images.brightness[:, MIDDLE, MIDDLE:]
    for column in (1, 2):
        in_order = [scan.peak_signal, axons, dendrites, cells, scan.signal]
        values = [float(each[column]) for each in in_order]
        assert (np.diff(values) > -0.002).all()
    assert axons[2] < 0.65 and cells[2] > 0.75


def test_a_perfect_design_is_as_bright_everywhere():
    same_piece = [replace(kind, pictures_at_um=kind.pictures_at_um[:1] * 9) for kind in SAMPLES]
    images = compute_two_photon_images(scan_bench(ideal=True), same_piece)
    assert images.brightness.min() > 0.975 and images.strehl.min() > 0.999
    for pictures in images.pictures:
        np.testing.assert_allclose(pictures[0, 0], pictures[1, 1], atol=0.03)


def test_light_cut_off_dims_a_perfect_design_as_its_square():
    """By a mirror that takes half of it at one end of the scan, say: here the power alone."""
    lights = lights_along_x(scan_bench(ideal=True))
    dimmed = [replace(light, power=share) for light, share in zip(lights, (1.0, 0.8, 0.5))]
    filled = make_sample(DENDRITES, *steps_um(lights)).filled
    np.testing.assert_allclose(brightness_of(filled, dimmed), [1.0, 0.64, 0.25], rtol=0.02)


# ---------------------------------------------------------------------- the sums themselves


def test_the_mean_over_the_structures_of_the_images_is_the_brightness():
    """Exactly so over every plane of a block: the picture and the map are of one sum."""
    light = lights_along_x(scan_bench())[2]
    kind = SampleKind("", 16.0, 16.0, 2, 16.0, ((8.0, 8.0, 8.0),) * 9, lambda *_: [])
    step_um, depth_step_um = steps_um([light])
    sample = make_sample(kind, step_um, depth_step_um)
    random = np.random.default_rng(0)
    sample.filled[:] = random.random(sample.filled.shape) < 0.1
    spot = SpotVolume(light, step_um, depth_step_um)
    planes, total = list(spot.planes()), 0.0
    for plane, filled in enumerate(sample.filled):
        prepared = PreparedSample(sample, 2, 10**6)
        prepared.correlation = sample.own_correlation()[
            np.arange(-prepared.reach, prepared.reach + 1) % len(sample.filled)
        ]  # as the block lies, not turned
        brightness, image = prepared.look(spot, planes, plane)
        total += float(np.sum(image * filled))
    assert total / sample.filled.sum() == pytest.approx(brightness, rel=1e-5)


def structures_shown(kind: SampleKind, steps: tuple[float, float], size: int) -> np.ndarray:
    """What is in the nine pieces of a sample that are shown, ``size`` voxels wide (3, 3, y, x)."""
    sample = make_sample(kind, *steps)
    pieces = []
    for x, y, z in kind.pictures_at_um:
        plane = sample.filled[round(z / steps[1]) % len(sample.filled)]
        rows, columns = (
            (round(middle / sample.step_um) - size // 2 + np.arange(size)) % len(plane)
            for middle in (y, x)
        )
        pieces.append(plane[np.ix_(rows, columns)])
    return np.array(pieces).reshape(3, 3, size, size)


def test_the_pictures_agree_with_the_map():
    """The mean over the structures of the pieces shown, at the edges over the middle, although each
    is another piece."""
    counted = [replace(kind, background=None) for kind in SAMPLES]
    images, lights = compute_two_photon_images(scan_bench(), counted), lights_along_x(scan_bench())
    np.testing.assert_array_equal(images.brightness, real_images().brightness)
    for which, kind in enumerate(counted):
        pictures = images.pictures[which]
        structures = structures_shown(kind, steps_um(lights), pictures.shape[-1])
        seen = np.sum(pictures * structures, axis=(2, 3)) / structures.sum(axis=(2, 3))
        seen = seen / seen[1, 1]
        expected = images.brightness[which][::2, ::2] / images.brightness[which][MIDDLE, MIDDLE]
        np.testing.assert_allclose(seen, expected, atol=0.05)


@pytest.mark.parametrize("kind", SAMPLES, ids=lambda kind: kind.name)
def test_the_pieces_shown_are_alike_but_not_the_same(kind):
    pieces = structures_shown(kind, (0.25, 1.0), round(kind.picture_um / 0.25 / kind.coarseness))
    # How much a plane holds of thin structures changes within 1 um, and so with the voxels
    full = pieces.mean(axis=(2, 3))
    assert full.max() < 3.0 * full.min()
    flat = pieces.reshape(9, -1)
    likeness = np.corrcoef(flat) - np.eye(9)
    assert likeness.max() < 0.5


def test_going_deeper_changes_nothing(monkeypatch):
    steps = steps_um(lights_along_x(scan_bench()))
    filled = [make_sample(kind, *steps).filled for kind in (DENDRITES, AXONS)]
    usual = [brightness_of(each, lights_along_x(scan_bench())) for each in filled]
    monkeypatch.setattr(two_photon_light, "VOLUME_WIDTHS", 5.0)
    deeper = [brightness_of(each, lights_along_x(scan_bench())) for each in filled]
    np.testing.assert_allclose(usual, deeper, atol=0.01)


def test_another_seed_makes_other_samples_of_the_same_brightness():
    images, others = real_images(), compute_two_photon_images(scan_bench(), seed=7)
    assert np.abs(images.pictures[2] - others.pictures[2]).max() > 0.5
    np.testing.assert_allclose(images.brightness, others.brightness, atol=0.02)


def test_a_long_focus_is_summed_beyond_the_block_and_a_very_long_one_has_no_images():
    light = lights_along_x(scan_bench())[-1]
    step_um, depth_step_um = steps_um([light])
    whole = SpotVolume(light, step_um, depth_step_um)
    short = SpotVolume(light, step_um, depth_step_um, keep_um=3.0)
    assert max(-short.first, short.last) * depth_step_um <= 3.0 < whole.last * depth_step_um
    signals = [
        spot.beyond + sum(plane.values.sum() for plane in spot.planes()) for spot in (whole, short)
    ]
    assert signals[0] == pytest.approx(signals[1], rel=0.01)
    scan_lens_only = scan_bench()
    del scan_lens_only.elements[3:]
    scan_lens_only.image_z = scan_lens_only.elements[2].z + 110.0
    result = compute_two_photon_images(scan_lens_only)
    assert "too long to tell one cell" in result.unavailable_reason and not result.pictures


def test_it_can_be_stopped():
    asked = []

    def after_a_while() -> bool:
        asked.append(1)
        return len(asked) > 50

    with pytest.raises(TwoPhotonStopped):
        compute_two_photon_images(scan_bench(), should_stop=after_a_while)


# ------------------------------------------------------------------------------ the samples


@pytest.mark.parametrize("kind", SAMPLES, ids=lambda kind: kind.name)
def test_a_block_fills_whole_voxels_and_is_the_same_each_time(kind):
    sample = make_sample(kind, BLOCK_UNIT_UM / 128, BLOCK_UNIT_UM / 32)
    deep, rows, columns = sample.filled.shape
    assert rows * sample.step_um == columns * sample.step_um == kind.width_um
    assert deep * sample.depth_step_um == kind.depth_um
    assert 0.0 <= sample.filled.min() and sample.filled.max() <= 1.0
    again = make_sample(kind, BLOCK_UNIT_UM / 128, BLOCK_UNIT_UM / 32)
    np.testing.assert_array_equal(sample.filled, again.filled)


def test_a_cell_is_a_bright_rim_round_a_dim_nucleus():
    sample = make_sample(CELLS, 0.5, 1.0)
    shapes = CELLS.shapes(np.random.default_rng(649), CELLS.width_um, CELLS.depth_um)
    bodies, nuclei = shapes[::2], shapes[1::2]
    assert len(bodies) == len(nuclei) and all(each.replaces for each in nuclei)
    for body, nucleus in zip(bodies, nuclei):
        ends = np.array(body.start), np.array(body.end)
        length = np.linalg.norm(ends[1] - ends[0]) + body.start_radius + body.end_radius
        assert length == pytest.approx(CELL_DIAMETER_UM)
        x, y, z = 0.5 * (np.array(nucleus.start) + np.array(nucleus.end))
        deep, rows, columns = sample.filled.shape
        row = sample.filled[
            round(z / sample.depth_step_um) % deep, round(y / sample.step_um) % rows
        ]
        middle = round(x / sample.step_um)
        assert row[middle % columns] == pytest.approx(nucleus.label, abs=0.01)
        way = (middle + np.arange(round(18.0 / sample.step_um))) % columns
        assert row[way].max() == pytest.approx(body.label, abs=0.02)  # the rim
    dim = [each.label < 0.2 * body.label for body, each in zip(bodies, nuclei)]
    assert 0.75 < np.mean(dim) < 1.0  # a few are bright throughout


def test_round_the_cells_is_a_glow_that_leaves_them_and_other_cells_out():
    sample = make_sample(CELLS, 0.5, 1.0)
    round_them = sample.background
    assert round_them is not None and round_them.shape == sample.filled.shape
    assert round_them[sample.filled > 0.5].max() < 0.5  # only half filled voxels have both
    assert 0.08 < np.median(round_them[sample.filled == 0.0]) < 0.15
    assert 0.02 < np.mean((sample.filled == 0.0) & (round_them < 1e-3)) < 0.15  # the shadows
    finer = make_sample(CELLS, 0.375, 1.0).background
    assert finer is not None and finer.mean() == pytest.approx(round_them.mean(), rel=0.03)


def test_the_structures_have_the_sizes_the_report_gives():
    dendrites, axons = (
        kind.shapes(np.random.default_rng(1), kind.width_um, kind.depth_um)
        for kind in (DENDRITES, AXONS)
    )
    rods = [shape for shape in axons if shape.start != shape.end]
    radii = [each for shape in rods for each in (shape.start_radius, shape.end_radius)]
    assert 0.25 <= min(radii) and max(radii) <= 0.5
    heads = [shape.start_radius for shape in dendrites if shape.start == shape.end]
    assert 0.25 <= min(heads) and max(heads) <= 0.5 and len(heads) > 1000
    assert max(shape.start_radius for shape in dendrites) <= 1.5


def test_a_correlation_is_one_at_no_distance_and_the_mean_far_off():
    filled = (np.random.default_rng(3).random((8, 12, 12)) < 0.2).astype(np.float32)
    sample = Sample(filled, 1.0, 1.0)
    correlation = sample.own_correlation()
    assert correlation[0, 0, 0] == pytest.approx(1.0, abs=1e-5)
    assert np.median(correlation) == pytest.approx(sample.share_filled, abs=0.02)
    by_hand = (filled * np.roll(filled, (-1, -2, 3), (0, 1, 2))).sum() / filled.sum()
    assert correlation[1, 2, -3] == pytest.approx(by_hand, abs=1e-5)
    turned = over_all_turns(correlation)
    np.testing.assert_allclose(turned, turned.transpose(0, 2, 1), atol=1e-6)
    assert turned[1, 2, 3] == pytest.approx(turned[1, -2, 3], abs=1e-6)
    assert turned.sum() == pytest.approx(correlation.sum(), rel=1e-5)


# ------------------------------------------------------------------ which designs, which changes


def test_only_a_two_photon_scan_in_two_directions_has_images():
    assert two_photon_images_reason(scan_bench()) == ""
    visible = scan_bench()
    all_fields.set_all_fields(visible, "wavelength_nm", 555.0)
    assert "700 nm" in two_photon_images_reason(visible)
    one_way = without_second_scanner(scan_bench())
    assert two_photon_images_reason(one_way) == NO_MAP_REASON
    assert compute_two_photon_images(one_way).unavailable_reason == NO_MAP_REASON
    no_focus = scan_bench()
    del no_focus.elements[-1]
    assert compute_two_photon_images(no_focus).unavailable_reason == PARALLEL_REASON


def test_the_fingerprint_changes_only_with_what_matters():
    before = images_fingerprint(scan_bench())
    for name, value in (
        ("selected_field_index", 0),
        ("rays_per_field", 7),
        ("ignore_field_curvature", False),
        ("assembly_names", {1: "Scan lens"}),
    ):
        state = scan_bench()
        setattr(state, name, value)
        assert images_fingerprint(state) == before, name
    labelled = scan_bench()
    labelled.elements[2].label = "my lens"
    assert images_fingerprint(labelled) == before
    moved = scan_bench()
    moved.elements[2].z += 0.1
    wider = scan_bench(diameter_mm=4.1)
    assert before not in (images_fingerprint(moved), images_fingerprint(wider))


# ---------------------------------------------------------------------- the line and the maps


def test_the_line_never_rises_as_the_strehl_ratio_falls_and_stays_within_the_points():
    random = np.random.default_rng(5)
    strehl = random.uniform(0.2, 0.9, 25)
    brightness = strehl**1.5 + random.normal(0.0, 0.05, 25)
    brightness[3] = np.nan
    x, y = falling_line(strehl, brightness)
    assert (np.diff(x) > 0.0).all() and (np.diff(y) >= 0.0).all()
    assert strehl.min() <= x[0] and x[-1] <= strehl.max()
    assert np.abs(y - x**1.5).max() < 0.1
    for too_few in (np.full(25, 0.99), np.array([0.5])):
        assert falling_line(too_few, np.ones_like(too_few))[0].size == 0


def test_between_the_scan_points_a_missing_one_leaves_a_hole():
    result = made_up_images()
    whole = values_between(result, result.brightness[0], 9)
    np.testing.assert_allclose(whole[::2, ::2], result.brightness[0], atol=1e-9)
    holed = result.brightness[0].copy()
    holed[0, 0] = np.nan
    between = values_between(result, holed, 9)
    assert np.isnan(between[0, 0]) and np.isfinite(between[2:, 2:]).all()


# ------------------------------------------------------------------------------ the report


def made_up_images() -> TwoPhotonImages:
    """Images of no design: dimmer towards the corners, the pictures noise."""
    angles = np.linspace(-5.0, 5.0, 5)
    off = np.hypot(*np.meshgrid(angles, angles)) / 10.0
    brightness = np.stack([1.0 - share * off for share in (0.5, 0.8, 1.0)])
    random = np.random.default_rng(0)
    return TwoPhotonImages(
        920.0,
        sample_names=[kind.name for kind in SAMPLES],
        across_name="x",
        up_name="y",
        across_deg=angles,
        up_deg=angles,
        strehl=1.0 - off,
        light_through=np.ones((5, 5)),
        brightness=brightness,
        brightness_uncut=brightness,
        pictures=[random.random((3, 3, 20, 20), np.float32) for _kind in SAMPLES],
        picture_um=[110.0, 40.0, 40.0],
        picture_columns=[0, 2, 4],
        picture_rows=[0, 2, 4],
    )


def test_the_card_has_three_pictures_three_maps_and_one_graph():
    page = images_html(made_up_images())
    assert page.count('class="scan-picture"') == page.count('class="brightness-map"') == 3
    assert page.count('class="chart"') == 1 and page.count("data:image/png") == 27
    assert page.count(">x=-5°, y=5°<") == 3 and "20 µm" in page and page.count("10 µm") == 2
    assert "<li>" not in page  # no notes, unless something is wrong


def test_a_map_reads_out_the_brightness_at_its_angles():
    result = made_up_images()
    data = map_dict(result, 2)
    assert (data["across"], data["up"], data["names"]) == ([-5.0, 5.0], [-5.0, 5.0], ["x", "y"])
    last = data["count"] - 1
    row, column = round(0.75 * last), last
    expected = 100.0 * result.brightness[2][3, 4]
    assert data["brightness"][row * data["count"] + column] == pytest.approx(expected, abs=0.1)


def test_the_maps_share_their_lines_and_an_even_one_has_none():
    result = made_up_images()
    assert contour_step(result) == 0.1
    result.brightness = 1.0 - 0.1 * (1.0 - result.brightness)
    assert contour_step(result) == 0.02
    even = np.full((3, 5, 5), 0.995)
    even[:, 2, 2] = 1.0
    result.brightness = even
    figure = draw_brightness_map(result, 0, contour_step(result))
    assert not figure.axes[0].texts


def test_before_its_results_the_card_has_all_the_rest():
    """Black pictures with angles and scale bars, empty maps and an empty graph."""
    page = two_photon_images_report.waiting_html(model_of(scan_bench()))
    for words, count in (("Image", 3), ("Map", 3), ("Graph", 1)):
        assert page.count(f"{words} generating…") == count
    assert page.count(">x=-5°, y=5°<") == 3 and "20 µm" in page and "no spot" not in page
    assert page.count("<figcaption>") == 3 and page.count('class="chart"') == 1
    assert "data:image/png" not in page


def test_a_position_with_no_spot_says_so():
    result = made_up_images()
    result.brightness[:, 0, 0] = result.brightness_uncut[:, 0, 0] = result.strehl[0, 0] = np.nan
    for pictures in result.pictures:
        pictures[0, 0] = np.nan
    result.missing_reason = "The light is too far from a sharp focus"
    page = images_html(result)
    assert page.count("no spot here") == 3
    assert "No spot at some scan positions: the light is too far" in page


def test_the_report_has_the_card_only_where_it_means_something(monkeypatch):
    monkeypatch.setattr(
        two_photon_images_report, "compute_two_photon_images", lambda state: made_up_images()
    )
    cards = two_photon_cards(model_of(scan_bench()))
    assert [card_key(card) for card in cards] == ["two_photon", "two_photon_scan", CARD_KEY]
    late = two_photon_cards(model_of(scan_bench()), late=True)
    assert waiting_key(late[2]) == late_key_of_state(scan_bench()) != ""
    visible = scan_bench()
    all_fields.set_all_fields(visible, "wavelength_nm", 555.0)
    assert two_photon_cards(model_of(visible)) == []
    one_way = two_photon_cards(model_of(without_second_scanner(scan_bench())))
    assert CARD_KEY not in [card_key(card) for card in one_way]
