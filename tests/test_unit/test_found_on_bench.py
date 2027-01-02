"""What a relay or a scan lens that a search found has on the bench (#593): the scan mirror and an
objective of a real one's size, against the fixed beams and the slow lens that it was judged with."""

import copy
import math
from dataclasses import replace

import numpy as np
import pytest

from raycrafter.core import field_names, project_file, scanners
from raycrafter.core.analysis import trace_spot
from raycrafter.core.design_summary import compute_design_summary
from raycrafter.core.fast_trace import Light
from raycrafter.core.focusing import is_collimated
from raycrafter.core.found_on_bench import (
    ASSUMED,
    GIVEN,
    SHORTEST,
    objective_for,
    plain_mirror_mm,
    put_between_mirrors,
    put_on_bench,
    with_real_objective,
)
from raycrafter.core.model import OpticalModel
from raycrafter.core.perturbation import ElementErrors
from raycrafter.core.placement import make_ideal_objective, make_paraxial_lens
from raycrafter.core.project_file import ProjectFileError
from raycrafter.core.relay_measures import build_relay, focus_relay
from raycrafter.core.return_pass import element_problem
from raycrafter.core.scan_map import compute_scan_map, one_way_reason
from raycrafter.core.searched_design import PlacedPart, _each_field
from raycrafter.core.state import BeamProfile, LensAberrations
from raycrafter.core.tolerancing import evaluate_build, field_grid
from raycrafter.core.tube_lens_result import FoundDesign
from raycrafter.core.two_photon_light import ends_in_ideal_lens
from raycrafter.core.wavefront_results import compute_psf
from raycrafter.core.zmx_left_out import left_out_of_zmx
from raycrafter.lenscatalog import thorlabs
from raycrafter.lenscatalog.vendors import load_catalog

COLOURS = (920.0, 980.0, 1040.0)
ACHROMATS = (("AC254-050-B", True), ("AC508-200-B", False))


def strehl_ratios(state) -> np.ndarray:
    return np.array([compute_psf(each, with_picture=False).strehl for each in _each_field(state)])


@pytest.fixture(scope="module")
def judged():
    """A relay of two achromats, set for parallel light as those that the search finds, as the search
    judges it, and its light: 4 mm at 4 degrees onto
    16 mm."""
    light = Light(2.0, 4.0, COLOURS)
    parts = [PlacedPart(thorlabs.VENDOR_NAME, name, turned) for name, turned in ACHROMATS]
    state = build_relay(load_catalog(), parts, [247.7], 42.0, 200.0, light, 16.0, 4.0)
    focus_relay(state, light)
    return state, light


@pytest.fixture
def design(judged):
    state, light = judged
    found = FoundDesign.__new__(FoundDesign)
    found.state, found.notes, found.on_bench = state, [], []
    put_on_bench(found, light, "CRS 8 kHz", objective_for(16.0, 12.5, 1.0), 1)
    return found


def test_the_objective_is_the_users_or_15_mm_or_the_shortest_that_works():
    assert objective_for(20.0, 12.5, 2.5).chosen == GIVEN
    usual = objective_for(20.0, None, 2.5)
    assert (usual.focal_length_mm, usual.chosen) == (15.0, ASSUMED)
    assert usual.field_mm == pytest.approx(2 * 15.0 * math.sin(math.radians(2.5)))
    for given in (None, 10.0):
        wide = objective_for(30.0, given, 2.5)
        assert wide.chosen == SHORTEST and "shortest" in wide.words
        assert 0.94 < 15.0 / wide.focal_length_mm <= 0.95


@pytest.mark.parametrize("focal_mm", [10.0, 15.0, 20.0])
def test_a_real_objective_shows_what_the_search_judged(judged, focal_mm):
    state, light = judged
    seen = with_real_objective(state, light, focal_mm)
    assert strehl_ratios(seen) == pytest.approx(strehl_ratios(state), abs=0.01)
    objective = seen.elements[-1]
    assert seen.image_z - objective.z == pytest.approx(focal_mm, abs=0.1)
    assert objective.is_back_aperture and objective.sine_condition
    assert objective.name == f"Ideal objective f={focal_mm:g} mm"
    summary = compute_design_summary(seen)
    assert min(summary.rays_transmitted) == max(summary.rays_launched)


def test_a_plain_ideal_lens_would_flatter_it(judged):
    """Why the objective obeys the sine condition."""
    state, light = judged
    thin = with_real_objective(state, light, 10.0)
    thin.elements[-1].sine_condition = False
    focus_relay(thin, light)
    assert np.abs(strehl_ratios(thin) - strehl_ratios(state)).max() > 0.02


@pytest.mark.parametrize("turn_deg", [None, 0.0])  # the mirror scans along y, then along x
def test_the_scan_mirror_comes_first_and_says_what_was_judged(judged, design, turn_deg):
    state, light = judged
    scanning, fixed = design.on_bench
    assert scanning.name == "CRS 8 kHz, 980 nm"
    assert fixed.name == "Fixed beams, every colour"
    assert "980 nm" in scanning.note and "\u03bb" in scanning.note
    assert scanning.state.beam_profile == BeamProfile.UNIFORM
    model = OpticalModel(load_catalog(), empty=True)
    model.state = scanning.state
    if turn_deg is not None:
        model.set_mirror(0, turn_deg=turn_deg)
    expected = strehl_ratios(state).reshape(3, 3)[[2, 1, 0, 1, 2]]
    for number, colour in enumerate(COLOURS):  # another colour is one edit away
        model.set_field_values(2, {"wavelength_nm": colour})
        assert {each.wavelength_nm for each in model.state.fields} == {colour}
        assert strehl_ratios(model.state) == pytest.approx(expected[:, number], abs=0.01)
        summary = compute_design_summary(model.state)
        assert min(summary.rays_transmitted) == max(summary.rays_launched)


def test_with_no_scanner_a_plain_mirror_takes_the_whole_beam(judged):
    state, light = judged
    found = FoundDesign.__new__(FoundDesign)
    found.state, found.notes, found.on_bench = state, [], []
    put_on_bench(found, light, None)
    scanning = found.on_bench[0]
    assert scanning.name == "Scan mirror, 980 nm"
    mirror = scanning.state.elements[0]
    assert mirror.scan.max_angle_deg == 4.0
    assert mirror.diameter_mm == plain_mirror_mm(4.0, 4.0) > 4.0
    summary = compute_design_summary(scanning.state)
    assert min(summary.rays_transmitted) == max(summary.rays_launched)


def test_a_scanner_that_cannot_stand_there_leaves_the_fixed_beams(judged):
    state, light = judged
    found = FoundDesign.__new__(FoundDesign)
    found.state, found.notes, found.on_bench = state, [], []
    put_on_bench(found, Light(2.0, 40.0, COLOURS), "CRS 8 kHz")
    assert [each.name for each in found.on_bench] == ["Fixed beams, every colour"]
    assert "not shown on the bench" in found.notes[0]


def test_an_error_costs_on_the_bench_what_it_does_in_the_search(judged, design):
    state, _light = judged
    colours = [float(each) for each in COLOURS]

    def along_the_scan(bench, lens):
        grid = field_grid(bench, colours)
        errors = {lens: ElementErrors(decentre_y_mm=0.1)}
        strehl = evaluate_build(bench, grid, errors).strehl
        return min(
            strehl[number] for number, light in enumerate(grid.lights) if not light.angle_x_deg
        )

    slow = along_the_scan(state, 0)
    for version, lens in zip(design.on_bench, (1, 0), strict=True):
        tolerances = version.state.tolerances
        assert tolerances.wavelengths_nm == colours
        # What the report says is set anew: the distance between scan lens and tube lens
        assert tolerances.compensator_gaps == [version.state.elements[lens].element_id]
        assert along_the_scan(version.state, lens) == pytest.approx(slow, abs=0.01)


def test_the_tolerance_analysis_finds_the_focus_of_a_fast_objective(design):
    """Its depth of focus is 2 um: 0.9 um from the focus is not near enough."""
    bench = design.on_bench[1].state
    grid = field_grid(bench, [980.0])
    best = evaluate_build(bench, grid, {}).strehl.min()
    away = evaluate_build(replace(bench, image_z=bench.image_z + 0.0009), grid, {}).strehl.min()
    assert away == pytest.approx(best, abs=0.003)


@pytest.mark.parametrize("focal_mm", [10.0, 12.5])
def test_refocusing_a_build_never_makes_its_worst_light_worse(judged, focal_mm):
    """The foci of the fields then lie within 1 um, and their mean is not the best of all."""
    state, light = judged
    bench = with_real_objective(state, light, focal_mm)
    grid = field_grid(bench, [float(each) for each in COLOURS])
    as_searched = strehl_ratios(state).min()
    assert evaluate_build(bench, grid, {}).strehl.min() > as_searched - 0.01


def test_the_objective_is_kept_in_a_project_and_an_older_raycrafter_refuses_it(tmp_path, design):
    path = tmp_path / "relay.raycrafter"
    project_file.save_project(design.on_bench[0].state, path, design.on_bench)
    again = project_file.read_project(path)
    assert again.state.elements[-1].sine_condition
    assert [each.name for each in again.named_designs] == [each.name for each in design.on_bench]
    assert strehl_ratios(again.state) == pytest.approx(strehl_ratios(design.on_bench[0].state))
    # A plain ideal lens is written as it always was
    model = OpticalModel(empty=True)
    model.insert_element(make_paraxial_lens(50.0, 100.0))
    model.save_project(str(tmp_path / "plain.raycrafter"))
    assert "sine_condition" not in (tmp_path / "plain.raycrafter").read_text(encoding="utf-8")
    # What a version without the key says of one it does not know
    newer = path.read_text(encoding="utf-8").replace('"sine_condition"', '"of_a_later_version"')
    newer = newer.replace('"written_by": "', '"written_by": "RayCrafter 99.0, then ')
    path.write_text(newer, encoding="utf-8")
    with pytest.raises(ProjectFileError, match="update RayCrafter to open it"):
        project_file.read_project(path)


def test_editing_an_ideal_objective_and_what_it_cannot_do():
    model = OpticalModel(empty=True)
    model.insert_element(make_ideal_objective(15.0, 100.0, 20.0))
    model.set_paraxial_lens(0, 12.5, 20.0)
    objective = model.state.elements[0]
    assert objective.sine_condition and objective.name == "Ideal objective f=12.5 mm"
    with pytest.raises(ValueError, match="positive"):
        model.set_paraxial_lens(0, -12.5, 20.0)
    refused = model.state.elements[0]  # it keeps its name too
    assert (refused.name, refused.paraxial_focal_length_mm) == (objective.name, 12.5)
    assert refused.name == "Ideal objective f=12.5 mm"
    assert not ends_in_ideal_lens(model.state)
    assert "one way" in element_problem(model.state, objective)
    assert any("sine condition" in each for each in left_out_of_zmx(model.state))
    model.set_lens_aberrations(0, LensAberrations())
    assert not model.state.elements[0].sine_condition


@pytest.mark.parametrize("next_scanner, name", [(None, "Next scan mirror"), ("GVS001", "GVS001")])
def test_onto_a_next_mirror_an_ideal_lens_makes_an_image_of_the_light_that_leaves_it(
    judged, next_scanner, name
):
    state, light = judged
    found = FoundDesign.__new__(FoundDesign)
    found.state, found.notes, found.on_bench = state, [], []
    put_between_mirrors(found, light, "CRS 8 kHz", next_scanner, 16.0)
    assert not found.notes
    scanning, fixed = (each.state for each in found.on_bench)
    for bench in (scanning, fixed):
        mirror, lens = bench.elements[-2:]
        assert name in mirror.name and mirror.z == pytest.approx(state.elements[-1].z)
        # 50 mm behind the mirror, where the beams cross, and the image 50 mm behind that (#610)
        assert lens.is_paraxial and lens.paraxial_focal_length_mm == 50.0
        assert lens.z - mirror.z == pytest.approx(50.0)
        assert bench.image_z - lens.z == pytest.approx(50.0)
        assert not any(each.is_back_aperture for each in bench.elements)
        parallel = replace(bench, elements=bench.elements[:-1])
        for number in range(len(bench.fields)):  # no beam of the scan is cut off at its rim
            behind, before = (
                trace_spot(replace(each, selected_field_index=number)) for each in (bench, parallel)
            )
            assert behind.pattern_rays_through == before.pattern_rays_through > 0
        assert is_collimated(trace_spot(parallel))
    assert len(scanning.fields) == 5  # the first mirror alone turns the beams
    # The next scanner does not bring its own beam: it stays the one asked for
    assert scanning.fields[0].diameter_mm == pytest.approx(2.0 * light.semi_diameter_mm)
    assert scanning.beam_profile == fixed.beam_profile


@pytest.mark.parametrize(
    "beam_mm, part, angle_deg, why",
    [
        (
            4.1,
            "GVS001",
            8.0,
            "as the first does",
        ),  # a relay that is 1:1 within the lenses' tolerance
        (8.0, "GVS001", 4.02, "when it arrives there"),
        (2.0, "CRS 4 kHz", 12.0, "the most it can"),
    ],
)
def test_the_next_scanner_scans_as_far_as_the_first_and_across_it(
    judged, beam_mm, part, angle_deg, why
):
    """#652: both used to scan in y, the next one by 5 degrees whatever was asked for."""
    state, light = judged
    light = replace(light, field_deg=8.0)
    assert 2.0 * light.semi_diameter_mm == pytest.approx(4.0)
    found = FoundDesign.__new__(FoundDesign)
    found.state, found.notes, found.on_bench = state, [], []
    put_between_mirrors(found, light, "CRS 8 kHz", part, beam_mm)
    opened = found.on_bench[0]
    assert field_names.axis_names(opened.state) == ["y", "x"]
    scans = [each.scan for each in scanners.scanning_mirrors(opened.state)]
    assert scans[0].max_angle_deg == pytest.approx(8.0)
    assert (
        scans[1].max_angle_deg == pytest.approx(angle_deg, abs=0.01) and scans[1].angle_count == 1
    )
    assert part in opened.note and why in opened.note


def test_a_relay_onto_a_next_scanner_opens_with_a_map_whose_corners_are_lit(judged):
    state, light = judged
    found = FoundDesign.__new__(FoundDesign)
    found.state, found.notes, found.on_bench = state, [], []
    put_between_mirrors(found, light, "CRS 8 kHz", "QS30X-AG", 16.0)
    bench = found.on_bench[0].state
    shown = compute_scan_map(bench, 3)
    assert not shown.unavailable_reason and shown.lit.all() and not shown.vignetted.any()
    # It stands still, so the five beams are as sharp as they were when it was turned the other way
    alike = copy.deepcopy(bench)
    alike.elements[-2].turn_deg = 90.0
    assert one_way_reason(alike)
    assert strehl_ratios(bench) == pytest.approx(strehl_ratios(alike), abs=1e-6)


def test_onto_a_next_mirror_the_bench_is_as_sharp_as_the_search_says():
    """The search focuses for the whole scan behind its ideal lens, and the bench has no lens there:
    the space between scan lens and tube lens does it instead."""
    light = Light(2.0, 8.0, COLOURS)
    parts = [PlacedPart(thorlabs.VENDOR_NAME, name, turned) for name, turned in ACHROMATS]
    state = build_relay(load_catalog(), parts, [247.7], 42.0, 200.0, light, 16.0, 4.0)
    focus_relay(state, light)
    searched = [compute_psf(each, with_picture=False).strehl for each in _each_field(state)]

    def worst_difference(scan_count):
        found = FoundDesign.__new__(FoundDesign)
        found.state, found.notes, found.on_bench = state, [], []
        put_between_mirrors(found, light, "CRS 8 kHz", None, 16.0, scan_count)
        fixed = found.on_bench[1].state
        bench = [compute_psf(each, with_picture=False).strehl for each in _each_field(fixed)]
        return np.abs(np.array(bench) - searched).max(), found

    left_alone, _ = worst_difference(0)
    moved, found = worst_difference(1)
    assert left_alone > 0.1 and moved < 0.02
    assert "further apart" in found.notes[0] or "closer together" in found.notes[0]


@pytest.mark.parametrize("width_mm", [3.0, 5.4])
def test_a_scanner_that_is_not_listed_cuts_on_the_bench_what_the_search_cut(judged, width_mm):
    """#643: the plain mirror in its place is as wide as was said, not wider."""
    _state, light = judged
    light = replace(light, semi_diameter_mm=width_mm / 2.0, fill_factor=4.0 / width_mm)
    parts = [PlacedPart(thorlabs.VENDOR_NAME, name, turned) for name, turned in ACHROMATS]
    state = build_relay(load_catalog(), parts, [247.7], 42.0, 200.0, light, 4.0 * width_mm, 4.0)
    focus_relay(state, light)
    found = FoundDesign.__new__(FoundDesign)
    found.state, found.notes, found.on_bench = state, [], []
    objective = objective_for(4.0 * width_mm, 12.5, 1.0)
    put_on_bench(found, light, None, objective, 1, mirror_width_mm=width_mm)
    scanning, _fixed = found.on_bench
    assert scanning.state.elements[0].diameter_mm == width_mm
    at_full_scan = strehl_ratios(scanning.state)[[0, -1]].mean()
    at_edge = [
        each.angle_deg == pytest.approx(4.0) and each.wavelength_nm == 980.0
        for each in state.fields
    ]
    (judged_strehl,) = strehl_ratios(state)[at_edge]
    assert at_full_scan == pytest.approx(judged_strehl, abs=0.03)
