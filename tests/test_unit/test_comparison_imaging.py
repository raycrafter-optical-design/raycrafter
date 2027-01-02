"""The comparison page of the searches judged by an image (#622)."""

from __future__ import annotations

import json
from copy import deepcopy
from dataclasses import replace

import pytest

from raycrafter.core.beam_profile import BeamProfile
from raycrafter.core.design_request import EXPAND, FOCUS_TO_SPOT
from raycrafter.core.image_scene import ImageScene, asked_image_scene
from raycrafter.core.model import OpticalModel
from raycrafter.core.placement import make_paraxial_lens
from raycrafter.core.relay_measures import share_inside
from raycrafter.core.relay_request import PLAIN
from raycrafter.core.relay_symmetric import is_symmetric_bench
from raycrafter.core.search_forms import (
    BETTER_LENS,
    MIRROR_RELAY,
    PHANTOM_PATH,
    SCAN_AND_TUBE,
    SCAN_LENS,
    TUBE_LENS,
)
from raycrafter.core.source_forms import COLLIMATOR
from raycrafter.core.state import state_to_dict
from raycrafter.lenscatalog.vendors import load_catalog
from raycrafter.report import comparison_imaging
from raycrafter.report.comparison import (
    ComparedDesign,
    build_comparison_from_data,
    comparison_request,
)
from raycrafter.report.comparison_metrics import SearchFigures

SCENE = ImageScene(SCAN_LENS, "f = 100 mm", "lenses \u00b1 0.15 mm off centre", "Scanner")
BUILDS = (0.7, 0.75, 0.8, 0.85, 0.9)


def design(name: str, part: str, builds=BUILDS, builds_set=()) -> ComparedDesign:
    model = OpticalModel(empty=True)
    model.add_lens(part, "Thorlabs")
    model.set_field_values(0, {"diameter_mm": 5.0, "angle_deg": 3.0, "wavelength_nm": 587.6})
    model.autofocus()
    figures = SearchFigures(
        practice=0.8,
        builds=builds,
        builds_set=builds_set,
        wavelengths_nm=(587.6,),
        facts=(("Length", "107 mm", "first glass to image"),),
    )
    return ComparedDesign(name, "", model.state, figures)


def page(designs: list[ComparedDesign], scene: ImageScene | None) -> str:
    return build_comparison_from_data(
        json.loads(json.dumps(comparison_request(designs, "scan lens", scene)))
    )


@pytest.fixture(scope="module")
def scan_page() -> str:
    better = tuple(each + 0.09 for each in BUILDS)
    return page(
        [
            design("one", "AC254-100-A", builds_set=better),
            design("two", "LA1509-A", tuple(0.5 * each for each in BUILDS), better),
        ],
        SCENE,
    )


def test_the_page_leads_with_the_builds_and_the_curves_over_the_scan(scan_page):
    order = [
        "the sharpest once built",
        "Sharpness, once built",
        "Over the scan",
        "Field curvature",
        "Distortion",
        "Telecentricity",
        "What has to be right",
        "Parts and distances",
    ]
    start = scan_page.index(order[0])  # the bar above names the sections too
    places = [scan_page.index(words, start) for words in order]
    assert places == sorted(places)
    assert "Mount the scanner so that it can be moved" in scan_page
    assert scan_page.count('fill-opacity="0.35"') == 4 * len(BUILDS)  # a dot for every build
    assert "107 mm" in scan_page and "lenses \u00b1 0.15 mm off centre" in scan_page


def test_a_search_without_builds_says_so_and_a_collimator_has_no_plots_of_an_image():
    bare = design("one", "AC254-100-A", builds=())
    bare = replace(bare, figures=replace(bare.figures, practice=None))
    said = page([bare, bare], replace(SCENE, key=COLLIMATOR, source_name="Source"))
    assert "This search simulates no builds" in said and "Spot diagram" not in said
    assert "No builds were simulated" in page([bare, bare], SCENE)
    swapped = replace(bare, figures=SearchFigures(facts=(("Spot radius", "2.1 \u00b5m", ""),)))
    assert "No builds were simulated" in page([swapped, swapped], None)
    assert "No builds were simulated" not in page([replace(bare, figures=None)], None)


def test_builds_better_than_perfect_alignment_are_explained_and_only_gains_are_advised():
    lucky, worse = (*BUILDS, 1.0), tuple(0.9 * each for each in BUILDS)
    said = page(
        [
            design("one", "AC254-100-A", lucky, worse),
            design("two", "LA1509-A", BUILDS, tuple(each + 0.09 for each in BUILDS)),
        ],
        SCENE,
    )
    assert "Perfect alignment: every part exactly in its place" in said
    assert "Some builds do better than that" in said and "Scanner position adjusted" in said
    advice = said[said.index("Mount the scanner so that it can be moved") :].split("</p>")[0]
    assert ">B</span>" in advice and ">A</span>" not in advice


def test_symmetric_relays_are_told_from_others_and_explained_only_beside_them():
    def relay(*parts: tuple[str, bool], gap_mm: float = 90.0) -> ComparedDesign:
        model = OpticalModel(empty=True)
        for number, (part, flipped) in enumerate(parts):
            model.add_lens(part, "Thorlabs")
            if flipped:
                model.flip_lens(number)
        for number in range(len(parts) - 1):
            model.set_gap(number, gap_mm)
        figures = SearchFigures(builds=BUILDS, wavelengths_nm=(587.6,))
        return ComparedDesign("a relay", "", model.state, figures)

    pair = relay(("AC254-100-A", True), ("AC254-100-A", False))
    same_way = relay(("AC254-100-A", False), ("AC254-100-A", False))
    other = relay(("AC254-100-A", True), ("AC254-150-A", False))
    both_ways_alike = relay(("LB1676", False), ("LB1676", False))  # a biconvex lens
    found = [is_symmetric_bench(each.state) for each in (pair, same_way, other, both_ways_alike)]
    assert found == [True, False, False, True]
    conic = deepcopy(both_ways_alike.state)
    first = conic.elements[0]
    first.surfaces = [replace(first.surfaces[0], conic=-3.0), *first.surfaces[1:]]
    assert not is_symmetric_bench(conic)
    figures = SearchFigures(builds=BUILDS)

    def line(*symmetric: bool) -> str:
        return comparison_imaging._symmetry_line(
            [
                comparison_imaging.ImagingDesign(
                    "one", "", letter, "#123456", None, figures, None, is_symmetric=each
                )
                for letter, each in zip("ABC", symmetric)
            ]
        )

    assert line(True, True) == line(False, False) == ""
    said = line(False, True, True)
    assert said.index(">B<") < said.index("are symmetric") < said.index(">A<")
    assert "Coma, distortion and lateral colour then cancel" in said


def test_light_missing_the_back_aperture_is_said_of_a_relay():
    figures = SearchFigures(builds=BUILDS)
    made = comparison_imaging.ImagingDesign("one", "", "A", "#123456", None, figures, None)
    assert made.light_kept(1.0, 20.0) is None  # no beam was looked at
    assert comparison_imaging._light_line([made], replace(SCENE, key=SCAN_AND_TUBE)) == ""


def test_a_relay_onto_a_mirror_shows_no_image_plane_to_build_and_old_results_say_why():
    one = design("one", "AC254-100-A")
    model = OpticalModel(empty=True)
    model.state = deepcopy(one.state)
    model.state.elements.append(make_paraxial_lens(50.0, z=model.state.image_z + 10.0))
    model.state.image_z += 60.0
    ends = replace(one, state=model.state, judged=one.state)
    scene = replace(SCENE, key=MIRROR_RELAY)
    said = page([ends, ends], scene)
    parts = said[said.index("Parts and distances") :].split("Along the axis")[0]
    assert "AC254-100-A" in parts and "Paraxial" not in parts and "Image plane" not in parts
    assert "behind the ideal lens at the next mirror" in said
    assert "of the relay alone: the scan lens and tube lens behind it will change them" in said
    old = replace(one, figures=SearchFigures(practice=0.8))
    said = page([old, old], scene)
    assert "older RayCrafter" in said and "No builds were simulated" not in said


def test_only_searches_judged_by_an_image_have_a_scene():
    assert asked_image_scene(PHANTOM_PATH, {}, "") is None
    scene = asked_image_scene(TUBE_LENS, {}, "f = 200 mm")
    assert scene is not None and scene.mapping == "f-tan" and not scene.is_scanned


def test_light_is_only_lost_at_a_next_mirror_whose_size_is_known():
    values = {"next_mm": 4.0, "next_mirror": PLAIN, "beam_mm": 4.0}
    scene = asked_image_scene(MIRROR_RELAY, values, "")
    assert scene.aperture_mm is None and scene.asked_mm == 4.0 and scene.mapping == "f-tan"
    assert "the width asked for there, 4 mm" in comparison_imaging._dashed_words(scene)
    named = asked_image_scene(MIRROR_RELAY, {**values, "next_mirror": "GVS011/M"}, "")
    assert named.aperture_mm > 8.0 and named.asked_mm == 4.0
    assert "widest beam" in comparison_imaging._dashed_words(named)
    back = asked_image_scene(SCAN_AND_TUBE, {"back_mm": 20.0}, "")
    assert back.aperture_mm == back.asked_mm == 20.0


def test_the_parts_say_which_lens_is_turned_round():
    turned = design("one", "AC254-100-A")
    model = OpticalModel(empty=True)
    model.state = turned.state
    model.flip_lens(0)
    said = page([replace(turned, state=model.state), design("two", "AC254-100-A")], SCENE)
    assert said.count("turned round</small>") == 1


def test_the_number_of_builds_is_said_of_each_design():
    said = page([design("one", "AC254-100-A"), design("two", "AC254-100-A", BUILDS[:3])], SCENE)
    assert "simulated builds (5 of A, 3 of B" in said and "rough" in said


def test_a_design_that_was_not_built_is_named_and_a_collimator_of_old_is_called_old():
    said = page([design("one", "AC254-100-A"), design("two", "AC254-100-A", ())], SCENE)
    assert "Not judged as built: two." in said and "older RayCrafter" not in said
    old = design("one", "AC254-100-A", ())
    said = page([old, old], replace(SCENE, key=COLLIMATOR, source_name="Source"))
    assert "older RayCrafter" in said and "simulates no builds" not in said


def expander(builds: tuple[float, ...]) -> ComparedDesign:
    model = OpticalModel(empty=True)
    model.add_lens("AC127-050-A", "Thorlabs")
    model.add_lens("AC254-200-A", "Thorlabs")
    model.set_gap(0, 244.0)
    model.set_field_values(0, {"diameter_mm": 3.0, "wavelength_nm": 587.6})
    model.state.tolerances.decentre_mm = 0.07
    figures = SearchFigures(practice=0.9, builds=builds, wavelengths_nm=(587.6,))
    return ComparedDesign("one", "", model.state, figures)


@pytest.mark.parametrize("builds", [BUILDS, ()])
def test_a_better_lens_in_a_beam_expander_is_not_judged_by_spots(builds):
    each = expander(builds)
    bench = state_to_dict(each.state)
    scene = asked_image_scene(BETTER_LENS, {"task": EXPAND}, "4x", bench)
    assert scene.is_parallel and "\u00b1 0.07 mm off centre" in scene.limits
    assert asked_image_scene(BETTER_LENS, {"task": FOCUS_TO_SPOT}, "", bench) is None
    said = page([each, each], scene)
    assert ("Sharpness, once built" in said) == bool(builds)
    for of_an_image in ("Spot diagram", "Ray fan", "Spot radius", "RMS spot", "Back focal"):
        assert of_an_image not in said, of_an_image
    if (
        not builds
    ):  # the plain page of the same designs, not known to leave parallel light, has them
        assert "Spot radius" in page([each, each], None)


def test_light_missing_the_aperture_is_that_of_the_designs_own_beam(monkeypatch):
    """A Gaussian beam loses less at its edge than an evenly lit one as wide (#632)."""
    monkeypatch.setattr(comparison_imaging.ImagingDesign, "spread", (3.0, 18.0))
    model = OpticalModel(load_catalog(), empty=True)
    made = comparison_imaging.ImagingDesign(
        "one", "", "A", "#123456", model.state, SearchFigures(builds=BUILDS), None
    )
    even = made.light_kept(0.5, 18.0)
    model.state.beam_profile = BeamProfile.GAUSSIAN
    model.state.gaussian_fill_factor = 4.0 / 6.0
    fill = model.state.gaussian_fill_factor
    whole = share_inside(18.0, 18.0, 0.0, fill)
    assert made.light_kept(0.5, 18.0) == pytest.approx(share_inside(18.0, 18.0, 1.5, fill) / whole)
    assert made.light_kept(0.5, 18.0) > even


def test_the_page_asks_for_a_tolerance_analysis_of_the_whole_bench(scan_page):
    assert "Tolerance analysis" in scan_page and "real scan mirrors" in scan_page
    assert "most for off-axis parabolas" not in scan_page  # there are none
    # The page of one design may be that very report
    assert "Before you buy" not in page([design("one", "AC254-100-A")], SCENE)


def test_the_whole_bench_matters_most_for_parabolas():
    model = OpticalModel(empty=True)
    model.add_instrument("parabolic_scan_engine", {})
    figures = SearchFigures(builds=BUILDS)
    designs = [
        comparison_imaging.ImagingDesign("one", "", letter, "#123456", model.state, figures, None)
        for letter in "AB"
    ]
    assert "most for off-axis parabolas" in comparison_imaging.whole_bench_line(designs, SCENE)
