"""The search for a scan lens among catalogue lenses (#593, recipe C), on a small table of
lenses: the fast numbers, what it returns, what it says it covered, and what it refuses."""

import json
import math
from copy import deepcopy
from dataclasses import replace

import numpy as np
import pytest

from raycrafter import Bench
from raycrafter.core import scan_lens_search
from raycrafter.core.fast_trace import Traced
from raycrafter.core.lens_shapes import LensShapeTable
from raycrafter.core.model import OpticalModel
from raycrafter.core.mounting_loss import mounting_loss_waves
from raycrafter.core.scan_lens_combinations import few_representatives, representatives
from raycrafter.core.scan_lens_measures import scan_measures
from raycrafter.core.scan_lens_request import checked_scan
from raycrafter.core.scan_lens_result import bought_sentence, poor_sentence
from raycrafter.core.scan_lens_search import find_scan_lenses
from raycrafter.core.scan_lens_task import even_focus, polish
from raycrafter.core.searched_design import AsBuilt
from raycrafter.core.tube_lens_search import are_alike
from raycrafter.lenscatalog.catalog import LensCatalog
from raycrafter.lenscatalog.vendors import load_catalog
from tests.small_scan_lens_table import ASKED, found_scan_lenses, small_scan_catalog


@pytest.fixture(scope="module")
def result():
    return found_scan_lenses()


@pytest.fixture(scope="module")
def task_and_lenses():
    request = checked_scan(ASKED)
    lenses = scan_lens_search._lenses_for(request, LensShapeTable(small_scan_catalog()))
    return scan_lens_search._task(request, lenses.oriented), lenses


def test_triples_are_formed_among_no_more_kinds_than_wanted(task_and_lenses):
    lenses = task_and_lenses[0].lenses
    kinds = representatives(lenses)
    np.testing.assert_array_equal(few_representatives(lenses, 1.0, len(kinds)), kinds)
    fewer = few_representatives(lenses, 1.0, len(kinds) - 1)
    assert 0 < len(fewer) < len(kinds)


def test_the_field_is_even_and_better_than_one_achromat_or_a_pair(result):
    best = result.designs[0]
    assert len(best.parts) == 3 and min(best.measures.strehl) > 0.85
    assert best.scan.evenness > 0.9 and best.scan.edge_brightness > 0.98
    for simple in (result.single_achromat, result.achromat_pair):
        assert min(simple.measures.strehl) < 0.6
        assert simple.scan.evenness < 0.8
    one, other = result.achromat_pair.parts
    assert one.part_number == other.part_number and one.reversed != other.reversed
    assert {len(design.parts) for design in result.designs} >= {2, 3}  # the best pair is kept


def test_every_design_keeps_the_limits(result):
    for design in result.designs:
        measures, scan = design.measures, design.scan
        assert measures.focal_length_mm == pytest.approx(50.0, rel=2e-4)
        assert measures.light_through == pytest.approx(1.0) and not measures.warnings
        assert measures.length_mm <= 125.0 and measures.room_behind_mm >= 15.0 - 0.5
        assert measures.smallest_air_mm >= 0.9
        assert scan.telecentric_deg <= 1.15 and scan.f_theta_percent <= 3.25
        # The nearest glass of the first lens, its rim if that is hollow, leaves the scanner room
        first = design.state.lenses[0]
        rim_mm = first.semi_aperture
        radius_mm = first.surfaces_in_use()[0].radius
        hollow = math.isfinite(radius_mm) and radius_mm < 0
        sag_mm = -radius_mm - math.sqrt(radius_mm**2 - rim_mm**2) if hollow else 0.0
        assert design.pupil_distance_mm - sag_mm >= 18.0 - 0.01


def test_a_bought_lens_may_have_its_mirror_moved_as_the_designs_may(result):
    """By the same rules: within the limit on the angle at the image."""
    bought = result.bought_lens
    assert bought.name == "Thorlabs SL50-2P2"
    # At 37.8 mm, its maker's place, it loses a tenth of the light at 13 degrees
    assert 33.5 < bought.pupil_distance_mm < 37.0 and bought.measures.light_through > 0.98
    assert bought.scan.telecentric_deg <= 1.0
    assert any("maker's distance, 37.8 mm" in note and "90 %" in note for note in bought.notes)
    assert any("beyond the vendor file's" in note for note in bought.notes)


def test_two_lenses_with_the_same_optics_are_one_to_buy(result):
    """The LSM54-850 and the LSM54-1050 differ in their coatings: not two rows of one figure."""
    request = checked_scan(ASKED)
    bought, others, _ = scan_lens_search._lenses_to_buy(request, small_scan_catalog())
    (both,) = [each for each in (bought, *others) if "LSM54" in each.name]
    middle_nm = 0.5 * (min(request.wavelengths_nm) + max(request.wavelengths_nm))
    shown, other = ("LSM54-850", "LSM54-1050") if middle_nm < 950 else ("LSM54-1050", "LSM54-850")
    assert both.parts[0].part_number == f"Thorlabs {shown}"
    assert both.same_optics == f"Thorlabs {other}" and other in both.name
    assert "same optics" in both.notes[0]


def test_a_bought_lens_asked_to_go_too_far_is_shown_at_its_own_angle_too(result):
    """The SL50-2P2 is made for 11.5 degrees: it is better there, and passes all the light."""
    bought = result.bought_lens
    assert bought.made_for.field_deg == 11.5 and bought.made_for.light_through > 0.99
    assert min(bought.made_for.strehl) > min(bought.measures.strehl) + 0.03
    sentence = result.covered[-2]
    assert "It is made for 11.5 deg" in sentence and "and the design's 0.9" in sentence
    assert result.others_to_buy[0].made_for is None


def test_the_other_scan_lenses_to_buy_are_shown_at_their_own_focal_length(result):
    """The LSM54 beats every design found at 50 mm: the user must see it."""
    (other,) = result.others_to_buy
    assert other.name == "Thorlabs LSM54-1050 or Thorlabs LSM54-850"
    assert min(other.measures.strehl) > 0.95
    assert other.measures.focal_length_mm == pytest.approx(53.9, abs=0.1)
    assert other.pupil_distance_mm == pytest.approx(17.8, abs=0.1)  # its maker's: no better place
    assert any("nearer than the 18 mm of room" in note for note in other.notes)
    assert "LSM54-850" in result.table()
    sentence = result.covered[-1]
    assert "is not as good as the bought Thorlabs LSM54-1050" in sentence
    assert "8 % longer: larger spots, an easier task" in sentence
    assert "17.8 mm in front of it, nearer than the 18 mm of room" in sentence


def test_what_a_bought_lens_loses_in_its_making_can_only_speak_for_the_design(result):
    """The bought lens's figure is the most it can be: a design above it is better, one below it
    by no more than the design's own loss may be as good."""

    def with_strehl(design, paper: float, built: float):
        measures = deepcopy(design.measures)
        measures.strehl = [paper] * 3
        measures.as_built = AsBuilt(built, 0.001, built, built, 1.0, paper, 60, [980.0], False)
        return replace(design, measures=measures)

    first, bought = result.designs[0], with_strehl(result.bought_lens, 0.90, 0.90)
    for paper, built, words in (
        (0.97, 0.94, "is better than"),
        (0.95, 0.91, "is as good as"),
        (0.94, 0.86, "is about as good as"),
        (0.88, 0.86, "is not as good as"),
    ):
        assert words in bought_sentence(with_strehl(first, paper, built), bought)
        assert not poor_sentence(with_strehl(first, paper, built))
    # 0.04 against 0.00 makes nothing "better": at 25 degrees each way neither is of any use
    useless = with_strehl(first, 0.04, 0.03)
    assert "is as poor as" in bought_sentence(useless, with_strehl(bought, 0.0, 0.0))
    assert "NO GOOD DESIGN" in poor_sentence(useless)


def test_the_search_is_for_quality_as_built(task_and_lenses):
    """What errors of mounting add is part of the merit, unless quality on paper is asked for."""
    on_paper, _ = task_and_lenses  # the request has ``as_built=False``
    assert on_paper.mounting_loss_weight == 0.0
    task = scan_lens_search._task(checked_scan(replace(ASKED, as_built=True)), on_paper.lenses)
    assert task.mounting_loss_weight == scan_lens_search.MOUNTING_LOSS_WEIGHT
    combination = np.array([[0, 5, 9], [3, 8, 1], [7, 2, 4]])
    gaps_mm = task.smallest_gaps(combination)
    mirror_mm = np.full(3, 20.0)
    paper = on_paper.with_mounting_loss(np.full(3, 0.05), combination, gaps_mm, mirror_mm)
    built = task.with_mounting_loss(np.full(3, 0.05), combination, gaps_mm, mirror_mm)
    loss = mounting_loss_waves(task.lenses, combination, gaps_mm, mirror_mm, task.light)
    assert (paper == 0.05).all() and (loss > 0.0).all()
    assert built == pytest.approx(np.hypot(0.05, task.mounting_loss_weight * loss))


def test_it_says_in_words_how_good_the_field_is_and_what_was_searched(result):
    text = result.designs[0].field_sentence()
    assert "The field is even" in text and "It is flat" in text and "of f-theta" in text
    assert "UNEVEN" in result.single_achromat.field_sentence()
    assert "CURVED" in result.single_achromat.field_sentence()
    covered = " ".join(result.covered)
    assert "8 lens shapes" in covered and "CRS 8 kHz" in covered
    assert "every triple" in covered and "no coating made for these wavelengths" in covered
    assert "STOPPED" not in covered and not result.stopped
    lines = result.table().splitlines()
    assert len(lines) == 1 + len(result.designs) + 4


def test_the_result_is_plain_and_each_design_opens_as_an_ordinary_design(result, tmp_path):
    written = result.save_projects(tmp_path)
    assert len(written) == len(result.designs) + 4
    plain = json.loads(json.dumps(result.to_plain()))
    assert plain["achromat_pair"]["project_file"].startswith(str(tmp_path))
    assert plain["others_to_buy"][0]["project_file"].startswith(str(tmp_path))
    assert plain["bought_lens"]["made_for"]["field_deg"] == 11.5
    first = plain["designs"][0]
    assert first["mirror_distance_mm"] >= 18.0 and "pupil_distance_mm" not in first
    assert first["scan"]["evenness"] > 0.9 and first["field"].startswith("The field is")
    model = OpticalModel(small_scan_catalog(), empty=True)
    model.load_project(first["project_file"])
    assert [lens.part_number for lens in model.state.lenses] == [
        part["part_number"] for part in first["parts"]
    ]


def test_the_fast_numbers_are_raycrafters(task_and_lenses):
    """Random triples, traced by the fast code and by RayCrafter on the same plane."""
    task, lenses = task_and_lenses
    random = np.random.default_rng(3)
    combination = random.integers(0, len(task.lenses), (4000, 3))
    gaps_mm = task.smallest_gaps(combination) + random.uniform(0.0, 5.0, (4000, 2))
    allowed, gaps_mm = task.complete(combination, gaps_mm)
    combination, gaps_mm = combination[allowed][:200], gaps_mm[allowed][:200]
    merit, gaps_mm, mirror_mm, traced = polish(task, combination, gaps_mm, rounds=4)
    light = task.light
    fields = [light.relative_fields.index(field) for field in (0.0, 0.5, 1.0)]
    checked = 0
    for row in np.where(merit < 0.15)[0][:3]:
        parts = [
            scan_lens_search.PlacedPart(
                lenses.parts[task.lenses.shape_index[lens]].vendor,
                lenses.parts[task.lenses.shape_index[lens]].part_number,
                bool(task.lenses.reversed[lens]),
            )
            for lens in combination[row]
        ]
        state = scan_lens_search.build_design(
            small_scan_catalog(), parts, gaps_mm[row], mirror_mm[row], light, traced.focus_mm[row]
        )
        measures = scan_lens_search.measure_as_asked(state, light, small_scan_catalog())
        fast = traced.rms_waves[row][fields].max(axis=1)
        assert measures.rms_wavefront_waves == pytest.approx(fast, rel=0.03, abs=0.002)
        # The chief ray's, both of them: the middle of the beam is up to 0.5 % elsewhere (coma)
        scan = scan_measures(state, light, measures, small_scan_catalog())
        # RayCrafter's is from each wavelength's own scale, the fast code's from the focal length
        # asked for: colour adds up to 0.25 % to that
        own = task.scan_error_percent(traced)[row]
        assert own - 0.25 < scan.f_theta_percent < own + 0.03
        # RayCrafter looks at more angles, and the greatest slope may lie between the fast code's
        slope_deg = task.slope_deg(traced)[row]
        assert slope_deg - 0.001 < scan.telecentric_deg < slope_deg + scan_lens_search.LIMIT_SLACK
        checked += 1
    assert checked == 3


def test_near_equal_lenses_count_as_one_whichever_way_round():
    """The catalogues sell many lenses under two numbers: designs of those are not two."""
    everything = load_catalog()
    catalog = LensCatalog([everything.find(part) for part in ("48795", "67581", "65439")])
    request = checked_scan(ASKED)
    lenses = scan_lens_search._lenses_for(request, LensShapeTable(catalog))
    ways = {
        (lenses.parts[shape].part_number, bool(turned)): lens
        for lens, (shape, turned) in enumerate(
            zip(lenses.oriented.shape_index, lenses.oriented.reversed, strict=True)
        )
    }
    pairs = [
        [ways["65439", True], ways["48795", False]],
        [ways["65439", False], ways["67581", True]],
        [ways["48795", False], ways["67581", False]],
    ]
    designs = scan_lens_search.Designs(
        np.array(pairs), np.full((3, 1), 10.0), np.full(3, 25.0), np.full(3, 0.1)
    )
    task = scan_lens_search._task(request, lenses.oriented)
    one, same, other = scan_lens_search._of_designs(task, designs, lenses, request)
    assert are_alike(one.glasses, same.glasses) and one.parts != same.parts
    assert other.glasses[0] == other.glasses[1] != one.glasses[0]


def test_the_plane_is_where_the_worst_point_is_best(task_and_lenses):
    """Two points in focus 2 mm apart, one of them with another error too: not the middle."""
    task, _ = task_and_lenses
    shape = (1, len(task.light.relative_fields), len(task.light.wavelengths_nm))
    square = np.full(shape, 0.01)
    centres = np.zeros(shape)
    centres[0, 0], centres[0, -1] = -1.0, 1.0  # mm: where each is best
    floor = np.zeros(shape)
    floor[0, -1] = 0.03  # the other error, squared, of the edge
    traced = Traced(
        np.sqrt(floor + square * centres**2),
        np.zeros(1),
        np.ones(1),
        np.ones(shape),
        np.zeros(shape),
        -square * centres,
        square,
    )
    even_focus(traced)
    # 0.01 (z + 1)^2 = 0.03 + 0.01 (z - 1)^2 at z = 0.75
    assert traced.focus_mm[0] == pytest.approx(0.75, abs=0.02)
    assert traced.rms_waves[0, 0] == pytest.approx(traced.rms_waves[0, -1], rel=0.02)


def test_a_request_nothing_can_meet_says_why():
    short = find_scan_lenses(replace(ASKED, longest_mm=20.0), small_scan_catalog())
    assert short.designs == []
    text = short.covered[-1]
    assert text.startswith("NO DESIGN") and "length of at most 20 mm" in text
    with pytest.raises(ValueError, match="No lens of .* smaller scan angle"):
        find_scan_lenses(
            replace(ASKED, beam_diameter_mm=60.0, largest_diameter_mm=52.0), small_scan_catalog()
        )


def test_a_part_to_leave_out_that_does_not_exist_is_refused():
    """Else a slip of the pen would use the part after all."""
    with pytest.raises(ValueError, match="cannot be left out: AC508-075-X"):
        find_scan_lenses(replace(ASKED, leave_out=("AC508-075-X",)), small_scan_catalog())


def test_the_room_for_the_scanner_comes_first_and_who_uses_it_up_says_so(result):
    assert result.covered[0].startswith("CHECK THE ROOM FOR THE SCANNER: 18 mm")
    for design in result.designs:
        near = design.pupil_distance_mm < 20.0
        assert any("uses up" in note for note in design.notes) == near
    assert any(design.pupil_distance_mm < 20.0 for design in result.designs)


def test_one_supplier_only_uses_no_other():
    result = find_scan_lenses(
        replace(ASKED, suppliers=("Thorlabs",), most_lenses=2), small_scan_catalog()
    )
    assert result.designs
    for design in result.designs:
        assert design.suppliers == ["Thorlabs"]


def test_a_stopped_search_answers_with_what_it_has():
    said = []

    def stop() -> bool:
        return any("Three lenses" in text for text in said)

    result = find_scan_lenses(
        replace(ASKED, as_built=True),
        small_scan_catalog(),
        progress=lambda fraction, text: said.append(text),
        stop=stop,
    )
    assert result.stopped and result.designs and result.designs[0].measures.as_built is None
    assert any("STOPPED" in sentence for sentence in result.covered)


def test_bench_finds_and_opens_a_design_ranked_as_built():
    bench = Bench(empty=True)
    bench._catalog = small_scan_catalog()
    result = bench.find_scan_lens(
        50.0, wavelengths_nm=980.0, designs=1, most_lenses=2, as_built_builds=20
    )
    (design,) = result.designs
    assert 0.3 < design.measures.as_built.median_strehl <= min(design.measures.strehl) + 0.02
    assert result.achromat_pair.measures.as_built is not None
    assert "Ranked by the median Strehl ratio of 20 builds" in " ".join(result.covered)
    assert len(bench.open_found_design(design)["elements"]) == 3  # with its mirror
