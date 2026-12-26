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
from raycrafter.core.scan_lens_request import ScanLensRequest, checked_scan
from raycrafter.core.scan_lens_result import bought_sentence
from raycrafter.core.scan_lens_search import find_scan_lenses
from raycrafter.core.scan_lens_task import even_focus, polish
from raycrafter.core.tube_lens_search import are_alike
from raycrafter.lenscatalog.catalog import LensCatalog
from raycrafter.lenscatalog.vendors import load_catalog
from tests.small_scan_lens_table import small_scan_catalog

ASKED = ScanLensRequest(50.0, designs=3, as_built=False)


@pytest.fixture(scope="module")
def result():
    return find_scan_lenses(ASKED, small_scan_catalog())


@pytest.fixture(scope="module")
def task_and_lenses():
    request = checked_scan(ASKED)
    lenses = scan_lens_search._lenses_for(request, LensShapeTable(small_scan_catalog()))
    return scan_lens_search._task(request, lenses.oriented), lenses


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


def test_the_bought_scan_lens_stands_where_its_maker_puts_it(result):
    bought = result.bought_lens
    assert bought.name == "Thorlabs SL50-2P2" and bought.pupil_distance_mm == pytest.approx(
        37.8, abs=0.1
    )
    assert bought.scan.telecentric_deg < 0.5
    assert any("LSM54-850" in note for note in result.comparison_notes)
    assert any("beyond the vendor file's" in note for note in bought.notes)


def test_a_small_lead_over_a_bought_lens_is_not_called_better(result):
    """What a bought lens loses in its making is not known."""
    best, bought = deepcopy(result.designs[0].measures), result.bought_lens
    first = replace(result.designs[0], measures=best)
    for strehl, words in ((0.9, "is as good as"), (0.99, "is better than"), (0.5, "is not as")):
        best.strehl = [strehl] * 3
        assert words in bought_sentence(first, bought)
    assert "% of the light" in bought_sentence(first, bought)
    assert "The first design is" in result.covered[-1]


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
    assert len(lines) == 1 + len(result.designs) + 3


def test_the_result_is_plain_and_each_design_opens_as_an_ordinary_design(result, tmp_path):
    written = result.save_projects(tmp_path)
    assert len(written) == len(result.designs) + 3
    plain = json.loads(json.dumps(result.to_plain()))
    assert plain["achromat_pair"]["project_file"].startswith(str(tmp_path))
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
        measures = scan_lens_search.measure(state, light, small_scan_catalog())
        fast = traced.rms_waves[row][fields].max(axis=1)
        assert measures.rms_wavefront_waves == pytest.approx(fast, rel=0.03, abs=0.002)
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
    assert len(bench.open_found_design(design)["elements"]) == 2
