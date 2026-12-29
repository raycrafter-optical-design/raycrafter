"""The light collection search from an objective into a light guide (#616): by one lens, or by a 4f pair
that images the objective's back onto the guide.

The lenses and the photons are few, so that the tests take seconds."""

import math
from dataclasses import replace

import numpy as np
import pytest

from raycrafter.core import collection_adapter, collection_bench_form, collection_problem
from raycrafter.core.collection_into_guide import gaps_at_image
from raycrafter.core.collection_phantom import phantom_source
from raycrafter.core.collection_results import finish
from raycrafter.core.collection_scene import (
    CageCube,
    DetectorChoice,
    LensSlot,
    ceiling,
    check_scene,
    into_guide,
    scene_from_plain,
    scene_to_plain,
)
from raycrafter.core.collection_search import search_collection
from raycrafter.core.collection_trace import scores
from raycrafter.core.state import OpticalState
from tests.test_unit.test_collection_phantom import bench, few_photons, fewer_photons  # noqa: F401

FIRST_MM = 80.0
WIDE = LensSlot(focal_length_range_mm=(38.0, 42.0), diameter_range_mm=(24.0, 50.9))
STEEP = LensSlot(focal_length_range_mm=(9.0, 13.0), diameter_range_mm=(12.0, 25.6))


@pytest.fixture(scope="module")
def light(bench):  # noqa: F811
    with pytest.MonkeyPatch.context() as patch:
        fewer_photons(patch)
        yield phantom_source(bench._state(), 0.8, to_first_lens_mm=FIRST_MM)


def scene_with(light, images_back: bool, numerical_aperture: float = 0.59, **settings):
    scene = into_guide(
        light, 5.0, numerical_aperture, images_back, suppliers=("Thorlabs",), **settings
    )
    return replace(scene, parts=(WIDE, STEEP) if images_back else (WIDE,))


@pytest.fixture(scope="module", params=[False, True], ids=["one lens", "4f pair"])
def found(request, light):
    with pytest.MonkeyPatch.context() as patch:
        fewer_photons(patch)
        yield finish(search_collection(scene_with(light, request.param)))


def test_the_opened_design_has_the_guide_and_the_bench_finds_the_same_share(found):
    assert found.designs
    best = found.designs[0]
    detector = best.state.detector
    assert (detector.diameter_mm, detector.acceptance_na) == (5.0, 0.59)
    assert best.gaps_mm[0] == FIRST_MM
    allowed = 4.0 * math.hypot(best.score_error, best.checked_error)
    assert best.checked == pytest.approx(best.whole_glass_score, abs=allowed)
    assert 0.2 < best.score <= found.ceiling
    assert "light guide takes what lands on its core" in " ".join(found.notes)


def test_a_4f_pairs_guide_stands_in_the_image_of_the_objectives_back(light):
    """Checked by tracing real rays of small slope from the middle of the objective's back."""
    scene = scene_with(light, True)
    prepared = collection_problem.prepare(scene)
    front, back = prepared.slot_rows
    chosen = np.stack(np.meshgrid(front, back, indexing="ij"), axis=-1).reshape(-1, 2)
    least = collection_problem.least_gaps(prepared, chosen)
    gaps, fits = gaps_at_image(prepared, chosen, least[:, 1] + 60.0)
    assert fits.any()
    small = 1e-3
    rays = rays_from_the_middle(collection_problem.source_rays(light, 1, 64, 0), small)
    # On a detector a few micrometres wide every ray lands that starts in the middle
    pin = collection_problem.prepare(
        replace(scene, detector=DetectorChoice(size_mm=0.004, numerical_aperture=0.59))
    )
    here = scores(pin.lenses, pin.path, rays, chosen[fits], gaps[fits])
    moved = gaps[fits].copy()
    moved[:, 3] += 5.0
    assert (here > 0.9 * here.max()).all() and here.max() > 0.7
    assert (scores(pin.lenses, pin.path, rays, chosen[fits], moved) < 0.5 * here).any()


def rays_from_the_middle(rays, slope: float):
    """The rays, all from the axis and at slopes of up to ``slope``."""
    count = rays.start.shape[1]
    angles = np.linspace(0.0, 2.0 * np.pi, count, endpoint=False)
    sines = slope * np.sqrt(np.linspace(0.0, 1.0, count))
    start = np.zeros((5, count))
    start[2], start[3] = sines * np.cos(angles), sines * np.sin(angles)
    start[4] = np.sqrt(1.0 - sines**2)
    return rays._replace(start=start)


def test_light_beyond_the_guides_na_does_not_count(light):
    lenses = scene_with(light, False)
    shares = []
    for numerical_aperture in (0.2, 0.4, 0.59):
        scene = replace(
            lenses, detector=replace(lenses.detector, numerical_aperture=numerical_aperture)
        )
        shares.append(search_collection(scene).leaders[0].score)
        assert shares[-1] <= ceiling(scene) + 0.01
    # These lenses hardly send light beyond NA 0.4
    assert shares[0] < 0.8 * shares[1] and shares[1] < shares[2]


def test_a_scene_goes_through_plain_data_and_says_what_it_cannot_be(light):
    pair = into_guide(light, 5.0, 0.59, images_back=True)
    assert scene_from_plain(scene_to_plain(pair)) == pair
    check_scene(pair)
    single = into_guide(light, 5.0, 0.59)
    check_scene(single)
    cube = CageCube("C4W")
    for refused, why in (
        (replace(pair, parts=(LensSlot(), cube, LensSlot())), "no cube"),
        (replace(pair, source=replace(light, to_first_lens_mm=None)), "exact distance"),
        (replace(single, detector=DetectorChoice(size_mm=5.0, numerical_aperture=1.2)), "NA"),
        (
            replace(single, detector=DetectorChoice("PMT5101/M", numerical_aperture=0.5)),
            "round detector",
        ),
    ):
        with pytest.raises(ValueError, match=why):
            check_scene(refused)


def test_the_form_asks_for_the_guide_and_makes_the_scene(bench):  # noqa: F811
    now = [OpticalState()]
    form = collection_adapter.joined_into_guide_form(lambda: now[0])
    values = form.starting_values()
    assert form.problem(values)[0] == collection_bench_form.BENCH
    now[0] = bench._state()
    assert form.problem(values) == ("", "")
    rows = {row.key for row in form.every_row}
    assert {"guide_mm", "guide_na", "goes_in"} <= rows and not {
        "cubes",
        "detector",
        "lenses",
    } & rows
    source = collection_bench_form.source_of(values, now[0])
    for goes_in, lenses in (("one lens", 1), ("4f pair", 2)):
        asked = {**values, "goes_in": goes_in}
        scene = collection_adapter.scene_of(asked, source)
        check_scene(scene)
        assert len(scene.parts) == lenses and scene.images_back == (lenses == 2)
        assert (scene.detector.size_mm, scene.detector.numerical_aperture) == (5.0, 0.59)
        assert scene.source.to_first_lens_mm == 80.0
        assert form.sketch(asked).lenses and form.outlook(asked)
        assert "5 mm guide of NA 0.59" in form.asked(asked)
    assert form.problem({**values, "longest": 70.0})[0] == "longest"
    assert form.problem({**values, "thorlabs": False, "edmund": False})[0] == "makers"


def test_a_pair_that_finds_no_room_says_so_without_a_bound(light):
    result = finish(search_collection(scene_with(light, True, longest_mm=84.0)))
    assert not result.designs
    assert "no pair of lenses can image the objective's back" in result.statement
    assert "bound" not in result.statement
