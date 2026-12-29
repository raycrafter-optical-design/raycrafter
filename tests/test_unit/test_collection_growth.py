"""Three to five lenses in the light collection search (#593): the placings of the lenses among
the cubes, and the designs grown from those with fewer lenses. Only a few lenses of the catalogue are
tried and the designs are tuned with few rays, so that these take seconds."""

from dataclasses import replace

import numpy as np
import pytest

from raycrafter.core import (
    collection_adapter,
    collection_bounds,
    collection_growth,
    collection_problem,
    collection_results,
    collection_triples,
)
from raycrafter.core.collection import compute_collection
from raycrafter.core.collection_scene import (
    CageCube,
    CollectionScene,
    LensSlot,
    check_scene,
    placing_text,
    placings,
    recipe_a,
    with_one_less,
)
from raycrafter.core.collection_search import search_collection
from raycrafter.core.collection_trace import scores
from raycrafter.core.face_reflection import ASSUMED
from raycrafter.core.state import PlacedLens
from raycrafter.core.windows import is_window

FEW = LensSlot(focal_length_range_mm=(18.0, 40.0), diameter_range_mm=(25.35, 25.45))


def small_scene(lenses: int, cubes: int = 1, slot: LensSlot = FEW, **settings) -> CollectionScene:
    """The window's default guide onto a PDA45 through DFM1/M cubes, with few lenses to try."""
    settings = {"suppliers": ("Thorlabs", "Edmund Optics"), "longest_mm": 200.0, **settings}
    scene = recipe_a(5.0, 0.59, "PDA45", cubes, lenses, "DFM1/M", **settings)
    parts = tuple(slot if isinstance(part, LensSlot) else part for part in scene.parts)
    return replace(scene, parts=parts)


LESS_WORK = (
    (collection_bounds, "FORWARD_RAYS", 256),
    (collection_bounds, "BACKWARD_RAYS", 1024),
    (collection_triples, "FIRST_LENSES", 2),
    (collection_triples, "LAST_LENSES", 2),
    (collection_triples, "QUIET_TRIPLES", 40),
    (collection_growth, "WIDTH", 2),
    (collection_growth, "FIRST_PAIRS", 3),
    (collection_growth, "NEARER", (1.0, 0.3)),
    (collection_growth, "REFINED", 6),
    (collection_growth, "ROUGHLY", 12),
    (collection_growth, "MOST_TRIALS", 150),
    (collection_results, "FIRST_TUNING_RAYS", 256),
    (collection_results, "TUNING_RAYS", 512),
    (collection_problem, "SCORING_RAYS", 4096),
    (collection_results, "TUNED_FULLY", 3),
    (collection_results, "FIRST_TRY_STARTS", 8),
)


@pytest.fixture(scope="module", autouse=True)
def less_work():
    """Rougher bounds, fewer designs grown from and less tuning than in a real search."""
    with pytest.MonkeyPatch.context() as patch:
        for module, name, value in LESS_WORK:
            patch.setattr(module, name, value)
        yield patch


class Watched:
    """A search, and what was seen of it on the way."""

    def __init__(self, lenses: int) -> None:
        self.told: list[float] = []
        self.better: list[tuple[int, float]] = []  # lenses and score
        self.settled_in_full: list[str] = []
        self.sifted = None  # the best design before any was grown
        grow, settle = collection_growth.search_growing, collection_growth._Growth._settle

        def grow_noted(outcome, *rest):
            self.sifted = outcome.leaders[0] if outcome.leaders else None
            grow(outcome, *rest)

        def settle_noted(growth, pool, width):
            if width > 1:
                self.settled_in_full.append(placing_text(pool.prepared.scene))
            settle(growth, pool, width)

        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(collection_growth, "search_growing", grow_noted)
            patch.setattr(collection_growth._Growth, "_settle", settle_noted)
            self.outcome = search_collection(
                small_scene(lenses),
                progress=lambda fraction, _text: self.told.append(fraction),
                on_better=lambda prepared, found: self.better.append(
                    (prepared.slot_count, found.score)
                ),
            )

    def best_of(self, order: str) -> float:
        """The best score of the placing that ``placing_text`` says so."""
        return next(
            each.score for each in self.outcome.placings if placing_text(each.scene) == order
        )


@pytest.fixture(scope="module")
def three(less_work):
    return Watched(3)


@pytest.fixture(scope="module")
def four(less_work):
    return Watched(4)


# --- the placings ---


def test_every_placing_of_the_lenses_among_the_cubes_is_tried():
    def orders(lenses: int, cubes: int) -> set[str]:
        return {placing_text(each) for each in placings(small_scene(lenses, cubes))}

    cube = "DFM1/M"
    assert orders(2, 1) == {f"1 lens, {cube}, 1 lens"}
    assert orders(3, 1) == {f"2 lenses, {cube}, 1 lens", f"1 lens, {cube}, 2 lenses"}
    assert f"2 lenses, {cube}, 2 lenses" in orders(4, 1) and len(orders(4, 1)) == 3
    assert f"2 lenses, {cube}, {cube}, 2 lenses" in orders(4, 2) and len(orders(4, 2)) == 6
    assert orders(4, 0) == {"4 lenses"}


def test_a_scene_written_by_hand_keeps_its_order_and_kept_lenses_keep_theirs():
    scene = small_scene(3)
    assert placings(replace(scene, any_placing=False)) == [replace(scene, any_placing=False)]
    kept = LensSlot(part_number="ACL25416U-A")
    mixed = replace(scene, parts=(kept, FEW, CageCube("DFM1/M"), FEW))
    assert placings(mixed)[0] == mixed and len(placings(mixed)) == 2
    assert all(each.slots == (kept, FEW, FEW) for each in placings(mixed))
    assert {less.slots for less, _slot in with_one_less(mixed)} == {(kept, FEW), (FEW, FEW)}


def test_five_lenses_are_served_and_six_are_refused():
    check_scene(small_scene(5))
    with pytest.raises(ValueError, match="six are too many"):
        check_scene(small_scene(6))


# --- looking lenses up ---


@pytest.mark.parametrize("slot", [0, 1, 2, 3])
def test_a_lens_looked_up_brings_what_the_trace_says_at_the_gaps_it_is_given(slot):
    """In each slot of 2 + 2 lenses, and no design longer than asked for."""
    prepared = collection_problem.prepare(small_scene(4, longest_mm=140.0))
    rows = prepared.slot_rows[slot]
    design = np.array([prepared.slot_rows[0][k] for k in (0, 5, 9, 2)])
    gaps = collection_problem.least_gaps(prepared, design[None, :])[0]
    light, found = collection_growth._look_up(prepared, prepared.rays, design, gaps, slot, rows)
    chosen = np.repeat(design[None, :], len(rows), axis=0)
    chosen[:, slot] = rows
    traced = scores(
        prepared.lenses, prepared.path, prepared.rays, chosen, found, ASSUMED,
        collection_problem.SOFT_EDGE_MM,
    )  # fmt: skip
    assert light.max() > 0.05
    assert light == pytest.approx(traced, abs=1e-9)
    assert (found >= collection_problem.least_gaps(prepared, chosen) - 1e-9).all()
    possible = ~collection_problem.is_too_long(prepared, chosen)
    assert possible.any()
    assert (prepared.length_of(chosen, found)[possible] <= 140.0 + 1e-6).all()


# --- the search ---


def test_two_lenses_at_the_detector_beat_any_one_lens_there(three):
    """Three lenses were once tried with one alone at the detector only, and no lens alone brings
    more than 65 % onto a PDA45 from behind a cube, whatever stands in front of it (#593)."""
    result = collection_results.finish(three.outcome, check=False)
    best = result.designs[0]
    assert best.parts_in_order[1] == "DFM1/M" and len(best.parts_in_order) == 4
    assert best.score > three.best_of("2 lenses, DFM1/M, 1 lens") + 0.1
    # the design on the bench stands in that order too
    lenses = [each for each in best.state.elements if isinstance(each, PlacedLens)]
    names = [each.part_number for each in lenses if not is_window(each)]
    assert names == list(best.lenses)
    assert is_window(lenses[-1])  # the detector's own
    delivered = compute_collection(best.state).delivered
    assert delivered == pytest.approx(best.whole_glass_score, abs=0.015)
    # and the window counts its lenses in that order
    facts = {fact.name for fact in collection_adapter._facts(best, result.scene, result.ceiling)}
    assert {"Lens 1 to the cube", "The cube to lens 2", "Lens 2 to lens 3"} <= facts
    assert not result.complete and result.statement.startswith("A better design may exist")
    plain = collection_results.result_to_plain(result)
    assert plain["designs"][0]["parts_in_order"] == list(best.parts_in_order)
    assert len(plain["best_of_each_order"]) == 3  # two of three lenses, and the pair


def test_three_lenses_never_end_below_the_sift_alone(three):
    assert three.sifted is not None
    assert three.outcome.leaders[0].ranking >= three.sifted.ranking
    in_that_order = three.best_of("2 lenses, DFM1/M, 1 lens")
    assert in_that_order >= three.sifted.score
    keys = [(each.choice, each.chosen) for each in three.outcome.leaders]
    assert len(keys) == len(set(keys))


def test_four_lenses_bring_more_than_three_and_a_poor_placing_is_left_early(four):
    best = "2 lenses, DFM1/M, 2 lenses"
    assert four.best_of(best) > four.best_of("1 lens, DFM1/M, 2 lenses") + 0.02
    assert four.outcome.leaders[0].score == four.best_of(best)
    assert {slots for slots, _score in four.better} == {4}  # fewer lenses are only a step
    # with one lens alone at the PDA45, 3 + 1 lenses cannot come near
    assert best in four.settled_in_full
    assert "3 lenses, DFM1/M, 1 lens" not in four.settled_in_full
    assert four.best_of("3 lenses, DFM1/M, 1 lens") < four.best_of(best) - 0.1


def test_the_progress_only_goes_on(three, four):
    for each in (three, four):
        assert each.told == sorted(each.told) and 0.7 < each.told[-1] < 1.0


def test_a_stop_keeps_the_best_so_far(four):
    better = []
    outcome = search_collection(
        small_scene(4),
        stop=lambda: bool(better),
        on_better=lambda _prepared, found: better.append(found),
    )
    assert outcome.stopped and outcome.leaders and outcome.tried < four.outcome.tried
    said = collection_results.finish(outcome, check=False).statement
    assert "before the search was stopped" in said


def test_a_kept_lens_and_the_margin_for_a_supplier_hold_in_every_placing():
    kept = LensSlot(part_number="ACL25416U-A", turned=False)
    scene = small_scene(3, suppliers=None, preferred_supplier="Thorlabs")
    narrow = replace(FEW, focal_length_range_mm=(24.0, 26.0))
    scene = replace(scene, parts=(narrow, narrow, CageCube("DFM1/M"), kept))
    outcome = search_collection(scene)
    assert len(outcome.prepared) == 2
    for each in outcome.leaders:
        rows = [outcome.prepared[each.choice].rows[row] for row in each.chosen]
        assert rows[-1].part_number == "ACL25416U-A" and not rows[-1].turned
        others = sum(row.vendor != "Thorlabs" for row in rows)
        assert each.ranking == pytest.approx(each.score - 0.05 * others)
