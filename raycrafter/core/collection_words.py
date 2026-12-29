"""What a light collection search says of itself in words (#593): what was searched and what was not
(``statement``), the best of each order of the lenses and cubes (``placing_lines``), and what else
to know (``search_notes``). ``collection_results`` hands them back with the designs. It has no Qt
code.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

from raycrafter.core.collection_build_errors import errors_in_words
from raycrafter.core.collection_builds import BUILDS
from raycrafter.core.collection_phantom import PhantomSource, starts_at
from raycrafter.core.collection_scene import (
    BEFORE_CUBES,
    BEFORE_DETECTOR,
    BEHIND_CUBES,
    CollectionScene,
    placing_text,
)
from raycrafter.core.collection_search import SearchOutcome

if TYPE_CHECKING:
    from raycrafter.core.collection_results import FoundDesign

# Pairs searched all the same, in nine scenes, and compared with their bound (log/collection.md)
BOUND_CHECKS = 27_000
# Scenes with no cube searched with no pair passed over: whether one of the ten best would have been
LOOK_CHECKS = 20
SAME_SHARE = 0.01  # designs that deliver within this of each other are a tie


FREE_WORDS = {
    BEFORE_CUBES: "between the first cube and the lens in front of it",
    BEHIND_CUBES: "between the last cube and the lens behind it",
    BEFORE_DETECTOR: "in front of the {goal}",
}


def free_words(scene: CollectionScene) -> str:
    """That a space is kept free, and where."""
    goal = "detector's housing" if scene.detector.numerical_aperture is None else "light guide"
    where = FREE_WORDS[scene.free_space_at].format(goal=goal)
    return f"At least {scene.free_space_mm:g} mm are kept free of glass {where}, in every design."


def statement(outcome: SearchOutcome, designs: Sequence[FoundDesign]) -> str:
    """What was searched and what was not, in plain words that are true."""
    if not designs and outcome.stopped:
        return "Nothing was found: the search was stopped before it had found a design."
    if not designs:
        longest_mm = outcome.scene.longest_mm
        within = f" within {longest_mm:g} mm" if longest_mm is not None else ""
        if outcome.scene.images_back and not outcome.tried:
            return f"Nothing was found: no pair of lenses can image the objective's back{within}."
        if not outcome.tried:
            return "Nothing was found: by our upper bound no pair brings light to the detector."
        return (
            f"Nothing was found: none of the {outcome.tried:,} combinations whose gaps were "
            f"searched brings light to the detector{within}."
        )
    if len(outcome.scene.slots) == 1 or outcome.scene.images_back:
        return _statement_into_guide(outcome)
    if len(outcome.scene.slots) > 2:
        return _statement_for_more(outcome)
    preferred = outcome.scene.preferred_supplier
    counted = f" (after the margin for lenses not from {preferred})" if preferred else ""
    left = 100.0 * min(outcome.highest_bound_left, 1.0)
    looked_at = ""
    if outcome.looked_up:
        looked_at = (
            f" {outcome.looked_up:,} more were looked at, at a few gaps each, and passed over, as they "
            "were far behind there. That is a rule of thumb and no bound, so one of them may still "
            f"belong here; none did in {LOOK_CHECKS} searches that passed over none."
        )
    if not outcome.complete:
        return (
            f"The search was stopped after {outcome.seconds:.0f} s, so a better pair may exist. "
            f"{outcome.tried:,} of {outcome.combinations:,} pairs had their gaps searched.{looked_at} One of "
            f"the others could deliver up to {left:.1f} % in a mount{counted}."
        )
    searched = "A pair whose gaps were searched may do better at gaps that the search did not find."
    if outcome.tried == outcome.combinations:
        return f"All {outcome.combinations:,} pairs of these lenses had their gaps searched. {searched}"
    best = 100.0 * max(design.ranking for design in designs)
    if left <= best:
        compared = "less than the best shown"
    elif left - best < 0.05:
        compared = "no more than the best shown"
    else:
        compared = f"at most {left - best:.1f} points more than the best shown"
    return (
        f"Every one of the {outcome.combinations:,} pairs of these lenses was considered. "
        f"{outcome.tried:,} had their gaps searched.{looked_at} By our upper bound each of the others delivers "
        f"at most {left:.1f} % in a mount{counted}, {compared}. The bound is not a mathematical proof; it held "
        f"in {BOUND_CHECKS:,} checks. {searched}"
    )


def _statement_into_guide(outcome: SearchOutcome) -> str:
    """``statement`` for one lens, or two that image the objective's back."""
    stopped = " The search was stopped early, so a better one may exist." * outcome.stopped
    if len(outcome.scene.slots) == 1:
        return (
            f"{outcome.tried:,} of {outcome.combinations:,} lenses were tried, each way round counted, at "
            f"many distances from the detector.{stopped}"
        )
    seen = outcome.tried + outcome.looked_up
    return (
        f"{seen:,} of {outcome.combinations:,} pairs of lenses were looked at, at a few distances "
        f"between the two each, and the {outcome.tried:,} most promising had that distance searched "
        "finely. That is a rule of thumb and no bound, so one of the others may be a little better."
        f"{stopped}"
    )


def _statement_for_more(outcome: SearchOutcome) -> str:
    """``statement`` for more than two lenses."""
    count = len(outcome.scene.slots)
    number = {3: "three", 4: "four", 5: "five"}[count]
    asked_for = [each for each in outcome.placings if len(each.scene.slots) == count]
    said = (
        f"A better design may exist: there are {outcome.combinations:,} ways to choose and place "
        f"{number} lenses, too many to try them all. Good designs with fewer lenses were given one more, "
        f"then one lens was changed at a time for as long as that helped. {outcome.looked_up:,} "
        f"groups of lenses were looked at, at a few gaps each, and {outcome.tried:,} had their gaps searched"
    )
    said += ", before the search was stopped." if outcome.stopped else "."
    if len(asked_for) > 1:
        said += f" The lenses were tried in {len(asked_for)} orders among the cubes; a poor order was left early."
    if outcome.orders_left_out:
        said += (
            f" {outcome.orders_left_out} more orders were not tried with {number}: with one lens fewer "
            "they were far behind."
        )
    return said


def placing_lines(outcome: SearchOutcome) -> list[str]:
    """The best share found for each order of the lenses and cubes, in words, best first; those
    with fewer lenses, which the others were grown from, behind them."""
    placings = sorted(outcome.placings, key=lambda each: (-len(each.scene.slots), -each.ranking))
    best: dict[str, float] = {}
    for each in placings:
        best.setdefault(placing_text(each.scene), each.score)
    return [f"{order}: {100.0 * score:.0f} % in a mount" for order, score in best.items()]


def search_notes(outcome: SearchOutcome, designs: Sequence[FoundDesign]) -> list[str]:
    scene = outcome.scene
    source = scene.source
    if isinstance(source, PhantomSource):
        target = "detector" if scene.detector.numerical_aperture is None else "light guide"
        warned_of = "place in the scanned field"
        taken = [
            "Shares are of the light that leaves the objective, not of all that the tissue sends out. "
            f"The light comes from a disc {source.field_width_mm:g} mm wide, the scanned field; the "
            "share from its centre and from its edge is given beside the whole.",
            "The light is counted on photons, so each share has a statistical error. The bench's own "
            "figure follows other and more photons. Designs closer than these errors are about the same.",
            f"The shares are of the design as drawn. {BUILDS} builds of each are simulated too, each part "
            f"off its place by up to: {errors_in_words(scene.build_errors, target)}.",
            "What the objective's own glass takes is left out.",
        ]
        if starts_at(source) == "back aperture" and source.to_first_lens_mm is None:
            taken.append(
                "The objective is drawn without its glass, so the distance to the first lens is from its "
                "back aperture. That may be inside its housing, which is not modelled: ask for room "
                "behind the objective (room_mm) if the housing reaches further."
            )
        if source.to_first_lens_mm is not None:
            taken.append(
                f"The first lens stands {source.to_first_lens_mm:g} mm behind the objective's "
                f"{starts_at(source)}, as asked for, in every design. The space between is taken as "
                "empty: a dichroic there is not modelled, neither its edge nor its losses."
            )
        elif source.room_mm > scene.clearance_mm:
            taken.append(f"{source.room_mm:g} mm are kept free behind the objective.")
    else:
        warned_of = "point of the guide"
        taken = [
            "Lenses are taken as perfectly centred, the guide as even over its core and within its NA."
        ]
    if scene.detector.numerical_aperture is not None:
        taken.append(
            f"The light guide takes what lands on its core within its NA of "
            f"{scene.detector.numerical_aperture:g}. What its face reflects and what is lost along it "
            "are left out, and so is the housing of its end."
        )
    if len(outcome.by_size) > 1:
        taken.append(
            "The designs with each size of first lens are for comparison: a slightly better one of a size "
            "that is not the best may exist."
        )
    if scene.images_back:
        taken.append(
            "The guide stands where the two lenses image the objective's back, to first order: the light "
            "stays in place there while the laser scans."
        )
    in_order_of = "what nine builds in ten reach" if scene.from_objective else "room for error"
    notes = [
        f"Lens mounts are not modelled: glass stays {scene.clearance_mm:g} mm clear of the "
        f"{scene.source_name}, "
        "the cubes, the detector's housing and other lenses.",
        *([free_words(scene)] if scene.free_space_mm else []),
        "Each design has two shares. In a mount: only light inside every lens's stated clear aperture "
        "counts, as a mount may block the rest; the search and the order go by this one. Through the "
        "whole glass: light may use each lens out to its edge, as on the bench, so the opened design "
        "shows this one. Its warning of light outside a clear aperture is for the worst "
        f"{warned_of} and counts light that misses the detector, so it can be far more than the two shares differ.",
        *taken,
        f"Designs with the same rank deliver within {100 * SAME_SHARE:g} point of each other: choose "
        f"among them by {in_order_of} (they are in that order), length or lenses to buy.",
    ]
    for prepared in outcome.prepared[:1]:
        for slot, left_out in enumerate(prepared.left_out):
            if left_out:
                reasons = "; ".join(f"{count} {reason}" for reason, count in left_out.items())
                considered = len(prepared.slot_rows[slot])
                notes.append(
                    f"Lens slot {slot + 1}: {considered} lenses considered, counting each way round. "
                    f"Shapes left out: {reasons}."
                )
    guessed = list(dict.fromkeys(note for design in designs for note in design.notes))
    return notes + guessed
