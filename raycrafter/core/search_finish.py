"""The last steps that the tube lens, scan lens and expander searches share (#593): for each design
listed what to make adjustable (``adjustments``), and the best design with each number of lenses
(``lens_counts``). It has no Qt code.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

from raycrafter.core.adjustments import (
    BUILDS,
    CHECKED_BUILDS,
    WORTH_STREHL,
    AdjustmentAdvice,
    Progress,
    Stop,
)
from raycrafter.core.lens_counts import lens_count_advice, quality_by_lens_count
from raycrafter.core.searched_design import Stopped
from raycrafter.core.tube_lens_result import FoundDesign, TubeLensResult

ADJUSTMENTS_SHARE = 0.12  # of a search's time, taken from that of the builds
NOT_ASKED_SENTENCE = "What to make adjustable was not worked out (adjustments=False)."
NEEDS_BUILDS_SENTENCE = (
    "What to make adjustable was not worked out: it needs the quality as built (as_built=True)."
)

Advise = Callable[[FoundDesign, Progress, Stop], AdjustmentAdvice]


def adjustments_share(as_built: bool, adjustments: bool) -> float:
    """What share of a search's time the advice on adjustments takes."""
    return ADJUSTMENTS_SHARE if as_built and adjustments else 0.0


def _adjustments_sentence(has_image: bool) -> str:
    """What ``FoundDesign.adjustments`` compares, for ``covered``."""
    focus = "the image plane" if has_image else "the one gap that makes the light parallel"
    ranking = (
        " The ranking assumes a little more: there one gap may be set as well "
        "(as_built.adjusted_gap says which)."
        if has_image
        else ""
    )
    return (
        f"What to make adjustable (adjustments): each design is compared on the same {BUILDS} "
        f"simulated builds with only {focus} set, then with one more gap set or one lens centred, "
        f"then two; an adjustment that adds less than {WORTH_STREHL:g} is left out. "
        f"{CHECKED_BUILDS} of the builds were traced in full to check." + ranking
    )


def advise_designs(
    designs: Sequence[FoundDesign],
    advise: Advise,
    asked: tuple[bool, bool],
    covered: list[str],
    progress: Progress,
    stop: Stop,
    has_image: bool = True,
) -> bool:
    """Work out what to make adjustable in each of ``designs`` and say in ``covered`` what was
    compared. True if it was stopped before the end; the designs left have no ``adjustments``.

    Parameters
    ----------
    designs : sequence of FoundDesign
        Those that are listed.
    advise : callable
        The advice for one of them, given how to report progress and when to stop.
    asked : (bool, bool)
        The request's ``as_built`` and ``adjustments``.
    covered : list of str
        Added to.
    progress, stop : callable
        The fraction is that of this step.
    has_image : bool
        False for a beam expander.
    """
    as_built, adjustments = asked
    if not designs:
        return False
    if not adjustments:
        covered.append(NOT_ASKED_SENTENCE)
        return False
    if not as_built:
        covered.append(NEEDS_BUILDS_SENTENCE)
        return False
    for number, design in enumerate(designs):

        def tell(fraction: float, text: str, number: int = number, name: str = design.name) -> None:
            progress(
                (number + fraction) / len(designs),
                f"What to adjust, design {number + 1} of {len(designs)} ({name}): {text}",
            )

        try:
            if stop():
                raise Stopped
            design.adjustments = advise(design, tell, stop)
        except Stopped:
            covered.append(
                f"Stopped while what to make adjustable was worked out: {number} of "
                f"{len(designs)} designs have it."
            )
            return True
        except ValueError as reason:
            design.notes.append(f"What to make adjustable is not known: {reason}")
    covered.append(_adjustments_sentence(has_image))
    return False


def compare_lens_counts(
    result: TubeLensResult,
    judged: Sequence[FoundDesign],
    beside: Sequence[tuple[FoundDesign | None, str]],
    searched: Sequence[int],
    impossible: dict[int, str] | None = None,
) -> None:
    """Fill in a result's best design with each number of lenses, and the advice.

    Parameters
    ----------
    result : TubeLensResult
        Changed.
    judged, searched, impossible
        As ``lens_counts.quality_by_lens_count``.
    beside : sequence of (FoundDesign or None, str)
        The simple designs it is compared with, those there are.
    """
    if not judged:
        return
    known = [(design, what) for design, what in beside if design is not None]
    result.by_lens_count = quality_by_lens_count(
        judged, known, searched, impossible, listed=result.designs
    )
    result.lens_count_advice = lens_count_advice(result.by_lens_count)
