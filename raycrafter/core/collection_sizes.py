"""Sizes of the first lens behind an objective, in the light collection search (#616).

The light behind an objective spreads on its way to the first lens, so how wide that lens is decides
how much is lost at its rim. The search ranks all sizes together, and the best of a small size would
soon be dropped. So each ``LensSize`` keeps its own best designs (``collection_search.SearchOutcome``),
and the result compares them (``FirstLensSize``). It has no Qt code.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING

import numpy as np

from raycrafter.core.collection_problem import Prepared
from raycrafter.core.collection_scene import CollectionScene
from raycrafter.lenscatalog.vendors import load_catalog

if TYPE_CHECKING:
    from raycrafter.core.collection_results import FoundDesign
    from raycrafter.core.collection_search import SearchOutcome

# The names of the sizes, by the usual lens mounts, and the widest lens of each (mm)
SIZE_NAMES = ('up to 1"', "30 mm", '1.5"', '2"')
WIDEST_OF_SIZE_MM = (25.9, 33.0, 42.0, np.inf)
KEPT_OF_SIZE = 4  # designs of each size that are handed on to be refined
WORTH_A_SIZE = 0.03  # what a wider lens must add to the light on the detector


@dataclass
class FirstLensSize:
    """The best design with one size of first lens.

    Attributes
    ----------
    size : str
        One of ``SIZE_NAMES``.
    name : str
        The design's lenses; empty if none was found.
    position : int
        Its place in the result's ``designs``, from 1; 0 if there is none.
    delivered : float or None
        The share of the light on the detector, in a mount.
    into_first_lens : float or None
        The share of the objective's light that gets into the first lens.
    length_mm : float or None
    """

    size: str
    name: str = ""
    position: int = 0
    delivered: float | None = None
    into_first_lens: float | None = None
    length_mm: float | None = None

    def to_plain(self) -> dict:
        """As plain data, for JSON."""
        plain = asdict(self)
        for key, digits in (("delivered", 4), ("into_first_lens", 4), ("length_mm", 1)):
            if plain[key] is not None:
                plain[key] = round(plain[key], digits)
        return plain


def compares_sizes(scene: CollectionScene) -> bool:
    """True if the sizes of the first lens are compared: behind an objective, unless the user keeps
    a lens there."""
    return scene.from_objective and scene.slots[0].part_number is None


def size_of(diameter_mm: float) -> int:
    """The size of a lens, as its place in ``SIZE_NAMES``."""
    return int(np.searchsorted(WIDEST_OF_SIZE_MM, diameter_mm))


def first_sizes(prepared: Prepared) -> np.ndarray:
    """The size of each row that may stand in the first slot."""
    return np.array([size_of(prepared.rows[row].diameter_mm) for row in prepared.slot_rows[0]])


def size_advice(rows: Sequence[FirstLensSize]) -> str:
    """Which size of first lens is worth it, in a sentence; empty with fewer than two to compare."""
    known = [row for row in rows if row.delivered is not None]
    if len(known) < 2:
        return ""

    def percent(row: FirstLensSize) -> str:
        return f"{100.0 * (row.delivered or 0.0):.0f} %"

    best = max(known, key=lambda row: row.delivered or 0.0)
    enough = next(
        row for row in known if (row.delivered or 0.0) >= (best.delivered or 0.0) - WORTH_A_SIZE
    )
    if enough is known[0]:
        return (
            f"A first lens of {enough.size} is enough: it brings {percent(enough)}, "
            f"and no wider one brings more than {percent(best)}."
        )
    narrower = known[known.index(enough) - 1]
    return (
        f"A first lens of {enough.size} is worth it: it brings {percent(enough)}, "
        f"one of {narrower.size} {percent(narrower)}."
    )


def _first_size(design: FoundDesign) -> int:
    """The size of a design's first lens (``collection_sizes``)."""
    diameter_mm = load_catalog()[design.lenses[0]].outer_diameter_mm
    assert diameter_mm is not None  # every lens of the search has one
    return size_of(diameter_mm)


def with_each_size(kept: list[FoundDesign], judged: list[FoundDesign]) -> list[FoundDesign]:
    """Behind an objective: the listed designs with the best of each size of first lens among them.
    It takes the place of the last one that is neither the best of its size nor the best of its number
    of lenses; where there is none left, it is added."""
    if not judged or judged[0].scene is None or not compares_sizes(judged[0].scene):
        return kept
    first_of: dict[tuple[str, int], FoundDesign] = {}
    for design in judged:
        first_of.setdefault(("lenses", len(design.lenses)), design)
        first_of.setdefault(("size", _first_size(design)), design)
    needed = list(first_of.values())
    kept = list(kept)
    for (what, _number), design in first_of.items():
        if what != "size" or any(design is each for each in kept):
            continue
        spare = [
            place for place, each in enumerate(kept) if all(each is not other for other in needed)
        ]
        if spare:
            kept[spare[-1]] = design
        else:
            kept.append(design)
    return kept


def size_rows(outcome: SearchOutcome, designs: list[FoundDesign]) -> list[FirstLensSize]:
    """The best listed design with each size of first lens that was tried; empty for a guide."""
    if not compares_sizes(outcome.scene):
        return []
    rows = []
    for size in sorted({int(each) for tried in outcome.prepared for each in first_sizes(tried)}):
        mine = [(place, each) for place, each in enumerate(designs, 1) if _first_size(each) == size]
        row = FirstLensSize(SIZE_NAMES[size])
        if mine:
            row.position, best = max(mine, key=lambda each: each[1].ranking)
            row.name = best.name
            row.delivered, row.length_mm = best.score, best.length_mm
            row.into_first_lens = best.into_first_lens
        rows.append(row)
    return rows
