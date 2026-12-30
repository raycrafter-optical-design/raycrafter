"""How thorough a search of the lens optimiser will be, said on its form before it is started (#593).

``coverage_words`` gives the heading and a sentence for the values as they are. A search is called
**exhaustive** only where every combination has its gaps searched or is ruled out by a bound that was
worked out for it. The rest say what is passed over. The result says what was covered in full, with
numbers; the two must agree. No Qt.
"""

from __future__ import annotations

from raycrafter.core.collection_bench_form import GOES_IN, ONE_LENS
from raycrafter.core.search_form import Values
from raycrafter.core.search_forms import (
    BETTER_LENS,
    EXPANDER,
    MIRROR_RELAY,
    ONTO_DETECTOR,
    PHANTOM_INTO_GUIDE,
    PHANTOM_PATH,
    SCAN_AND_TUBE,
    SCAN_LENS,
)
from raycrafter.core.source_forms import IMAGING

SAME_AGAIN = (
    " Asked the same again, with the same catalogue and version, it finds the same designs, if you let it "
    "finish."
)
GROWN = (
    "Not exhaustive: a better design may exist",
    "There are too many combinations to try them all. Good designs with fewer lenses are given one more, "
    "and then their lenses are exchanged one at a time for as long as that helps.",
)
ALL_SINGLES = ("Exhaustive", "Every lens is tried, each way round.")
PAIRS_BY_FOCAL_LENGTH = (
    "Exhaustive for the lenses",
    "Every lens and every pair is tried, each way round, with the gap between them that gives the focal "
    "length; the best have their gaps searched around that.",
)
EXPANDER_PAIRS = (
    "Exhaustive for the lenses",
    "Every pair is tried, each way round, with the gap between them that makes the light parallel.",
)
ALL_PAIRS = (
    "Exhaustive for the lenses, not for every gap",
    "Every lens and every pair is tried, each way round, at several gaps, and the best have their gaps "
    "searched. A pair that is good only at a gap in between can be missed.",
)
ALL_TRIPLES = (
    "Nearly exhaustive",
    "Every pair, and every group of three among up to a few hundred lens shapes, is tried at several "
    "gaps; only the best have their gaps searched. A group that is good only at a gap in between can be "
    "missed.",
)


def coverage_words(key: str, values: Values) -> tuple[str, str]:
    """A heading and a sentence or two: whether the search ``key`` with these values tries everything."""
    heading, words = _words(key, values)
    return heading, words + SAME_AGAIN


def _words(key: str, values: Values) -> tuple[str, str]:
    most = int(values.get("most_lenses", 1))
    if key == BETTER_LENS:
        return (
            "Every suitable lens is considered",
            "All of the catalogue's lenses that fit are judged by a quick trace, and only the most "
            "promising have their gaps searched in full.",
        )
    if key == PHANTOM_INTO_GUIDE:
        if values[GOES_IN] == ONE_LENS:
            return "Exhaustive", "Every lens is tried, each way round, at many distances."
        return (
            "Nearly exhaustive",
            "Every pair is looked at, and only the most promising have the distance between them searched.",
        )
    if key in (PHANTOM_PATH, ONTO_DETECTOR):
        if most > 2:
            return GROWN
        if values["cubes"]:
            return (
                "Exhaustive: every pair of lenses is considered",
                "Each has its gaps searched, or is ruled out as an upper bound shows that it cannot be among "
                "the best.",
            )
        return (
            "Nearly exhaustive",
            "Every pair is considered. Those that are far behind at a few gaps are passed over.",
        )
    if key in (SCAN_AND_TUBE, MIRROR_RELAY):
        return (
            "Not exhaustive: a better pair may exist",
            "There are too many combinations to try them all. The most promising lenses for each end are "
            "joined, and then exchanged one at a time for as long as that helps.",
        )
    if most == 1:
        return ALL_SINGLES
    if most == 2:
        return {IMAGING: ALL_PAIRS, EXPANDER: EXPANDER_PAIRS}.get(key, PAIRS_BY_FOCAL_LENGTH)
    if key == IMAGING or most > 3:
        return GROWN
    if key in (EXPANDER, SCAN_LENS):
        return (
            "Exhaustive for two lenses, not for three",
            "Every pair is tried. Groups of three are made of lenses that differ enough to matter, and then "
            "their lenses are exchanged for others. A better group may exist.",
        )
    return ALL_TRIPLES
