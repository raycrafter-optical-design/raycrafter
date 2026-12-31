"""What a search for a tube lens among catalogue lenses returns (#593, recipe E): the designs
(``FoundDesign``), the whole result (``TubeLensResult``) and the sentences that say what the
search covered and left out. ``tube_lens_search`` makes them. It has no Qt code.
"""

from __future__ import annotations

import math
import os
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

from raycrafter.core import project_file
from raycrafter.core.adjustments import AdjustmentAdvice
from raycrafter.core.build_limits import FIXED_THERE, MOVES, SET_TO_MM, BuildLimits
from raycrafter.core.lens_counts import LensCountQuality, lens_count_table
from raycrafter.core.lens_search import FIRST_GAP_SHARES, Coverage
from raycrafter.core.named_designs import NamedDesign
from raycrafter.core.search_limits import SearchLimits, SpaceAndPulse
from raycrafter.core.searched_design import LIKELY_ERRORS, DesignMeasures, PlacedPart, _plain
from raycrafter.core.state import OpticalState
from raycrafter.core.tube_lens_request import TubeLensRequest

if TYPE_CHECKING:
    from raycrafter.core.wide_source_builds import SpreadBuilds

FOUND = "found"
SINGLE_ACHROMAT = "single achromat"
BOUGHT = "bought"
# Strehl ratios closer than this are the same for any use: the loss that the tolerance analysis
# allows one error (``tolerance_set.DEFAULT_STREHL_DROP``)
SAME_STREHL = 0.02
POOR_STREHL = 0.5  # below this at its worst point a design is of little use
FOCAL_LENGTH_APART = 0.05  # as a share: a bought lens further off is another task

# Why a request leaves a catalogue part out (beside ``oriented_lenses``' own reasons)
WRONG_SIZE = "too narrow or too wide"
LEFT_OUT_BY_NAME = "left out by name"
OTHER_SUPPLIER = "of another supplier"


@dataclass
class FoundDesign:
    """One design of the result.

    Attributes
    ----------
    kind : str
        ``FOUND`` (by the search), ``SINGLE_ACHROMAT`` (the design to beat) or ``BOUGHT`` (a
        tube lens of the catalogue).
    name : str
        The parts, front to back, e.g. "47319 + AC508-180-AB (turned round) + 49539".
    parts : list of PlacedPart
    part_focal_lengths_mm : list of float
        As the catalogue states them.
    coatings : list of str
    gaps_mm : list of float
        Between the lenses, vertex to vertex.
    pupil_distance_mm : float
    suppliers : list of str
    merit_waves : float or None
        The search's own measure (``fast_trace``): the RMS wavefront error over fields and
        wavelengths. None for a bought lens.
    spherical_sizes_waves : float or None
        The sizes of the third-order spherical aberration of its surfaces, added up without
        their signs, in waves: a warning sign. A design whose surfaces cancel several waves
        among themselves is hard to build, whatever its quality on paper.
    measures : DesignMeasures
        What RayCrafter's analyses say, ``as_built`` included once it is worked out.
    notes : list of str
        What to know of it: used with a coating not made for the wavelengths, a focal length
        that is not the one asked for, a bought lens used beyond what it was made for.
    space_and_pulse : SpaceAndPulse or None
        What it leaves empty, rims included, and how much it stretches a short pulse.
    rank : int
        Its place in the result, from 1. Designs too close to call share one (``give_ranks``);
        0 for the two that the others are compared with.
    state : OpticalState
        The design itself, as a bench.
    spread_builds : wide_source_builds.SpreadBuilds or None
        The simulated builds of a collimator for a wide source (``collimator_adapter``), which has no
        ``measures.as_built``.
    project_file : str
        Where it has been saved (``save_project``); empty if it has not.
    adjustments : AdjustmentAdvice or None
        What to make adjustable, how far and how finely, and what can be fixed; None if it was not
        worked out.
    good_pupil_range_mm : (float, float) or None
        Where the search chose the distance from the pupil: over which distances the design stays
        about as good (``tube_lens_distance.good_range_mm``). None if it was not worked out.
    same_optics : str
        Of a bought lens: the part number of another with the same optics in its maker's files, which
        has no row of its own (``whitebox.one_of_each``); empty if there is none.
    on_bench : list of NamedDesign
        The design as it goes on the bench, where that is not simply ``state``: the first is what
        is opened, the others are kept beside it (``found_on_bench``).
    all_coated : bool
        False if a lens of it has no coating made for the wavelengths.
    """

    kind: str
    name: str
    parts: list[PlacedPart]
    part_focal_lengths_mm: list[float]
    coatings: list[str]
    gaps_mm: list[float]
    pupil_distance_mm: float
    suppliers: list[str]
    merit_waves: float | None
    spherical_sizes_waves: float | None
    measures: DesignMeasures
    notes: list[str] = field(default_factory=list)
    space_and_pulse: SpaceAndPulse | None = None
    rank: int = 0
    state: OpticalState | None = field(default=None, repr=False)  # pages of numbers
    spread_builds: SpreadBuilds | None = None
    project_file: str = ""
    adjustments: AdjustmentAdvice | None = None
    good_pupil_range_mm: tuple[float, float] | None = None
    same_optics: str = ""
    on_bench: list[NamedDesign] = field(default_factory=list, repr=False)
    all_coated: bool = True

    @property
    def lens_count(self) -> int:
        return len(self.parts)

    @property
    def score(self) -> tuple[int, float]:
        """What designs are ranked by, higher first: the median Strehl ratio as built where it
        is known; behind those, the worst Strehl ratio over the field on paper."""
        built = self.measures.as_built
        if built is not None:
            return (1, built.median_strehl)
        return (0, min(self.measures.strehl))

    @property
    def safe_name(self) -> str:
        """Its name with only what a file name may have."""
        return "".join(c if c.isalnum() or c in "-+ ()" else "_" for c in self.name)

    def save_project(self, file_path: str | Path) -> Path:
        """Save the design as a RayCrafter project, which opens like any other: as it goes on the
        bench, with its other versions as named designs (``on_bench``)."""
        assert self.state is not None
        target = Path(file_path).expanduser()
        if not target.suffix:
            target = target.with_name(target.name + project_file.FILE_EXTENSION)
        state = self.on_bench[0].state if self.on_bench else self.state
        project_file.save_project(state, target, self.on_bench)
        self.project_file = str(target)
        return target

    def _spread_plain(self) -> dict:
        built = self.spread_builds
        if built is None:
            return {}
        return {
            "parallel_share_as_built": {
                "median": built.median,
                "nine_builds_in_ten_reach": built.low,
                "with_perfect_alignment": built.designed,
                "builds": len(built.each),
            }
        }

    def to_plain(self) -> dict:
        """As plain data, for JSON; the design itself is in ``project_file``, if saved."""
        return {
            "kind": self.kind,
            "rank": self.rank,
            "name": self.name,
            "lenses": self.lens_count,
            "parts": [asdict(part) for part in self.parts],
            "part_focal_lengths_mm": self.part_focal_lengths_mm,
            "coatings": self.coatings,
            "gaps_mm": [round(gap, 3) for gap in self.gaps_mm],
            "pupil_distance_mm": self.pupil_distance_mm,
            "good_pupil_range_mm": self.good_pupil_range_mm,
            "suppliers": self.suppliers,
            "merit_waves": self.merit_waves,
            "spherical_sizes_waves": self.spherical_sizes_waves,
            **self.measures.to_plain(),
            **(self.space_and_pulse.to_plain() if self.space_and_pulse else {}),
            "adjustments": self.adjustments and self.adjustments.to_plain(),
            "notes": self.notes,
            "project_file": self.project_file,
            "bench_designs": [each.name for each in self.on_bench],
            **self._spread_plain(),
        }


@dataclass
class TubeLensResult:
    """What a search for a tube lens found.

    Attributes
    ----------
    request : TubeLensRequest
        What was asked (or another search's request), every value filled in.
    designs : list of FoundDesign
        Best first (``FoundDesign.score``); those with the same ``rank`` are a tie. Empty if
        nothing meets the request: ``covered`` then says why.
    single_achromat : FoundDesign or None
        The best single achromat of the focal length for the same light: the design to beat.
    bought_lens : FoundDesign or None
        The catalogue's tube lens nearest in focal length that covers the wavelengths.
    comparison_notes : list of str
        Why either of the two is missing.
    coverage : list of Coverage
        The numbers of each stage of the search, by number of lenses.
    covered : list of str
        In sentences: what was searched, what was left out, and whether it was stopped.
    stopped : bool
        True if the search was stopped before its end.
    seconds : float
    by_lens_count : list of LensCountQuality
        The best design judged with one, two and three lenses, and which were not searched.
    lens_count_advice : str
        Whether another lens is worth it, in plain words.
    other_coatings : str
        In a search with any coating: what lenses without a coating for the wavelengths gain over
        the best design that has none of them; empty if that is not known.
    """

    request: SearchLimits
    designs: list[FoundDesign]
    single_achromat: FoundDesign | None
    bought_lens: FoundDesign | None
    comparison_notes: list[str]
    coverage: list[Coverage]
    covered: list[str]
    stopped: bool
    seconds: float
    by_lens_count: list[LensCountQuality] = field(default_factory=list)
    lens_count_advice: str = ""
    other_coatings: str = ""

    def to_plain(self) -> dict:
        """As plain data, for JSON."""
        return {
            "request": _plain(asdict(self.request)),
            "designs": [design.to_plain() for design in self.designs],
            "single_achromat": self.single_achromat and self.single_achromat.to_plain(),
            "bought_lens": self.bought_lens and self.bought_lens.to_plain(),
            "comparison_notes": self.comparison_notes,
            "coverage": [asdict(each) for each in self.coverage],
            "by_lens_count": [each.to_plain() for each in self.by_lens_count],
            "lens_count_advice": self.lens_count_advice,
            "other_coatings": self.other_coatings,
            "covered": self.covered,
            "stopped": self.stopped,
            "seconds": round(self.seconds, 1),
        }

    def lens_count_table(self) -> str:
        """The best design with each number of lenses, a line each, and the advice."""
        return f"{lens_count_table(self.by_lens_count)}\n{self.lens_count_advice}"

    def adjustments_table(self) -> str:
        """What to make adjustable in each design, for printing."""
        return "\n".join(
            f"{number}. {design.name}: "
            + (design.adjustments.advice if design.adjustments else "not worked out")
            for number, design in enumerate(self.designs, start=1)
        )

    def table(self) -> str:
        """The designs and the two they are compared with, a line each, for printing: rank, focal
        length, the worst Strehl ratio over the field on paper and the median as built, length,
        room behind the last lens, the glass's dispersion (GDD), and the parts."""
        lines = [
            f"{'rank':<16}{'f mm':>7}{'paper':>7}{'built':>7}{'long mm':>9}{'room mm':>9}{'GDD fs2':>9}  "
            "parts"
        ]
        compared = [each for each in (self.single_achromat, self.bought_lens) if each is not None]
        for design in [*self.designs, *compared]:
            measures = design.measures
            built = "-" if measures.as_built is None else f"{measures.as_built.median_strehl:.2f}"
            if design.spread_builds is not None:  # a wide source: the share of the spread
                built = f"{design.spread_builds.median:.0%}"
            tied = sum(other.rank == design.rank for other in self.designs) > 1
            rank = f"{design.rank}{' (tie)' if tied else ''}" if design.rank else design.kind
            pulse = design.space_and_pulse
            gdd = pulse.gdd_text if pulse else "-"
            lines.append(
                f"{rank:<16}{measures.focal_length_mm:>7.1f}{min(measures.strehl):>7.2f}{built:>7}"
                f"{measures.length_mm:>9.0f}{measures.room_behind_mm:>9.0f}{gdd:>9}  "
                f"{design.name}"
            )
        return "\n".join(lines)

    def save_projects(self, folder: str | Path) -> list[Path]:
        """Save every design (the two to compare with too) as a project in a folder, made if
        need be: "1 <parts>.raycrafter" and so on, "single achromat ..." and "bought ...". A file
        that is there already is kept, and the new one gets a number behind its name. Each
        design's ``project_file`` then says where it is."""
        target = made_folder(folder)
        written = []
        named = [(str(rank), design) for rank, design in enumerate(self.designs, start=1)]
        named += [(d.kind, d) for d in (self.single_achromat, self.bought_lens) if d is not None]
        for label, design in named:
            stem, number = f"{label} {design.safe_name}", 1
            file_path = target / f"{stem}{project_file.FILE_EXTENSION}"
            while file_path.exists():
                number += 1
                file_path = target / f"{stem} ({number}){project_file.FILE_EXTENSION}"
            written.append(design.save_project(file_path))
        return written


def are_tied(one: FoundDesign, other: FoundDesign) -> bool:
    """True if two designs are too close to say which is better: their Strehl ratios (as built,
    the medians) differ by less than ``SAME_STREHL``, or by less than so few builds can tell
    (the medians of two sets of builds of one design would differ by as much 1 time in 20)."""
    (one_kind, one_strehl), (other_kind, other_strehl) = one.score, other.score
    if one_kind != other_kind:  # one was judged as built, the other only on paper
        return False
    least = SAME_STREHL
    if one.measures.as_built is not None and other.measures.as_built is not None:
        errors = (one.measures.as_built.median_error, other.measures.as_built.median_error)
        least = max(least, LIKELY_ERRORS * math.hypot(*errors))
    return abs(one_strehl - other_strehl) <= least


def comparison(
    best: FoundDesign, other: FoundDesign, unknown_loss: bool = False
) -> tuple[str, str, float]:
    """How a found design compares with another, in words.

    Parameters
    ----------
    best, other : FoundDesign
    unknown_loss : bool
        True for a bought lens. Its quality as built has no errors of its own making, which are
        not known, so it is the MOST that lens can be. A design above it is better, whatever
        those errors are. A design below it may still be as good: the bought lens is taken to
        lose at most what the design itself loses between paper and as built.

    Returns
    -------
    verdict : str
        Such as "as good as".
    numbers : str
        The two Strehl ratios and what they are.
    loss : float
        What the design loses as built, against itself without errors; NaN where the two are compared on paper.
    """
    if best.measures.as_built is not None and other.measures.as_built is not None:
        ours, theirs = best.measures.as_built.median_strehl, other.measures.as_built.median_strehl
        # Of the builds' own measure: ``measures.strehl`` is on another image plane
        loss = max(best.measures.as_built.design_strehl - ours, 0.0)
        how, tied = "median Strehl ratio as built", are_tied(best, other)
    else:
        ours, theirs = min(best.measures.strehl), min(other.measures.strehl)
        loss, how = float("nan"), "lowest Strehl ratio on paper"
        tied = abs(ours - theirs) <= SAME_STREHL
    if max(ours, theirs) < POOR_STREHL:
        verdict = "as poor as"
    elif tied:
        verdict = "as good as"
    elif ours > theirs:
        verdict = "better than"
    elif unknown_loss and ours >= theirs - loss:
        verdict = "about as good as"
    else:
        verdict = "not as good as"
    return verdict, f"{how} {ours:.2f} against {theirs:.2f}", loss


def bought_sentence(
    best: FoundDesign, bought: FoundDesign, at_the_edge: str = "full field", limits: str = ""
) -> str:
    """How the first design compares with a bought lens (``comparison``), in words. ``limits``:
    the limits asked for that the bought lens does not keep (``search_limits.compared_notes``)."""
    verdict, numbers, loss = comparison(best, bought, unknown_loss=True)
    text = (
        f"The first design is {verdict} the bought {bought.name} "
        f"({bought.measures.focal_length_mm:.1f} mm) for this light: {numbers}"
    )
    if math.isfinite(loss):
        text += (
            ", which for the bought lens leaves out what it loses in its own making (not known; "
            f"the design loses {loss:.2f})"
        )
    longer = bought.measures.focal_length_mm / best.measures.focal_length_mm - 1.0
    if abs(longer) > FOCAL_LENGTH_APART:
        text += f". Its focal length is {100.0 * abs(longer):.0f} % " + (
            "longer: larger spots, an easier task"
            if longer > 0.0
            else "shorter: smaller spots, a harder task"
        )
    through = bought.measures.light_through
    if through < 0.999:
        text += f". At {at_the_edge} it passes {100.0 * through:.0f} % of the light"
    if limits:
        text += f". {limits}"
    return text + "."


def give_ranks(designs: list[FoundDesign]) -> None:
    """Number designs that are in order, best first. Those tied with the best of a group get its
    number, and the count goes on behind them (1, 1, 1, 4)."""
    leader = None
    for place, design in enumerate(designs, start=1):
        if leader is None or not are_tied(leader, design):
            leader = design
            design.rank = place
        else:
            design.rank = leader.rank


TIE_WORDS = "Designs with the same rank are too close to say which is better"


def tie_sentence(designs: list[FoundDesign]) -> str:
    """What the ranks mean, and how many designs share the first."""
    first = sum(design.rank == 1 for design in designs)
    if first > 1:
        everyone = "All the designs" if first == len(designs) else f"The first {first} designs"
        start = f"{everyone} are a tie: choose among them by lenses to buy, length or room. "
    else:
        start = ""
    return start + (
        f"{TIE_WORDS}: their Strehl ratios "
        f"differ by less than {SAME_STREHL:g}, or by less than this number of builds can tell."
    )


def tolerance_sentence(limits: BuildLimits, has_image: bool = True) -> str:
    """The errors that the builds are given, and what is set again in each: the image plane, or
    where there is none (a beam expander) the spacing."""
    said = (
        f"Each build has random errors: {limits.words}; and the makers' tolerances on focal length, "
        "thickness and centring. This takes each lens to be in a mount made for its diameter. "
    )
    if limits.can_set_source:
        said += (
            "The scanner stays where it was put (as_built.scanner says what centring it would add). "
            if limits.source_moves == FIXED_THERE
            else f"In each the scanner is set in {MOVES[limits.source_moves]}, to within {SET_TO_MM:g} mm "
            "(as_built.each_unset: the same builds without that; as_built.scanner: what it does). "
        )
    return said + (
        "The image plane is refocused in each build, and one gap is set for the best image where "
        "that helps (as_built.adjusted_gap says which)."
        if has_image
        else "In each build the spacing is set again for parallel light, as a user does."
    )


def made_folder(folder: str | Path) -> Path:
    """The folder to save designs in, made if need be: before a search, not after it.

    Raises
    ------
    ValueError
        If it cannot be made or written to.
    """
    target = Path(folder).expanduser().absolute()
    try:
        target.mkdir(parents=True, exist_ok=True)
    except OSError as problem:
        raise ValueError(f"The designs cannot be saved in {target}: {problem}") from problem
    if not os.access(target, os.W_OK):
        raise ValueError(f"The designs cannot be saved in {target}: it cannot be written to")
    return target


def left_out_sentence(left_out: Counter) -> str:
    listed = [
        f"{count} {reason}" for reason, count in left_out.most_common() if reason != OTHER_SUPPLIER
    ]
    return "Catalogue parts left out: " + ("; ".join(listed) if listed else "none") + "."


def pairs_traced(coverage: Coverage) -> str:
    """Which of the pairs that have the focal length and the room were traced, in words."""
    if coverage.traced == coverage.allowed:
        return "and all of those were traced"
    return (
        f"and the best {coverage.traced:,} of those by their third-order aberrations, without light "
        "at a rim, were traced"
    )


def coverage_sentence(coverage: Coverage, shapes: int, held: str = "the focal length") -> str:
    """One number of lenses, in words. ``held`` is what every design must have."""
    if coverage.lens_count == 1:
        return (
            f"One lens: all {coverage.lenses} lenses (each way round) looked at, "
            f"{coverage.allowed} have {held}."
        )
    what = "pairs" if coverage.lens_count == 2 else "triples"
    if coverage.looked_at == coverage.combinations:
        start = f"All {coverage.combinations:,} {what} among {shapes} lens shapes"
    else:
        start = (
            f"STOPPED EARLY: only {coverage.looked_at:,} of the {coverage.combinations:,} {what} "
            f"among {shapes} lens shapes"
        )
    if coverage.lens_count == 2:
        return (
            f"{start} (each way round, in either order): {coverage.allowed:,} have {held} "
            "and the room" + (f", {pairs_traced(coverage)}." if coverage.allowed else ".")
        )
    if not coverage.allowed:
        return (
            f"{start} (each way round, in every order) were tried with the first gap at "
            f"{len(FIRST_GAP_SHARES)} lengths: none has the focal length and the room."
        )
    if coverage.refined:
        unfinished = "" if coverage.finished else ", until the search was stopped"
        moved = (
            f", and the gaps of the best {coverage.refined:,} moved for the best image{unfinished}"
        )
    elif coverage.finished:
        moved = ": none lets all the light through"
    else:
        moved = "; the search was stopped before any gap was moved for the best image"
    return (
        f"{start} (each way round, in every order) were tried with the first gap at "
        f"{len(FIRST_GAP_SHARES)} lengths: {coverage.allowed:,} of these have the focal length and "
        f"the room, and were ranked by their third-order aberrations. The best "
        f"{coverage.traced:,} were traced{moved}. A triple that is good only at a first gap "
        "between those lengths can be missed."
    )


def nothing_found(
    request: TubeLensRequest, coverage: list[Coverage], dropped: Counter, stopped: bool = False
) -> str:
    """Why there is no design, as far as the numbers say."""
    if stopped:
        return "NO DESIGN: the search was stopped before it had found one."
    tolerance = request.focal_tolerance_percent
    off = f"or within {tolerance:g} % of it" if tolerance else "exactly"
    if not any(each.allowed for each in coverage):
        return (
            f"NO DESIGN: no combination of these lenses has a focal length of "
            f"{request.focal_length_mm:g} mm ({off}) with "
            f"at least {request.least_room_behind_mm:g} mm behind the last lens and a length of "
            f"at most {request.longest_mm:g} mm. Allow more length, less room behind, a wider "
            "tolerance or more lenses."
        )
    if dropped:
        return "NO DESIGN: every combination the search found was dropped by RayCrafter's check."
    return (
        "NO DESIGN: every combination with the focal length has light at the rim of a lens. "
        "Allow wider lenses, or ask for a narrower beam or field."
    )


def same_optics_note(bought: str, other: str) -> str:
    """That one bought lens stands for another too."""
    return (
        f"{other} has the same optics in its maker's files and so the same figures; the two differ "
        f"in their coatings. Shown is {bought}, whose coating suits this light better by its name"
    )
