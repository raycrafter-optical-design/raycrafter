"""What a search for a scan lens and a tube lens together returns (#593): the designs
(``RelayDesign``), the whole result (``RelayResult``) and the sentences that say what was searched
and what doing it together gains. It is ``tube_lens_result`` with what counts in a relay.
``relay_search`` makes them. It has no Qt code.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Iterator, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path

from raycrafter.core.focal_bow import OBJECTIVE_MM, bow_words, parallel_at_sample_um
from raycrafter.core.found_on_bench import GIVEN, BenchObjective
from raycrafter.core.relay_lists import MIRROR_SHIFTS, RelayCoverage
from raycrafter.core.relay_measures import RelayMeasures
from raycrafter.core.relay_request import RelayRequest
from raycrafter.core.scan_lens_result import written_beside
from raycrafter.core.searched_design import PlacedPart
from raycrafter.core.tube_lens_result import (
    FoundDesign,
    TubeLensResult,
    are_tied,
    comparison,
)
from raycrafter.core.tube_lens_search import _name
from raycrafter.lenscatalog import whitebox

FOUND_APART = "found apart"
PLOSSLS = "two Plossls"
BETWEEN_PARTS = " / "  # in a relay's name, between its scan lens and its tube lens
WANDER_ROUNDING_PERCENT = 0.2  # more than asked that RayCrafter's own numbers may give
ALL_THE_LIGHT = 0.999  # from this share on, no light is lost at a rim
NEAR_THE_LIMIT = 0.85  # from this share of the limit on wander, a design says that it is on it


@dataclass
class RelayDesign(FoundDesign):
    """One relay of the result: ``FoundDesign``, where ``pupil_distance_mm`` is the distance from
    the middle of the scan mirror to the first vertex.

    Attributes
    ----------
    scan_count : int
        How many of the parts are the scan lens.
    objective_distance_mm : float
        From the last vertex to the objective's back aperture.
    relay : RelayMeasures or None
        What RayCrafter's analyses say of it as a relay.
    mounting_loss_waves : float or None
        As ``ScanDesign.mounting_loss_waves``.
    objective : BenchObjective or None
        The objective it has on the bench; None while the search runs, and with a ``next_mirror``.
    next_mirror : str or None
        ``RelayRequest.next_mirror``.
    is_mirror_pair : bool
        True if its tube lens is its scan lens turned round: the same lenses and the same gaps.
    """

    scan_count: int = 1
    objective_distance_mm: float = 0.0
    relay: RelayMeasures | None = None
    mounting_loss_waves: float | None = None
    objective: BenchObjective | None = None
    next_mirror: str | None = None
    is_mirror_pair: bool = False

    @property
    def scan_lens(self) -> str:
        """The scan lens's parts."""
        return self.name.split(BETWEEN_PARTS)[0]

    @property
    def tube_lens(self) -> str:
        return self.name.split(BETWEEN_PARTS)[-1]

    @property
    def different_lenses(self) -> int:
        """How many different parts there are to buy."""
        return len({(part.vendor, part.part_number) for part in self.parts})

    @property
    def symmetric_words(self) -> str:
        """That it is symmetric, and what that leaves to buy; empty if it is not."""
        return f"Symmetric, {_to_buy(self)}" if self.is_mirror_pair else ""

    @property
    def lenses_apart_mm(self) -> float:
        """From the scan lens's last vertex to the tube lens's first."""
        return self.gaps_mm[self.scan_count - 1]

    def bow_um_with(self, objective_mm: float | None) -> float | None:
        """How curved the focal plane is at the sample of an objective, None for the assumed one."""
        if self.relay is None or self.relay.bow_per_mm is None:
            return None
        to_mirror = self.next_mirror is not None
        return parallel_at_sample_um(self.relay.bow_per_mm, objective_mm, to_mirror)

    @property
    def given_objective_mm(self) -> float | None:
        """The focal length of the objective if the user gave it: theirs, by which the bow was judged,
        also where the bench has a longer one that takes the light in air."""
        objective = self.objective
        if objective and objective.given_mm is not None:
            return float(objective.given_mm)
        return objective.focal_length_mm if objective and objective.chosen == GIVEN else None

    @property
    def bow_um(self) -> float | None:
        """``bow_um_with`` the user's objective, or the assumed one."""
        return self.bow_um_with(self.given_objective_mm)

    @property
    def bow_sentence(self) -> str:
        """The bow in words, with the objective it goes by; empty where it is not known."""
        if self.bow_um is None:
            return ""
        given = self.given_objective_mm
        return bow_words(self.bow_um, given or OBJECTIVE_MM, assumed=given is None)

    def light_sentence(self) -> str:
        """What the light is like at the back aperture, in words."""
        relay, strehl = self.relay, self.measures.strehl
        assert relay is not None
        at, over = "back aperture", "aperture"
        if self.next_mirror is not None:
            at = over = "next mirror"
            over = "beam's width"
        angles = "each angle in its own focus" if self.measures.strehl_on_flat_plane else ""
        focus = f"{angles or 'all angles'} and colours in one focus"
        if self.measures.strehl_in_one_focus:
            focus = f"{angles or 'all angles in one focus'}, set for each colour"
        elif angles:
            focus = f"{angles}, the same for all colours"
        text = (
            f"At the {at} the light gives a Strehl ratio of {strehl[0]:.2f} on the axis, "
            f"{strehl[1]:.2f} at half and {strehl[-1]:.2f} at full scan, {focus}. "
            f"The beam is {relay.beam_mm:.1f} mm wide ({relay.magnification:.2f} x) and "
            f"moves by {relay.wander_mm:.2f} mm over the scan ({100.0 * relay.wander_share:.1f} % of "
            f"the {over})"
        )
        if self.next_mirror is None:  # a mirror wider than the beam cuts nothing off
            text += f", which costs {100.0 * (1.0 - relay.edge_share):.1f} % of the light"
        if relay.lateral_colour_airy > 1.0:
            text += (
                f". The colours land {relay.lateral_colour_airy:.1f} Airy radii apart at full scan: "
                "images taken in different colours differ a little in scale"
            )
        text += "."
        if self.bow_sentence:
            text += f" The focal plane bows by {self.bow_sentence}."
        return text

    def to_plain(self) -> dict:
        plain = super().to_plain()
        mirror_distance_mm = plain.pop("pupil_distance_mm")
        assert self.relay is not None
        return {
            **plain,
            "scan_lens": self.scan_lens,
            "tube_lens": self.tube_lens,
            "scan_lens_count": self.scan_count,
            "is_symmetric": self.is_mirror_pair,
            "bow_at_sample_um": self.bow_um,
            "different_lenses": self.different_lenses,
            "mirror_distance_mm": mirror_distance_mm,
            "scan_to_tube_mm": self.lenses_apart_mm,
            "objective_distance_mm": self.objective_distance_mm,
            "relay": self.relay.to_plain(),
            "light": self.light_sentence(),
            "next_mirror": self.next_mirror,
            "bench_objective": self.objective
            and {
                **asdict(self.objective),
                "why": self.objective.words,
            },
        }


@dataclass
class RelayResult(TubeLensResult):
    """What a search for a relay found: ``TubeLensResult`` (its ``single_achromat`` is None, its
    ``bought_lens`` the first pair to buy), and beside it

    Attributes
    ----------
    apart : RelayDesign or None
        The best scan lens and the best tube lens, each found by itself, put together.
    others_to_buy : list of RelayDesign
        The other pairs of a scan lens and a tube lens to buy.
    gain : str
        What the search for both together gains over ``apart``, in words.
    symmetry : str
        Where the beam keeps its width: what symmetry costs, that the first design is symmetric, or
        why none of the designs is, in words; empty at any other magnification.
    plossls : RelayDesign or None
        The best relay of two Plossl pairs, each one achromat twice (``relay_plossl``).
    scan_lens_twice : RelayDesign or None
        Where the beam keeps its width: the best scan lens to buy twice, the second turned round.
    other_scan_lenses_twice : list of RelayDesign
        The others, best first.
    bought_twice : str
        How ``scan_lens_twice`` compares with the first design, in words.
    """

    apart: RelayDesign | None = None
    others_to_buy: list[RelayDesign] = field(default_factory=list)
    gain: str = ""
    symmetry: str = ""
    plossls: RelayDesign | None = None
    scan_lens_twice: RelayDesign | None = None
    other_scan_lenses_twice: list[RelayDesign] = field(default_factory=list)
    bought_twice: str = ""

    @property
    def symmetric(self) -> RelayDesign | None:
        """The best of the designs whose second half is the first turned round; None if none is."""
        for design in self.designs:
            assert isinstance(design, RelayDesign)
            if design.is_mirror_pair:
                return design
        return None

    def compared(self) -> Iterator[RelayDesign]:
        """The relays that the found ones are compared with, those there are."""
        for design in (
            self.apart,
            self.bought_lens,
            *self.others_to_buy,
            self.plossls,
            self.scan_lens_twice,
            *self.other_scan_lenses_twice,
        ):
            if design is not None:
                assert isinstance(design, RelayDesign)
                yield design

    def table(self) -> str:
        """The relays and what they are compared with, a line each, for printing: rank, the two
        focal lengths, the Strehl ratio on the axis, at half and at full scan, the median of the
        worst one as built, how far the beam wanders on the back aperture (per cent), how far
        apart the colours land (Airy radii), the distances from the mirror to the first lens and
        from the last lens to the back aperture, the whole length, the glass's dispersion (GDD), and
        the parts: scan lens / tube lens."""
        lines = [
            f"{'rank':<14}{'f scan':>7}{'f tube':>7}{'Strehl 0, half, full':>22}{'built':>7}"
            f"{'wander %':>10}{'colour':>8}{'mirror':>8}{'free':>6}{'long':>6}{'GDD':>7}  parts"
        ]
        for design in [*self.designs, *self.compared()]:
            measures = design.measures
            assert isinstance(design, RelayDesign) and design.relay is not None
            relay = design.relay
            built = "-" if measures.as_built is None else f"{measures.as_built.median_strehl:.2f}"
            tied = sum(other.rank == design.rank for other in self.designs) > 1
            rank = f"{design.rank}{' (tie)' if tied else ''}" if design.rank else design.kind
            strehl = " ".join(f"{value:.2f}" for value in measures.strehl)
            pulse = design.space_and_pulse
            gdd = pulse.gdd_text if pulse else "-"
            words = design.symmetric_words if design.rank else ""  # of one of the designs found
            mark = f"  ({words[0].lower()}{words[1:]})" if words else ""
            lines.append(
                f"{rank:<14}{relay.scan_focal_length_mm:>7.1f}{relay.tube_focal_length_mm:>7.0f}"
                f"{strehl:>22}{built:>7}{100.0 * relay.wander_share:>10.1f}"
                f"{relay.lateral_colour_airy:>8.1f}{design.pupil_distance_mm:>8.0f}"
                f"{measures.room_behind_mm:>6.0f}{relay.relay_length_mm:>6.0f}{gdd:>7}  {design.name}"
                f"{mark}"
            )
        return "\n".join(
            [*lines, *(said for said in (self.gain, self.symmetry, self.bought_twice) if said)]
        )

    def to_plain(self) -> dict:
        plain = super().to_plain()
        del plain["single_achromat"]
        return {
            **plain,
            "gain": self.gain,
            "symmetry": self.symmetry,
            "apart": self.apart and self.apart.to_plain(),
            "others_to_buy": [design.to_plain() for design in self.others_to_buy],
            "plossls": self.plossls and self.plossls.to_plain(),
            "scan_lens_twice": self.scan_lens_twice and self.scan_lens_twice.to_plain(),
            "other_scan_lenses_twice": [each.to_plain() for each in self.other_scan_lenses_twice],
            "bought_twice": self.bought_twice,
        }

    def save_projects(self, folder: str | Path) -> list[Path]:
        """As ``TubeLensResult.save_projects``, with all that the designs are compared with."""
        written = super().save_projects(folder)
        for design in self.compared():
            if design is not self.bought_lens:  # which is saved already
                stem = f"{design.kind} {design.safe_name}"
                written.append(design.save_project(written_beside(folder, stem)))
        return written


def relay_name(parts: list[PlacedPart], scan_count: int) -> str:
    """The parts from the mirror to the objective: scan lens / tube lens."""
    return _name(parts[:scan_count]) + BETWEEN_PARTS + _name(parts[scan_count:])


def gain_sentence(
    best: FoundDesign | None,
    apart: FoundDesign | None,
    as_many: FoundDesign | None = None,
    limits: str = "",
) -> str:
    """What the search for both together gains over the best two found apart.

    Parameters
    ----------
    best : RelayDesign or None
        The first design.
    apart : RelayDesign or None
    as_many : RelayDesign or None
        The best design with no more lenses than ``apart``, where the first has more.
    limits : str
        What ``apart`` does not keep of what was asked, which the designs do.
    """
    if best is None:
        return ""
    if apart is None:
        return (
            "What searching for both together gains is not known: apart, no scan lens and tube lens "
            "were found that can be put together."
        )
    verdict, numbers, _ = comparison(best, apart)
    judged = best.measures.as_built is not None and apart.measures.as_built is not None
    if judged:
        gain = best.score[1] - apart.score[1]
    else:
        gain = min(best.measures.strehl) - min(apart.measures.strehl)
    # What is said is the difference of the two Strehl ratios as ``numbers`` writes them
    said_gain = _as_written(best, judged) - _as_written(apart, judged)
    if are_tied(best, apart) or abs(gain) < 0.02:
        start = "SEARCHING FOR BOTH TOGETHER GAINS NOTHING THAT CAN BE TOLD"
    elif gain < 0.0:
        start = "SEARCHING FOR BOTH TOGETHER FOUND NOTHING BETTER"
    elif gain < 0.05:
        start = f"Searching for both together gains little (at most about {said_gain:.2f})"
    else:
        start = f"Searching for both together gains at most about {said_gain:.2f}"
    text = (
        f"{start}: the first design is {verdict} the best scan lens and the best tube lens found "
        f"apart and put together ({apart.name}): {numbers}, with {best.lens_count} lenses against "
        f"{apart.lens_count}"
    )
    if as_many is not None and best.lens_count > apart.lens_count and as_many is not best:
        text += (
            f". With no more lenses than that, the best found together has {as_many.score[1]:.2f} "
            f"({as_many.name})"
        )
    if limits:
        text += f". The two found apart are not held to all that was asked: {limits}"
    if gain >= 0.02:
        text += (
            ". Those two come from a quick search for each: find_scan_lens and find_tube_lens look "
            "further and may find better ones, which makes the gain smaller"
        )
    return text + "."


def symmetry_sentence(designs: Sequence[RelayDesign], why: str) -> str:
    """What a relay whose second half is the first turned round costs or gains against the best of
    the others, from the designs in the order of the list. ``why``: why there is none in it."""
    symmetric = next((each for each in designs if each.is_mirror_pair), None)
    if symmetric is None:
        return f"{why}." if why else ""
    best = designs[0]
    if symmetric is best:
        said = (
            "The best design is symmetric: its second half is the first turned round, with "
            f"{_to_buy(best)} to buy."
        )
        other = next((each for each in designs if not each.is_mirror_pair), None)
        if other is None or _only_the_first_is_judged(best, other):
            return said
        figures = _against(other, best)
        return f"{said} The best that is not symmetric: {figures}, with {_to_buy(other)}."
    number = next(place for place, each in enumerate(designs, start=1) if each is symmetric)
    start = f"The best symmetric relay is number {number} in the list"
    if _only_the_first_is_judged(best, symmetric):
        return f"{start}, but was not judged as built."
    text = f"{start}: {_against(symmetric, best)}, with "
    if symmetric.different_lenses == best.different_lenses:
        return text + f"as many different lenses to buy as the first ({best.different_lenses})."
    return text + f"{_to_buy(symmetric)} to buy; the first has {best.different_lenses}."


def _only_the_first_is_judged(best: RelayDesign, other: RelayDesign) -> bool:
    """True if only ``best`` was judged as built, so that the two cannot be compared."""
    return best.measures.as_built is not None and other.measures.as_built is None


def _against(design: RelayDesign, best: RelayDesign) -> str:
    """The figure of a design against that of the first."""
    judged = best.measures.as_built is not None and design.measures.as_built is not None
    how = "as built" if judged else "on paper"
    close = " (too close to tell apart)" if are_tied(best, design) else ""
    return f"{_as_written(design, judged):.2f} {how} against {_as_written(best, judged):.2f}{close}"


def _to_buy(design: RelayDesign) -> str:
    count = design.different_lenses
    return f"{count} different lenses" if count > 1 else "1 kind of lens"


def _as_written(design: FoundDesign, judged: bool) -> float:
    """The design's Strehl ratio as a comparison writes it: as built if both are ``judged``."""
    built = design.measures.as_built
    figure = built.median_strehl if judged and built is not None else min(design.measures.strehl)
    return round(figure, 2)


def pair_sentence(best: RelayDesign, bought: RelayDesign, limits: str = "") -> str:
    """How the first design compares with a pair of lenses to buy, in words. ``limits``: those
    asked for that the pair does not keep (``search_limits.compared_notes``)."""
    verdict, numbers, loss = comparison(best, bought, unknown_loss=True)
    ours, theirs = best.relay, bought.relay
    assert ours is not None and theirs is not None
    text = (
        f"The first design is {verdict} the bought {bought.scan_lens} with {bought.tube_lens} for "
        f"the same beam at the mirror: {numbers}"
    )
    if math.isfinite(loss):
        text += (
            ", which for the bought pair leaves out what it loses in its own making (not known; the "
            f"design loses {loss:.2f})"
        )
    whole = "the back aperture's diameter" if best.next_mirror is None else "the width asked for"
    if abs(theirs.magnification / ours.magnification - 1.0) > 0.02:
        text += (
            f". It magnifies {theirs.magnification:.2f} x, so its beam fills "
            f"{100.0 * theirs.fills:.0f} % of {whole}, not "
            f"{100.0 * ours.fills:.0f} %"
        )
    of_what = "the aperture" if best.next_mirror is None else "its width"
    text += f". Its beam moves by {100.0 * theirs.wander_share:.1f} % of {of_what} over the scan"
    through = bought.measures.light_through
    if through < 0.999:
        text += f", and at full scan it passes {100.0 * through:.0f} % of the light"
    if limits:
        text += f". {limits}"
    return text + "."


def beats_the_best(best: RelayDesign, twice: RelayDesign) -> bool:
    """True if a scan lens bought twice does better than the first design, even after losing as much in
    its own making as the design does (``comparison``), and all the light gets through it, as through
    every design. (Its Strehl ratio is that of the light that does.)"""
    is_better = comparison(best, twice, unknown_loss=True)[0] == "not as good as"
    return is_better and twice.measures.light_through >= ALL_THE_LIGHT


def twice_sentence(best: RelayDesign | None, twice: RelayDesign | None, limits: str = "") -> str:
    """How a scan lens bought twice compares with the first design, plainly where it is the better.
    ``limits``: what it does not keep of what was asked."""
    if twice is None:
        return ""
    name = whitebox.short_name(twice.parts[0].part_number)
    judged = twice.measures.as_built is not None and (
        best is None or best.measures.as_built is not None
    )
    how = "as built" if judged else "on paper"
    theirs = f"{_as_written(twice, judged):.2f} {how}"
    through = twice.measures.light_through
    if best is None:
        does_it = through >= ALL_THE_LIGHT and not limits
        start = (
            "Two pre-built scan lenses can do it"
            if does_it
            else "Two pre-built scan lenses, to compare with"
        )
        text = f"{start}: two {name} back to back, {theirs}"
    else:
        theirs += f" against {_as_written(best, judged):.2f}"
        if beats_the_best(best, twice):
            text = (
                f"TWO BOUGHT SCAN LENSES DO BETTER THAN EVERY DESIGN FOUND: two {name} back to back, "
                f"{theirs}"
            )
        else:
            verdict = comparison(best, twice, unknown_loss=True)[0]
            if verdict == "not as good as":
                text = f"Two pre-built {name} back to back are sharper but lose light: {theirs}"
            else:
                text = f"The first design is {verdict} two bought {name} back to back: {theirs}"
    text += ". What the bought lenses lose in their own making is not known and not counted"
    if through < ALL_THE_LIGHT:
        text += f". At full scan {100.0 * through:.0f} % of the light gets through them"
    if limits:
        text += f". {limits}"
    return text + "."


def relay_coverage_sentences(coverage: RelayCoverage, counts: list[tuple[int, int]]) -> list[str]:
    """What was searched, and what was not."""
    grid = ", ".join(f"{focal:.1f}" for focal in sorted(coverage.focal_mm))
    fewer = coverage.ways_in_pairs < coverage.ways
    of_pairs = f" of {coverage.ways_in_pairs} ways round" if fewer else ""
    said = [
        f"The lists were made at a scan lens of {grid} mm (the tube lens in step), and the best then "
        f"moved freely over the whole range. Scan lenses: every pair{of_pairs}"
        + (
            f", and every triple of {coverage.ways_for_triples} ways round that stand for all "
            f"{coverage.ways}"
            + (
                f", {coverage.ways_elsewhere} at all but the longest focal length"
                if len(coverage.focal_mm) > 1
                else ""
            )
            + f" ({coverage.triples:,} have the focal length and the room), of which "
            "those best by themselves were kept"
            if coverage.triples
            else ("" if fewer else f" of {coverage.ways} ways round")
        )
        + ". Tube lenses, of those wide enough: every single lens and every pair"
        + (
            f", and triples in the same way ({coverage.tube_triples:,})"
            if coverage.tube_triples
            else ""
        )
        + ". The best by themselves also had their gaps moved and each lens exchanged.",
        f"Their wavefront errors were added for {coverage.added:,} relays, the mirror at "
        f"{len(MIRROR_SHIFTS)} places, and {coverage.traced:,} of the best were traced whole. In the "
        "best of those the focal lengths, the gaps and the mirror were moved, and each lens was "
        "exchanged for every other, but for relays of a focal length clearly behind. (Searched: "
        + ", ".join(f"{scan} + {tube}" for scan, tube in counts)
        + " lenses.)",
        "Found apart: at each of those focal lengths, the best few scan lenses and the best few tube "
        "lenses, each judged by itself, were put together in every pair, with the scan "
        "mirror and the place that the light is brought to moved to where they work best. The best of "
        "these pairs is shown, even if its beam moves by up to 5 % there.",
        "NOT SEARCHED: three lenses that are poor by themselves but would suit the other part are "
        "found only by exchanging lenses in a relay, or by adding one to its tube lens. More than "
        "three lenses in either were not tried. A better relay may have been missed.",
    ]
    if not coverage.finished:
        said.append("The search was STOPPED before these were finished.")
    return said


def _measured_by(request: RelayRequest) -> str:
    """What the beam's movement is given as a share of, in words."""
    return "the back aperture" if request.next_mirror is None else "its width on the next mirror"


def on_the_wander_limit(relay: RelayMeasures, request: RelayRequest) -> list[str]:
    """Says so if the beam moves about as far as it may, as then the limit decided the design."""
    moves_percent, most_percent = 100.0 * relay.wander_share, request.wander_limit_percent
    if not NEAR_THE_LIMIT * most_percent <= moves_percent <= most_percent + WANDER_ROUNDING_PERCENT:
        return []
    return [
        f"The beam moves by {moves_percent:.1f} % of {_measured_by(request)} over the scan, about "
        f"as far as the limit of {most_percent:g} % lets it: a lower limit gives another design, a higher one "
        "may give a sharper one"
    ]


def over_the_wander_limit(relay: RelayMeasures, request: RelayRequest) -> list[str]:
    if 100.0 * relay.wander_share <= request.wander_limit_percent + WANDER_ROUNDING_PERCENT:
        return []
    return [
        f"The beam moves by {100.0 * relay.wander_share:.1f} % of {_measured_by(request)} over the "
        f"scan, more than the {request.wander_limit_percent:g} % asked for"
    ]


def where_it_stands(request: RelayRequest) -> str:
    """Where the objective or the next mirror is, and how still the beam is there, in words."""
    limit = f"{request.wander_limit_percent:g} %"
    if request.next_mirror is None:
        return (
            "The objective is taken as perfect, and stands where the beam moves least: within "
            f"{limit} of its back aperture over the scan."
        )
    return (
        f"The next mirror stands where the beam moves least: within {limit} of the beam's width there "
        "over the scan. The light is judged as if a perfect lens focused it from there."
    )


def no_relay(
    request: RelayRequest, coverage: RelayCoverage, dropped: Counter, stopped: bool
) -> str:
    """Why there is no design, as far as the numbers say."""
    if stopped:
        return "NO DESIGN: the search was stopped before it had found one."
    pulse = ""
    if request.gdd_limit_fs2 is not None:
        pulse = (
            f" THE LIMIT ON PULSE STRETCHING ({request.gdd_limit_fs2:,.0f} fs^2) may be in the way: "
            "allow more, or leave it out to see what the lenses add."
        )
    if dropped:
        return "NO DESIGN: every relay the search found was dropped by RayCrafter's check." + pulse
    assert request.scan_focal_mm is not None and request.tube_focal_mm is not None
    what = "joined" if coverage.scan_lenses and coverage.tube_lenses else "found"
    return (
        f"NO DESIGN: no scan lens of {request.scan_focal_mm[0]:g} to {request.scan_focal_mm[1]:g} "
        f"mm and tube lens of {request.tube_focal_mm[0]:g} to {request.tube_focal_mm[1]:g} mm could "
        f"be {what} within {request.longest_mm:.0f} mm, with {request.least_mirror_room_mm:g} mm for "
        f"the scanner and {request.free_space_mm:g} mm in front of {request.goes_to}, all the light "
        f"inside the lenses and the beam within {request.wander_limit_percent:g} % on "
        f"{request.arrives_at}. Allow more length, less room, wider lenses, longer focal lengths or a smaller "
        "scan angle." + pulse
    )
