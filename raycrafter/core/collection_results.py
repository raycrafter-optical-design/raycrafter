"""What a light collection search hands back (#593): about ten designs, checked and ordered,
with a statement of what the search covered.

``finish`` takes the search's leaders (``collection_search.SearchOutcome``) and

- tunes their gaps again with many rays and the detector's true, sharp edge, and scores them:
  the share of the guide's light on the detector, with each ray's own losses in glass and at
  coatings, as assumed and with the least and the most that the coatings may lose at an angle
  (``face_reflection``): the *coating range*. Each design has two shares. **In a mount**, only
  light inside every lens's stated clear aperture counts: designs are searched, tuned and ordered
  by this one. **Through the whole glass**, light may pass out to each lens's edge, as on the bench;
- adds **a person's first try**, its gaps tuned as hard (``first_try``);
- makes each an ordinary RayCrafter design (``design_state``: the guide, the lenses, the cage
  cubes as live instruments, the detector) and has ``collection`` check it: the full
  calculation through the whole glass, which the fast share through the whole glass must agree with;
- gives **ties** one rank: designs that deliver within ``SAME_SHARE`` of the best of them, with the
  same assumption about the coatings. Within a tie they are ordered by **room for error**: the share they
  keep, at the same gaps, if every lens passes light only over ``ROOM_LENS_SHARE`` of its clear
  aperture and the detector is only ``ROOM_DETECTOR_SHARE`` of its size. A design that needs
  the last millimetre of a lens or of the detector has little room for a lens off centre or a
  gap set wrongly. **Behind a phantom's objective** real builds are simulated in place of that
  (``collection_builds``, #609), and ties are ordered by what nine builds in ten reach;
- adds **the best design with each smaller number of lenses** (``SearchOutcome.fewer``) and says how
  many lenses are worth it (``LIGHT_RULE``, by the rules of ``lens_counts``);
- says what was searched and what was not (``statement``). Nothing is called proven: the bounds
  that spare the search most pairs are worked out with traced rays (``collection_bounds``), and
  gaps are searched, so a better arrangement of a pair may be missed.

It has no Qt code.
"""

from __future__ import annotations

import copy
import math
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from raycrafter.core import instruments, light_guide, project_file
from raycrafter.core.assemblies import flip_lens
from raycrafter.core.clear_aperture import light_outside
from raycrafter.core.collection import compute_collection
from raycrafter.core.collection_build_errors import errors_in_words
from raycrafter.core.collection_builds import BUILDS, BuildablePath, Builds, simulated
from raycrafter.core.collection_into_guide import is_into_guide, tuned_at_image
from raycrafter.core.collection_phantom import (
    CENTRE,
    EDGE,
    PhantomSource,
    bench_figure,
    bench_of,
    figure_rays,
    share_error,
    start_z_mm,
)
from raycrafter.core.collection_problem import (
    Prepared,
    cube_inputs,
    evaluate,
    least_gaps,
    most_gaps,
    pair_starts,
    random_starts,
    share_into_first,
    source_rays,
)
from raycrafter.core.collection_scene import (
    MOST_LENS_SLOTS,
    SQUARE,
    CageCube,
    CollectionScene,
    DetectorChoice,
    GuideSource,
    LensSlot,
)
from raycrafter.core.collection_search import (
    DESIGNS_WANTED,
    Candidate,
    SearchOutcome,
    Workers,
)
from raycrafter.core.collection_sizes import (
    FirstLensSize,
    size_advice,
    size_rows,
    with_each_size,
)
from raycrafter.core.collection_trace import Rays, gap_moves, refine, scores
from raycrafter.core.collection_words import SAME_SHARE, placing_lines, search_notes, statement
from raycrafter.core.detector import set_detector
from raycrafter.core.detector_window import add_window
from raycrafter.core.face_reflection import ASSUMED, LEAST, MOST
from raycrafter.core.lens_counts import CountRule, lens_count_advice, quality_by_lens_count
from raycrafter.core.placement import make_lens
from raycrafter.core.state import BeamProfile, ObjectPoint, OpticalState, PlacedLens
from raycrafter.lenscatalog.vendors import load_catalog

FIRST_TUNING_RAYS, TUNING_RAYS, TUNING_SEED = 1024, 4096, 8
SCORING_RAYS, SCORING_SEED = 16384, 51
TUNED_FULLY = 14  # the best after the first stage of the tuning go through the others
# The stages of the last tuning: the detector's edge ever sharper (``collection_trace.refine``);
# the first with ``FIRST_TUNING_RAYS``, the others with ``TUNING_RAYS``
TUNING: tuple[dict[str, Any], ...] = (
    {"soft_mm": 0.15, "step_mm": 0.7, "stop_mm": 0.03},
    {"soft_mm": 0.05, "step_mm": 0.2, "stop_mm": 0.02},
    {"soft_mm": 0.02, "step_mm": 0.3, "stop_mm": 0.01},
)
ROOM_LENS_SHARE = 0.9
ROOM_DETECTOR_SHARE = 0.8
WORTH_A_LENS = 0.03  # what a further lens must add to the light on the detector
SEARCHES_DIFFER = 0.02  # the same scene with four lenses gave 92 % once and 90 % another time
SEARCH_ERROR = 0.01  # how far the best design found may be below the best there is, typically
# Each leading pair's gaps are searched twice more from this many random starts, near the least
# gaps and far from them, the best few refined: a pair may have two good arrangements, compact
# and spread out, a point or more apart (5 mm guide on the PDA45: 63.7 and 65.0 %)
LEADER_STARTS, LEADER_REFINED = 32, 6
LEADER_NEAR_MM = (25.0, 25.0, 25.0, 40.0)
LEADER_FAR_MM = (30.0, 50.0, 50.0, 30.0)
FIRST_TRY_STARTS = 100
FIRST_TRY_REFINED = 12
SOURCE_Z_MM = 100.0
CONDENSER_PREFIX = "ACL"  # Thorlabs' aspheric condensers, a person's first choice for a guide
RELAY_FOCAL_LENGTHS_MM = (25.0, 50.0)  # of the biconvex lens a person puts between two cubes


@dataclass
class FoundDesign:
    """One design of the result.

    Attributes
    ----------
    lenses : tuple of str
        The part in each slot.
    turned : tuple of bool
        True where it stands turned round from how the catalogue has it.
    suppliers : tuple of str
        Of each lens.
    cubes : tuple of str
        The cage cubes' part numbers, in order.
    scene : CollectionScene
        Its ``parts`` say where each lens slot and each cube (named) stands. It is not always the
        order asked for: with ``CollectionScene.any_placing`` the search chooses it.
    gaps_mm : tuple of float
        Along the axis, between vertices and cube faces: guide to lens 1, lens 1 to the
        cubes, the cubes to lens 2, ..., last lens to the detector's active area.
    length_mm : float
        From the source (the guide's end, the objective's back) to the detector's active area.
    score : float
        In a mount: the share of the guide's light on the detector that passes every lens inside
        its clear aperture, with losses, coatings as assumed.
    score_range : (float, float)
        ``score`` with the most and the least that the coatings may lose at an angle.
    whole_glass_score : float
        Through the whole glass: the same share if light may use each lens out to its edge. The
        opened design shows this one.
    ranking : float
        The score less the margins of suppliers who are not the preferred one.
    room_for_error : float
        See the module docstring; NaN behind an objective.
    builds : Builds or None
        Behind an objective: the simulated builds. None for a guide, or if they could not be made.
    rank : int
        Its place in the result, from 1. Designs too close to call share one (``in_order``); 0
        for the person's first try, if it is not among them.
    centre_score, edge_score : float
        Behind an objective: ``score`` for the light from the middle of the scanned field alone
        (within ``collection_phantom.CENTRE_WITHIN`` of its radius), and from its edge (beyond
        ``EDGE_FROM``), each as a share of what the objective collects from there. NaN for a guide.
    into_first_lens : float
        Behind an objective: the share of its light that gets into the first lens, inside its clear
        aperture; NaN for a guide.
    score_error : float
        Behind an objective: the statistical error of ``score``, which is counted on photons. 0 for
        a guide, whose rays are even.
    checked, checked_range, checked_error : float, (float, float), float
        What the bench's own analysis gives for the design, through the whole glass, and its
        sampling error; NaN if not checked. That is ``collection`` behind a guide, and
        ``collection_phantom.bench_figure`` behind an objective, from more and other photons.
    notes : list of str
        Parts whose coating or glass data are guessed, or whose clear aperture is not stated, and
        light outside a stated clear aperture.
    state : OpticalState
        The design itself.
    project_file : str
        Where it has been saved (``save_project``); empty if it has not.
    """

    lenses: tuple[str, ...]
    turned: tuple[bool, ...]
    suppliers: tuple[str, ...]
    cubes: tuple[str, ...]
    gaps_mm: tuple[float, ...]
    length_mm: float
    score: float
    score_range: tuple[float, float]
    ranking: float
    room_for_error: float
    rank: int = 0
    scene: CollectionScene | None = field(default=None, repr=False)
    checked: float = float("nan")
    checked_range: tuple[float, float] = (float("nan"), float("nan"))
    checked_error: float = float("nan")
    notes: list[str] = field(default_factory=list)
    state: OpticalState | None = field(default=None, repr=False)  # pages of numbers
    project_file: str = ""
    whole_glass_score: float = float("nan")
    centre_score: float = float("nan")
    edge_score: float = float("nan")
    into_first_lens: float = float("nan")
    score_error: float = 0.0
    builds: Builds | None = field(default=None, repr=False)

    @property
    def forgives(self) -> float:
        """What equally good designs are ordered by: what nine builds in ten reach, or else the room for
        error."""
        return self.room_for_error if self.builds is None else self.builds.at_least

    @property
    def parts_in_order(self) -> tuple[str, ...]:
        """Every lens and cage cube by its part number, in the order the light meets them."""
        if self.scene is None:
            return self.lenses
        lenses, cubes = iter(self.lenses), iter(self.cubes)
        return tuple(
            next(lenses) if isinstance(part, LensSlot) else next(cubes) for part in self.scene.parts
        )

    @property
    def name(self) -> str:
        """Its lenses, front to back."""
        return " + ".join(
            part + (" (turned round)" if turned else "")
            for part, turned in zip(self.lenses, self.turned, strict=True)
        )

    @property
    def safe_name(self) -> str:
        """Its lenses, with only what a file name may have."""
        name = " + ".join(self.lenses)
        return "".join(each if each.isalnum() or each in "-+ ()" else "_" for each in name)

    def save_project(self, file_path: str | Path) -> Path:
        """Save the design as a RayCrafter project, which opens like any other."""
        assert self.state is not None
        target = Path(file_path).expanduser()
        if not target.suffix:
            target = target.with_name(target.name + project_file.FILE_EXTENSION)
        project_file.save_project(self.state, target)
        self.project_file = str(target)
        return target


@dataclass
class LensCountLight:
    """The best design with one number of lenses: a row of ``lens_counts``.

    Attributes
    ----------
    lenses : int
    searched : bool
        True: every number up to the one asked for is.
    name : str
        The design's parts in order; empty if there is none.
    position : int
        Its place in the result's ``designs``, from 1; 0 if it is not among them.
    delivered : float or None
        The share of the light on the detector, in a mount.
    delivered_error : float
        How far the search is likely to be below the best there is (``SEARCH_ERROR``).
    length_mm : float or None
    different_parts : int
        How many different lenses there are to buy.
    compared : int
        How many designs of this number of lenses went through the last tuning.
    note : str
        Why there is no design.
    """

    lenses: int
    searched: bool
    name: str = ""
    position: int = 0
    delivered: float | None = None
    delivered_error: float = SEARCH_ERROR
    length_mm: float | None = None
    different_parts: int = 0
    compared: int = 0
    note: str = ""
    as_built = True  # of ``lens_counts``: the figure is the one the search ranks by

    @property
    def figure(self) -> float | None:
        """What the numbers of lenses are compared by."""
        return self.delivered

    @property
    def figure_error(self) -> float:
        """Its uncertainty."""
        return self.delivered_error

    @property
    def figure_on_paper(self) -> float | None:
        """The same: nothing here is toleranced."""
        return self.delivered

    def to_plain(self) -> dict:
        """As plain data, for JSON."""
        plain = asdict(self)
        if self.delivered is not None:
            plain["delivered"] = round(self.delivered, 4)
        if self.length_mm is not None:
            plain["length_mm"] = round(self.length_mm, 1)
        return plain


def _light_row(
    design: FoundDesign, position: int, searched: bool, compared: int, note: str = ""
) -> LensCountLight:
    return LensCountLight(
        len(design.lenses),
        searched,
        design.name,
        position,
        design.score,
        length_mm=design.length_mm,
        different_parts=len(set(zip(design.suppliers, design.lenses, strict=True))),
        compared=compared,
        note=note,
    )


def _points(share: float) -> str:
    points = f"{100.0 * share:.0f}"
    return f"{points} point{'' if points == '1' else 's'}"


# By points of light. A coating's unknown loss at an angle is about as large for each number of lenses
LIGHT_RULE = CountRule(
    row=_light_row,
    none=LensCountLight,
    score=lambda design: (0.0, design.ranking),
    length_mm=lambda design: design.length_mm,
    lens_count=lambda design: len(design.lenses),
    as_good=SAME_SHARE,
    worth=WORTH_A_LENS,
    differ=SEARCHES_DIFFER,
    needed=float("inf"),
    good=float("inf"),
    figure=lambda share: f"{100.0 * share:.0f} %",
    gain=_points,
    change=lambda before, now: f"{100.0 * before:.0f} \u2192 {100.0 * now:.0f} %",
    how=("", ""),
)


@dataclass
class CollectionSearchResult:
    """The result of a light collection search.

    Attributes
    ----------
    scene : CollectionScene
    ceiling : float
        The most that any lenses could deliver (``collection_scene.ceiling``).
    designs : list of FoundDesign
        About ten, best group first, within a group by room for error.
    first_try : FoundDesign or None
        What a person would try first, for comparison; None if the scene's lenses do not
        include it. It is one of ``designs`` if the search lists the same lenses.
    first_try_text : str
        What that first try is.
    complete : bool
        True if every pair of lenses was considered: its gaps searched, its upper bound below the
        ten best, or, with no cube between two lenses, passed over after a look at a few gaps
        (``SearchOutcome.looked_up`` of them), which is no bound: one may still belong to the ten
        best. False for more lenses, and for a search that was stopped.
    untried_at_most : float
        The highest upper bound among the pairs that were neither searched nor looked at, as a share
        of the light, with the suppliers' margins taken off; 0 if there is none. NaN for more lenses.
    statement : str
        What was searched and what was not, in plain words.
    notes : list of str
        What else to know: the clearance, lenses left out, guessed data.
    outcome : SearchOutcome
        The counts of the search.
    by_lens_count : list of LensCountLight
        The best design with each number of lenses, from two to as many as were asked for.
    lens_count_advice : str
        How many of them are worth it; empty if there is nothing to compare.
    by_first_lens_size : list of FirstLensSize
        Behind an objective: the best design with each size of first lens; empty for a guide.
    first_lens_advice : str
        Which size is worth it; empty if there is nothing to compare.
    """

    scene: CollectionScene
    ceiling: float
    designs: list[FoundDesign]
    first_try: FoundDesign | None
    first_try_text: str
    complete: bool
    untried_at_most: float
    statement: str
    notes: list[str]
    outcome: SearchOutcome
    by_lens_count: list[LensCountLight] = field(default_factory=list)
    lens_count_advice: str = ""
    by_first_lens_size: list[FirstLensSize] = field(default_factory=list)
    first_lens_advice: str = ""

    @property
    def first_try_is_listed(self) -> bool:
        """True if the person's first try is one of ``designs``."""
        return any(design is self.first_try for design in self.designs)


def finish(
    outcome: SearchOutcome,
    progress: Callable[[float, str], None] | None = None,
    check: bool = True,
    threads: int = 1,
) -> CollectionSearchResult:
    """Refine, check and order a search's leaders (see the module docstring).

    Parameters
    ----------
    outcome : SearchOutcome
    progress : callable, optional
    check : bool
        False to leave out ``collection``'s check of each design (a second or so each).
    threads : int
        How many threads trace at the same time.
    """
    progress = progress or (lambda fraction, text: None)
    progress(0.0, "Tuning the gaps of the best designs")
    designs: list[FoundDesign] = []
    tried, first_try_text = None, ""
    for choice, prepared in enumerate(outcome.prepared):
        mine = [each for each in outcome.leaders if each.choice == choice]
        with Workers(prepared, threads) as workers:
            if mine:
                designs += _tuned(workers, mine)
            for of_size in outcome.by_size.values():
                # Apart from the leaders, of which only the best go through the whole tuning
                mine = [each for each in of_size.values() if each.choice == choice]
                if mine:
                    designs = _each_once([*designs, *_tuned(workers, mine)])
            if choice == 0 and not is_into_guide(prepared):
                tried, first_try_text = first_try(workers)
    designs, tried = _first_try_once([*designs, *_tuned_fewer(outcome, threads)], tried)
    judged = sorted(designs, key=lambda design: -design.ranking)
    designs = with_each_size(_with_each_count(judged), judged)
    is_listed = any(design is tried for design in designs)
    everyone = designs + ([] if tried is None or is_listed else [tried])
    notes = search_notes(outcome, everyone)  # before what concerns one design only is added
    if tried is not None and is_listed:
        tried.notes.append("A person would try these lenses first")
    for number, design in enumerate(everyone):
        if check:
            progress(0.2 + 0.8 * number / len(everyone), "Checking the designs in full")
            _check(design)
            build(design, outcome.scene, threads)
    designs = in_order(designs)
    lenses = len(outcome.scene.slots)
    counts = range(0) if outcome.scene.images_back else range(2, lenses + 1)
    rows = quality_by_lens_count(
        judged, [], counts, listed=designs, counts=counts, ended=outcome.stopped, rule=LIGHT_RULE
    )
    known = sum(row.figure is not None for row in rows)
    sizes = size_rows(outcome, designs)
    return CollectionSearchResult(
        scene=outcome.scene,
        ceiling=outcome.ceiling,
        designs=designs,
        first_try=tried,
        first_try_text=first_try_text,
        complete=outcome.complete and bool(designs),
        untried_at_most=outcome.highest_bound_left,
        statement=statement(outcome, designs),
        notes=notes,
        outcome=outcome,
        by_lens_count=rows,
        lens_count_advice=(
            lens_count_advice(rows, LIGHT_RULE, MOST_LENS_SLOTS) if known > 1 else ""
        ),
        by_first_lens_size=sizes,
        first_lens_advice=size_advice(sizes, outcome.stopped),
    )


def _tuned(workers: Workers, found: Sequence[Candidate]) -> list[FoundDesign]:
    """These designs of the search, all of one placing, tuned and scored: two lenses also from other
    starts, of which every arrangement goes on; the tuning keeps the best."""
    chosen = np.array([each.chosen for each in found])
    gaps = [np.array([each.gaps for each in found])]
    if workers.prepared.slot_count == 2 and not workers.prepared.scene.images_back:
        pieces = workers.split(np.arange(len(found)))
        for seed, reach_mm in enumerate((LEADER_NEAR_MM, LEADER_FAR_MM)):
            again = [(chosen[each], seed + 1, reach_mm) for each in pieces]
            gaps.append(np.concatenate(workers.run(_leaders_task, again)))
    return tuned_and_scored(workers, np.concatenate([chosen] * len(gaps)), np.concatenate(gaps))


def _each_once(designs: list[FoundDesign]) -> list[FoundDesign]:
    """Each group of lenses in each placing once, with the better of its gaps."""
    best: dict[tuple, FoundDesign] = {}
    for design in designs:
        key = design.scene, design.lenses, design.turned
        if key not in best or design.ranking > best[key].ranking:
            best[key] = design
    return list(best.values())


def _first_try_once(
    designs: list[FoundDesign], tried: FoundDesign | None
) -> tuple[list[FoundDesign], FoundDesign | None]:
    """The designs and the person's first try, which are one and the same where the search has found the
    same lenses in the same order: the better of the two arrangements, so that they are not listed
    twice with two figures. One that is longer than asked for stays a design of its own."""
    if tried is None or tried.scene is None:
        return designs, tried
    longest_mm = tried.scene.longest_mm
    if longest_mm is not None and tried.length_mm > longest_mm + 1e-6:
        return designs, tried
    for place, design in enumerate(designs):
        if (design.scene, design.lenses, design.turned) != (
            tried.scene,
            tried.lenses,
            tried.turned,
        ):
            continue
        better = max(design, tried, key=lambda each: each.ranking)
        return [*designs[:place], better, *designs[place + 1 :]], better
    return designs, tried


def _tuned_fewer(outcome: SearchOutcome, threads: int) -> list[FoundDesign]:
    """The best designs with fewer lenses than were asked for, tuned and scored as the others."""
    placed: dict[int, tuple[Prepared, list[Candidate]]] = {}
    for found in [*outcome.fewer.values(), *outcome.fewer_by_size.values()]:
        for prepared, candidate in found:
            mine = placed.setdefault(id(prepared), (prepared, []))[1]
            if all(candidate.chosen != each.chosen for each in mine):
                mine.append(candidate)
    designs: list[FoundDesign] = []
    for prepared, mine in placed.values():
        with Workers(prepared, threads) as workers:
            chosen = np.array([each.chosen for each in mine])
            designs += tuned_and_scored(workers, chosen, np.array([each.gaps for each in mine]))
    return designs


def _with_each_count(judged: list[FoundDesign]) -> list[FoundDesign]:
    """The ``DESIGNS_WANTED`` best, but with the best of each number of lenses among them: it takes
    the place of the last one whose number of lenses is there more than once."""
    kept = judged[:DESIGNS_WANTED]
    for design in judged[DESIGNS_WANTED:]:
        counts = [len(each.lenses) for each in kept]
        if len(design.lenses) in counts:
            continue
        spare = [place for place, count in enumerate(counts) if counts.count(count) > 1]
        if spare:
            kept[spare[-1]] = design
    return kept


def _leaders_task(
    prepared: Prepared, chosen: np.ndarray, seed: int, reach_mm: tuple[float, float, float, float]
) -> np.ndarray:
    """The best gaps found for these pairs from ``LEADER_STARTS`` random starts."""
    colours = len(prepared.scene.wavelengths_nm)
    rays = source_rays(prepared.scene.source, colours, FIRST_TUNING_RAYS, TUNING_SEED)
    starts = pair_starts(prepared, chosen, LEADER_STARTS, seed, reach_mm)
    return evaluate(prepared, chosen, starts, LEADER_REFINED, rays)[1]


def _tuning_task(
    prepared: Prepared, chosen: np.ndarray, gaps: np.ndarray, rays: Rays, settings: dict
) -> tuple[np.ndarray, np.ndarray]:
    """One stage of the last tuning (``TUNING``): (scores, gaps)."""
    if prepared.scene.images_back:
        return tuned_at_image(prepared, chosen, gaps, rays, **settings)[:2]
    least = least_gaps(prepared, chosen)
    score, gaps, _trials = refine(
        prepared.lenses, prepared.path, rays, chosen, gaps, least, most_gaps(prepared, least),
        gap_moves(prepared.slot_count), longest_sum_mm=prepared.longest_gap_sum_mm(chosen),
        variant=ASSUMED, **settings,
    )  # fmt: skip
    return score, gaps


def _scoring_rays(scene: CollectionScene) -> Rays:
    """The rays of the figure that is given for a design, which the search did not use."""
    if isinstance(scene.source, PhantomSource):
        return figure_rays(scene.source)
    return source_rays(scene.source, len(scene.wavelengths_nm), SCORING_RAYS, SCORING_SEED)


def _shares_by_place(
    prepared: Prepared, chosen: np.ndarray, gaps: np.ndarray
) -> dict[str, np.ndarray]:
    """Each design's score for the light from the ``CENTRE`` and from the ``EDGE`` of the scanned
    field alone; empty for a guide."""
    source = prepared.scene.source
    if not isinstance(source, PhantomSource):
        return {}
    return {
        place: scores(
            prepared.lenses, prepared.path, figure_rays(source, place), chosen, gaps, ASSUMED
        )
        for place in (CENTRE, EDGE)
    }


def tuned_and_scored(workers: Workers, chosen: np.ndarray, gaps: np.ndarray) -> list[FoundDesign]:
    """The best ``TUNED_FULLY`` of these designs, their gaps tuned on many rays, and scored (not
    yet checked). A design that comes twice, with other gaps, is kept once with the better."""
    prepared = workers.prepared
    scene = prepared.scene
    colours = len(scene.wavelengths_nm)
    for stage, settings in enumerate(TUNING):
        tuning_rays = source_rays(
            scene.source, colours, TUNING_RAYS if stage else FIRST_TUNING_RAYS, TUNING_SEED
        )
        pieces = [
            (chosen[each], gaps[each], tuning_rays, settings)
            for each in workers.split(np.arange(len(chosen)))
        ]
        tuned = workers.run(_tuning_task, pieces)
        score, gaps = (np.concatenate(each) for each in zip(*tuned))
        if stage == 0:  # each design once, with its better gaps; then the best of them
            order = np.argsort(-(score - prepared.penalty[chosen].sum(axis=1)), kind="stable")
            _lenses, first_of_each = np.unique(chosen[order], axis=0, return_index=True)
            best = order[np.sort(first_of_each)[:TUNED_FULLY]]
            chosen, gaps = chosen[best], gaps[best]
    return scored_designs(prepared, chosen, gaps)


def scored_designs(prepared: Prepared, chosen: np.ndarray, gaps: np.ndarray) -> list[FoundDesign]:
    """These designs scored as they are: rows of ``prepared`` (designs, slots) and gaps (designs,
    2 x slots)."""
    scene = prepared.scene
    rays = _scoring_rays(scene)
    places = _shares_by_place(prepared, chosen, gaps)
    by_variant = [
        scores(prepared.lenses, prepared.path, rays, chosen, gaps, variant)
        for variant in (ASSUMED, LEAST, MOST)
    ]
    narrowed = prepared.lenses._replace(
        semi_diameter_mm=ROOM_LENS_SHARE * prepared.lenses.semi_diameter_mm
    )
    detector = prepared.path.detector.copy()
    detector[:2] *= ROOM_DETECTOR_SHARE
    whole_glass = scores(prepared.whole_glass, prepared.path, rays, chosen, gaps, ASSUMED)
    room = (
        np.full(len(chosen), np.nan)  # its builds are simulated instead
        if scene.from_objective
        else scores(
            narrowed, prepared.path._replace(detector=detector), rays, chosen, gaps, ASSUMED
        )
    )
    into_first = share_into_first(prepared, chosen, gaps, rays) if places else None
    lengths = prepared.length_of(chosen, gaps)
    cubes = tuple(part.part for part in scene.parts if isinstance(part, CageCube))
    designs = []
    for number, lenses in enumerate(chosen):
        rows = [prepared.rows[row] for row in lenses]
        catalog = load_catalog()
        notes = [
            f"{row.part_number}: no longer sold"  # only a lens the user keeps can be one
            for row in rows
            if catalog[row.part_number].discontinued
        ]
        notes += [f"{row.part_number}: {row.coating_note}" for row in rows if row.coating_note]
        notes += [
            f"{row.part_number}: {row.clear_aperture_note}"
            for row in rows
            if row.clear_aperture_note
        ]
        notes += [
            f"{row.part_number}: no absorption data for {', '.join(row.glasses_without_absorption)}; taken as clear"
            for row in rows
            if row.glasses_without_absorption
        ]
        score = float(by_variant[0][number])
        designs.append(
            FoundDesign(
                lenses=tuple(row.part_number for row in rows),
                turned=tuple(row.turned for row in rows),
                suppliers=tuple(row.vendor for row in rows),
                cubes=cubes,
                gaps_mm=tuple(float(gap) for gap in gaps[number]),
                length_mm=float(lengths[number]),
                score=score,
                score_range=(float(by_variant[2][number]), float(by_variant[1][number])),
                ranking=score - float(prepared.penalty[lenses].sum()),
                room_for_error=float(room[number]),
                notes=list(dict.fromkeys(notes)),
                state=design_state(prepared, lenses, gaps[number]),
                whole_glass_score=float(whole_glass[number]),
                scene=scene,
                centre_score=float(places[CENTRE][number]) if places else float("nan"),
                edge_score=float(places[EDGE][number]) if places else float("nan"),
                into_first_lens=float("nan") if into_first is None else float(into_first[number]),
                score_error=share_error(score, rays) if places else 0.0,
            )
        )
    return designs


def design_state(prepared: Prepared, chosen: np.ndarray, gaps: np.ndarray) -> OpticalState:
    """A design of the search as an ordinary RayCrafter design: the guide's end at
    ``SOURCE_Z_MM`` or the user's own bench up to the objective's back, the lenses, the cage cubes
    (live instruments) and the detector."""
    scene = prepared.scene
    catalog = load_catalog()
    if isinstance(scene.source, PhantomSource):
        state = bench_of(scene.source)
        z_mm = start_z_mm(state) + float(gaps[0])
    else:
        state = OpticalState()
        state.elements = []
        state.source_gap_locked = False
        z_mm = SOURCE_Z_MM + float(gaps[0])
    slot = 0
    parts = list(scene.parts)
    for number, part in enumerate(parts):
        if isinstance(part, LensSlot):
            row = prepared.rows[chosen[slot]]
            lens = make_lens(catalog[row.part_number], 0.0)
            if row.turned:
                alone = OpticalState()
                alone.elements = [lens]
                flip_lens(alone, 0)
                turned_round = alone.elements[0]
                assert isinstance(turned_round, PlacedLens)
                lens = turned_round
            lens = copy.deepcopy(lens)
            lens.z = z_mm
            state.elements.append(lens)
            z_mm += float(prepared.length_mm[chosen[slot]])
            if slot < prepared.slot_count - 1:
                z_mm += float(gaps[2 * slot + 1])
            slot += 1
        else:
            assert isinstance(part, CageCube)
            instruments.add_instrument(state, "cage_cube", cube_inputs(part), front_z=z_mm)
            back = state.elements[-1]
            z_mm = back.z + back.thickness
            if isinstance(parts[number + 1], LensSlot):
                z_mm += float(gaps[2 * slot])
            else:
                z_mm += part.gap_after_mm
    state.image_z = z_mm + float(gaps[-1])
    if isinstance(scene.source, GuideSource):
        state.fields = [ObjectPoint(wavelength_nm=each) for each in scene.wavelengths_nm]
        state.selected_field_index = 0
        light_guide.set_light_guide(
            state, scene.source.diameter_mm, scene.source.numerical_aperture
        )
        state.beam_profile = BeamProfile.UNIFORM
        state.source_z = SOURCE_Z_MM
    place_detector(state, scene.detector)
    add_window(state, scene.detector.part)
    return state


def place_detector(state: OpticalState, detector: DetectorChoice) -> None:
    """Put a scene's detector on the bench's image plane."""
    if detector.own is not None:
        state.detector = detector.own
    elif detector.part_number is not None:
        set_detector(state, part_number=detector.part_number)
    elif detector.shape == SQUARE:
        set_detector(
            state, shape="rectangle", width_mm=detector.size_mm, height_mm=detector.size_mm
        )
    else:
        set_detector(
            state,
            shape="round",
            diameter_mm=detector.size_mm,
            acceptance_na=detector.numerical_aperture,
        )


def _check(design: FoundDesign) -> None:
    """Have the bench's own analysis work out the design in full."""
    assert design.state is not None
    if design.scene is not None and design.scene.from_objective:
        share, error, reason = bench_figure(design.state)
        if reason:
            design.notes.append(f"Not checked in full: {reason}")
            return
        design.checked, design.checked_range = share, (share, share)
        design.checked_error = error
        return
    result = compute_collection(design.state)
    if result.unavailable_reason:
        design.notes.append(f"Not checked in full: {result.unavailable_reason}")
        return
    design.notes += [f"The bench warns: {each.text()}" for each in light_outside(design.state)]
    design.checked = float(result.delivered)
    design.checked_range = tuple(float(each) for each in result.delivered_range)  # type: ignore[assignment]
    design.checked_error = float(result.standard_error * result.collected_of_all)


def are_tied(one: FoundDesign, other: FoundDesign) -> bool:
    """True if two designs are too close to say which is better: within ``SAME_SHARE``, or the
    statistical error of their figures where that is more, both with
    the same assumption about the coatings (what a coating loses at an angle is unknown, but it
    is nearly the same for both, so their coating ranges do not count here)."""
    error = math.hypot(one.score_error, other.score_error)
    return abs(one.ranking - other.ranking) <= max(SAME_SHARE, error)


def build(design: FoundDesign, scene: CollectionScene, threads: int = 1) -> None:
    """Simulate the builds of a design behind a phantom's objective; nothing for a guide's light."""
    if not isinstance(scene.source, PhantomSource):
        return
    assert design.state is not None
    path = BuildablePath(design.state, scene.source, scene.detector)
    try:
        design.builds = simulated(path, scene.build_errors, threads=threads)
    except ValueError as reason:  # some part of the user's own cannot have such an error
        design.notes.append(f"Its builds were not simulated ({reason})")


def in_order(designs: list[FoundDesign]) -> list[FoundDesign]:
    """The designs best first, with their ranks: those tied with the best of a group get its
    number, and the count goes on behind them (1, 1, 1, 4). Within a tie they are ordered by
    room for error."""
    left = sorted(designs, key=lambda design: -design.ranking)
    ordered: list[FoundDesign] = []
    while left:
        ties = [each for each in left if are_tied(left[0], each)]
        for each in ties:
            each.rank = len(ordered) + 1
        left = left[len(ties) :]
        ordered += sorted(ties, key=lambda design: -design.forgives)
    return ordered


def first_try(workers: Workers) -> tuple[FoundDesign | None, str]:
    """What a person would try first, and what that is in words.

    The same aspheric condenser before and behind the cubes, steep sides facing each other: the
    better of the two steepest of the widest size the scene allows (Thorlabs' ACL condensers if
    it has them, else its aspheres). With three lenses, the best biconvex lens of
    ``RELAY_FOCAL_LENGTHS_MM`` stands between them, with four two of the same, with five three.
    They stand in the placing that the scene gives. A slot whose lens the user keeps holds that
    lens. The gaps are searched from many starts (fewer of them refined with more than two lenses).
    """
    prepared = workers.prepared
    lenses = prepared.lenses
    front_curve = np.abs(lenses.curvature_per_mm[:, 0])
    back_curve = np.abs(
        lenses.curvature_per_mm[np.arange(len(prepared.rows)), lenses.surface_count - 1]
    )
    is_asphere = (lenses.term_count > 0).any(axis=1) | (lenses.conic != 0.0).any(axis=1)

    def condensers(slot: int, steep_side_behind: bool) -> list[int]:
        rows = prepared.slot_rows[slot]
        if prepared.scene.slots[slot].part_number is not None:
            return list(rows[:2])
        steep_behind = back_curve[rows] > front_curve[rows]
        rows = rows[is_asphere[rows] & (steep_behind == steep_side_behind)]
        named = [row for row in rows if prepared.rows[row].part_number.startswith(CONDENSER_PREFIX)]
        rows = np.array(named) if named else rows
        if not len(rows):
            return []
        widest = max(prepared.rows[row].diameter_mm for row in rows)
        wide = [row for row in rows if prepared.rows[row].diameter_mm > 0.9 * widest]
        return sorted(wide, key=lambda row: prepared.rows[row].focal_length_mm)[:2]

    first, last = condensers(0, True), condensers(prepared.slot_count - 1, False)
    if not first or not last:
        return None, "No first try: the scene's lenses include no aspheric condenser"
    inner = range(1, prepared.slot_count - 1)
    kept = {
        slot: prepared.slot_rows[slot][0]
        for slot in inner
        if prepared.scene.slots[slot].part_number is not None
    }
    groups = []
    for front, back in zip(first, last):
        if prepared.slot_count == 2:
            groups.append([front, back])
            continue
        open_slots = [slot for slot in inner if slot not in kept]
        between = prepared.slot_rows[open_slots[0]] if open_slots else [-1]
        if open_slots:
            widest = max(prepared.rows[row].diameter_mm for row in between)
            between = [
                row
                for row in between
                if not is_asphere[row]
                and lenses.surface_count[row] == 2
                and lenses.curvature_per_mm[row, 0] > 0.0
                and abs(front_curve[row] - back_curve[row]) < 1e-9
                and RELAY_FOCAL_LENGTHS_MM[0]
                <= prepared.rows[row].focal_length_mm
                <= RELAY_FOCAL_LENGTHS_MM[1]
                and prepared.rows[row].diameter_mm > 0.9 * widest
                and prepared.head_on[row] > 0.9
            ]
        groups += [[front, *(kept.get(slot, row) for slot in inner), back] for row in between]
    if not groups:
        return None, "No first try: the scene's lenses include no biconvex lens for the middle"
    chosen = np.array(groups)
    if prepared.slot_count == 2:
        starts = pair_starts(prepared, chosen, FIRST_TRY_STARTS, 0)
    else:
        starts = random_starts(prepared, chosen, FIRST_TRY_STARTS, 0)
    score, gaps, _trials = evaluate(
        prepared, chosen, starts, FIRST_TRY_REFINED if prepared.slot_count == 2 else 4
    )
    designs = tuned_and_scored(workers, chosen, gaps)
    best = max(designs, key=lambda design: design.score)
    text = f"A person's first try: {best.lenses[0]} and {best.lenses[-1]}, steep sides facing each other"
    if len(best.lenses) > 2:
        between_them = " and ".join(best.lenses[1:-1])
        text += f", with {between_them} between them"
    longest_mm = prepared.scene.longest_mm
    if longest_mm is not None and best.length_mm > longest_mm + 1e-6:
        text += f"; at {best.length_mm:.0f} mm it is longer than asked for"
    return best, text


def save_projects(result: CollectionSearchResult, folder: str | Path) -> list[Path]:
    """Save every design and the person's first try as projects in a folder (made if need be),
    named by their place and lenses, and return the files."""
    target = Path(folder)
    target.mkdir(parents=True, exist_ok=True)
    named = [(str(place), design) for place, design in enumerate(result.designs, start=1)]
    if result.first_try is not None and not result.first_try_is_listed:
        named.append(("first try", result.first_try))
    return [
        design.save_project(target / f"{label} {design.safe_name}{project_file.FILE_EXTENSION}")
        for label, design in named
    ]


def design_to_plain(design: FoundDesign) -> dict:
    """A design as plain data, for JSON (without its state)."""

    def number(value: float) -> float | None:
        return None if np.isnan(value) else round(float(value), 4)

    return {
        "rank": design.rank,
        "parts": [
            {"vendor": vendor, "part_number": part, "reversed": turned}
            for vendor, part, turned in zip(design.suppliers, design.lenses, design.turned)
        ],
        "cubes": list(design.cubes),
        "parts_in_order": list(design.parts_in_order),
        "gaps_mm": [round(gap, 2) for gap in design.gaps_mm],
        "length_mm": round(design.length_mm, 1),
        "delivered_in_mount": number(design.score),
        "delivered_in_mount_range": [number(each) for each in design.score_range],
        "delivered_through_whole_glass": number(design.whole_glass_score),
        "ranking": number(design.ranking),
        **(
            {"room_for_error": number(design.room_for_error)}
            if design.builds is None
            else {
                "nine_builds_in_ten_reach": number(design.builds.at_least),
                "nine_in_ten_with_detector_set": number(design.builds.adjusted_at_least),
            }
        ),
        **(
            {
                "delivered_in_mount_error": number(design.score_error),
                "delivered_from_field_centre": number(design.centre_score),
                "delivered_from_field_edge": number(design.edge_score),
                "into_first_lens": number(design.into_first_lens),
            }
            if not np.isnan(design.centre_score)
            else {}
        ),
        "checked_by_collection": number(design.checked),
        "checked_range": [number(each) for each in design.checked_range],
        "checked_error": number(design.checked_error),
        "notes": design.notes,
        "project_file": design.project_file,
    }


def result_to_plain(result: CollectionSearchResult) -> dict:
    """A result as plain data, for JSON."""
    outcome = result.outcome
    first = None if result.first_try is None else design_to_plain(result.first_try)
    return {
        "ceiling": round(result.ceiling, 4),
        "statement": result.statement,
        "complete": result.complete,
        "complete_explained": (
            "every pair of two lenses had its gaps searched, or is ruled out by an upper bound, or is "
            "one of those looked_up: these were passed over as they were far behind at a few gaps, a "
            "rule of thumb and no bound, so one of them may still be better"
        ),
        "untried_at_most": (
            None if np.isnan(result.untried_at_most) else round(min(result.untried_at_most, 1.0), 4)
        ),
        "designs": [design_to_plain(design) for design in result.designs],
        "by_lens_count": [row.to_plain() for row in result.by_lens_count],
        "lens_count_advice": result.lens_count_advice,
        **(
            {
                "by_first_lens_size": [row.to_plain() for row in result.by_first_lens_size],
                "first_lens_advice": result.first_lens_advice,
            }
            if result.by_first_lens_size
            else {}
        ),
        "first_try": first,
        "first_try_text": result.first_try_text,
        "notes": result.notes,
        "stopped": outcome.stopped,
        "combinations": outcome.combinations,
        "tried": outcome.tried,
        "looked_up": outcome.looked_up,
        "best_of_each_order": placing_lines(outcome),
        "designs_traced": outcome.trials,
        "seconds": round(outcome.seconds, 1),
        "gaps_explained": (
            "gaps_mm run along the axis between lens vertices and cube faces: "
            f"{result.scene.source_name} to lens 1, "
            "lens 1 to the cubes, the cubes to lens 2, ..., last lens to the detector's active area"
        ),
        **(
            {
                "builds_explained": (
                    f"{BUILDS} builds of each design are simulated, each part off its place by up to: "
                    f"{errors_in_words(result.scene.build_errors, 'detector')}. "
                    "nine_builds_in_ten_reach: the share delivered in a mount, as placed; "
                    "nine_in_ten_with_detector_set: once the detector is slid along x, y and z for "
                    "most light"
                )
            }
            if result.scene.from_objective
            else {"room_for_error_explained": _room_words()}
        ),
    }


def _room_words() -> str:
    return (
        f"the share delivered in a mount at the same gaps if each lens passes light over only "
        f"{100 * ROOM_LENS_SHARE:.0f} % of its clear aperture and the detector is "
        f"{100 * ROOM_DETECTOR_SHARE:.0f} % of its size"
    )
