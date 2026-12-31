"""What the search for a better lens returns (#593): each lens of the list (``LensAlternative``),
the whole result with its notes (``LensSwapResult``), and the best so far while it runs
(``BestSoFar``). ``lens_swap`` makes them. It has no Qt code.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from raycrafter.core.design_check import DesignCheck
from raycrafter.core.gap_search import GapChange
from raycrafter.core.lens_shapes import OTHER_KIND
from raycrafter.core.lens_swap_builds import SAME_STREHL, SwapBuilds
from raycrafter.core.lens_swap_limits import NOT_COUNTED, PARALLEL_LIGHT_SENTENCE
from raycrafter.core.lens_swap_request import LensSwapRequest
from raycrafter.core.search_limits import (
    SpaceAndPulse,
    limit_sentences,
    limits_not_kept,
    nothing_found_sentences,
)

SAME_RANK_PERCENT = 2.0  # designs whose light differs by no more share a rank in the list
SHOWN_OFF_PERCENT = 0.1  # a magnification further off than this gets a note
NEAR_END = 0.1  # the best lens this near an end of the range of focal lengths: a wider one is named
BY_BUILDS = (
    "In order of the middle one of many simulated builds of each, with the tolerances of your design: near "
    "the diffraction limit the smallest spot is often not the best once it is built"
)
ON_PAPER = (
    "All figures are for lenses made and mounted perfectly; real ones do worse, and may come in "
    "another order: run the tolerance analysis on the design you choose"
)
NOT_BUILT = "Its builds could not be simulated, so it is listed after the others ({})"
BUILDS_STOPPED = (
    "It was stopped while the builds were simulated: the list goes by the designs on paper"
)
NOTHING_WITHIN_THE_LIMITS = (
    "No lens was found that keeps the limits asked for and loses no light that gets through now"
)
NARROW_RANGE = 1.5  # high over low, below which it is not


@dataclass(frozen=True)
class BestSoFar:
    """The best design found so far, while a search runs."""

    name: str
    part_number: str
    supplier: str
    turned_round: bool
    is_present_lens: bool
    quality: float
    quality_unit: str
    magnification: float  # NaN if there is none
    length_mm: float
    flipped: bool  # as LensAlternative's, and the gaps too: enough to put it on a bench
    changes: tuple[GapChange, ...]


@dataclass(frozen=True)
class LensAlternative:
    """One lens in the place of the present one, with its gaps.

    Attributes
    ----------
    rank : int
        Its place in the list, from 1; designs that are as good (``SAME_RANK_PERCENT``) share one.
    is_present_lens : bool
        True for the lens that is there now, as it is or turned round.
    turned_round : bool
        For the present lens, whether it is turned from how it stands now; for another lens,
        whether it is turned from how the catalogue has it.
    flipped : bool
        ``PlacedLens.flipped`` on the bench.
    part_number, supplier, kind, coating : str
        Of the part; the kind is the catalogue's category. Empty where the present lens is
        not in the catalogue.
    focal_length_mm, diameter_mm : float
        The focal length is the supplier's; the diameter that of the glass.
    transmission : float
        The least share of the light, over the design's wavelengths, that its glass and
        coatings pass on the axis; NaN if it is not known.
    coating_unknown, absorption_unknown : bool
        True where that rests on a guess: the coating has no known range (it is taken as uncoated),
        or a glass no absorption data (it is taken as clear).
    discontinued : bool
        True if it is no longer sold.
    same_shape : tuple of str
        Other parts that would trace alike and suit the wavelengths: "part number (coating)".
    changes : tuple of GapChange
        The gaps that were set, with their lengths on the bench now.
    check : DesignCheck
        The full check of the design with this lens.
    gdd_fs2 : float
        How much the whole design stretches a short pulse (group delay dispersion), at
        ``LensSwapResult.gdd_wavelength_nm``; NaN if it is not known.
    searched_fully : bool
        False if only the short searches were done: it was stopped, or the full search had gained
        next to nothing for the lenses in front of it.
    notes : tuple of str
        What to know about this design, e.g. a magnification that is not the one asked for, or
        each limit that the present lens does not keep.
    space_and_pulse : SpaceAndPulse
        What the whole design leaves free (before its first element, between each two and behind
        the last) and does to a short pulse, as in the other searches.
    keeps_limits : bool
        False only for the present lens as it stands, which is listed in any case, last then.
    builds : SwapBuilds or None
        Its simulated builds, where the list is in their order.
    """

    rank: int
    is_present_lens: bool
    turned_round: bool
    flipped: bool
    part_number: str
    supplier: str
    kind: str
    coating: str
    focal_length_mm: float
    diameter_mm: float
    transmission: float
    coating_unknown: bool
    absorption_unknown: bool
    discontinued: bool
    same_shape: tuple[str, ...]
    changes: tuple[GapChange, ...]
    check: DesignCheck
    gdd_fs2: float
    searched_fully: bool
    notes: tuple[str, ...]
    space_and_pulse: SpaceAndPulse
    keeps_limits: bool = True
    builds: SwapBuilds | None = None

    @property
    def name(self) -> str:
        """The part and which way round it is, e.g. "AC254-100-A, turned round"."""
        return name_of(self.part_number, self.turned_round)


@dataclass(frozen=True)
class LensSwapResult:
    """The result of ``find_better_lenses``.

    Attributes
    ----------
    request : LensSwapRequest
        What was asked, with what was left open filled in.
    design : str
        The ``design_fingerprint`` of the bench it was worked out for.
    before : DesignCheck
        The full check of the bench as it is.
    designs : tuple of LensAlternative
        Best first. The present lens, as it stands, is always among them, with its gaps set again;
        turned round too if that alone makes it better.
    shapes_in_catalogue, shapes_searched : int
        How many different lens shapes there are, and how many were tried on the bench.
    candidates, candidates_searched : int
        Lenses left after the sifting, each way round counted, and how many were tried.
    left_out : dict of str to int
        How many shapes were left out, by reason.
    coatings_unknown : int
        How many of the shapes that were left in have a coating whose range is not known.
    stopped : bool
        True if it was stopped before it was done.
    trials : int
        How many designs were traced.
    scanner_not_imaged : bool
        As in ``gap_search.GapsOptimisation``.
    as_good_not_listed : int
        How many more lenses that were searched would share the first rank.
    element_id : str
        The ``element_id`` of the lens that was to be swapped.
    gdd_fs2 : float
        The bench's as it is, as ``LensAlternative.gdd_fs2``, and
    gdd_wavelength_nm : float
        where it is taken: ``pulse_wavelength_nm`` of the request, the middle one of the design's
        wavelengths unless another was asked for. It is taken along the field nearest the axis.
    gdd_not_counted : str
        Names the objectives and ideal lenses, but for the lens swapped, whose own is not in it; or "".
    present_is_ideal : bool
        True if the lens to be swapped is an ideal one, whose GDD is not known either.
    limits_in_the_way : tuple of str
        With no design within the limits: which of them no lens can keep, and what would help.
    """

    request: LensSwapRequest
    design: str
    before: DesignCheck
    designs: tuple[LensAlternative, ...]
    shapes_in_catalogue: int
    shapes_searched: int
    candidates: int
    candidates_searched: int
    left_out: dict[str, int]
    coatings_unknown: int
    stopped: bool
    trials: int
    scanner_not_imaged: bool
    as_good_not_listed: int
    element_id: str
    gdd_fs2: float
    gdd_wavelength_nm: float
    gdd_not_counted: str
    present_is_ideal: bool
    limits_in_the_way: tuple[str, ...] = ()
    light_note: str = ""  # on a tissue phantom's rays (``emitter_points.held_cone_note``)
    builds_stopped: bool = False  # stopped once the lenses were searched; ``stopped`` is True too

    @property
    def is_by_builds(self) -> bool:
        """True if the designs are in the order of their simulated builds, not of their spots."""
        return any(design.builds is not None for design in self.designs)

    @property
    def wider_focal_lengths_mm(self) -> tuple[float, float] | None:
        """A wider range of focal lengths to try, if the best lens is within ``NEAR_END`` of an end
        of the one that was looked at; None if it is not. (Not for a range so narrow that every
        lens is: without a magnification to reach, another focal length is another design.)"""
        best, looked_at = self.designs[0], self.request.focal_lengths_mm
        if best.is_present_lens or looked_at is None:
            return None
        low, high = looked_at
        if low <= 0.0 or high < NARROW_RANGE * low:
            return None
        focal_length_mm = abs(best.focal_length_mm)
        near_low = focal_length_mm <= low * (1.0 + NEAR_END)
        near_high = focal_length_mm >= high * (1.0 - NEAR_END)
        if not (near_low or near_high):
            return None
        return (low / 2.0 if near_low else low, high * 2.0 if near_high else high)

    @property
    def present(self) -> LensAlternative:
        """The present lens as it stands, with its gaps set again."""
        return next(each for each in self.designs if each.is_present_lens and not each.turned_round)

    @property
    def better(self) -> tuple[LensAlternative, ...]:
        """The designs in a better place than the present lens with its gaps set again."""
        return tuple(each for each in self.designs if each.rank < self.present.rank)

    def notes(self) -> list[str]:
        """What the user should know about the result, in sentences."""
        notes = []
        request, best, present = self.request, self.designs[0], self.present
        if self.builds_stopped:
            notes.append(BUILDS_STOPPED)
        elif self.stopped:
            notes.append(
                "It was stopped before it was done: these are the best so far, from "
                f"{self.candidates_searched} of {self.candidates} lenses"
            )
        notes.append(BY_BUILDS if self.is_by_builds else ON_PAPER)
        if not present.searched_fully:
            notes.append("It was stopped before the present lens had its gaps set again")
        elif not present.keeps_limits:
            if not self.better and not self.stopped:
                notes += nothing_found_sentences(
                    NOTHING_WITHIN_THE_LIMITS, list(self.limits_in_the_way), request
                )
            notes.append(
                "The present lens is listed last, to compare with. " + " ".join(present.notes[-1:])
            )
        elif not self.better:
            notes.append("No better lens was found than the present one with its gaps set again")
        elif best.is_present_lens:
            notes.append("The present lens is the best, turned round")
        notes += limit_sentences(request)
        if self.light_note:
            notes.append(self.light_note)
        if self.gdd_not_counted:
            alone = "" if request.gdd_limit_fs2 is None else ": the limit is for the rest alone"
            notes.append(self.gdd_not_counted + alone)
        if self.present_is_ideal:
            notes.append(
                "The present lens is ideal: how much a real one stretches pulses is not known"
            )
        if request.free_space_mm is not None and not request.free_space_gaps:
            notes.append(PARALLEL_LIGHT_SENTENCE)
        first, more = sum(each.rank == 1 for each in self.designs), self.as_good_not_listed
        if first > 1 or more:
            share = "design has" if first == 1 else "designs share"
            notes.append(
                f"{first} {share} the first rank"
                + (f", and at least {more} more lenses, not listed, are as good" if more else "")
                + (
                    f": the Strehl ratios of their builds differ by no more than {SAME_STREHL:g}"
                    if self.is_by_builds
                    else f": they differ by no more than {SAME_RANK_PERCENT:g} %"
                )
                + ", so choose by price, size "
                "or what is in stock"
            )
        notes += [
            f"Target not met by the best: {target.describe()}" for target in best.check.missed
        ]
        if request.magnification is not None:
            off = [
                each.check.magnification
                for each in self.designs
                if magnification_notes(request, each.check)
            ]
            held = (
                f"The magnification is held at {request.magnification:g}x where the gaps allow it"
            )
            if off:
                most = max(_off_percent(request.magnification, each) for each in off)
                held += (
                    f"; {len(off)} of the designs listed do not have it exactly (by up to "
                    f"{most:.2g} %), and say so"
                )
            notes.append(held)
        wider = self.wider_focal_lengths_mm
        if wider is not None:
            notes.append(
                f"The best lens, f = {best.focal_length_mm:.4g} mm, is near the end of the range of "
                f"focal lengths that was looked at: {wider[0]:.4g} to {wider[1]:.4g} mm may have "
                "better ones"
            )
        gained = present.check.quality < self.before.quality * (1.0 - SAME_RANK_PERCENT / 100.0)
        if gained and self.before.task.met:
            notes.append(
                f"Setting the gaps again with the present lens gives {quality_text(present.check)}, "
                f"from {quality_text(self.before)} now"
            )
        if request.magnification is None and request.task in ("expand", "relay"):
            notes.append(
                "The magnification was left free, as none was given and the design is not adjusted"
            )
        notes.append(self._what_was_searched())
        if self.coatings_unknown:
            notes.append(
                f"The coating's range is not known for {self.coatings_unknown} of these: they are "
                "marked, and taken as uncoated"
            )
        if self.scanner_not_imaged:
            notes.append(
                "Where the scanned beams cross behind the lenses was not looked at, and may move"
            )
        return notes

    def in_words(self, design: LensAlternative) -> str:
        """What one design of the list gains over the present lens with its gaps set again, and what
        it costs in length, light and pulse stretching."""
        present, check = self.present, design.check
        said = [quality_text(check)]
        if design.builds is not None:
            said[0] = (
                f"Strehl ratio {design.builds.middle:.2f} in the middle simulated build "
                f"({design.builds.designed:.2f} with perfect alignment), " + said[0]
            )
        if design is not present:
            change = _change_percent(check.quality, present.check.quality)
            if math.isfinite(change):
                than = f"the present lens ({quality_text(present.check)})"
                size = f"{abs(change):.0f} % {'less' if change < 0.0 else 'more'} than {than}"
                said[0] += ", " + (size if abs(change) >= 0.5 else f"the same as {than}")
            longer_mm = check.length_mm - present.check.length_mm
            if abs(longer_mm) < 0.05:
                said.append("as long")
            else:
                said.append(f"{abs(longer_mm):.1f} mm {'longer' if longer_mm > 0.0 else 'shorter'}")
        if not check.task.met:
            said.append(f"does not do the task ({check.task.describe()})")
        if math.isfinite(design.transmission):
            guess = design.coating_unknown or design.absorption_unknown
            light = f"the lens passes {100.0 * design.transmission:.1f} % of the light"
            light += " if uncoated" if design.coating_unknown else ""
            light += " (a guess)" if guess and not design.coating_unknown else ""
            if design is not present and math.isfinite(present.transmission):
                light += f" (present lens {100.0 * present.transmission:.1f} %)"
            said.append(light)
        if math.isfinite(design.gdd_fs2):
            pulse = f"stretches pulses by {design.gdd_fs2:,.0f} fs²"
            if self.present_is_ideal:
                pulse += " (present lens: ideal, so not known)" if design is not present else ""
            elif design is not present and math.isfinite(present.gdd_fs2):
                pulse += f" (present lens {present.gdd_fs2:,.0f})"
            pulse += f" at {self.gdd_wavelength_nm:g} nm"
            if NOT_COUNTED in design.space_and_pulse.gdd_note:
                pulse += f" ({design.space_and_pulse.gdd_note})"
            said.append(pulse)
        space = design.space_and_pulse
        if space.pulse_fs is not None and space.pulse_behind_fs is not None:
            said.append(
                f"a pulse of {space.pulse_fs:g} fs leaves {space.pulse_behind_fs:.0f} fs long"
            )
        if self.request.free_space_mm is not None and self.request.free_space_gaps:
            free_mm = self.request.free_at_place_mm(space)
            said.append(f"{max(free_mm, 0.0):.1f} mm free {self.request.free_space_words}")
        if not design.keeps_limits:
            broken = limits_not_kept(space, self.request)
            said.append(f"does not keep the limits asked for ({', and '.join(broken)})")
        if design.discontinued:
            said.append("no longer sold")
        return "; ".join(said)

    def table(self) -> str:
        """The designs, a line each, for printing."""
        unit = self.before.quality_unit
        lines = [
            f"{'rank':<6}{unit:>9}{'magn.':>8}{'long mm':>9}{'light %':>9}{'GDD fs²':>9}  lens"
        ]
        for design in self.designs:
            check, light, gdd = design.check, 100.0 * design.transmission, design.gdd_fs2
            lens = f"{design.name} ({design.supplier})" if design.supplier else design.name
            marks = ", present lens" if design.is_present_lens else ""
            marks += ", no longer sold" if design.discontinued else ""
            marks += "" if design.keeps_limits else ", over the limits"
            lines.append(
                f"{design.rank:<6}{check.quality:>9.4g}"
                + (
                    f"{check.magnification:>8.3f}"
                    if math.isfinite(check.magnification)
                    else " " * 8
                )
                + f"{check.length_mm:>9.1f}"
                + (f"{light:>9.1f}" if math.isfinite(light) else f"{'?':>9}")
                + (f"{gdd:>9.0f}" if math.isfinite(gdd) else f"{'?':>9}")
                + f"  {lens}{marks}"
            )
        if self.gdd_not_counted:
            lines.append(f"GDD: {self.gdd_not_counted}")
        return "\n".join(lines)

    def _what_was_searched(self) -> str:
        """How many shapes were tried, and why the others were not."""
        shares = sorted(self.left_out.items(), key=lambda each: -each[1])
        low_high = self.request.focal_lengths_mm
        reasons = []
        for reason, count in shares:
            if low_high is not None and reason.startswith("focal length"):
                reason = f"focal length outside {low_high[0]:.4g} to {low_high[1]:.4g} mm"
            elif reason == OTHER_KIND and not self.request.same_kind:
                reason = "of a kind not looked at (such as cylinders and camera lenses)"
            reasons.append(f"{count} {reason}")
        text = f"Tried {self.shapes_searched} of {self.shapes_in_catalogue} lens shapes"
        return text + (f"; left out: {'; '.join(reasons)}" if reasons else "")


def name_of(part_number: str, turned_round: bool) -> str:
    """A lens and which way round it is, e.g. "AC254-100-A, turned round"."""
    return part_number + (", turned round" if turned_round else "")


def magnification_notes(request: LensSwapRequest, check: DesignCheck) -> tuple[str, ...]:
    """What to say of a design whose magnification is not the one asked for."""
    wanted = request.magnification
    if wanted is None or not math.isfinite(check.magnification):
        return ()
    off_percent = _off_percent(wanted, check.magnification)
    if off_percent <= SHOWN_OFF_PERCENT:
        return ()
    if request.gap_indices is not None and len(request.gap_indices) == 1:
        why = "the one gap that may change is needed for the light"
    else:
        why = f"no gaps were found that do the task at {wanted:g}x with this lens"
    return (f"The magnification is {check.magnification:.4g}x, {off_percent:.2g} % off: {why}",)


def _off_percent(wanted: float, reached: float) -> float:
    return 100.0 * abs(reached / wanted - 1.0)


def _change_percent(value: float, start: float) -> float:
    return 100.0 * (value / start - 1.0) if start > 0.0 else math.nan


def quality_text(check: DesignCheck) -> str:
    """A design's light in words, e.g. "8.21 µm"."""
    if not math.isfinite(check.quality):
        return "too little light to measure"
    digits = ".0f" if check.quality >= 1000.0 else ".3g"
    return f"{check.quality:{digits}} {check.quality_unit}"
