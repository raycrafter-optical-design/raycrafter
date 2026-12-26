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
from raycrafter.core.lens_swap_request import LensSwapRequest

SAME_RANK_PERCENT = 2.0  # designs whose light differs by no more share a rank in the list
SHOWN_OFF_PERCENT = 0.1  # a magnification further off than this gets a note
NEAR_END = 0.1  # the best lens this near an end of the range of focal lengths: a wider one is named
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
    searched_fully : bool
        False if only the short search was done, as it was stopped.
    notes : tuple of str
        What to know about this design, e.g. a magnification that is not the one asked for.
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
    searched_fully: bool
    notes: tuple[str, ...] = ()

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
        Best first. The present lens, as it stands, is always among them, with its gaps set again.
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
        if self.stopped:
            notes.append(
                "It was stopped before it was done: these are the best so far, from "
                f"{self.candidates_searched} of {self.candidates} lenses"
            )
        if not self.better:
            notes.append("No better lens was found than the present one with its gaps set again")
        elif best.is_present_lens:
            notes.append("The present lens is the best, turned round")
        first = sum(each.rank == 1 for each in self.designs)
        if first > 1:
            notes.append(
                f"{first} designs share the first rank: they differ by no more than "
                f"{SAME_RANK_PERCENT:g} %"
            )
        notes += [
            f"Target not met by the best: {target.describe()}" for target in best.check.missed
        ]
        if request.magnification is not None:
            off = [each.check.magnification for each in self.designs if each.notes]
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


def quality_text(check: DesignCheck) -> str:
    """A design's light in words, e.g. "8.21 µm"."""
    return f"{check.quality:.3g} {check.quality_unit}"
