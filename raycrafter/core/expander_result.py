"""What a search for a beam expander among catalogue lenses returns (#593): the designs
(``ExpanderDesign``), the whole result (``BeamExpanderResult``) and the sentences that say what
the search covered. ``expander_search`` makes them. It has no Qt code.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

from raycrafter.core.expander_measures import LARGEST_DECENTRE_MM, ExpanderMeasures
from raycrafter.core.expander_request import FOCUS_ONLY, NO_FOCUS, ExpanderRequest
from raycrafter.core.lens_search import Coverage
from raycrafter.core.scan_lens_result import written_beside
from raycrafter.core.search_limits import compared_notes
from raycrafter.core.search_pupil import light_sentence
from raycrafter.core.tube_lens_result import FoundDesign, TubeLensResult, comparison

SIMPLE_PAIR = "simple lenses"

# Of ``FoundDesign``'s plain data, what parallel light does not have
_NOT_OF_AN_EXPANDER = (
    "focal_length_mm",
    "rms_spot_um",
    "strehl",
    "rms_wavefront_waves",
    "airy_radius_um",
    "tangential_focus_mm",
    "sagittal_focus_mm",
    "lateral_colour_um",
    "room_behind_mm",
    "pupil_distance_mm",
    "free_before_mm",
    "free_behind_mm",
)


@dataclass
class ExpanderDesign(FoundDesign):
    """One design of the result: ``FoundDesign``, whose ``measures`` have no focal length and no
    image (NaN), as the light leaves parallel.

    Attributes
    ----------
    expander : ExpanderMeasures or None
        What RayCrafter's analyses say of it as a beam expander.
    """

    expander: ExpanderMeasures | None = None

    def expander_sentence(self) -> str:
        """What it does to the beam, in words."""
        expander = self.expander
        assert expander is not None
        span = "at one spacing" if expander.one_spacing else "with the spacing set for each"
        strehls = ", ".join(
            f"{strehl:.2f} at {wavelength:g} nm"
            for strehl, wavelength in zip(expander.strehl, expander.wavelengths_nm, strict=True)
        )
        text = (
            f"It makes the beam {expander.ratio:.3g} times as wide over "
            f"{self.measures.length_mm:.0f} mm. Strehl ratio {strehls}, {span}. "
        )
        if len(expander.wavelengths_nm) > 1:
            moves = ", ".join(f"{change:+.2f}" for change in expander.spacing_change_mm)
            where = f"gap {expander.adjusted_gap}"
            if expander.focused_part:
                where = f"the focus of the {expander.focused_part}"
            text += (
                f"The best spacing for each wavelength alone is {moves} mm from the design's "
                f"({where}). "
            )
        off_axis_mm = min(expander.decentre_error_mm)
        text += (
            f"The spacing must be right to {expander.spacing_error_mm:.2g} mm (that error alone "
            "costs a fifth of the Strehl ratio), "
            + (
                f"and no lens more than {off_axis_mm:.2g} mm off the axis (as much). "
                if off_axis_mm < LARGEST_DECENTRE_MM
                else f"and a lens {LARGEST_DECENTRE_MM:g} mm off the axis costs less than that. "
            )
        )
        focus = expander.inner_focus
        return text + (
            f"{focus.sentence()}." if focus else "The light has no focus between the lenses."
        )

    def to_plain(self) -> dict:
        plain = super().to_plain()
        for name in _NOT_OF_AN_EXPANDER:
            plain.pop(name, None)
        assert self.expander is not None
        return {
            **plain,
            "expander": self.expander.to_plain(),
            "in_words": self.expander_sentence(),
        }


@dataclass
class BeamExpanderResult(TubeLensResult):
    """What a search for a beam expander found: ``TubeLensResult`` (``single_achromat`` is always
    None: one lens expands no beam), and beside it

    Attributes
    ----------
    simple_pair : FoundDesign or None
        The best two simple lenses (singlets) for the same light: what one would build without a
        search, and cheaper.
    """

    simple_pair: FoundDesign | None = None

    def compared(self) -> Iterator[FoundDesign]:
        """The designs that the found ones are compared with, those there are."""
        for design in (self.simple_pair, self.bought_lens):
            if design is not None:
                yield design

    def table(self) -> str:
        """The designs and what they are compared with, a line each, for printing: rank, ratio,
        the worst Strehl ratio of the wavelengths on paper and the median as built, length, the
        share of light that glass and coatings pass (the least of the wavelengths), the glass's
        dispersion (GDD), how far apart the wavelengths' best spacings are, whether there is a
        focus, and the parts."""
        lines = [
            f"{'rank':<14}{'ratio':>7}{'paper':>7}{'built':>7}{'long mm':>9}{'passes %':>10}"
            f"{'GDD fs2':>9}{'spacing mm':>12}  {'kind':<13} parts"
        ]
        for design in [*self.designs, *self.compared()]:
            measures = design.measures
            assert isinstance(design, ExpanderDesign) and design.expander is not None
            expander = design.expander
            built = "-" if measures.as_built is None else f"{measures.as_built.median_strehl:.2f}"
            tied = sum(other.rank == design.rank for other in self.designs) > 1
            rank = f"{design.rank}{' (tie)' if tied else ''}" if design.rank else design.kind
            known = [passed for passed in measures.transmission if passed is not None]
            passes = f"{100.0 * min(known):.1f}" if known else "unknown"
            pulse = design.space_and_pulse
            gdd = pulse.gdd_text if pulse else "-"
            apart = max(expander.spacing_change_mm) - min(expander.spacing_change_mm)
            lines.append(
                f"{rank:<14}{expander.ratio:>7.2f}{min(measures.strehl):>7.2f}{built:>7}"
                f"{measures.length_mm:>9.0f}{passes:>10}{gdd:>9}{apart:>12.2f}  "
                f"{expander.kind:<13} {design.name}"
            )
        return "\n".join(lines)

    def to_plain(self) -> dict:
        plain = super().to_plain()
        del plain["single_achromat"]
        return {**plain, "simple_pair": self.simple_pair and self.simple_pair.to_plain()}

    def save_projects(self, folder: str | Path) -> list[Path]:
        """As ``TubeLensResult.save_projects``, with "simple lenses ..." too."""
        written = super().save_projects(folder)
        if self.simple_pair is not None:
            stem = f"{SIMPLE_PAIR} {self.simple_pair.safe_name}"
            written.append(self.simple_pair.save_project(written_beside(folder, stem)))
        return written


PARALLEL_SPACE_SENTENCE = (
    "In front of the first lens and behind the last the light is parallel: any space there can be "
    "left free, whatever the design."
)


def kinds_sentence(request: ExpanderRequest) -> str:
    """Which kinds were searched."""
    if request.focus == NO_FOCUS:
        return (
            "Only designs without a focus between the lenses were searched: they are shorter, and "
            "a strong pulse can ionise the air at a focus. focus='allowed' takes both kinds."
        )
    if request.focus == FOCUS_ONLY:
        return "Only designs with one focus between the lenses, in air, were searched."
    return "Designs without a focus between the lenses, and with one in air, were searched."


def judged_sentence(request: ExpanderRequest) -> str:
    """How the wavelengths are judged."""
    count = len(request.wavelengths_nm)
    lit_mm = 2.0 * request.light.semi_diameter_mm
    text = "The Strehl ratio is that of the parallel light that leaves. " + light_sentence(
        request.beam_in_mm, request.beam_profile, lit_mm
    )
    if count == 1:
        return text
    return text + (
        " All the wavelengths are judged at one spacing of the lenses."
        if request.one_spacing
        else " The spacing is set again for each wavelength."
    )


def expander_coverage_sentence(coverage: Coverage, shapes: int, tried_among: int) -> str:
    """One number of lenses, in words. ``tried_among``: as ``scan_coverage_sentence``."""
    stopped = "" if coverage.finished else " The search was STOPPED before these were finished."
    if coverage.lens_count == 2:
        return (
            f"Two lenses: {coverage.looked_at:,} of {coverage.combinations:,} pairs among {shapes} "
            f"lens shapes (each way round, in either order) were tried: {coverage.allowed:,} keep "
            f"to the ratio and the length, and all of those were traced.{stopped}"
            if coverage.traced == coverage.allowed
            else f"Two lenses: {coverage.looked_at:,} of {coverage.combinations:,} pairs were "
            f"tried: {coverage.allowed:,} keep to the ratio and the length; the best "
            f"{coverage.traced:,} by third-order aberrations were traced.{stopped}"
        )
    return (
        f"Three lenses: of the {coverage.lenses} ways round, {tried_among} that differ were "
        f"taken, and of the {coverage.combinations:,} triples of those {coverage.looked_at:,} were "
        f"tried, each with the two gaps that give the exact ratio: {coverage.allowed:,} are "
        "possible, ranked by their third-order aberrations. The best "
        f"{coverage.traced:,} were traced; then in the best of them each lens was exchanged for "
        f"every other of all {coverage.lenses}. A better set may have been missed.{stopped}"
    )


def simple_pair_sentence(
    best: FoundDesign, simple: ExpanderDesign, request: ExpanderRequest
) -> str:
    """How the first design compares with the best two simple lenses. Both are built with the same
    errors, all known, so no allowance is made for either (as ``bought_sentence`` does)."""
    if best.name == simple.name:
        return f"The first design is itself the best pair of simple lenses ({simple.name})."
    verdict, numbers, _ = comparison(best, simple)
    text = (
        f"The first design is {verdict} the best two simple lenses ({simple.name}): {numbers}, "
        f"{best.measures.length_mm:.0f} mm long against {simple.measures.length_mm:.0f} mm"
    )
    assert simple.space_and_pulse is not None
    return ". ".join([text, *compared_notes(simple.space_and_pulse, request)]) + "."


def no_expander(
    request: ExpanderRequest, coverage: list[Coverage], dropped: Counter, stopped: bool
) -> str:
    """Why there is no design, as far as the numbers say."""
    if stopped:
        return "NO DESIGN: the search was stopped before it had found one."
    if not any(each.allowed for each in coverage):
        focus = " without a focus between them" if request.focus == NO_FOCUS else ""
        return (
            f"NO DESIGN: no combination of these lenses{focus} makes a beam of "
            f"{request.beam_in_mm:g} mm {request.ratio:g} times as wide (within "
            f"{request.ratio_tolerance_percent:g} % for two lenses) in at most "
            f"{request.longest_mm:g} mm. Allow more length, a wider tolerance on the ratio, three "
            "lenses, or wider lenses."
        )
    if dropped:
        return "NO DESIGN: every combination the search found was dropped by RayCrafter's check."
    return "NO DESIGN: every combination that gives the ratio loses light at the rim of a lens."
