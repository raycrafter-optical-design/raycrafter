"""What a search for a scan lens among catalogue lenses returns (#593, recipe C): the designs
(``ScanDesign``), the whole result (``ScanLensResult``) and the sentences that say what was
searched. It is ``tube_lens_result`` with what counts in a scan lens beside it: how even, how
flat and how telecentric the field is. ``scan_lens_search`` makes them. It has no Qt code.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterator
from dataclasses import asdict, dataclass, field
from pathlib import Path

from raycrafter.core.lens_search import Coverage
from raycrafter.core.scan_lens_measures import ScanMeasures
from raycrafter.core.scan_lens_request import ScanLensRequest
from raycrafter.core.tube_lens_result import FoundDesign, TubeLensResult, are_tied

ACHROMAT_PAIR = "pair of achromats"

POOR_STREHL = 0.5  # below this at its worst point a design is of little use
FOCAL_LENGTH_APART = 0.05  # as a share: a bought lens further off is another task
EVEN_FROM = 0.9  # a field whose lowest Strehl ratio is this share of its highest is even


@dataclass
class AtAngle:
    """How a design does over a smaller scan angle than was asked for: the one that a bought lens
    is made for.

    Attributes
    ----------
    field_deg : float
    strehl : list of float
        On the axis, at half and at the whole of ``field_deg``, the worst of the wavelengths,
        on the flat plane that is best for those.
    light_through : float
        The least share of a beam that gets through.
    """

    field_deg: float
    strehl: list[float]
    light_through: float


@dataclass
class ScanDesign(FoundDesign):
    """One design of the result: ``FoundDesign``, where ``pupil_distance_mm`` is the distance
    from the middle of the scan mirror to the first vertex, chosen for this design.

    Attributes
    ----------
    scan : ScanMeasures or None
        What RayCrafter's analyses say of it as a scan lens.
    made_for : AtAngle or None
        A bought lens asked to go further than its maker made it for: how it is over its own
        angle, with the mirror where its maker puts it.
    mounting_loss_waves : float or None
        The RMS wavefront error that lenses mounted a little off should add at full field, to
        third order (``mounting_loss``): it chose which designs were judged as built.
    """

    scan: ScanMeasures | None = None
    made_for: AtAngle | None = None
    mounting_loss_waves: float | None = None

    def field_sentence(self) -> str:
        """How even, how flat and how telecentric its field is, in words."""
        scan, strehl = self.scan, self.measures.strehl
        assert scan is not None
        even = "even" if scan.evenness >= EVEN_FROM else "UNEVEN"
        text = (
            f"The field is {even}: Strehl ratio {strehl[0]:.2f} on the axis, {strehl[1]:.2f} at "
            f"half and {strehl[-1]:.2f} at full scan, on one flat plane"
        )
        if scan.edge_brightness is not None:
            text += f", with {100.0 * scan.edge_brightness:.0f} % of the axis's light at full scan"
        text += ". "
        if scan.curvature_mm is not None:
            # The plane can stand midway between the two foci
            flat = "flat" if scan.curvature_mm <= 2.0 * scan.depth_of_focus_mm else "CURVED"
            text += (
                f"It is {flat}: the focus at full scan is {scan.curvature_mm:.2f} mm from that on "
                f"the axis, for a depth of focus of {scan.depth_of_focus_mm:.2f} mm each way. "
            )
        return text + (
            f"The beam reaches the image within {scan.telecentric_deg:.1f} deg of square, and the "
            f"spot is within {scan.f_theta_percent:.1f} % of f-theta and "
            f"{scan.f_tan_theta_percent:.1f} % of f-tan-theta."
        )

    def to_plain(self) -> dict:
        plain = super().to_plain()
        mirror_distance_mm = plain.pop("pupil_distance_mm")
        assert self.scan is not None
        return {
            **plain,
            "mirror_distance_mm": mirror_distance_mm,
            "scan": self.scan.to_plain(),
            "field": self.field_sentence(),
            "made_for": self.made_for and asdict(self.made_for),
        }


@dataclass
class ScanLensResult(TubeLensResult):
    """What a search for a scan lens found: ``TubeLensResult``, and beside it

    Attributes
    ----------
    achromat_pair : FoundDesign or None
        The best pair of one achromat facing itself (a Plossl) of the focal length: the scan
        lens one would build without a search.
    others_to_buy : list of ScanDesign
        The catalogue's other scan lenses near the focal length, nearest first, each at its own.
    """

    achromat_pair: FoundDesign | None = None
    others_to_buy: list[ScanDesign] = field(default_factory=list)

    def compared(self) -> Iterator[FoundDesign]:
        """The designs that the found ones are compared with, those there are."""
        simple = (self.single_achromat, self.achromat_pair)
        for design in (*simple, self.bought_lens, *self.others_to_buy):
            if design is not None:
                yield design

    def table(self) -> str:
        """The designs and what they are compared with, a line each, for printing: rank, focal
        length, the Strehl ratio on the axis, at half and at full scan, the median of the worst
        one as built, the curvature of the field, the angle at the image, the departure from
        f-theta, the distances from the mirror to the lens and from the lens to the image, and the
        glass's dispersion (GDD)."""
        lines = [
            f"{'rank':<18}{'f mm':>6}{'Strehl 0, half, full':>23}{'built':>7}{'curved mm':>11}"
            f"{'square deg':>12}{'f-theta %':>11}{'mirror mm':>11}{'image mm':>10}{'GDD fs2':>9}  parts"
        ]
        for design in [*self.designs, *self.compared()]:
            measures = design.measures
            assert isinstance(design, ScanDesign) and design.scan is not None
            scan = design.scan
            built = "-" if measures.as_built is None else f"{measures.as_built.median_strehl:.2f}"
            tied = sum(other.rank == design.rank for other in self.designs) > 1
            rank = f"{design.rank}{' (tie)' if tied else ''}" if design.rank else design.kind
            strehl = " ".join(f"{value:.2f}" for value in measures.strehl)
            curved = "-" if scan.curvature_mm is None else f"{scan.curvature_mm:.2f}"
            pulse = design.space_and_pulse
            gdd = pulse.gdd_text if pulse else "-"
            lines.append(
                f"{rank:<18}{measures.focal_length_mm:>6.1f}{strehl:>23}{built:>7}{curved:>11}"
                f"{scan.telecentric_deg:>12.1f}{scan.f_theta_percent:>11.1f}"
                f"{design.pupil_distance_mm:>11.1f}{measures.room_behind_mm:>10.1f}{gdd:>9}  "
                f"{design.name}"
            )
        return "\n".join(lines)

    def to_plain(self) -> dict:
        pair = self.achromat_pair and self.achromat_pair.to_plain()
        others = [design.to_plain() for design in self.others_to_buy]
        return {**super().to_plain(), "achromat_pair": pair, "others_to_buy": others}

    def save_projects(self, folder: str | Path) -> list[Path]:
        """As ``TubeLensResult.save_projects``, with "pair of achromats ..." and the other
        lenses to buy too."""
        written = super().save_projects(folder)
        for design in (self.achromat_pair, *self.others_to_buy):
            if design is not None:
                stem = f"{design.kind} {design.safe_name}"
                written.append(design.save_project(written_beside(folder, stem)))
        return written


def written_beside(folder: str | Path, stem: str) -> Path:
    """A project file's path in a folder that no file has yet."""
    target = Path(folder).expanduser().absolute()
    file_path, number = target / f"{stem}.raycrafter", 1
    while file_path.exists():
        number += 1
        file_path = target / f"{stem} ({number}).raycrafter"
    return file_path


def scan_coverage_sentence(coverage: Coverage, shapes: int, tried_among: int) -> str:
    """One number of lenses of a scan lens search, in words. ``tried_among`` is how many of the
    ``coverage.lenses`` ways round the combinations were formed from (``representatives``)."""
    stopped = "" if coverage.finished else " The search was STOPPED before these were finished."
    if coverage.lens_count == 2:
        return (
            f"Two lenses: {coverage.looked_at:,} of {coverage.combinations:,} pairs among {shapes} "
            f"lens shapes (each way round, in either order) were tried: {coverage.allowed:,} have "
            f"the focal length and the room, and all of those were traced.{stopped}"
        )
    return (
        f"Three lenses: of the {coverage.lenses} ways round, {tried_among} differ enough to matter "
        "here, and every triple of those was tried with the first gap at several lengths: "
        f"{coverage.looked_at:,} trials, {coverage.allowed:,} with the focal length and "
        "room for the scanner, ranked by their third-order aberrations. The best "
        f"{coverage.traced:,} were traced and the best {coverage.refined:,} had their gaps and "
        "mirror moved; then in the best of them each lens was exchanged for every other of all "
        f"{coverage.lenses}. A better set may have been missed.{stopped}"
    )


def poor_sentence(best: FoundDesign) -> str:
    """A warning if even the first design is of little use; "" if it is not so."""
    lowest = min(best.measures.strehl)
    if lowest >= POOR_STREHL:
        return ""
    return (
        f"NO GOOD DESIGN: at its worst point the first has a Strehl ratio of {lowest:.2f}, where "
        "0.8 is as good as perfect. A smaller scan angle, a narrower beam or a longer focal "
        "length is easier."
    )


def bought_sentence(
    best: FoundDesign, bought: FoundDesign, best_there: AtAngle | None = None
) -> str:
    """How the first design compares with a bought lens, in words.

    The bought lens's quality as built has no errors of its own making, which are not known, so
    it is the MOST that lens can be. A design above it is better, whatever those errors are. A
    design below it may still be as good: the bought lens is taken to lose at most what the
    design itself loses between paper and as built. ``best_there`` is the design over the angle
    that the bought lens is made for, where that is less than was asked."""
    loss = 0.0
    if best.measures.as_built is not None and bought.measures.as_built is not None:
        ours, theirs = best.measures.as_built.median_strehl, bought.measures.as_built.median_strehl
        loss = max(min(best.measures.strehl) - ours, 0.0)
        how = "median Strehl ratio as built"
        unknown = (
            ", which for the bought lens leaves out what it loses in its own making (not known; "
            f"the design loses {loss:.2f})"
        )
    else:
        ours, theirs = min(best.measures.strehl), min(bought.measures.strehl)
        how, unknown = "lowest Strehl ratio of the field on paper", ""
    if max(ours, theirs) < POOR_STREHL:
        verdict = "as poor as"
    elif are_tied(best, bought):
        verdict = "as good as"
    elif ours > theirs:
        verdict = "better than"
    elif ours >= theirs - loss:
        verdict = "about as good as"
    else:
        verdict = "not as good as"
    text = (
        f"The first design is {verdict} the bought {bought.name} "
        f"({bought.measures.focal_length_mm:.1f} mm) for this light: {how} {ours:.2f} against "
        f"{theirs:.2f}{unknown}"
    )
    longer = bought.measures.focal_length_mm / best.measures.focal_length_mm - 1.0
    if abs(longer) > FOCAL_LENGTH_APART:
        text += (
            f". Its focal length is {100.0 * abs(longer):.0f} % "
            + ("longer: larger spots, an easier task" if longer > 0.0 else "shorter: smaller spots")
            + ("" if longer > 0.0 else ", a harder task")
        )
    through = bought.measures.light_through
    if through < 0.999:
        text += f". At full scan it passes {100.0 * through:.0f} % of the light"
    if isinstance(bought, ScanDesign) and bought.made_for is not None:
        own = bought.made_for
        text += (
            f". It is made for {own.field_deg:g} deg: there, on paper, its lowest Strehl ratio is "
            f"{min(own.strehl):.2f}"
        )
        if best_there is not None:
            text += f" and the design's {min(best_there.strehl):.2f}"
    return text.removesuffix(".") + "."


def nothing_to_scan_with(
    request: ScanLensRequest, coverage: list[Coverage], dropped: Counter, stopped: bool
) -> str:
    """Why there is no design, as far as the numbers say."""
    if stopped:
        return "NO DESIGN: the search was stopped before it had found one."
    if not any(each.allowed for each in coverage):
        return (
            f"NO DESIGN: no combination of these lenses has a focal length of "
            f"{request.focal_length_mm:g} mm with at least {request.least_room_behind_mm:g} mm "
            f"behind the last lens and a length of at most {request.longest_mm:g} mm. Allow more "
            "length, less room behind, wider lenses or more lenses."
        )
    if dropped:
        return (
            "NO DESIGN: every combination the search found was dropped by RayCrafter's check. "
            f"Less room for the scanner than {request.least_mirror_room_mm:g} mm, a smaller scan "
            "angle, or wider limits on the angle at the image "
            f"({request.telecentric_limit_deg:g} deg) and on the error of the scan "
            f"({request.scan_error_limit_percent:g} %) allow more."
        )
    return (
        "NO DESIGN: every combination with the focal length has light at the rim of a lens. "
        f"Less room for the scanner than {request.least_mirror_room_mm:g} mm, a smaller scan angle, "
        "a narrower beam or wider lenses allow more."
    )
