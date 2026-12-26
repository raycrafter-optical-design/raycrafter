"""What a search for a tube lens among catalogue lenses returns (#593, recipe E): the designs
(``FoundDesign``), the whole result (``TubeLensResult``) and the sentences that say what the
search covered and left out. ``tube_lens_search`` makes them. It has no Qt code.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path

from raycrafter.core import project_file
from raycrafter.core.lens_search import FIRST_GAP_SHARES, Coverage
from raycrafter.core.searched_design import DesignMeasures, PlacedPart
from raycrafter.core.state import OpticalState
from raycrafter.core.tube_lens_request import TubeLensRequest

FOUND = "found"
SINGLE_ACHROMAT = "single achromat"
BOUGHT = "bought"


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
    state : OpticalState
        The design itself, as a bench.
    project_file : str
        Where it has been saved (``save_project``); empty if it has not.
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
    state: OpticalState | None = None
    project_file: str = ""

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
        """Save the design as a RayCrafter project, which opens like any other."""
        assert self.state is not None
        target = Path(file_path).expanduser()
        if not target.suffix:
            target = target.with_name(target.name + project_file.FILE_EXTENSION)
        project_file.save_project(self.state, target)
        self.project_file = str(target)
        return target

    def to_plain(self) -> dict:
        """As plain data, for JSON; the design itself is in ``project_file``, if saved."""
        return {
            "kind": self.kind,
            "name": self.name,
            "lenses": self.lens_count,
            "parts": [asdict(part) for part in self.parts],
            "part_focal_lengths_mm": self.part_focal_lengths_mm,
            "coatings": self.coatings,
            "gaps_mm": [round(gap, 3) for gap in self.gaps_mm],
            "pupil_distance_mm": self.pupil_distance_mm,
            "suppliers": self.suppliers,
            "merit_waves": self.merit_waves,
            "spherical_sizes_waves": self.spherical_sizes_waves,
            **self.measures.to_plain(),
            "notes": self.notes,
            "project_file": self.project_file,
        }


@dataclass
class TubeLensResult:
    """What a search for a tube lens found.

    Attributes
    ----------
    request : TubeLensRequest
        What was asked, every value filled in.
    designs : list of FoundDesign
        Best first (``FoundDesign.score``). Empty if nothing meets the request: ``covered``
        then says why.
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
    """

    request: TubeLensRequest
    designs: list[FoundDesign]
    single_achromat: FoundDesign | None
    bought_lens: FoundDesign | None
    comparison_notes: list[str]
    coverage: list[Coverage]
    covered: list[str]
    stopped: bool
    seconds: float

    def to_plain(self) -> dict:
        """As plain data, for JSON."""
        return {
            "request": asdict(self.request),
            "designs": [design.to_plain() for design in self.designs],
            "single_achromat": self.single_achromat and self.single_achromat.to_plain(),
            "bought_lens": self.bought_lens and self.bought_lens.to_plain(),
            "comparison_notes": self.comparison_notes,
            "coverage": [asdict(each) for each in self.coverage],
            "covered": self.covered,
            "stopped": self.stopped,
            "seconds": round(self.seconds, 1),
        }

    def save_projects(self, folder: str | Path) -> list[Path]:
        """Save every design (the two to compare with too) as a project in a folder, made if
        need be: "1 <parts>.raycrafter" and so on, "single achromat ..." and "bought ...". Each
        design's ``project_file`` then says where it is."""
        target = Path(folder).expanduser()
        target.mkdir(parents=True, exist_ok=True)
        written = []
        named = [(str(rank), design) for rank, design in enumerate(self.designs, start=1)]
        named += [(d.kind, d) for d in (self.single_achromat, self.bought_lens) if d is not None]
        for label, design in named:
            file_name = f"{label} {design.safe_name}{project_file.FILE_EXTENSION}"
            written.append(design.save_project(target / file_name))
        return written


def left_out_sentence(left_out: Counter) -> str:
    listed = [
        f"{count} {reason}" for reason, count in left_out.most_common() if reason != OTHER_SUPPLIER
    ]
    return "Catalogue parts left out: " + ("; ".join(listed) if listed else "none") + "."


def coverage_sentence(coverage: Coverage, shapes: int) -> str:
    """One number of lenses, in words."""
    if coverage.lens_count == 1:
        return (
            f"One lens: all {coverage.lenses} lenses (each way round) looked at, "
            f"{coverage.allowed} have the focal length."
        )
    what = "pairs" if coverage.lens_count == 2 else "triples"
    if coverage.finished:
        start = f"All {coverage.combinations:,} {what} among {shapes} lens shapes"
    else:
        start = (
            f"STOPPED after {coverage.looked_at:,} of {coverage.combinations:,} {what} "
            f"among {shapes} lens shapes"
        )
    judged = (
        f"{coverage.traced:,} traced"
        if coverage.lens_count == 2
        else f"third-order aberrations summed for all of those, the best {coverage.traced:,} traced"
    )
    return (
        f"{start} (each way round"
        + (
            f", the first gap started at {len(FIRST_GAP_SHARES)} lengths"
            if coverage.lens_count == 3
            else ""
        )
        + f"): {coverage.allowed:,} have the focal length within the limits, {judged}, "
        f"the gaps of the best {coverage.refined:,} moved with real rays."
    )


def nothing_found(request: TubeLensRequest, coverage: list[Coverage], dropped: Counter) -> str:
    """Why there is no design, as far as the numbers say."""
    if not any(each.allowed for each in coverage):
        return (
            f"NO DESIGN: no combination of these lenses has a focal length of "
            f"{request.focal_length_mm:g} mm within {request.focal_tolerance_percent:g} % with "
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
