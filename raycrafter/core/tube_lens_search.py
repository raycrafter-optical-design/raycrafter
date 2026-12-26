"""Find a tube lens made of catalogue lenses that is better than one achromat (#593, recipe E).

``find_tube_lenses`` takes a ``TubeLensRequest`` and returns about ten designs that are truly
different from each other, each an ordinary RayCrafter design measured with RayCrafter's own
analyses, beside the two things one would otherwise buy: the best single achromat, and the
catalogue's tube lens nearest in focal length that covers the wavelengths (or a plain statement
that none does).

**How.** ``lens_search`` ranks every pair, and every triple among the lenses, with fast code. The
best of each number of lenses that differ enough (``are_alike``) are built as benches and
measured (``searched_design``); a design that RayCrafter finds light lost in, light outside a
clear aperture in, or glass too close in, is dropped. Then comes the quality AS BUILT: a design
that is excellent on paper may be impossible to build (the best triple for the visible has a
Strehl ratio of 0.98 on paper and a median of 0.40 built with the default tolerances), so the
designs are ranked by the median Strehl ratio of the tolerance analysis's builds, not by the
paper value. That analysis takes most of the time, so it is run on the most promising only
(``_promise``).

**What is not searched.** Lenses narrower than the whole light at the first lens (one further
back could be narrower); aspheres, cylinders and complete designs; parts without a coating made
for the wavelengths, unless any coating is allowed; with very many lenses, triples with the
widest of them (only the ``MOST_LENSES_FOR_TRIPLES`` narrowest are tried). A triple's first gap
starts at a few lengths (``lens_search.FIRST_GAP_SHARES``) and only the best have their gaps
moved, so a design that is poor at all of those and good in between is missed. The result says
what was covered in ``covered``.

It has no Qt code.
"""

from __future__ import annotations

import gc
import math
import time
from collections import Counter
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from raycrafter.core import fast_trace, project_file
from raycrafter.core.fast_trace import Light
from raycrafter.core.lens_search import FIRST_GAP_SHARES, Coverage, Found, SearchTask, search
from raycrafter.core.lens_shapes import LensShape, LensShapeTable, lens_shape_table
from raycrafter.core.oriented_lenses import (
    OrientedLenses,
    SearchLenses,
    glass_key,
    has_coating_for,
    lenses_for_search,
)
from raycrafter.core.searched_design import (
    GOOD_STREHL,
    DesignMeasures,
    PlacedPart,
    as_built,
    build_bought_lens,
    build_design,
    measure,
    refocus,
)
from raycrafter.core.state import OpticalState
from raycrafter.core.tube_lens_request import TubeLensRequest, checked
from raycrafter.lenscatalog.catalog import (
    ACHROMATIC_TRIPLETS,
    ACHROMATS,
    TUBE_LENSES,
    CatalogEntry,
    LensCatalog,
)
from raycrafter.lenscatalog.vendors import load_catalog

Progress = Callable[[float, str], None]
Stop = Callable[[], bool]

# Lenses (each way round counted) among which every triple is tried. The time goes with the
# cube: 330 take about two minutes on a slow computer. With more, the narrowest are taken.
MOST_LENSES_FOR_TRIPLES = 330
CLEAR_SHARE_NEEDED = 0.995  # of the light's width at the first lens: allows for rounding
# How many designs RayCrafter measures, and how many more than are returned get the tolerance
# analysis, so that its ranking has something to choose from
MEASURED_PER_DESIGN = 2.4
EXTRA_AS_BUILT = 2
BEST_OF_EACH_COUNT = 2  # designs of each number of lenses that are always checked
# The single achromat to beat may be this far from the focal length (the catalogue's 200 mm
# achromats are 199 to 202 mm at other wavelengths) ...
ACHROMAT_FOCAL_TOLERANCE = 0.025
ACHROMAT_FOCAL_REACH = 0.25  # the nearest achromat is shown if it is no further off than this
# ... and a bought lens is "nearest" only within this much of it
BOUGHT_FOCAL_REACH = 0.5
# Waves of RMS error as built for each wave of spherical aberration that the surfaces cancel
# among themselves (``Sums.spherical_sizes_waves``). Measured on 55 pairs and triples for
# f = 200 mm in two bands, 60 builds each (#593): the weight that explains each design's loss
# has a median of 0.037 (quartiles 0.029 and 0.049). It is a warning sign and no more: alone it
# does not rank the designs (rank correlation with the built median -0.06); added to the error
# on paper it raises that from 0.71 to 0.76. So it only chooses which designs are analysed.
SPHERICAL_SIZE_WEIGHT = 0.03
MOST_AS_BUILT_WAVELENGTHS = 3

FOUND = "found"
SINGLE_ACHROMAT = "single achromat"
BOUGHT = "bought"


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


WRONG_SIZE = "too narrow or too wide"
LEFT_OUT_BY_NAME = "left out by name"
OTHER_SUPPLIER = "of another supplier"


def _wanted(request: TubeLensRequest) -> Callable[[CatalogEntry], str | None]:
    """What a request says of a catalogue part: None to take it, or why not."""
    needed = CLEAR_SHARE_NEEDED * request.clear_diameter_needed_mm
    leave_out = set(request.leave_out)

    def reason(entry: CatalogEntry) -> str | None:
        if entry.vendor not in request.suppliers:
            return OTHER_SUPPLIER
        if entry.part_number in leave_out:
            return LEFT_OUT_BY_NAME
        diameter = entry.glass_diameter_mm
        too_small = (
            request.smallest_diameter_mm is not None and diameter < request.smallest_diameter_mm
        )
        assert request.largest_diameter_mm is not None
        if (
            2.0 * entry.semi_aperture < needed
            or too_small
            or diameter > request.largest_diameter_mm
        ):
            return WRONG_SIZE
        return None

    return reason


def _lenses_for(request: TubeLensRequest, table: LensShapeTable) -> SearchLenses:
    """The lenses a request allows, as arrays at its wavelengths."""
    return lenses_for_search(
        table,
        request.wavelengths_nm,
        _wanted(request),
        CLEAR_SHARE_NEEDED * request.clear_diameter_needed_mm / 2.0,
        request.any_coating,
        request.preferred_supplier,
        too_narrow=WRONG_SIZE,
    )


def _light(request: TubeLensRequest) -> Light:
    return Light(
        request.beam_diameter_mm / 2.0,
        request.field_deg,
        request.wavelengths_nm,
        request.colours_together,
    )


def _task(request: TubeLensRequest, lenses: OrientedLenses) -> SearchTask:
    assert request.pupil_distance_mm is not None and request.longest_mm is not None
    assert request.least_room_behind_mm is not None
    return SearchTask(
        lenses=lenses,
        light=_light(request),
        focal_length_mm=request.focal_length_mm,
        focal_tolerance=request.focal_tolerance_percent / 100.0,
        pupil_distance_mm=request.pupil_distance_mm,
        longest_mm=request.longest_mm,
        least_room_behind_mm=request.least_room_behind_mm,
    )


@dataclass
class _Candidate:
    """A combination the search found, before RayCrafter has looked at it."""

    parts: list[PlacedPart]
    shapes: list[LensShape]
    coatings: list[str]
    gaps_mm: list[float]
    focus_mm: float
    merit_waves: float
    spherical_sizes_waves: float
    any_coating_notes: list[str]

    @property
    def glasses(self) -> list[tuple]:
        return [glass_key(shape) for shape in self.shapes]


def _candidates(found: Found, lenses: SearchLenses, request: TubeLensRequest) -> list[_Candidate]:
    """The search's combinations as parts to buy, best first."""
    oriented = lenses.oriented
    candidates = []
    for row in range(len(found)):
        indices = [int(index) for index in found.combination[row]]
        shape_indices = [int(oriented.shape_index[index]) for index in indices]
        bought = [lenses.parts[index] for index in shape_indices]
        notes = [
            f"{part.part_number} has no coating made for these wavelengths ({part.coating})"
            for part in {id(each): each for each in bought}.values()
            if not has_coating_for(part, request.wavelengths_nm)
        ]
        candidates.append(
            _Candidate(
                parts=[
                    PlacedPart(part.vendor, part.part_number, bool(oriented.reversed[index]))
                    for part, index in zip(bought, indices, strict=True)
                ],
                shapes=[oriented.shapes[index] for index in shape_indices],
                coatings=[part.coating for part in bought],
                gaps_mm=[float(gap) for gap in found.gaps_mm[row]],
                focus_mm=float(found.focus_mm[row]),
                merit_waves=float(found.merit[row]),
                spherical_sizes_waves=float(found.spherical_sizes_waves[row]),
                any_coating_notes=notes,
            )
        )
    return candidates


def are_alike(one: list[tuple], other: list[tuple]) -> bool:
    """True if two designs, given as the glass of each of their lenses
    (``oriented_lenses.glass_key``), are too alike to list both: the same number of lenses, and
    fewer than half of them (one of two, two of three) of another glass, in whatever order. The
    same lens turned round, with another coating or of another diameter is the same glass, so a
    design and its mirror image are alike."""
    if len(one) != len(other):
        return False
    shared = sum((Counter(one) & Counter(other)).values())
    return len(one) - shared < math.ceil(len(one) / 2)


def _truly_different(candidates: list[_Candidate], most: int) -> list[_Candidate]:
    """The first ``most`` candidates that are not alike any taken before them."""
    taken: list[_Candidate] = []
    for candidate in candidates:
        if len(taken) >= most:
            break
        if not any(are_alike(candidate.glasses, other.glasses) for other in taken):
            taken.append(candidate)
    return taken


def _first_with_each_count(designs: list[FoundDesign], most: int) -> list[FoundDesign]:
    """The first ``most`` designs, but with the best design of two lenses and of three among
    them where there is one: it takes the place of the last design whose number of lenses is
    there more than once."""
    kept = designs[:most]
    for design in designs[most:]:
        count = len(design.parts)
        if count < 2 or any(len(other.parts) == count for other in kept):
            continue
        for position in reversed(range(len(kept))):
            same = sum(len(other.parts) == len(kept[position].parts) for other in kept)
            if same > 1:
                del kept[position]
                kept.append(design)
                break
    return kept


def _name(parts: list[PlacedPart]) -> str:
    return " + ".join(
        part.part_number + (" (turned round)" if part.reversed else "") for part in parts
    )


def _wholly_of(parts: list[PlacedPart], supplier: str) -> bool:
    return all(part.vendor == supplier for part in parts)


def _measured(
    candidate: _Candidate, request: TubeLensRequest, catalog: LensCatalog, kind: str = FOUND
) -> FoundDesign:
    """A candidate as a design, measured by RayCrafter's analyses at its best image plane.

    Raises
    ------
    ValueError
        If RayCrafter cannot place the lenses like this.
    """
    assert request.pupil_distance_mm is not None
    light = _light(request)
    state = build_design(
        catalog,
        candidate.parts,
        candidate.gaps_mm,
        request.pupil_distance_mm,
        light,
        candidate.focus_mm,
    )
    refocus(state, light)
    gc.collect()  # the analyses' optics, which Python would free only now and then
    return FoundDesign(
        kind=kind,
        name=_name(candidate.parts),
        parts=candidate.parts,
        part_focal_lengths_mm=[shape.focal_length_mm for shape in candidate.shapes],
        coatings=candidate.coatings,
        gaps_mm=candidate.gaps_mm,
        pupil_distance_mm=request.pupil_distance_mm,
        suppliers=sorted({part.vendor for part in candidate.parts}),
        merit_waves=candidate.merit_waves,
        spherical_sizes_waves=candidate.spherical_sizes_waves,
        measures=measure(state, light, catalog),
        notes=list(candidate.any_coating_notes),
        state=state,
    )


def _why_dropped(design: FoundDesign, request: TubeLensRequest, clearance_mm: float) -> str:
    """Why RayCrafter's check refuses a design the fast code let through; "" if it does not."""
    measures = design.measures
    if measures.light_through < 0.999:
        return "light is lost at a rim"
    if measures.warnings:
        return "light passes outside a clear aperture"
    if measures.smallest_air_mm is not None and measures.smallest_air_mm < 0.9 * clearance_mm:
        return "two lenses come too close"
    off = abs(measures.focal_length_mm / request.focal_length_mm - 1.0)
    if not off <= 1.05 * request.focal_tolerance_percent / 100.0:
        return "the focal length is out of tolerance"
    return ""


def as_built_wavelengths(request: TubeLensRequest) -> list[float]:
    """The wavelengths a design is judged at as built: all of them, or of more than
    ``MOST_AS_BUILT_WAVELENGTHS`` the shortest, the middle one and the longest. (One wavelength
    alone would hide the colour: each build is refocused.)"""
    wavelengths = list(request.wavelengths_nm)
    if len(wavelengths) > MOST_AS_BUILT_WAVELENGTHS:
        wavelengths = [wavelengths[0], wavelengths[len(wavelengths) // 2], wavelengths[-1]]
    return wavelengths


def _add_as_built(design: FoundDesign, request: TubeLensRequest, progress: Progress) -> None:
    """Work out a design's quality as built; one that cannot be toleranced gets a note."""
    assert design.state is not None
    try:
        design.measures.as_built = as_built(
            design.state, as_built_wavelengths(request), request.as_built_builds, progress
        )
    except ValueError as reason:
        design.notes.append(f"Not judged as built: {reason}")


def _expected_error(error_waves: float, spherical_sizes_waves: float) -> float:
    """A guess of the RMS wavefront error of a design as built, in waves: its error on paper,
    with ``SPHERICAL_SIZE_WEIGHT`` waves for each wave of spherical aberration that its
    surfaces cancel among themselves (a design that balances several waves is spoilt by a small
    decentre). It only decides which designs are looked at more closely: see the constant."""
    return math.hypot(error_waves, SPHERICAL_SIZE_WEIGHT * spherical_sizes_waves)


def _promise(candidate: _Candidate) -> float:
    """How promising a combination of the search is as built; lower is better."""
    return _expected_error(candidate.merit_waves, candidate.spherical_sizes_waves)


def _promise_measured(design: FoundDesign) -> float:
    """The same of a design RayCrafter has measured, from its worst Strehl ratio on paper
    (as an RMS wavefront error, by Marechal's rule)."""
    worst = max(min(design.measures.strehl), 1e-6)
    error_waves = math.sqrt(-math.log(worst)) / (2.0 * math.pi)
    return _expected_error(error_waves, design.spherical_sizes_waves or 0.0)


def _single_achromat(
    request: TubeLensRequest, lenses: SearchLenses, catalog: LensCatalog
) -> tuple[FoundDesign | None, str]:
    """The best single achromat for the light, and what to say if there is none or it is not
    of the focal length asked for."""
    oriented = lenses.oriented
    light = _light(request)
    focal = 1.0 / oriented.power[:, light.reference]
    is_achromat = np.array(
        [
            oriented.shapes[index].kind in (ACHROMATS, ACHROMATIC_TRIPLETS)
            for index in oriented.shape_index
        ],
        dtype=bool,
    )
    if not is_achromat.any():
        return None, "No achromat among the lenses that were searched"
    off = np.where(is_achromat, np.abs(focal / request.focal_length_mm - 1.0), np.inf)
    reach = max(ACHROMAT_FOCAL_TOLERANCE, request.focal_tolerance_percent / 100.0)
    note = ""
    if off.min() > ACHROMAT_FOCAL_REACH:
        return None, (
            f"No single achromat among the lenses searched has a focal length within "
            f"{100 * ACHROMAT_FOCAL_REACH:.0f} % of {request.focal_length_mm:g} mm"
        )
    if off.min() > reach:
        nearest = float(focal[int(np.argmin(off))])
        note = (
            f"No single achromat has a focal length of {request.focal_length_mm:g} mm: the "
            f"nearest, {nearest:.0f} mm, is shown"
        )
        reach = off.min() * 1.02
    chosen = np.where(off <= reach)[0]
    assert request.pupil_distance_mm is not None
    traced = fast_trace.trace(
        oriented, chosen[:, None], np.zeros((len(chosen), 0)), request.pupil_distance_mm, light
    )
    merit = np.where(traced.rim_use <= 1.0, traced.merit, np.inf)
    if not np.isfinite(merit).any():
        return None, "No single achromat of the focal length passes the light inside its rim"
    best = int(np.argmin(merit))
    found = Found(
        chosen[best : best + 1, None],
        np.zeros((1, 0)),
        merit[best : best + 1],
        traced.focus_mm[best : best + 1],
        traced.rms_waves[best : best + 1],
        np.zeros(1),
    )
    (candidate,) = _candidates(found, lenses, request)
    design = _measured(candidate, request, catalog, SINGLE_ACHROMAT)
    if note:
        design.notes.append(note)
    return design, ""


def _bought_lens(request: TubeLensRequest, catalog: LensCatalog) -> tuple[FoundDesign | None, str]:
    """The catalogue's tube lens nearest in focal length that covers the wavelengths, set up
    for the same light; or why there is none."""
    low, high = min(request.wavelengths_nm), max(request.wavelengths_nm)
    tube_lenses = [entry for entry in catalog.values() if entry.category == TUBE_LENSES]
    covering = [
        entry
        for entry in tube_lenses
        if entry.coating_range_nm is not None
        and entry.coating_range_nm[0] <= low
        and entry.coating_range_nm[1] >= high
        and not any(gap[0] < high and gap[1] > low for gap in entry.gaps_nm)
    ]
    span = f"{low:g} nm" if low == high else f"{low:g} to {high:g} nm"
    if not covering:
        return None, f"No tube lens of the catalogue covers {span}"
    covering.sort(
        key=lambda entry: (abs(entry.focal_length - request.focal_length_mm), entry.part_number)
    )
    entry = covering[0]
    off = abs(entry.focal_length / request.focal_length_mm - 1.0)
    if off > BOUGHT_FOCAL_REACH:
        return None, (
            f"No tube lens of the catalogue that covers {span} has a focal length near "
            f"{request.focal_length_mm:g} mm (the nearest: {entry.part_number}, "
            f"{entry.focal_length:.0f} mm)"
        )
    assert request.pupil_distance_mm is not None
    light = _light(request)
    try:
        state = build_bought_lens(
            catalog, entry.vendor, entry.part_number, request.pupil_distance_mm, light
        )
        refocus(state, light)
        measures = measure(state, light, catalog)
    except ValueError as reason:
        return None, f"{entry.part_number} could not be set up for this light: {reason}"
    notes = list(measures.warnings)  # a black box used beyond what it was fitted for says so
    if off > request.focal_tolerance_percent / 100.0:
        notes.append(
            f"Its focal length is {entry.focal_length:.0f} mm, not the "
            f"{request.focal_length_mm:g} mm asked for"
        )
    notes.append(
        f"Set up with its pupil {request.pupil_distance_mm:g} mm in front, as the other "
        "designs, which need not be where its maker puts it"
    )
    design = FoundDesign(
        kind=BOUGHT,
        name=entry.part_number,
        parts=[PlacedPart(entry.vendor, entry.part_number)],
        part_focal_lengths_mm=[float(entry.focal_length)],
        coatings=[entry.coating],
        gaps_mm=[],
        pupil_distance_mm=request.pupil_distance_mm,
        suppliers=[entry.vendor],
        merit_waves=None,
        spherical_sizes_waves=None,
        measures=measures,
        notes=notes,
        state=state,
    )
    return design, ""


def _left_out_sentence(left_out: Counter) -> str:
    listed = [
        f"{count} {reason}" for reason, count in left_out.most_common() if reason != OTHER_SUPPLIER
    ]
    return "Catalogue parts left out: " + ("; ".join(listed) if listed else "none") + "."


def _coverage_sentence(coverage: Coverage, shapes: int) -> str:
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


def _apply_preference(designs: list[FoundDesign], request: TubeLensRequest) -> tuple[list, str]:
    """With a preferred supplier: drop the designs with a lens of another supplier that do not
    beat the best design of the preferred one alone by the margin."""
    preferred = request.preferred_supplier
    if preferred is None:
        return designs, ""
    own = [design for design in designs if _wholly_of(design.parts, preferred)]
    if not own:
        return designs, f"No design of {preferred} lenses alone was found, so none is preferred."
    best = max(design.score for design in own)
    margin = 1.0 + request.preference_margin_percent / 100.0
    kept = [
        design
        for design in designs
        if _wholly_of(design.parts, preferred)
        or (design.score[0] >= best[0] and design.score[1] > best[1] * margin)
    ]
    dropped = len(designs) - len(kept)
    return kept, (
        f"{preferred} is preferred: {dropped} design(s) with a lens of another supplier were "
        f"left out, as none is better than the best of {preferred} alone by more than "
        f"{request.preference_margin_percent:g} % (Strehl ratio "
        f"{'as built' if best[0] else 'on paper'} {best[1]:.2f})."
        if dropped
        else f"{preferred} is preferred: every design listed with another supplier's lens "
        f"beats the best of {preferred} alone by more than "
        f"{request.preference_margin_percent:g} %."
    )


def find_tube_lenses(
    request: TubeLensRequest,
    catalog: LensCatalog | None = None,
    progress: Progress | None = None,
    stop: Stop | None = None,
) -> TubeLensResult:
    """Search the catalogue for tube lenses (module docstring).

    Parameters
    ----------
    request : TubeLensRequest
        What is wanted.
    catalog : LensCatalog, optional
        The packaged catalogue if left out.
    progress : callable, optional
        Called with the fraction done (0 to 1) and what is being done.
    stop : callable, optional
        Asked often; once it returns True the search ends soon with the best of what it has
        (designs then lack their quality as built, and ``covered`` says how far it got).

    Raises
    ------
    ValueError
        If the request makes no sense, or no lens of the catalogue can be used for it. A
        request that the lenses cannot meet is not an error: the result then has no designs,
        and ``covered`` says what stood in the way.
    """
    started = time.monotonic()
    report = progress or (lambda fraction, text: None)
    stop = stop or (lambda: False)
    request = checked(request)
    if catalog is None or catalog is load_catalog():
        catalog, table = load_catalog(), lens_shape_table()  # read once, then shared
    else:
        table = LensShapeTable(catalog)
    report(0.0, "Reading the lenses")
    lenses = _lenses_for(request, table)
    shape_count = len(lenses.oriented.shapes)
    if not len(lenses.oriented):
        raise ValueError(
            f"No lens of {' or '.join(request.suppliers)} can be used: the light is "
            f"{request.clear_diameter_needed_mm:.1f} mm wide at the first lens, and lenses up to "
            f"{request.largest_diameter_mm:.1f} mm were looked at. "
            + _left_out_sentence(lenses.left_out)
        )
    covered = [
        f"{shape_count} lens shapes of {' and '.join(request.suppliers)} were searched: round "
        f"lenses with spherical surfaces, a clear diameter of at least "
        f"{CLEAR_SHARE_NEEDED * request.clear_diameter_needed_mm:.1f} mm (the light at the first "
        f"lens) and a diameter up to {request.largest_diameter_mm:.1f} mm"
        + ("" if request.any_coating else ", sold with a coating made for all the wavelengths")
        + ".",
        _left_out_sentence(lenses.left_out),
    ]

    # What share of the time each part takes, roughly: the triples and the builds
    as_built_share = 0.5 if request.as_built else 0.0
    search_share = (1.0 - as_built_share) * 0.8
    counts = list(range(request.fewest_lenses, request.most_lenses + 1))
    weights = {1: 0.01, 2: 0.05, 3: 0.94}
    total_weight = sum(weights[count] for count in counts)
    coverage: list[Coverage] = []
    candidates: list[_Candidate] = []
    done = 0.0
    for count in counts:
        share = search_share * weights[count] / total_weight
        used = lenses
        if count == 3 and len(lenses.oriented) > MOST_LENSES_FOR_TRIPLES:
            used = lenses.narrowest(MOST_LENSES_FOR_TRIPLES)
            widest = max(shape.outer_diameter_mm for shape in used.oriented.shapes)
            covered.append(
                f"Triples were tried among the {len(used.oriented.shapes)} narrowest shapes "
                f"only (up to {widest:.1f} mm diameter), as all {shape_count} would take "
                f"{(len(lenses.oriented) / len(used.oriented)) ** 3:.0f} times as long."
            )

        def tell(fraction: float, text: str, base: float = done, share: float = share) -> None:
            report(base + share * fraction, text)

        found, numbers = search(_task(request, used.oriented), count, tell, stop)
        coverage.append(numbers)
        covered.append(_coverage_sentence(numbers, len(used.oriented.shapes)))
        candidates += _candidates(found, used, request)
        done += share
        if stop():
            break
    stopped = stop()
    if stopped:
        missing = [count for count in counts if count not in [c.lens_count for c in coverage]]
        if missing:
            covered.append(
                "Stopped before designs of "
                + " and ".join(str(count) for count in missing)
                + " lenses were looked at."
            )

    report(done, "Checking the best with RayCrafter's analyses")
    achromat, achromat_note = _single_achromat(request, lenses, catalog)
    bought, bought_note = _bought_lens(request, catalog)
    comparison_notes = [note for note in (achromat_note, bought_note) if note]

    candidates.sort(key=_promise)
    wanted = math.ceil(MEASURED_PER_DESIGN * request.designs)
    shortlist = _truly_different(candidates, wanted)
    # The best of each number of lenses is wanted too: two lenses cost less than three
    for count in counts:
        of_count = [c for c in candidates if len(c.parts) == count and count > 1]
        best_of_count = _truly_different(of_count, BEST_OF_EACH_COUNT)
        shortlist += [c for c in best_of_count if c not in shortlist]
    preferred = request.preferred_supplier
    if preferred is not None:  # the preferred supplier's own best must be among them
        own = [c for c in candidates if _wholly_of(c.parts, preferred)]
        shortlist += [c for c in _truly_different(own, request.designs) if c not in shortlist]
    shortlist.sort(key=_promise)
    if stopped:
        shortlist = shortlist[: request.designs]
    check_share = (1.0 - as_built_share) - search_share
    designs: list[FoundDesign] = []
    dropped: Counter = Counter()
    clearance_mm = 1.0
    for number, candidate in enumerate(shortlist):
        if len(designs) >= request.designs and stop():  # enough to answer with
            stopped = True
            break
        report(
            done + check_share * number / max(len(shortlist), 1),
            f"Checking design {number + 1} of {len(shortlist)} with RayCrafter's analyses",
        )
        try:
            design = _measured(candidate, request, catalog)
        except ValueError:
            dropped["the lenses cannot be placed"] += 1
            continue
        reason = _why_dropped(design, request, clearance_mm)
        if reason:
            dropped[reason] += 1
        else:
            designs.append(design)
    if dropped:
        covered.append(
            "RayCrafter's own check dropped "
            + "; ".join(f"{count} design(s) where {reason}" for reason, count in dropped.items())
            + "."
        )
    done += check_share
    designs.sort(key=_promise_measured)  # the tolerance analysis takes these in this order

    if request.as_built and not stopped:
        to_build = _first_with_each_count(designs, request.designs + EXTRA_AS_BUILT)
        compared = [design for design in (achromat, bought) if design is not None]
        jobs = to_build + compared
        for number, design in enumerate(jobs):
            if stop():
                stopped = True
                break

            def tell_build(
                fraction: float, text: str, number: int = number, design: FoundDesign = design
            ) -> None:
                report(
                    done + as_built_share * (number + fraction) / len(jobs),
                    f"As built, design {number + 1} of {len(jobs)} ({design.name}): {text}",
                )

            _add_as_built(design, request, tell_build)
        if stopped:
            covered.append(
                "Stopped while the designs' quality as built was worked out: those without "
                "it are ranked behind the others, by their Strehl ratio on paper."
            )
        elif len(designs) > len(to_build):
            covered.append(
                f"The quality as built was worked out for the {len(to_build)} most promising "
                f"of {len(designs)} designs, and the list is of those."
            )
            designs = to_build
    elif stopped:
        covered.append("Stopped before the designs' quality as built was worked out.")

    designs.sort(key=lambda design: design.score, reverse=True)
    designs, preference_note = _apply_preference(designs, request)
    if preference_note:
        covered.append(preference_note)
    designs = _first_with_each_count(designs, request.designs)
    if not designs:
        covered.append(_nothing_found(request, coverage, dropped))
    elif request.as_built and not stopped:
        covered.append(
            f"Ranked by the median Strehl ratio of {request.as_built_builds} builds with the "
            f"default tolerances (each build refocused to one plane; its worst point of the "
            f"field and worst wavelength of "
            f"{', '.join(f'{w:g}' for w in as_built_wavelengths(request))} nm counts); "
            f"a build counts as good from {GOOD_STREHL:g}."
        )
    report(1.0, "Done")
    return TubeLensResult(
        request=request,
        designs=designs,
        single_achromat=achromat,
        bought_lens=bought,
        comparison_notes=comparison_notes,
        coverage=coverage,
        covered=covered,
        stopped=stopped,
        seconds=time.monotonic() - started,
    )


def _nothing_found(request: TubeLensRequest, coverage: list[Coverage], dropped: Counter) -> str:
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
