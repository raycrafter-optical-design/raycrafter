"""What a search for lenses tells the search window (#593): its progress and its designs.

Every search over the catalogue (tube lens, scan lens, light onto a small detector, swapping one
lens, ...) has its own request, engine and result. The window (``raycrafter.gui.search_window``)
knows none of them. It shows what is written down here, so that all searches look and work alike:

- ``SearchReport``: the designs to compare, with what stands beside them;
- ``SearchProgress``: how far a search is, and the best design so far;
- ``Search`` and ``RunningSearch``: what a search must offer. A search joins the window with one
  short adapter that has these methods and turns its own result into a ``SearchReport``.

``drawing_of`` makes the small drawing of a design from RayCrafter's own drawing code.
``report_to_plain`` and ``report_from_plain`` carry a report between processes, or to a file.

It has no Qt code.
"""

from __future__ import annotations

import copy
import types
import typing
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, fields, is_dataclass, replace
from typing import Any, Protocol

import numpy as np

from raycrafter.core import fold_path
from raycrafter.core.analysis import trace_fast
from raycrafter.core.build_fingerprint import MadeWith
from raycrafter.core.folded_drawing import FoldedDrawing, Polyline, folded_drawing
from raycrafter.core.named_designs import NamedDesign
from raycrafter.core.scanner_figures import ScannerFigures
from raycrafter.core.search_form import SearchForm
from raycrafter.core.state import OpticalState, PlacedMirror

# The kinds of design in a report
FOUND = "found"  # by the search
SIMPLE = "simple"  # what a person would try first: the design to beat
BOUGHT = "bought"  # a lens sold whole for the task
PRESENT = "present"  # the design on the bench, when one of its lenses is to be swapped
OWN = "own"  # a design of the user's, added to compare it with those found

DRAWING_RAYS = 5  # of each field, in a design's drawing
UP_DEG = 90.0  # a mirror's ``turn_deg`` that sends the light up the page
NO_VALUE = "\u2014"


@dataclass(frozen=True)
class Measure:
    """The one figure the designs are compared by.

    Attributes
    ----------
    name : str
        In plain words, e.g. "Strehl ratio".
    explanation : str
        One short line: what opticians call the figure, and how to read it.
    lowest, highest : float
        The ends of the scale it is drawn on.
    decimals : int
    unit : str
        With its space, e.g. " %"; empty for a ratio.
    higher_is_better : bool
    mark : float or None
        Where a line is drawn on the scale, such as the most that any lenses could reach.
    mark_name : str
        What that line is.
    words : tuple of (float, str)
        A word for each stretch of the scale, best first: the word of the first value that the
        figure is as good as. Empty for none.
    in_practice : bool
        True if the figure is what the tolerancing suggests in practice, so that the design's own
        (``ReportedDesign.places``) are shown before it.
    """

    name: str
    explanation: str
    lowest: float
    highest: float
    decimals: int = 2
    unit: str = ""
    higher_is_better: bool = True
    mark: float | None = None
    mark_name: str = ""
    words: tuple[tuple[float, str], ...] = ()
    in_practice: bool = False

    @property
    def limit(self) -> float | None:
        """``mark`` where it says something: not where it reads as the end of the scale."""
        if self.mark is None or self.text(self.mark) == self.text(self.highest):
            return None
        return self.mark

    def text(self, value: float | None) -> str:
        """The value with its unit; a dash if there is none."""
        if value is None or not np.isfinite(value):
            return NO_VALUE
        return f"{value:.{self.decimals}f}{self.unit}"

    def word(self, value: float | None) -> str:
        """How good the value is, in a word; empty if there is none for it."""
        if value is None or not np.isfinite(value):
            return ""
        for limit, word in self.words:
            if value >= limit if self.higher_is_better else value <= limit:
                return word
        return ""


@dataclass(frozen=True)
class Part:
    """One catalogue part of a design.

    Attributes
    ----------
    part_number, maker : str
    turned : bool
        True if it stands turned round from how the catalogue has it.
    what : str
        What it is, e.g. "achromat, f = 200 mm".
    coating : str
    gap_after_mm : float or None
        The air behind it, along the axis.
    is_new : bool
        True for the lens that was swapped in, and for the one it is to replace: the list then
        names only this one.
    """

    part_number: str
    maker: str
    turned: bool = False
    what: str = ""
    coating: str = ""
    gap_after_mm: float | None = None
    is_new: bool = False


@dataclass(frozen=True)
class Fact:
    """One figure behind the main one, e.g. ("Length", "237 mm", "first glass to image")."""

    name: str
    value: str
    detail: str = ""


@dataclass(frozen=True)
class Adjustment:
    """What to make adjustable, so that the design comes back to its best once it is built.

    Attributes
    ----------
    what : str
        What moves, e.g. "Lens 3, along the axis".
    travel_mm : float
        How far it must be able to go, either way.
    precision_mm : float
        How finely it must be set.
    gain : str
        What it brings, in a sentence; may be empty.
    """

    what: str
    travel_mm: float
    precision_mm: float
    gain: str = ""


@dataclass(frozen=True)
class Length:
    """A length marked under a design's drawing, from one z to another (mm)."""

    start_mm: float
    end_mm: float
    text: str


@dataclass(frozen=True)
class CurvePoint:
    """The measure at one angle or wavelength; None for what is not known there.

    Attributes
    ----------
    at : float
        The angle or wavelength.
    design : float or None
        The design itself, at its worst colour.
    practice, low, high : float or None
        What tolerancing suggests there, and the range of eight builds in ten.
    place_mm : float or None
        Where in the image that is, from its middle.
    """

    at: float
    design: float | None = None
    practice: float | None = None
    low: float | None = None
    high: float | None = None
    place_mm: float | None = None


ANGLE_UNIT = "\u00b0"  # of a ``Curve`` against the angle


@dataclass(frozen=True)
class Curve:
    """How the measure changes across what a design must do, for the figure beside it.

    Attributes
    ----------
    across : str
        What changes: "Angle" or "Wavelength".
    unit : str
        Put straight behind the number: "\u00b0" or " nm".
    points : tuple of CurvePoint
        In order. The first, the middle and the last angle are those whose rays are drawn.
    good : float
        The measure is good from here up.
    good_words : str
        Said at that line.
    can_be_finer : bool
        True if there is more between the points: ``Search.curve`` works it out.
    has_places : bool
        False if an angle has no place in an image, as where the light leaves parallel for an
        objective, for which an ideal lens stands on the bench.
    """

    across: str
    unit: str
    points: tuple[CurvePoint, ...]
    good: float
    good_words: str
    can_be_finer: bool = False
    has_places: bool = True


@dataclass(frozen=True)
class UseFigures:
    """A design's figures where some wavelengths share one focus, or one of them has its own (#636).

    Attributes
    ----------
    wavelengths_nm : tuple of float
    value, low, high, places, builds
        As those of ``ReportedDesign``.
    error : float
        How far the value may be off, as there are only so many builds: a standard error.
    points : tuple of CurvePoint
        Of its ``Curve``.
    """

    wavelengths_nm: tuple[float, ...]
    value: float
    low: float
    high: float
    error: float = 0.0
    places: tuple[tuple[str, float], ...] = ()
    builds: tuple[float, ...] = ()
    points: tuple[CurvePoint, ...] = ()


# The measure of the search for lenses onto a detector: light outside a lens's stated clear aperture
# does not count. The bench counts what gets through the whole glass (``core.collection``).
LIGHT_IN_A_MOUNT = "Light on the detector, in a mount"
LIGHT_INTO_THE_GUIDE = "Light into the guide, in a mount"
LIGHT_NAMES = (LIGHT_IN_A_MOUNT, LIGHT_INTO_THE_GUIDE)  # of measures that are a share of light


@dataclass(frozen=True)
class ReportedDesign:
    """One design, as the window shows it.

    Attributes
    ----------
    key : str
        Its name for the search (``Search.design``); no other design of the report has it.
    kind : str
        ``FOUND``, ``SIMPLE``, ``BOUGHT``, ``PRESENT`` or ``OWN``.
    parts : tuple of Part
        The lenses, in the order the light meets them.
    value : float or None
        The report's ``Measure``; None if it was not worked out, as when the search was ended first.
    low, high : float or None
        The range it is likely to be in: eight builds in ten, or what the coatings may do.
    places : tuple of (str, float)
        The measure of the design itself, without errors, and where each is taken: ("middle",
        0.97), ("edge", 0.85). Empty if ``value`` is all there is to say.
    drawing : FoldedDrawing
        ``drawing_of`` the design.
    tie_group : int
        Designs of one group cannot be told apart; 1 is the best group, 0 is for a design that
        stands beside the list.
    facts : tuple of Fact
        The first six are shown beside the drawing, all of them in the close look.
    adjustments : tuple of Adjustment
        The most useful first; empty if nothing needs to be adjustable.
    adjustments_known : bool
        False if the search did not work out what to make adjustable: nothing is said of it then.
    advice : tuple of str
        What else to know of setting it up, such as how the focus is set, in short sentences.
    lengths : tuple of Length
        For the close look; empty for a design with a bent path.
    notes : tuple of str
        What to know before building it.
    title : str
        For a design beside the list, what it is: "Best single lens". For one found, what sets it apart
        from the others: "Symmetric, 2 different lenses"; most have none.
    also : str
        Another lens to buy that this design stands for, as the two have the same optics.
    doubt : str
        Why its figures are not to be relied on as the others' are, in a few words: "beyond the
        maker's data (11.5\u00b0)". Empty if they are.
    curve : Curve or None
        None if the search has no such figure.
    warning : str
        What must be seen in the list already, in a few words: "light lost in the lens 33.0 %".
    in_builds : float or None
        What nine of ten simulated builds reach, where ``value`` is the design's own figure.
    builds : tuple of float
        What each simulated build reaches, a scanner being set as far as it can be; empty if they were not
        kept.
    builds_unset : tuple of float
        The same builds with the scanner left where it was put; empty without one that can be moved.
    scanner : ScannerFigures or None
        What setting the scanner does; None for a search without one.
    builds_set : tuple of float
        In searches saved before #625: the builds with the scanner set, ``builds`` being those without.
    uses : tuple of UseFigures
        Its figures with each wavelength alone, each two together and all together
        (``report_in_use``); its own are then with one wavelength at a time. Empty where all are
        judged in one focus.
    """

    key: str
    kind: str
    parts: tuple[Part, ...]
    value: float | None
    low: float | None
    high: float | None
    drawing: FoldedDrawing
    tie_group: int = 0
    facts: tuple[Fact, ...] = ()
    adjustments: tuple[Adjustment, ...] = ()
    adjustments_known: bool = True
    advice: tuple[str, ...] = ()
    lengths: tuple[Length, ...] = ()
    notes: tuple[str, ...] = ()
    title: str = ""
    also: str = ""
    doubt: str = ""
    places: tuple[tuple[str, float], ...] = ()
    curve: Curve | None = None
    warning: str = ""
    in_builds: float | None = None
    builds: tuple[float, ...] = ()
    builds_set: tuple[float, ...] = ()
    builds_unset: tuple[float, ...] = ()
    scanner: ScannerFigures | None = None
    uses: tuple[UseFigures, ...] = ()

    @property
    def lens_count(self) -> int:
        """How many lenses there are to buy."""
        return len(self.parts)

    @property
    def name(self) -> str:
        """Its part numbers, front to back."""
        return " + ".join(part.part_number for part in self.parts)

    @property
    def heading(self) -> str:
        """What it is, its part numbers, and the lens it stands for too."""
        named = f"{self.name}, or {self.also}" if self.also else self.name
        return f"{self.title}: {named}" if self.title else named

    @property
    def swapped(self) -> Part | None:
        """The one lens it is about, where only that one differs from design to design."""
        return next((part for part in self.parts if part.is_new), None)

    @property
    def makers(self) -> str:
        """Whose lenses it is made of, each once."""
        return ", ".join(dict.fromkeys(part.maker for part in self.parts))


@dataclass(frozen=True)
class LensCount:
    """The best design with one number of lenses, for quality against number of lenses.

    Attributes
    ----------
    lenses : int
    key : str
        The best design's; empty if there is none.
    words : str
        Why there is none ("not searched", "none reaches the focal length"), or what is particular
        about it.
    """

    lenses: int
    key: str = ""
    words: str = ""


@dataclass(frozen=True)
class FirstSize:
    """The best design with one size of first lens, behind an objective.

    Attributes
    ----------
    size : str
        Such as ``2"``.
    key : str
        The best design's; empty if none was found.
    """

    size: str
    key: str = ""


@dataclass(frozen=True)
class SearchReport:
    """What a search found.

    Attributes
    ----------
    asked : str
        What was asked for, in one line.
    measure : Measure
    designs : tuple of ReportedDesign
        About ten, in the order to show them: by ``tie_group``, and within a group the one to
        try first at the top.
    beside : tuple of ReportedDesign
        What they are compared with: the simple design, a bought lens, the present design.
    own : tuple of ReportedDesign
        The user's own designs, in the order they were added (``own_design_adapter``). They are in no
        ranking and change nothing in what is said of the others.
    lens_counts : tuple of LensCount
        In order; empty if every design has as many lenses, as when one is swapped.
    first_sizes : tuple of FirstSize
        Behind an objective: the sizes of the first lens, side by side; else empty.
    summary : str
        What to take from it in a sentence or two, such as how many lenses to buy; may be empty.
    range_words : str
        What the range of each design is, e.g. "The bar holds nine builds in ten."
    order_words : str
        How designs that are equally good are ordered.
    searched, left_out : tuple of str
        What was searched and what was not, in short sentences.
    stopped : bool
        True if the user ended the search early.
    why_nothing : str
        If there is no design: why.
    try_instead : tuple of (str, str)
        If there is no design, what would help: the key of the row of the form to change
        (``search_form.Row.key``), and the advice.
    """

    asked: str
    measure: Measure
    designs: tuple[ReportedDesign, ...]
    beside: tuple[ReportedDesign, ...] = ()
    lens_counts: tuple[LensCount, ...] = ()
    first_sizes: tuple[FirstSize, ...] = ()
    summary: str = ""
    range_words: str = ""
    order_words: str = ""
    searched: tuple[str, ...] = ()
    left_out: tuple[str, ...] = ()
    stopped: bool = False
    why_nothing: str = ""
    try_instead: tuple[tuple[str, str], ...] = ()
    own: tuple[ReportedDesign, ...] = ()

    @property
    def everything(self) -> tuple[ReportedDesign, ...]:
        """The designs found, then those beside them, then the user's own."""
        return self.designs + self.beside + self.own

    def find(self, key: str) -> ReportedDesign | None:
        """The design of that key, if there is one."""
        return next((design for design in self.everything if design.key == key), None)


@dataclass(frozen=True)
class SearchProgress:
    """How far a search is.

    Attributes
    ----------
    fraction : float
        0 to 1.
    stages : tuple of str
        What the search does, in order.
    stage : int
        Which of them it is at.
    doing : str
        What it is doing now, in a few words.
    seconds_left : float or None
        None while it cannot be said.
    best : ReportedDesign or None
        The best so far, with what is known of it.
    measure : Measure or None
        That of ``best``, which may be a quicker figure than the report's.
    can_finish : bool
        True once ending now would give designs.
    """

    fraction: float
    stages: tuple[str, ...]
    stage: int
    doing: str = ""
    seconds_left: float | None = None
    best: ReportedDesign | None = None
    measure: Measure | None = None
    can_finish: bool = False


@dataclass(frozen=True)
class SearchResult:
    """What a search hands back when it ends: the report to show, and each of its designs, by its
    key, as a bench: as the search judged it (``benches``) and, where that is not what is opened,
    as the versions that go on the user's bench, first the one that is shown (``on_bench``,
    ``found_on_bench``)."""

    report: SearchReport
    benches: dict[str, OpticalState]
    on_bench: dict[str, list[NamedDesign]] = field(default_factory=dict)


class RunningSearch(Protocol):
    """A search under way, in a process of its own; the window asks it for news as it runs.

    Attributes
    ----------
    search : Search
        The search that has the designs once there is a report; another run does not change them.
    made_with : MadeWith or None
        The code and the catalogue it was run with, once there is a report; None if that is not
        known.
    """

    @property
    def search(self) -> Search: ...

    @property
    def made_with(self) -> MadeWith | None: ...

    def progress(self) -> SearchProgress:
        """How far it is."""
        ...

    def finish_now(self) -> None:
        """End it soon, with the best designs so far."""
        ...

    def cancel(self) -> None:
        """End it at once, with nothing."""
        ...

    def report(self) -> SearchReport | None:
        """The result; None while it runs.

        Raises
        ------
        RuntimeError
            If the search failed, with the reason in words for the user.
        """
        ...


class RunningCurve(Protocol):
    """A design's finer curve, being worked out."""

    def curve(self) -> Curve | None:
        """The curve; None while it is worked out. Raises RuntimeError if it cannot be."""
        ...


class RunningJudge(Protocol):
    """A design of the user's own, being judged as those of a search."""

    def fraction(self) -> float:
        """How much of it is done, 0 to 1."""
        ...

    def cancel(self) -> None:
        """End it at once, with nothing."""
        ...

    def result(self) -> Any:
        """What ``Search.add_own`` takes, with the ``ReportedDesign`` as its ``design``; None while
        it is judged. Raises RuntimeError if it cannot be, with the reason for the user."""
        ...


class Search(Protocol):
    """One kind of search, for the window."""

    form: SearchForm

    def form_to_start(self) -> SearchForm:
        """``form`` as it is to be shown for the first time, which may go by the bench as it is now."""
        ...

    def start(self, values: Mapping[str, Any]) -> RunningSearch:
        """Start to search. ``values`` has every value of the form, by its box's key.

        Raises
        ------
        ValueError
            If it cannot start with these values, with the reason in words for the user.
        """
        ...

    def curve(self, design: ReportedDesign) -> RunningCurve:
        """Start to work out what lies between the points of a design's curve."""
        ...

    def judge(
        self,
        own: OpticalState,
        values: Mapping[str, Any],
        bench: Mapping[str, Any] | None,
        is_built: bool,
    ) -> RunningJudge:
        """Start to judge a design of the user's own as those of a search that has ended, which was
        started with these values and this bench. Raises ValueError if too much runs already."""
        ...

    def add_own(self, key: str, judged: Any, bench: Mapping[str, Any] | None) -> None:
        """Keep what a ``RunningJudge`` gave, with the designs of the last report."""
        ...

    def design(self, key: str) -> OpticalState:
        """The design of that key in the last report, as a bench to open."""
        ...

    def judged(self, key: str) -> OpticalState:
        """That design as the search judged it, where the bench to open is another."""
        ...

    def versions(self, key: str) -> list[NamedDesign]:
        """That design's versions to keep beside each other, the one to open first; empty if it
        has only the one."""
        ...

    def starting_bench(self, values: Mapping[str, Any]) -> OpticalState | None:
        """The design on the bench now, if a search with these values begins with it."""
        ...

    def designs_as_plain(self) -> dict[str, Any]:
        """The designs of the last report as plain data, to be saved."""
        ...

    def with_designs(
        self, plain: Mapping[str, Any], values: Mapping[str, Any], bench: OpticalState | None
    ) -> Search:
        """This search with designs that were saved as ``designs_as_plain`` had them; ``values``
        and ``bench`` are those it was started with. Raises ValueError, TypeError or KeyError if they cannot
        be read."""
        ...


def design_figures(measure: Measure, design: ReportedDesign, brief: bool = False) -> str:
    """The figures of the design itself, each with its place: "0.97 middle \u00b7 0.85 edge"; its
    one value if it has no places. With ``brief``, only the first and the last of them."""
    places = design.places
    if not places:
        return measure.text(design.value)
    if brief and len(places) > 2:
        places = (places[0], places[-1])
    return " \u00b7 ".join(f"{measure.text(value)} {where}".strip() for where, value in places)


def practice_words(measure: Measure, design: ReportedDesign, brief: bool = False) -> str:
    """What the tolerancing suggests, in the words used everywhere; empty for another measure. With
    ``brief``, for a narrow place where the whole sentence stands beside it; a figure in doubt
    (``ReportedDesign.doubt``) then has a question mark."""
    if design.in_builds is not None:
        reach = measure.text(design.in_builds)
        return f"9 builds in 10: {reach}" if brief else f"nine builds in ten reach {reach}"
    if not measure.in_practice:
        return ""
    if design.value is None:
        return f"not toleranced, {design.doubt}" if design.doubt and not brief else "not toleranced"
    if brief:
        return f"{measure.text(design.value)} in practice" + ("?" if design.doubt else "")
    said = f"{measure.text(design.value)} in practice"
    return f"{said}, {design.doubt}" if design.doubt else said


def nine_in_ten_words(measure: Measure, design: ReportedDesign) -> str:
    """What nine simulated builds in ten reach, the figure that a tolerance report begins with; empty
    if there were none."""
    if not measure.in_practice or design.low is None or not design.builds:
        return ""
    return f"{measure.text(design.low)} in 9 of 10"


def length_words(length_mm: float) -> str:
    """A length to set something by: "2 mm", "0.5 mm", or "80 \u00b5m" below a tenth."""
    if length_mm < 0.095:
        return f"{1000.0 * length_mm:.0f}\u00a0\u00b5m"
    return f"{length_mm:.1f}\u00a0mm" if length_mm < 9.95 else f"{length_mm:.0f}\u00a0mm"


def drawing_of(
    state: OpticalState,
    wavelength_nm: float | None = None,
    with_image: bool = True,
    straight: bool = False,
) -> FoldedDrawing:
    """A design's drawing: the parts true to scale and a few rays of each field. A bent path is
    turned so that its last leg runs to the right, as drawings are wider than high.

    Parameters
    ----------
    state : OpticalState
        The design; it is not changed.
    wavelength_nm : float, optional
        Draw only the beams of this wavelength, where those of the others lie over them.
    with_image : bool
        False to leave out the image plane, for a design whose light ends parallel.
    straight : bool
        True to draw the path unfolded: it takes far less height in a list.
    """
    drawn = copy.deepcopy(state)
    if wavelength_nm is not None:
        kept = [light for light in drawn.fields if light.wavelength_nm == wavelength_nm]
        if kept:
            drawn.fields = kept
            drawn.selected_field_index = 0
    trace = trace_fast(drawn, ray_count=DRAWING_RAYS, exact_lit_pupil=False)
    if not straight and not fold_path.is_in_side_plane(
        drawn
    ):  # as a pair of scan mirrors: folded flat instead
        mirrors = [each for each in drawn.elements if isinstance(each, PlacedMirror)]
        for number, mirror in enumerate(mirrors):
            mirror.turn_deg = UP_DEG if number % 2 == 0 else -UP_DEG
    drawing = folded_drawing(
        drawn, trace.paths, trace.aperture_open_diameters_mm, straight=straight
    )
    # Where parallel light starts says nothing; a guide or an object is drawn as wide as it shines
    starts = np.array([[ray[0][0], ray[1][0]] for rays in drawing.rays for ray in rays])
    source = (
        []
        if not len(starts)
        else [(starts[[0, 0], 0], np.array([starts[:, 1].min(), starts[:, 1].max()]))]
    )
    drawing = levelled(replace(drawing, source=source if drawn.has_finite_object else []))
    return drawing if with_image else replace(drawing, image=None)


def is_bent(drawing: FoldedDrawing) -> bool:
    """True if the axis of a drawing turns anywhere."""
    if drawing.axis is None:
        return False
    along, up = drawing.axis
    return bool(np.ptp(up) > 1e-6 or np.any(np.diff(along) < 0.0))


def drawn_straight(report: SearchReport, bench_of: Callable[[str], OpticalState]) -> SearchReport:
    """A saved report with its bent drawings made again straight, from the benches of its designs:
    until December 2026 the searches for light saved them folded."""

    def redrawn(design: ReportedDesign) -> ReportedDesign:
        if design.drawing is None or not is_bent(design.drawing):
            return design
        return replace(design, drawing=drawing_of(bench_of(design.key), straight=True))

    changed: dict[str, Any] = {}
    for each in fields(report):
        value = getattr(report, each.name)
        if isinstance(value, tuple) and value and isinstance(value[0], ReportedDesign):
            changed[each.name] = tuple(redrawn(design) for design in value)
    return replace(report, **changed)


def levelled(drawing: FoldedDrawing) -> FoldedDrawing:
    """The drawing turned so that the last leg of its axis runs to the right; as it is, if it does
    already."""
    if drawing.axis is None:
        return drawing
    along, up = (float(np.diff(each)[-1]) for each in drawing.axis)
    length = np.hypot(along, up)
    if length == 0.0 or up == 0.0 and along > 0.0:
        return drawing
    cosine, sine = along / length, up / length

    def turned(piece: Polyline) -> Polyline:
        across, height = piece
        return cosine * across + sine * height, cosine * height - sine * across

    def all_turned(pieces: list[Polyline]) -> list[Polyline]:
        return [turned(piece) for piece in pieces]

    return replace(
        drawing,
        elements=[
            replace(
                element,
                bodies=all_turned(element.bodies),
                lines=all_turned(element.lines),
                thin_lines=all_turned(element.thin_lines),
                stamp=None,  # a name stamped across a box would lie on its side
            )
            for element in drawing.elements
        ],
        rays=[all_turned(field) for field in drawing.rays],
        axis=turned(drawing.axis),
        source=all_turned(drawing.source),
        image=None if drawing.image is None else turned(drawing.image),
        detector=None if drawing.detector is None else turned(drawing.detector),
        housing=all_turned(drawing.housing),
    )


# ---------------------------------------------------------------- plain data


def report_to_plain(report: SearchReport) -> dict:
    """A report as plain data, for JSON or another process. Drawings are kept to 0.01 mm."""
    return _to_plain(report)


def report_from_plain(plain: dict) -> SearchReport:
    """The report that ``report_to_plain`` was given."""
    return _from_plain(SearchReport, plain)


def design_to_plain(design: ReportedDesign) -> dict:
    """One design as plain data (see ``report_to_plain``)."""
    return _to_plain(design)


def design_from_plain(plain: dict) -> ReportedDesign:
    """The design that ``design_to_plain`` was given."""
    return _from_plain(ReportedDesign, plain)


def drawing_to_plain(drawing: FoldedDrawing) -> dict:
    """A drawing as plain data (see ``report_to_plain``)."""
    return _to_plain(drawing)


def drawing_from_plain(plain: dict) -> FoldedDrawing:
    """The drawing that ``drawing_to_plain`` was given."""
    return _from_plain(FoldedDrawing, plain)


def progress_to_plain(progress: SearchProgress) -> dict:
    """A search's progress as plain data (see ``report_to_plain``)."""
    return _to_plain(progress)


def progress_from_plain(plain: dict) -> SearchProgress:
    """The progress that ``progress_to_plain`` was given."""
    return _from_plain(SearchProgress, plain)


def _to_plain(value: Any) -> Any:
    if is_dataclass(value):
        return {each.name: _to_plain(getattr(value, each.name)) for each in fields(value)}
    if isinstance(value, np.ndarray):
        return [None if not np.isfinite(number) else round(float(number), 2) for number in value]
    if isinstance(value, (list, tuple)):
        return [_to_plain(item) for item in value]
    return value.item() if isinstance(value, np.generic) else value


# How results saved until December 2026 say it, and how it is said now
OLD_WORDS = (
    ("what tolerancing suggests in practice", "the Strehl ratio in practice"),
    ("What tolerancing suggests in practice", "Strehl ratios in practice"),
    ("tolerancing suggests ", ""),
)


PLAIN_KINDS: dict[Any, tuple[type, ...]] = {
    float: (int, float),
    int: (int,),
    str: (str,),
    bool: (bool,),
}


def _from_plain(kind: Any, plain: Any) -> Any:
    """Plain data as the type that a dataclass's annotation asks for."""
    if plain is None:
        return None
    origin, arguments = typing.get_origin(kind), typing.get_args(kind)
    if origin in (types.UnionType, typing.Union):
        return _from_plain(next(each for each in arguments if each is not type(None)), plain)
    if is_dataclass(kind):
        hints = typing.get_type_hints(kind)
        # What a later version has added is passed over
        values = {
            name: _from_plain(hints[name], item) for name, item in plain.items() if name in hints
        }
        return typing.cast(type, kind)(**values)
    if kind is np.ndarray:
        return np.array([np.nan if number is None else number for number in plain], dtype=float)
    if origin is list:
        return [_from_plain(arguments[0], item) for item in plain]
    if origin is tuple:
        if len(arguments) == 2 and arguments[1] is Ellipsis:
            return tuple(_from_plain(arguments[0], item) for item in plain)
        return tuple(_from_plain(each, item) for each, item in zip(arguments, plain, strict=True))
    wanted = PLAIN_KINDS.get(kind)
    if wanted is not None and not isinstance(plain, wanted):
        raise ValueError(f"{str(plain)[:40]!r} stands where a {kind.__name__} should")
    if isinstance(plain, str):
        for old, new in OLD_WORDS:
            plain = plain.replace(old, new)
    return plain
