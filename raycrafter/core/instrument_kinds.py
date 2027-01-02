"""What an instrument kind is made of (#377): its inputs, its builder and the results it shows.

A live instrument (``raycrafter.core.instruments``) is built by one *kind*: a Qt-free module
in ``raycrafter.core`` that defines an ``InstrumentKind``, e.g. ``raycrafter.core.relay_4f``.
The kind says

- which inputs the user sets (``InputSpec``: name, label, unit, limits, default, or a list of
  choices),
- how the elements are built from them (``InstrumentKind.build``: elements whose z start at 0,
  the front of the instrument; the framework puts them in place),
- which numbers it shows about itself (``InstrumentKind.results``: ``InstrumentResult``).

To add a kind: write its module with a ``KIND``, add it to ``instruments.KINDS``, and give it a
physics test. The window's Instruments menu, the agents' tools and the report then offer it.
This module has no Qt code.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass

from raycrafter.core.materials import AIR
from raycrafter.core.opening_view import OpeningView
from raycrafter.core.state import AnyElement, InstrumentInput, ScanPattern


@dataclass(frozen=True)
class InputSpec:
    """One input of an instrument kind: a number in a unit, or one of a list of choices.

    Attributes
    ----------
    name : str
        Its key in ``Instrument.inputs`` and in the agents' tools, e.g. "f1_mm".
    label : str
        What the window calls it, e.g. "f1".
    default : float or str
        Its value in a new instrument.
    unit : str
        Its unit for display, e.g. "mm" ("" for none or a choice).
    minimum, maximum : float
        The smallest and largest number allowed (unused for a choice).
    decimals : int
        Decimal places the window shows.
    choices : tuple of str
        For a choice input, the names allowed; empty for a number.
    description : str
        A few words saying what it is, e.g. "Focal length of the first lens" (the window's
        tooltip, the agents' help).
    minimum_text : str
        For a number whose minimum means something other than the number, what the window
        shows for it, e.g. "auto" ("" for none).
    choice_labels : tuple of str
        For a choice input, what the window shows for each choice, in the same order, e.g.
        "ROSS-CC-F4, designed for f/4"; empty to show the choices themselves.
    may_be_absent : bool
        True for an input added to the kind after files were saved with it: a file or part
        that lacks it opens with its default, which must build what the kind built
        before. Any other input missing from a file is refused.
    """

    name: str
    label: str
    default: InstrumentInput
    unit: str = ""
    minimum: float = -math.inf
    maximum: float = math.inf
    decimals: int = 1
    choices: tuple[str, ...] = ()
    description: str = ""
    minimum_text: str = ""
    choice_labels: tuple[str, ...] = ()
    may_be_absent: bool = False

    @property
    def is_choice(self) -> bool:
        """True if the input is one of ``choices``, not a number."""
        return bool(self.choices)

    def checked(self, value: object) -> InstrumentInput:
        """The value if it is allowed (a number as a float).

        Raises
        ------
        ValueError
            If it is not one of the choices, not a number, or outside the limits.
        """
        if self.is_choice:
            if value not in self.choices:
                allowed = ", ".join(repr(choice) for choice in self.choices)
                raise ValueError(f"{self.label} must be one of {allowed}, not {value!r}")
            return str(value)
        if isinstance(value, bool) or not isinstance(value, int | float):
            raise ValueError(f"{self.label} must be a number, not {value!r}")
        number = float(value)
        if not (self.minimum <= number <= self.maximum):  # also refuses NaN
            unit = f" {self.unit}" if self.unit else ""
            raise ValueError(
                f"{self.label} must be from {self.minimum:g} to {self.maximum:g}{unit}, "
                f"not {number:g}"
            )
        return number

    def choice_label(self, choice: str) -> str:
        """What the window shows for one of the choices (``choice_labels``, else itself)."""
        if self.choice_labels and choice in self.choices:
            return self.choice_labels[self.choices.index(choice)]
        return choice

    def text(self, value: InstrumentInput) -> str:
        """The input and its value for display, e.g. "f1 = 100 mm"."""
        if self.is_choice:
            return f"{self.label} = {self.choice_label(str(value))}"
        if self.minimum_text and value == self.minimum:
            return f"{self.label} = {self.minimum_text}"
        return f"{self.label} = {value:g} {self.unit}".rstrip()


@dataclass(frozen=True)
class InstrumentResult:
    """A number an instrument shows about itself, e.g. its magnification.

    Attributes
    ----------
    name : str
        Its key for scripts and agents, e.g. "magnification".
    label : str
        What the window calls it, e.g. "M".
    value : float
        The number.
    unit : str
        Its unit ("" for none).
    display : str
        What the window shows in place of "label = value unit", for a result that reads
        better in words, e.g. "corrector designed for f/4; mirror f/5" ("" for the usual).
    warning : bool
        True for a result that warns of a fault in the design, e.g. an element that clips
        the beam: it is shown before the others.
    """

    name: str
    label: str
    value: float
    unit: str = ""
    display: str = ""
    warning: bool = False

    def text(self) -> str:
        """The result for display, e.g. "M = -2" or "length = 600 mm"."""
        if self.display:
            return self.display
        return f"{self.label} = {self.value:.4g} {self.unit}".rstrip()


@dataclass(frozen=True)
class TelescopeOptics:
    """What an eyepiece needs to know of a telescope (#419).

    Attributes
    ----------
    focal_length_mm : float
        The telescope's effective focal length, with any corrector (mm).
    aperture_mm : float
        Its clear aperture, the diameter of its entrance pupil (mm).
    lit_field_mm : float or None
        The diameter at the focus of the field the telescope's design lights fully (mm);
        None for a design that sets no such limit.
    """

    focal_length_mm: float
    aperture_mm: float
    lit_field_mm: float | None = None


@dataclass(frozen=True)
class InstrumentLight:
    """The light an instrument is made for: one beam, which its scanners turn.

    Attributes
    ----------
    diameter_mm : float
        The beam's width where it enters.
    wavelength_nm : float
        Its wavelength.
    polarised : bool
        True for light polarised along y, for an instrument with a polarising cube.
    scan_pattern : ScanPattern
        Which combinations of two scanners' angles are fields.
    source_gap_mm : float
        How far in front of the instrument the source plane is, so that the light is seen arriving
        at a mirror.
    gaussian : bool
        True for a laser beam, whose ``diameter_mm`` is the 1/e^2 diameter; False for one that is
        evenly bright.
    """

    diameter_mm: float
    wavelength_nm: float
    polarised: bool = False
    scan_pattern: ScanPattern = ScanPattern.LINES_AND_CORNERS
    source_gap_mm: float = 0.0
    gaussian: bool = False


VALIDATION_PAGE = "https://raycrafter.org/evaluation/designs/{}/HTML_summary/index.html"


@dataclass(frozen=True)
class Publication:
    """Where a published instrument comes from, and what the window says of it before it is placed.

    Attributes
    ----------
    introduction : tuple of str
        A few short paragraphs of plain text for a microscopist: what the instrument is for, and
        what is put on the bench.
    authors, paper_title, journal : str
        The paper; ``journal`` with its volume, page and year.
    url : str
        The paper's address, a DOI link.
    licence, licence_url : str
        The licence the design is published under and the address of its text; "" if the paper
        gives none.
    validation : str
        The design's folder in the evaluation repository, e.g. "from_raycrafter/diesel2p", whose
        page compares RayCrafter with Zemax; "" if there is none.
    validation_text : str
        What was compared, in a sentence for the user.
    """

    introduction: tuple[str, ...]
    authors: str
    paper_title: str
    journal: str
    url: str
    licence: str = ""
    licence_url: str = ""
    validation: str = ""
    validation_text: str = ""

    @property
    def validation_url(self) -> str:
        """The address of the page that compares RayCrafter with Zemax ("" if there is none)."""
        return VALIDATION_PAGE.format(self.validation) if self.validation else ""

    @property
    def citation(self) -> str:
        """The paper in one line, for agents and scripts."""
        authors = self.authors.replace("\u00a0", " ")  # they keep a name on one line in the window
        return f'{authors}, "{self.paper_title}", {self.journal}'


@dataclass(frozen=True)
class InstrumentPreset:
    """One of the instruments a kind offers by name, each with inputs of its own (#605): the
    Instruments menu then opens a list of them.

    Attributes
    ----------
    title : str
        What the list calls it.
    shows : str
        One or two sentences: what it is there to show.
    facts : tuple of (str, str)
        A few key numbers, each with its name, e.g. ("Remote lens", "f 30 mm").
    kind : str
        The kind it is one of (a key of ``instruments.KINDS``): not always that of the list.
    inputs : mapping
        The inputs that differ from the kind's defaults.
    sketch : tuple of str
        What the light meets between its moving mirror and the sample, for a small drawing: "mirror",
        "objective", "lens", "cube", "scanners" and "sample", in order.
    publication : Publication or None
        The paper it comes from, and the page that compares it with Zemax.
    """

    title: str
    shows: str
    facts: tuple[tuple[str, str], ...]
    kind: str
    inputs: Mapping[str, InstrumentInput]
    sketch: tuple[str, ...] = ()
    publication: Publication | None = None


@dataclass(frozen=True)
class InstrumentCurve:
    """A curve of an instrument's panel: one quantity against another as one input sweeps.

    The stretch of it with ``y`` at or above ``threshold`` is marked, from ``marked[0]`` to
    ``marked[1]`` (None if there is none), and ``text`` says so.
    """

    x: tuple[float, ...]
    y: tuple[float, ...]
    threshold: float
    marked: tuple[float, float] | None
    text: str


@dataclass(frozen=True)
class InstrumentVerdict:
    """What an instrument's panel says of its inputs in words, and whether it is good news."""

    text: str
    is_good: bool


@dataclass(frozen=True)
class InstrumentExplorer:
    """The panel of an instrument that is there to be played with (#605): a slider or a list for
    each input, which change it at once with no Rebuild, its ``results``, and a curve.

    Attributes
    ----------
    readings : tuple of str
        The results it shows, by name, in order.
    verdict : callable
        ``verdict(inputs)``: the sentence under them.
    curve : callable
        ``curve(inputs, should_stop)``: the curve, worked out on a thread; it asks ``should_stop()``
        now and then, and returns None if that is True.
    here : callable
        ``here(results)``: the point of the plot that the present inputs are at, (x, y).
    curve_title : str
        What the plot is of.
    curve_labels : tuple of str
        What its x and y are, with their units.
    curve_limits : tuple of float
        (x from, x to, y from, y to) of the plot, which stay put as the curve changes.
    swept_input : str
        The input that the curve sweeps: changing it moves the point and not the curve.
    slider_limits : callable
        ``slider_limits(inputs)``: the smallest and largest value each number slides over, by name.
    is_used : callable
        ``is_used(name, inputs)``: False for an input that changes nothing beside the others, e.g.
        the focal length of a lens that is a catalogue part.
    """

    readings: tuple[str, ...]
    verdict: Callable[[Mapping[str, InstrumentInput]], InstrumentVerdict]
    curve: Callable[[Mapping[str, InstrumentInput], Callable[[], bool]], InstrumentCurve | None]
    here: Callable[[list[InstrumentResult]], tuple[float, float]]
    curve_title: str
    curve_labels: tuple[str, str]
    curve_limits: tuple[float, float, float, float]
    swept_input: str
    slider_limits: Callable[[Mapping[str, InstrumentInput]], dict[str, tuple[float, float]]]
    is_used: Callable[[str, Mapping[str, InstrumentInput]], bool] = lambda _name, _inputs: True


@dataclass(frozen=True)
class InstrumentKind:
    """A kind of instrument: its inputs, how it is built, and the results it shows.

    Attributes
    ----------
    name : str
        Its key, kept in files and given to the agents' tools, e.g. "relay_4f". Never change
        it once released: files name the kind by it.
    title : str
        What the window calls it, e.g. "4f relay"; also its assembly's name when placed.
    description : str
        One or two sentences on what it is, for the agents' help.
    inputs : tuple of InputSpec
        Its inputs, in the order the window shows them.
    build : callable
        ``build(inputs)``: the elements, in order along the axis, with the front of the first
        at z = 0 (two or more: they become an assembly). Raises ``ValueError`` with a reason
        for inputs that make no instrument (beyond each input's own limits).
    results : callable
        ``results(inputs)``: the list of ``InstrumentResult`` it shows.
    stop_index : int or None
        Which of its elements (by position) becomes the aperture stop, with the fields filling
        it, when it is placed on a bench that has no stop (a telescope's primary); None for
        none.
    focus_behind_mm : callable or None
        ``focus_behind_mm(inputs)``: how far behind its last element its image is (mm), for an
        instrument that forms one of its own (a telescope at prime focus). The image plane is
        put there while the instrument is the last thing on the bench. None for none.
    image_medium : str
        What is between its last element and that image, e.g. tissue behind a coverslip; put
        there when it is placed as the last thing on the bench.
    light : InstrumentLight or None
        The light it is made for, which takes the place of the bench's when it is placed as the
        first thing on the bench; the user may change it afterwards. None to leave the light as it
        is.
    publication : Publication or None
        For an instrument taken from a paper: where it comes from. The Instruments menu lists these
        last, below a divider, and shows this in place of asking for the inputs, which are on
        the context bar once it is on the bench.
    collimating_focus_behind_mm : callable or None
        ``collimating_focus_behind_mm(inputs)``: for a telescope whose ``focus_behind_mm`` is not
        the d line's paraxial focus (a refractor's is a compromise), where that focus is, which
        an eyepiece's front focal point goes on so that the d line leaves it collimated. None:
        the eyepiece goes on ``focus_behind_mm``.
    is_telescope : bool
        True for a telescope: while one is on the bench, the window shows the star pictures
        (the "Stars" and "Star test" tabs; ``has_telescope``).
    retired_inputs : tuple of str
        Names of inputs the kind no longer has: a file or part that still has them opens, and
        their values are dropped (its elements are as saved until it is rebuilt).
    summary : callable or None
        ``summary(inputs)``: a few lines on what these inputs make, which the window's dialog
        shows in place of the description and updates as they change. Raises ``ValueError``
        with the reason if they make no instrument. None to show the description.
    telescope_optics : callable or None
        ``telescope_optics(inputs)``: the ``TelescopeOptics`` of a telescope kind, which an
        eyepiece (``raycrafter.core.eyepieces.with_eyepiece``) needs; None for any other.
    assembly_name : callable or None
        ``assembly_name(inputs)``: what the instrument is called on the bench, for a kind
        whose name depends on its inputs (a cage cube's part number); None for its title.
        While the user has not renamed it, it is renamed when its inputs change.
    in_instruments_menu : bool
        False for a kind placed with a tool of its own (cage cubes, bought beam expanders,
        custom tunable lenses) rather
        than from the Instruments menu.
    single_part : bool
        True for a kind the user sees as one part, whose elements are only how it is built (a
        cage cube's openings and optic, a bought beam expander's two groups): it is listed, named
        and deleted as one, and cannot be detached, since its elements mean nothing apart.
    is_sealed : bool
        True for a single part of lenses in one housing (``core.sealed_parts``): it is mounted, and off
        its place, as one body, and light can go back through it.
    focus_gap_input : str or None
        For a sealed kind, the input that makes the gap inside it longer, mm for mm (a beam expander's
        focus ring); None if nothing does.
    bar_inputs : tuple of str
        For a single-part kind, the inputs that the context bar shows, each applied as it is
        changed: what can be adjusted on the part itself, not which part it is.
    input_limits : callable or None
        ``input_limits(inputs)``: the smallest and largest value of some inputs, by name, where they
        depend on the others (a beam expander's focus, by its part); within the ``InputSpec``'s own.
        ``build`` refuses a value outside them. None if none do.
    collimated_inputs : callable or None
        ``collimated_inputs(inputs, wavelength_nm, convergence_per_mm)``: the inputs with the part
        focused so that light of this wavelength (nm), which converges by this much where it meets the
        part (1 / the distance to its focus; 0 if parallel), leaves parallel (a beam expander); and
        why that is not quite reached, or "". ``core.part_focus`` measures the light on the bench. The
        window does this when the part is placed, and again with the context bar's Collimate. None
        if it has no such setting.
    focal_power_input : str or None
        For a single-part kind, which of its ``bar_inputs`` is a focal power in dioptres: the
        context bar then shows the focal length too, and either may be set (a tunable lens).
    inputs_in_dialog : bool
        True to have the window keep the inputs in its dialog ("Inputs…" on the context bar)
        even when there are few enough of them for the bar, e.g. the refractor, whose dialog
        shows the objective designed from them. A kind with more inputs than the bar holds
        has them in the dialog anyway.
    opens_folded : bool
        True for a kind whose bench the window opens in the folded side view (#498), because
        the straight view of its mirrors is the more confusing one (SCT, Newtonian, Hubble).
    opening_view : OpeningView or None
        The plots the window shows when it is placed from the menu; None to leave them as they are.
    return_pass : callable or None
        ``return_pass(inputs)``: for an instrument in which a mirror sends the light back through the
        elements in front of it (#605), how many elements are in front of that mirror. The light goes
        back as far as the first of them, and ``build`` makes the elements of the way back too.
    beam_diameter_mm : callable or None
        ``beam_diameter_mm(inputs)``: for an instrument whose inputs set the width of the beam that
        enters it. The bench's beam is given it when the instrument is placed first on the path,
        and again when a rebuild changes it, also behind a fold mirror put in front of it.
    presets : tuple of InstrumentPreset
        The instruments that the menu lists, in place of asking for this kind's inputs.
    explorer : InstrumentExplorer or None
        For an instrument to be played with: its panel.
    """

    name: str
    title: str
    description: str
    inputs: tuple[InputSpec, ...]
    build: Callable[[Mapping[str, InstrumentInput]], list[AnyElement]]
    results: Callable[[Mapping[str, InstrumentInput]], list[InstrumentResult]]
    stop_index: int | None = None
    focus_behind_mm: Callable[[Mapping[str, InstrumentInput]], float] | None = None
    collimating_focus_behind_mm: Callable[[Mapping[str, InstrumentInput]], float] | None = None
    is_telescope: bool = False
    retired_inputs: tuple[str, ...] = ()
    summary: Callable[[Mapping[str, InstrumentInput]], str] | None = None
    inputs_in_dialog: bool = False
    telescope_optics: Callable[[Mapping[str, InstrumentInput]], TelescopeOptics] | None = None
    assembly_name: Callable[[Mapping[str, InstrumentInput]], str] | None = None
    in_instruments_menu: bool = True
    single_part: bool = False
    is_sealed: bool = False
    focus_gap_input: str | None = None
    bar_inputs: tuple[str, ...] = ()
    input_limits: (
        Callable[[Mapping[str, InstrumentInput]], dict[str, tuple[float, float]]] | None
    ) = None
    collimated_inputs: (
        Callable[
            [Mapping[str, InstrumentInput], float, float], tuple[dict[str, InstrumentInput], str]
        ]
        | None
    ) = None
    focal_power_input: str | None = None
    opens_folded: bool = False
    opening_view: OpeningView | None = None
    image_medium: str = AIR
    light: InstrumentLight | None = None
    publication: Publication | None = None
    return_pass: Callable[[Mapping[str, InstrumentInput]], int] | None = None
    beam_diameter_mm: Callable[[Mapping[str, InstrumentInput]], float] | None = None
    presets: tuple[InstrumentPreset, ...] = ()
    explorer: InstrumentExplorer | None = None

    def default_name(self, inputs: Mapping[str, InstrumentInput]) -> str:
        """What an instrument of this kind with these inputs is called on the bench until the
        user renames it (``assembly_name``, else the title)."""
        return self.title if self.assembly_name is None else self.assembly_name(inputs)

    def input_spec(self, name: str) -> InputSpec:
        """The input called ``name``.

        Raises
        ------
        ValueError
            If the kind has no such input.
        """
        for spec in self.inputs:
            if spec.name == name:
                return spec
        known = ", ".join(spec.name for spec in self.inputs)
        raise ValueError(f"A {self.title} has no input {name!r}; its inputs are {known}")

    def default_inputs(self) -> dict[str, InstrumentInput]:
        """Every input at its default."""
        return {spec.name: spec.default for spec in self.inputs}

    def checked_inputs(
        self,
        changes: Mapping[str, object],
        current: Mapping[str, InstrumentInput] | None = None,
    ) -> dict[str, InstrumentInput]:
        """Every input: ``current`` (else the defaults) with ``changes`` made, each checked.

        Raises
        ------
        ValueError
            If a change names no input of this kind or has a value it does not allow.
        """
        inputs = dict(self.default_inputs() if current is None else current)
        for name, value in changes.items():
            inputs[name] = self.input_spec(name).checked(value)
        return inputs

    def inputs_text(self, inputs: Mapping[str, InstrumentInput]) -> str:
        """Every input and its value, e.g. "f1 = 100 mm, f2 = 200 mm, Ø = 25.4 mm"."""
        return ", ".join(spec.text(inputs[spec.name]) for spec in self.inputs)
