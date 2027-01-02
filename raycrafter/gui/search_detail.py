"""One design of a search looked at (#593): beside the list, and closely on a page of its own.

``DesignPane`` stands beside ``search_list.DesignList``: the chosen design's drawing, its figure in
words, six facts behind it and what to make adjustable. ``CloseLook`` has the whole width: a large
drawing with its lengths, every part, every fact, how to build it and what to know before.
"""

from __future__ import annotations

from html import escape

from PyQt6.QtCore import QEvent, QObject, Qt, pyqtSignal
from PyQt6.QtGui import QResizeEvent
from PyQt6.QtWidgets import (
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from raycrafter import palette
from raycrafter.core.search_report import (
    FOUND,
    Adjustment,
    Fact,
    Part,
    ReportedDesign,
    SearchReport,
    design_figures,
    length_words,
    nine_in_ten_words,
    practice_words,
)
from raycrafter.gui.design_drawing import DesignPicture
from raycrafter.gui.search_curve import CurveView, worst_words
from raycrafter.gui.search_list import DOT
from raycrafter.gui.search_uses import UsesMap
from raycrafter.gui.style import section_label, serif_family

BETWEEN_FIGURES = "&nbsp;\u00b7&nbsp; "
TABLE_CHANGES = (QEvent.Type.LayoutRequest, QEvent.Type.Show, QEvent.Type.Hide)
SCROLL_ROOM_PX = 22  # for the scroll bar beside the pane, and the margin before it
WIDEST_NEEDED_PX = 480  # the list beside it needs room too, in a very wide font
CURVE_PX = 300  # the figure beside the drawing
PAPER_MARGIN_PX = 18
FACTS_BESIDE = 6
FACT_COLUMNS = 3
NOTHING_TO_ADJUST = "No compensator is needed: fixed mounts will do."
FIXED_MOUNTS = "Fixed mounts will do for the rest."
WHOLE_BENCH = "Before you buy, run a tolerance analysis of the whole bench."


def adjustment_words(adjustment: Adjustment) -> str:
    """One adjustment as rich text: what, how far and how finely."""
    return (
        f"<b>{escape(adjustment.what)}</b>: \u00b1{length_words(adjustment.travel_mm)}, "
        f"set to within {length_words(adjustment.precision_mm)}."
    )


def words_label(object_name: str = "") -> QLabel:
    """A label for text that wraps, from the top left."""
    label = QLabel()
    label.setObjectName(object_name)
    label.setWordWrap(True)
    label.setTextFormat(Qt.TextFormat.RichText)
    label.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft)
    label.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Minimum)
    return label


def rule() -> QFrame:
    """A fine line across."""
    line = QFrame()
    line.setObjectName("gapsRule")
    line.setFixedHeight(1)
    return line


def empty(layout) -> None:
    """Take everything out of a layout."""
    while (item := layout.takeAt(0)) is not None:
        widget = item.widget()
        if widget is not None:
            widget.hide()
            widget.deleteLater()


def part_words(part: Part) -> str:
    """Whose part it is, and what."""
    return ", ".join(word for word in (part.maker, part.what) if word)


class FactGrid(QWidget):
    """Facts, each a small name over its value, in columns of one width."""

    def __init__(self, columns: int) -> None:
        super().__init__()
        self.columns = columns
        self.grid = QGridLayout(self)
        self.grid.setContentsMargins(0, 0, 0, 0)
        self.grid.setHorizontalSpacing(14)
        self.grid.setVerticalSpacing(7)
        for column in range(columns):
            self.grid.setColumnStretch(column, 1)

    def show_facts(self, facts: tuple[Fact, ...]) -> None:
        """Show these."""
        empty(self.grid)
        for number, fact in enumerate(facts):
            label = words_label()
            label.setText(
                f'<span style="color: {palette.TEXT_MUTED}; font-size: 11px;">{escape(fact.name)}'
                f"</span><br><b>{escape(fact.value)}</b>"
            )
            label.setToolTip(fact.detail)
            self.grid.addWidget(label, number // self.columns, number % self.columns)


class DesignPane(QFrame):
    """The design chosen in the list (see the module docstring).

    Signals
    -------
    look_closer()
    open_wanted()
    """

    look_closer = pyqtSignal()
    open_wanted = pyqtSignal()

    def __init__(self) -> None:
        super().__init__()
        self.setObjectName("searchPaper")
        self.title = section_label("", 16)
        self.title.setWordWrap(True)
        self.picture = DesignPicture(96)
        self.verdict = words_label()
        self.curve = CurveView(upright=False)
        self.uses = UsesMap()
        self.facts = FactGrid(FACT_COLUMNS)
        self.build = words_label()
        self.closer_button = QPushButton("Look closer")
        self.open_button = QPushButton("Open on the bench")
        self.open_button.setObjectName("mainButton")
        for button in (self.closer_button, self.open_button):
            button.setAutoDefault(False)

        # What does not fit a small screen, or a wide font, is scrolled to; the buttons stay.
        inside = QWidget()
        inside.setMinimumHeight(1)  # else that of its words at their narrowest, which is far more
        column = QVBoxLayout(inside)
        column.setContentsMargins(0, 0, 4, 0)
        column.setSpacing(9)
        column.addWidget(self.title)
        column.addWidget(self.picture, 1)
        column.addWidget(self.verdict)
        column.addWidget(self.curve)
        column.addWidget(self.uses)
        column.addWidget(rule())
        column.addWidget(self.facts)
        self.build_rule = rule()
        column.addWidget(self.build_rule)
        column.addWidget(self.build)
        scroller = self.scroller = QScrollArea()
        scroller.setObjectName("searchScroller")
        scroller.setWidgetResizable(True)
        scroller.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroller.setWidget(inside)
        self.curve.installEventFilter(self)

        # Of a search that simulates builds: it does so without the rest of the bench
        self.whole_bench = words_label("hintLabel")
        self.whole_bench.setText(WHOLE_BENCH)
        policy = self.whole_bench.sizePolicy()
        policy.setRetainSizeWhenHidden(True)
        self.whole_bench.setSizePolicy(policy)

        buttons = QHBoxLayout()
        buttons.addWidget(self.closer_button)
        buttons.addStretch(1)
        buttons.addWidget(self.open_button)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 12, 12, 12)
        layout.setSpacing(10)
        layout.addWidget(scroller, 1)
        layout.addWidget(self.whole_bench)
        layout.addLayout(buttons)
        self.closer_button.clicked.connect(self.look_closer)
        self.open_button.clicked.connect(self.open_wanted)

    def eventFilter(self, watched: QObject | None, event: QEvent | None) -> bool:
        """Keep the pane as wide as the table beside the curve needs: it cannot be scrolled to."""
        if watched is self.curve and event is not None and event.type() in TABLE_CHANGES:
            width = self.curve.minimumSizeHint().width() + SCROLL_ROOM_PX
            width = min(width, WIDEST_NEEDED_PX) if self.curve.isVisibleTo(self) else 0
            self.scroller.setMinimumWidth(width)
        return super().eventFilter(watched, event)

    def show_design(self, report: SearchReport, design: ReportedDesign) -> None:
        """Show this design of the report."""
        self.title.setText(design.heading)
        self.picture.show_design(design.drawing)
        self.verdict.setText(verdict_words(report, design))
        self.facts.show_facts(design.facts[:FACTS_BESIDE])
        self.build.setText(build_words(design, brief=True))
        self.whole_bench.setVisible(report.measure.in_practice)
        for widget in (self.build_rule, self.build):
            widget.setVisible(bool(self.build.text()))


def verdict_words(report: SearchReport, design: ReportedDesign) -> str:
    """The figure, how good that is, and its range, as rich text."""
    measure = report.measure
    word = measure.word(design.value)
    practice = practice_words(measure, design)
    if practice:  # the design's own figures first, and what is known of the building under them
        name = f"{escape(measure.name)} of the design"
        under = f"{practice[0].upper()}{practice[1:]}"
        figures = design_figures(measure, design)
        word, size = f"{under}: {word}" if word else under, 17
    else:
        name, figures, size = escape(measure.name), design_figures(measure, design), 21
    style = f"font-family: '{serif_family()}'; font-size: {size}px; font-weight: bold;"
    # The dots between them in the window's own font: the serif one has none, and Qt misplaces it
    large = [f'<span style="{style}">{escape(each)}</span>' for each in figures.split(DOT)]
    text = f"{BETWEEN_FIGURES.join(large)}&nbsp; {name}" + (
        (f"<br><b>{escape(word)}</b>" if practice else f": <b>{escape(word)}</b>") if word else ""
    )
    if design.low is not None and design.high is not None and report.range_words:
        low, high = measure.text(design.low), measure.text(design.high)
        limits = f"{low} to {high}" if low != high else f"{low} in every case"
        said = f"{report.range_words}: {limits}"
        if nine_in_ten_words(measure, design):
            said = f"The typical build. 9 builds in 10 reach {low}"
        text += f'<br><span style="color: {palette.TEXT_SECONDARY};">{escape(said)}</span>'
    return text


def build_words(design: ReportedDesign, brief: bool) -> str:
    """What to make adjustable, as rich text; with ``brief``, only the most useful. Empty if that
    was not worked out."""
    if not design.adjustments_known:
        return ""
    first = "Compensator: " if brief else ""
    chosen = design.adjustments[:1] if brief else design.adjustments
    lines = [first + adjustment_words(each) + f" {escape(each.gain)}" for each in chosen]
    advice = [escape(each) for each in design.advice]
    if not lines and advice:  # only what sets the focus, which the advice begins with
        lines, advice = [f"{advice[0]} {FIXED_MOUNTS}"], advice[1:]
    elif not lines:
        lines = [NOTHING_TO_ADJUST]
    if not brief:
        lines += advice
    return "".join(f'<p style="margin: 0px 0px 6px 0px;">{line}</p>' for line in lines)


class CloseLook(QWidget):
    """One design on a page of its own (see the module docstring).

    Signals
    -------
    step(int)
        The one before (-1) or behind (1) in the list is wanted.
    """

    step = pyqtSignal(int)

    def __init__(self) -> None:
        super().__init__()
        self.title = section_label("", 19)
        self.title.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.verdict = words_label()
        self.before_button = QPushButton("Previous design")
        self.after_button = QPushButton("Next design")
        for button, way in ((self.before_button, -1), (self.after_button, 1)):
            button.setAutoDefault(False)
            button.clicked.connect(lambda _checked, way=way: self.step.emit(way))
        head = QHBoxLayout()
        head.setSpacing(8)
        head.addWidget(self.title, 1)
        head.addWidget(self.before_button)
        head.addWidget(self.after_button)

        self.picture = DesignPicture(110)
        self.curve = CurveView(upright=True)
        self.curve.setFixedWidth(CURVE_PX)
        self.uses = UsesMap()
        self.shown = QHBoxLayout()
        self.shown.setSpacing(24)
        self.shown.addWidget(self.picture, 1)
        figures = QVBoxLayout()
        figures.addWidget(self.curve, 1)
        figures.addWidget(self.uses)
        self.shown.addLayout(figures)
        self.parts = QGridLayout()
        self.parts.setHorizontalSpacing(16)
        self.parts.setVerticalSpacing(5)
        self.facts = FactGrid(2)
        self.build = words_label()
        self.notes = words_label("hintLabel")

        columns = QHBoxLayout()
        columns.setSpacing(28)
        for heading, stretch, inside in (
            ("The parts", 11, self.parts),
            ("The figures", 9, self.facts),
            ("When you build it", 11, None),
        ):
            column = QVBoxLayout()
            column.setSpacing(8)
            title = section_label(heading, 15)
            column.addWidget(title)
            if inside is None:
                self.build_heading = title
                column.addWidget(self.build)
                column.addWidget(self.notes)
            elif isinstance(inside, QWidget):
                column.addWidget(inside)
            else:
                column.addLayout(inside)
            column.addStretch(1)
            columns.addLayout(column, stretch)
        self.below = QWidget()
        self.below.setLayout(columns)
        self.scroller = QScrollArea()  # as high as its words need: the drawing has the rest
        self.scroller.setObjectName("searchScroller")
        self.scroller.setWidgetResizable(True)
        self.scroller.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.scroller.setWidget(self.below)

        paper = QFrame()
        paper.setObjectName("searchPaper")
        inside_paper = QVBoxLayout(paper)
        inside_paper.setContentsMargins(PAPER_MARGIN_PX, 14, PAPER_MARGIN_PX, 14)
        inside_paper.setSpacing(10)
        inside_paper.addLayout(head)
        inside_paper.addWidget(self.verdict)
        inside_paper.addLayout(self.shown, 1)
        inside_paper.addWidget(rule())
        inside_paper.addWidget(self.scroller)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(paper)

    def show_design(self, report: SearchReport, design: ReportedDesign) -> None:
        """Show everything there is to know of this design."""
        name = design.heading
        self.title.setText(name)
        self.title.setToolTip(name)
        worst = "" if design.curve is None else worst_words(design.curve)
        self.verdict.setText(
            verdict_words(report, design)
            + f'<br><span style="color: {palette.TEXT_MUTED}; font-size: 11px;">'
            f"{escape(' '.join(filter(None, (report.measure.explanation, worst))))}</span>"
        )
        self.picture.show_design(design.drawing, design.lengths)
        self._show_parts(design)
        self.facts.show_facts(design.facts)
        self.build.setText(build_words(design, brief=False))
        self.build.setVisible(bool(self.build.text()))
        self.notes.setText("<br><br>".join(escape(note) for note in design.notes))
        self.notes.setVisible(bool(design.notes))
        self.build_heading.setVisible(bool(self.build.text() or design.notes))
        self._share_height()
        everything = report.everything
        place = everything.index(design)
        self.before_button.setEnabled(place > 0)
        self.after_button.setEnabled(place < len(everything) - 1)

    def resizeEvent(self, event: QResizeEvent | None) -> None:
        """Share the height anew."""
        super().resizeEvent(event)
        self._share_height()

    def _share_height(self) -> None:
        """Give the words the height they need, at most nearly half, and the drawing the rest."""
        layout = self.below.layout()
        assert layout is not None
        layout.activate()
        inside = self.width() - 2 * PAPER_MARGIN_PX
        needed = max(layout.heightForWidth(inside), layout.minimumSize().height()) + 4
        self.scroller.setFixedHeight(min(needed, int(0.46 * self.height())))

    def _show_parts(self, design: ReportedDesign) -> None:
        """A table: each lens, whose and what it is, and the air behind it."""
        empty(self.parts)
        for column, heading in enumerate(("", "Lens", "Air behind")):
            label = QLabel(heading)
            label.setObjectName("sliderLabel")
            self.parts.addWidget(label, 0, column)
        for number, part in enumerate(design.parts, start=1):
            place = QLabel(str(number))
            place.setObjectName("sliderLabel")
            lens = words_label()
            turned = " (turned round)" if part.turned else ""
            new = (
                f' <span style="color: {palette.TOOL_RAY};">new</span>'
                if part.is_new and design.kind == FOUND
                else ""
            )
            second = " \u00b7 ".join(word for word in (part_words(part), part.coating) if word)
            lens.setText(
                f"<b>{escape(part.part_number)}</b>{turned}{new}<br>"
                f'<span style="color: {palette.TEXT_SECONDARY}; font-size: 11px;">'
                f"{escape(second)}</span>"
            )
            air = QLabel("" if part.gap_after_mm is None else f"{part.gap_after_mm:.2f} mm")
            top = Qt.AlignmentFlag.AlignTop
            self.parts.addWidget(place, number, 0, top)
            self.parts.addWidget(lens, number, 1)
            self.parts.addWidget(air, number, 2, top | Qt.AlignmentFlag.AlignRight)
        self.parts.setColumnStretch(1, 1)
