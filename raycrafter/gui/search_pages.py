"""The first page of the search window, the page while it searches, and the page when nothing was
found (#593). The others are in ``search_values``, ``search_list`` and ``search_detail``.
"""

from __future__ import annotations

import gzip
import json
from html import escape
from pathlib import Path

from PyQt6.QtCore import QPointF, QRectF, QSize, Qt, pyqtSignal
from PyQt6.QtGui import QColor, QEnterEvent, QFont, QKeyEvent, QPainter, QPaintEvent, QPen
from PyQt6.QtWidgets import (
    QAbstractButton,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QProgressBar,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from raycrafter import palette
from raycrafter.core.folded_drawing import FoldedDrawing
from raycrafter.core.search_form import SearchForm
from raycrafter.core.search_report import (
    SearchProgress,
    SearchReport,
    design_figures,
    drawing_from_plain,
    practice_words,
)
from raycrafter.gui.design_drawing import DesignPicture, paint_design
from raycrafter.gui.own_designs import OwnDesignPanel
from raycrafter.gui.search_detail import words_label
from raycrafter.gui.style import section_label, serif_family

MOST_IN_TWO_ROWS = 6  # cards in rows of three; four stand two and two, and more in rows of four
# How many lines the sentence of a card may need, for cards at least this wide
SENTENCE_LINES = ((290, 2), (262, 3), (0, 4))
LINE_PX = 16
LARGEST_CARD = QSize(440, 340)
GREYED_OPACITY = 0.3  # of the drawing on a card that cannot be chosen
NONE_YET = "None yet: the first shows here once it has been checked."
SWAP_WORDS = (
    "For a better lens in the place of one on your bench, right-click that lens and choose "
    "<b>Find a better lens\u2026</b>"
)
NO_DESIGN, NOTHING_YET = "No design does all of this", "Nothing found yet"
PROGRESS_STEPS = 1000
ARROWS: dict[int, tuple[int, int]] = {  # from card to card: along a row, and down
    Qt.Key.Key_Right: (1, 0),
    Qt.Key.Key_Left: (-1, 0),
    Qt.Key.Key_Down: (0, 1),
    Qt.Key.Key_Up: (0, -1),
}
DRAWINGS_PATH = Path(__file__).parent / "assets/search_drawings.json.gz"


def first_page_drawings() -> dict[str, tuple[FoldedDrawing, int | None]]:
    """The first page's drawings, by the keys of the forms, each with the element pointed out in it
    (``scripts/make_search_drawings.py`` makes them)."""
    plain = json.loads(gzip.decompress(DRAWINGS_PATH.read_bytes()))
    return {
        key: (drawing_from_plain(each["drawing"]), each["chosen"]) for key, each in plain.items()
    }


class ChoiceCard(QAbstractButton):
    """One search to choose, or a family of them: its drawing, its name and what it does.

    The card that Enter would choose is lit, and the pointer takes that with it: never two at once.
    One that the bench lacks something for is greyed, and says what (``SearchForm.missing``).
    """

    def __init__(self, form: SearchForm, drawing: FoldedDrawing | None, chosen: int | None) -> None:
        super().__init__()
        self.form, self.drawing, self.chosen = form, drawing, chosen
        self.sentence = ""
        self.setText(form.name if form.family is None else form.family.name)
        self.setMinimumSize(238, 190)
        self.setMaximumSize(LARGEST_CARD)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.look_again()

    def look_again(self) -> None:
        """Grey the card if the bench lacks something for its search, or take it back."""
        form = self.form
        missing = form.missing()
        self.sentence = missing or (form.sentence if form.family is None else form.family.sentence)
        self.setAccessibleDescription(self.sentence)
        self.setEnabled(not missing)
        self.setCursor(Qt.CursorShape.ArrowCursor if missing else Qt.CursorShape.PointingHandCursor)
        self.update()

    def enterEvent(self, event: QEnterEvent | None) -> None:
        """The pointer moves the keyboard's place here, from the card or button that had it."""
        super().enterEvent(event)
        before = self._focused()
        self.setFocus(Qt.FocusReason.MouseFocusReason)
        for widget in (before, self):  # a window in the background tells neither
            if widget is not None:
                widget.update()

    def _focused(self) -> QWidget | None:
        """What has the keyboard's place in this window, also while another window is in front."""
        window = self.window()
        return None if window is None else window.focusWidget()

    def keyPressEvent(self, event: QKeyEvent | None) -> None:
        """Enter chooses, as the space bar does."""
        if event is not None and event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            self.click()
        elif event is not None and event.key() in ARROWS:
            event.ignore()  # for the page: a button would go to the next one, not the one below
        else:
            super().keyPressEvent(event)

    def paintEvent(self, event: QPaintEvent | None) -> None:
        """A sheet of paper with the drawing above the words."""
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        lit = self._focused() is self
        painter.setBrush(QColor(palette.MEDALLION if lit else palette.PAPER))
        painter.setPen(QPen(QColor(palette.ACCENT if lit else palette.BORDER), 1.6 if lit else 1.0))
        box = QRectF(self.rect()).adjusted(1, 1, -1, -1)
        painter.drawRoundedRect(box, 8, 8)
        inside = box.adjusted(18, 12, -18, -12)
        lines = next(lines for least_px, lines in SENTENCE_LINES if self.width() >= least_px)
        words_px = 30 + LINE_PX * lines
        if self.drawing is not None:
            room = inside.adjusted(4, 4, -4, -words_px - 8)
            painter.setOpacity(1.0 if self.isEnabled() else GREYED_OPACITY)
            paint_design(painter, self.drawing, room, chosen=self.chosen)
            painter.setOpacity(1.0)
        serif = QFont(serif_family())
        serif.setPixelSize(18)
        serif.setBold(True)
        painter.setFont(serif)
        painter.setPen(QColor(palette.TEXT if self.isEnabled() else palette.TEXT_MUTED))
        name = QRectF(inside.left(), inside.bottom() - words_px, inside.width(), 24)
        while serif.pixelSize() > 13 and painter.fontMetrics().horizontalAdvance(self.text()) > int(
            name.width()
        ):
            serif.setPixelSize(serif.pixelSize() - 1)  # a long name on a narrow card
            painter.setFont(serif)
        painter.drawText(
            name, Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, self.text()
        )
        painter.setFont(self.font())
        painter.setPen(QColor(palette.TEXT_SECONDARY))
        sentence = QRectF(
            inside.left(), inside.bottom() - words_px + 25, inside.width(), words_px - 25
        )
        painter.drawText(
            sentence,
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop | Qt.TextFlag.TextWordWrap,
            self.sentence,
        )
        painter.end()


class ChoosePage(QWidget):
    """What can be searched for, as cards; the arrow keys go from one to the next.

    Signals
    -------
    chosen(str)
        The key of the form of the search that was chosen; of a family, that of its first.
    """

    chosen = pyqtSignal(str)

    def __init__(
        self, forms: list[SearchForm], drawings: dict[str, tuple[FoldedDrawing, int | None]]
    ) -> None:
        super().__init__()
        self.cards: list[ChoiceCard] = []
        # A family has one card, in the place of its first
        forms = [
            form for form in forms if form.family is None or form.family.choices[0][0] == form.key
        ]
        most = 3 if len(forms) <= MOST_IN_TWO_ROWS else 4
        self.columns = 2 if len(forms) == 4 else min(max(len(forms), 1), most)
        self.swap_words = words_label("sliderLabel")
        self.swap_words.setText(SWAP_WORDS)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(12)
        grid = QGridLayout()
        layout.addLayout(grid, 1)
        layout.addWidget(self.swap_words)
        grid.setSpacing(14)
        for number, form in enumerate(forms):
            drawing, pointed_out = drawings.get(form.key, (None, None))
            card = ChoiceCard(form, drawing, pointed_out)
            card.clicked.connect(lambda _checked, key=form.key: self.chosen.emit(key))
            grid.addWidget(card, number // self.columns, 1 + number % self.columns)
            self.cards.append(card)
        for column in range(self.columns + 2):  # the outer two are empty: they keep a few together
            grid.setColumnStretch(column, 100 if 0 < column <= self.columns else 1)

    def keyPressEvent(self, event: QKeyEvent | None) -> None:
        """The arrow keys go from card to card."""
        arrow = ARROWS.get(event.key()) if event is not None else None
        now = next((n for n, card in enumerate(self.cards) if card.hasFocus()), None)
        if arrow is None or now is None:
            super().keyPressEvent(event)
            return
        step = arrow[0] + self.columns * arrow[1]
        there = now + step
        while 0 <= there < len(self.cards) and not self.cards[there].isEnabled():
            there += step  # past one that cannot be chosen
        if 0 <= there < len(self.cards):
            self.cards[there].setFocus(Qt.FocusReason.TabFocusReason)

    def look_again(self) -> None:
        """Bring the cards up to date with the bench, which may have changed meanwhile."""
        for card in self.cards:
            card.look_again()


class StageList(QWidget):
    """What the search does, one under the other: done, under way, still to come."""

    ROW_PX = 30

    def __init__(self) -> None:
        super().__init__()
        self.stages: tuple[str, ...] = ()
        self.stage = 0

    def show_stage(self, stages: tuple[str, ...], stage: int) -> None:
        """Show these stages, the one at ``stage`` under way."""
        self.stages, self.stage = stages, stage
        self.setMinimumHeight(self.ROW_PX * len(stages))
        self.setAccessibleName(stages[stage] if stages else "")
        self.update()

    def paintEvent(self, event: QPaintEvent | None) -> None:
        """A tick, a full dot or an open one before each."""
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        for number, name in enumerate(self.stages):
            middle = self.ROW_PX * (number + 0.5)
            done, now = number < self.stage, number == self.stage
            colour = QColor(
                palette.TEXT if now else palette.TEXT_SECONDARY if done else palette.TEXT_MUTED
            )
            if done:
                painter.setPen(QPen(QColor(palette.IMAGE), 2.0, cap=Qt.PenCapStyle.RoundCap))
                painter.drawPolyline(
                    [QPointF(4, middle), QPointF(8, middle + 4), QPointF(15, middle - 5)]
                )
            else:
                painter.setPen(QPen(QColor(palette.ACCENT if now else palette.BORDER), 1.4))
                painter.setBrush(QColor(palette.ACCENT if now else palette.PAPER))
                painter.drawEllipse(QPointF(9.5, middle), 4.5, 4.5)
            font = QFont(self.font())
            font.setBold(now)
            painter.setFont(font)
            painter.setPen(colour)
            box = QRectF(26, middle - 0.5 * self.ROW_PX, self.width() - 26, self.ROW_PX)
            painter.drawText(box, Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, name)
        painter.end()


def time_left_text(progress: SearchProgress) -> str:
    """The time left in words that do not jump about. An early estimate may be far too short, so
    "nearly done" is for the last stage only."""
    seconds = progress.seconds_left
    if seconds is None:
        return "Working out how long it takes"
    is_last_stage = progress.stage >= len(progress.stages) - 1
    if seconds < 10:
        return "Nearly done" if is_last_stage else "Less than a minute left"
    if seconds < 50:
        return f"About {10 * round(seconds / 10)} seconds left"
    minutes = max(1, round(seconds / 60))
    return f"About {minutes} minute{'' if minutes == 1 else 's'} left"


class RunningPage(QWidget):
    """How far the search is, what it is doing, and the best design so far."""

    def __init__(self) -> None:
        super().__init__()
        self.stages = StageList()
        self.stages.setMinimumWidth(270)
        self.time_left = section_label("", 19)
        self.doing = words_label()
        self.bar = QProgressBar()
        self.bar.setObjectName("gapsBar")
        self.bar.setRange(0, PROGRESS_STEPS)
        self.bar.setTextVisible(False)
        self.bar.setFixedHeight(12)
        self.best_title = section_label("The best so far", 17)
        self.best_name = words_label()
        self.picture = DesignPicture(150)
        self.own_designs = OwnDesignPanel()
        self.free_words = words_label("hintLabel")
        self.free_words.setText(
            "You can go on working in the main window, and even close this one: the search goes on."
            " Nothing on your bench changes."
        )

        left = QVBoxLayout()
        left.setSpacing(10)
        left.addWidget(section_label("What it does", 17))
        left.addWidget(self.stages)
        left.addStretch(1)
        left.addWidget(self.own_designs)
        left.addWidget(self.free_words)

        paper = QFrame()
        paper.setObjectName("searchPaper")
        best = QVBoxLayout(paper)
        best.setContentsMargins(18, 14, 18, 14)
        best.setSpacing(8)
        best.addWidget(self.best_title)
        best.addWidget(self.best_name)
        best.addWidget(self.picture, 1)

        middle = QHBoxLayout()
        middle.setSpacing(24)
        middle.addLayout(left, 3)
        middle.addWidget(paper, 8)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 4, 0, 0)
        layout.setSpacing(10)
        layout.addWidget(self.time_left)
        layout.addWidget(self.bar)
        layout.addWidget(self.doing)
        layout.addSpacing(6)
        layout.addLayout(middle, 1)

    def show_progress(self, progress: SearchProgress) -> None:
        """Show how far it is."""
        self.stages.show_stage(progress.stages, progress.stage)
        self.bar.setValue(round(PROGRESS_STEPS * progress.fraction))
        self.time_left.setText(time_left_text(progress))
        stage = progress.stages[progress.stage] if progress.stages else ""
        self.doing.setText(": ".join(escape(word) for word in (stage, progress.doing) if word))
        best = progress.best
        if best is None:
            self.best_name.setText(NONE_YET)
            self.picture.show_design(None)
            return
        text = f"<b>{escape(best.name)}</b>"
        if progress.measure is not None and best.value is not None:
            measure = progress.measure
            word, practice = measure.word(best.value), practice_words(measure, best)
            text += f"<br>{escape(measure.name)}: {escape(design_figures(measure, best))}"
            text += f"; {practice}" if practice else ""
            text += f", {escape(word)}" if word and (practice or not best.places) else ""
        self.best_name.setText(text)
        self.picture.show_design(best.drawing)


class NothingPage(QWidget):
    """Why nothing was found, and what would help: each advice leads to its value in the form.

    Signals
    -------
    change_wanted(str)
        The key of the row of the form to go to.
    beside_wanted()
        Show what the designs would have been compared with.
    """

    change_wanted = pyqtSignal(str)
    beside_wanted = pyqtSignal()

    def __init__(self) -> None:
        super().__init__()
        self.why = words_label()
        self.searched = words_label("hintLabel")
        self.advice = QGridLayout()
        self.advice.setHorizontalSpacing(16)
        self.advice.setVerticalSpacing(8)
        self.advice.setColumnStretch(0, 1)
        self.buttons: list[QPushButton] = []
        paper = QFrame()
        paper.setObjectName("searchPaper")
        paper.setMaximumWidth(760)
        inside = QVBoxLayout(paper)
        inside.setContentsMargins(30, 26, 30, 26)
        inside.setSpacing(12)
        self.title = section_label(NO_DESIGN, 22)
        self.help_title = section_label("What would help", 17)
        inside.addWidget(self.title)
        inside.addWidget(self.why)
        inside.addSpacing(8)
        inside.addWidget(self.help_title)
        inside.addLayout(self.advice)
        self.beside_button = QPushButton("Show designs to compare with")
        self.beside_button.setAutoDefault(False)
        self.beside_button.clicked.connect(self.beside_wanted)
        inside.addWidget(self.beside_button, 0, Qt.AlignmentFlag.AlignLeft)
        inside.addSpacing(8)
        inside.addWidget(self.searched)
        layout = QVBoxLayout(self)
        layout.addStretch(2)
        row = QHBoxLayout()
        row.addStretch(1)
        row.addWidget(paper, 6)
        row.addStretch(1)
        layout.addLayout(row)
        layout.addStretch(3)

    def show_report(self, report: SearchReport, names: dict[str, str]) -> None:
        """Say why, and what would help. ``names`` are those of the form's rows, by key."""
        self.title.setText(NOTHING_YET if report.stopped else NO_DESIGN)
        self.why.setText(escape(report.why_nothing))
        self.help_title.setVisible(bool(report.try_instead))
        self.beside_button.setVisible(bool(report.beside or report.own))
        self.searched.setText(" ".join(escape(line) for line in report.searched))
        while (item := self.advice.takeAt(0)) is not None:
            widget = item.widget()
            if widget is not None:
                widget.deleteLater()
        self.buttons = []
        for number, (key, words) in enumerate(report.try_instead):
            label = QLabel(words)
            label.setWordWrap(True)
            button = QPushButton("Change")
            button.setToolTip(names.get(key, ""))
            button.setAccessibleName(f"Change: {names.get(key, '')}")
            button.setAutoDefault(False)
            button.clicked.connect(lambda _checked, key=key: self.change_wanted.emit(key))
            self.advice.addWidget(label, number, 0)
            self.advice.addWidget(button, number, 1)
            self.buttons.append(button)
