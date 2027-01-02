"""The second page of the search window (#593): a few values, with a drawing of what they mean.

``ValuesPage`` draws any ``core.search_form.SearchForm``: the rows that must be right, the others
folded away under "More choices", and beside them the form's sketch, which follows the typing, and
what can be said before the search. Opening "More choices" moves nothing else. A value that makes
no sense is said beside its own row, and the search cannot be started until it is put right.
"""

from __future__ import annotations

from collections.abc import Callable
from functools import partial
from typing import Any

from PyQt6.QtCore import QEvent, QPointF, QSize, Qt, pyqtSignal
from PyQt6.QtGui import QColor, QIcon, QPainter, QPixmap, QPolygonF, QResizeEvent
from PyQt6.QtWidgets import (
    QAbstractButton,
    QAbstractSpinBox,
    QButtonGroup,
    QCheckBox,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from raycrafter import palette
from raycrafter.core.design_fingerprint import plain_values
from raycrafter.core.detector_parts import own_plain
from raycrafter.core.search_coverage import coverage_words
from raycrafter.core.search_form import (
    CHOICE,
    HOUSING,
    JOINED,
    NUMBER,
    TEXT,
    TICK,
    Box,
    Row,
    SearchForm,
)
from raycrafter.core.state import detector_from_dict
from raycrafter.gui.bar_controls import BOX_HEIGHT_PX, SLIM_PROPERTY, drop_down, number_box
from raycrafter.gui.current_first_combo import CurrentFirstComboBox
from raycrafter.gui.housing_dialog import HousingDialog
from raycrafter.gui.search_sketch_view import SketchView
from raycrafter.gui.style import check_box, section_label

NUMBER_WIDTH_PX = 104
TEXT_WIDTH_PX = 150
CHOICE_PADDING_PX = 46  # a drop-down's edges and arrow, beside its longest text
ROW_HEIGHT_PX = 30
JOINED_WIDTH_PX = 34
SCROLL_BAR_PX = 12
WIDEST_FORM_PX = 640
FORM_WIDTH_PX = 548
FOLD_ICON_PX = 12
FILLING_ROUNDS = 4

WRONG_STYLE = f"color: {palette.WARNING_TEXT};"  # of words that say what is wrong


def fold_icon(is_open: bool) -> QIcon:
    """The small triangle of something folded: to the right when closed, down when open."""
    scale = 4
    pixmap = QPixmap(FOLD_ICON_PX * scale, FOLD_ICON_PX * scale)
    pixmap.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    painter.scale(scale, scale)
    painter.setPen(Qt.PenStyle.NoPen)
    painter.setBrush(QColor(palette.TEXT_SECONDARY))
    corners = [(1.5, 3.5), (10.5, 3.5), (6, 9)] if is_open else [(3.5, 1.5), (3.5, 10.5), (9, 6)]
    painter.drawPolygon(QPolygonF([QPointF(x, y) for x, y in corners]))
    painter.end()
    return QIcon(pixmap)


def fit_to_longest(combo: CurrentFirstComboBox) -> None:
    """Make a drop-down as wide as its longest entry needs."""
    metrics = combo.fontMetrics()
    longest = max(metrics.horizontalAdvance(combo.itemText(n)) for n in range(combo.count()))
    combo.setFixedWidth(longest + CHOICE_PADDING_PX)


def _are_alike(wanted: dict[str, Any], now: dict[str, Any]) -> bool:
    """True if each of the wanted values is what it is now. A file has lists for the tuples of a
    detector's sizes."""
    return all(plain_values(now[key]) == plain_values(value) for key, value in wanted.items())


class _BoxWidget:
    """One box of a row on the screen: its widget, and how to read and set its value."""

    def __init__(self, box: Box, changed: Callable[[], None]) -> None:
        self.box = box
        self.is_typed = False  # by the user: it then follows no other value (``Box.follows``)
        self.is_ours = True  # while the program changes it
        self.lowered_from: Any = None  # the user's choice while it cannot be used (``Box.refused``)
        self.words: QLabel | None = None  # those in front of it
        self.widget: QWidget
        self.value: Callable[[], Any]
        self.set_value: Callable[[Any], object]
        if box.kind == NUMBER:
            number = number_box(NUMBER_WIDTH_PX, box.limits, box.decimals, box.unit)
            number.setSpecialValueText(box.empty)
            number.setPrefix(box.sign)
            number.setKeyboardTracking(True)  # the drawing follows the typing
            number.valueChanged.connect(self._typed)  # before the form asks what follows what
            number.valueChanged.connect(changed)
            self.widget, self.value, self.set_value = number, number.value, number.setValue
        elif box.kind == CHOICE:
            self._make_choice(changed)
        elif box.kind == JOINED:
            self._make_joined(changed)
        elif box.kind == TICK:
            tick = check_box(box.text)
            tick.toggled.connect(changed)
            self.widget, self.value, self.set_value = tick, tick.isChecked, tick.setChecked
        elif box.kind == HOUSING:
            self._make_housing(changed)
        else:
            assert box.kind == TEXT
            line = QLineEdit()
            line.setFixedSize(TEXT_WIDTH_PX, BOX_HEIGHT_PX)
            line.setProperty(SLIM_PROPERTY, True)
            line.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            line.textChanged.connect(changed)
            self.widget, self.value, self.set_value = line, line.text, line.setText
        self.widget.setToolTip(box.tip)
        self.set_value(box.start)
        self.is_ours = False

    def _typed(self) -> None:
        self.is_typed = self.is_typed or not self.is_ours

    def can_be(self, value: Any) -> bool:
        """False for a choice that there is none of, as one from another version may be."""
        choices = [each for each, _name in self.box.choices]
        return not choices or value in choices

    def settle(self, values: dict[str, Any]) -> None:
        """After the page was filled in: a value counts as typed if it is not what the others give."""
        self.lowered_from = None
        if self.box.follows is not None:
            given = self.box.follows(values)
            self.is_typed = self.value() != (self.box.start if given is None else given)

    def name_of_choice(self) -> str:
        """What the value of a choice is called."""
        return dict(self.box.choices)[self.value()]

    def follow(self, values: dict[str, Any]) -> bool:
        """Take the value the others give, unless the user typed one. True if it changed."""
        if self.box.follows is None or self.is_typed:
            return False
        value = self.box.follows(values)
        if value is None or value == self.value():
            return False
        self.is_ours = True
        self.set_value(value)
        self.is_ours = False
        return True

    def leave_refused(self, values: dict[str, Any]) -> bool:
        """Grey the choices that the others rule out, with the reason, and leave one of them for
        the next one down; take it again once it can be used. True if the value changed."""
        if self.box.refused is None:
            return False
        refused = self.box.refused(values)
        choices = [value for value, _name in self.box.choices]
        for value, button in zip(choices, self.widget.findChildren(QPushButton), strict=True):
            button.setEnabled(value not in refused)
            button.setToolTip(refused.get(value, ""))
        wanted = self.value() if self.lowered_from is None else self.lowered_from
        usable = [value for value in choices[: choices.index(wanted) + 1] if value not in refused]
        self.lowered_from = None if wanted not in refused else wanted
        if not usable or usable[-1] == self.value():
            return False
        self.is_ours = True
        self.set_value(usable[-1])
        self.is_ours = False
        return True

    def show_if_needed(self, values: dict[str, Any]) -> None:
        """Show the box, or hide it where the values of the others make it mean nothing."""
        if self.box.shown is not None:
            is_shown = self.box.shown(values)
            self.widget.setVisible(is_shown)
            if self.words is not None:
                self.words.setVisible(is_shown)

    def _make_choice(self, changed: Callable[[], None]) -> None:
        combo = drop_down(100)
        for value, name in self.box.choices:
            combo.addItem(name, value)
        fit_to_longest(combo)
        combo.currentIndexChanged.connect(changed)
        values = [value for value, _name in self.box.choices]
        self.widget, self.value = combo, combo.currentData
        self.set_value = lambda value: combo.setCurrentIndex(values.index(value))

    def _make_housing(self, changed: Callable[[], None]) -> None:
        button = QPushButton(self.box.text)
        button.setFixedHeight(BOX_HEIGHT_PX)
        button.setObjectName("slimButton")
        button.setAutoDefault(False)
        held = [self.box.start]

        def set_value(value: Any) -> None:
            is_new = value != held[0]
            held[0] = value
            if is_new:
                changed()

        self.widget, self.value, self.set_value = button, lambda: held[0], set_value

    def _make_joined(self, changed: Callable[[], None]) -> None:
        holder = QWidget()
        row = QHBoxLayout(holder)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(0)
        group = QButtonGroup(holder)
        choices = self.box.choices
        for number, (_value, name) in enumerate(choices):
            button = QPushButton(name)
            button.setObjectName("modeButton")
            button.setCheckable(True)
            place = "first" if number == 0 else "last" if number == len(choices) - 1 else "middle"
            button.setProperty("position", place)
            button.setMinimumWidth(JOINED_WIDTH_PX)  # of one digit; words take what they need
            button.setFixedHeight(BOX_HEIGHT_PX)
            button.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
            button.setAutoDefault(False)
            group.addButton(button, number)
            row.addWidget(button)

        def toggled(_number: int, is_on: bool) -> None:
            if is_on:
                if not self.is_ours:  # the user's own choice, which nothing takes back
                    self.lowered_from = None
                changed()

        group.idToggled.connect(toggled)
        values = [value for value, _name in choices]
        self.widget = holder
        self.value = lambda: values[group.checkedId()]

        def set_value(value: Any) -> None:
            button = group.button(values.index(value))
            assert button is not None
            button.setChecked(True)

        self.set_value = set_value


class _RowWidget(QWidget):
    """The boxes of one row, and the words beside them; its name is in the form's first column."""

    def __init__(self, row: Row, changed: Callable[[], None]) -> None:
        super().__init__()
        self.row = row
        self.name: QLabel | QCheckBox
        if row.switch is None:
            self.name = QLabel(row.name)
        else:
            self.name = check_box(row.name)
            self.name.setChecked(row.switch)
            self.name.toggled.connect(self._switched)
            self.name.toggled.connect(changed)
        self.boxes = [_BoxWidget(box, changed) for box in row.boxes]
        self.hint = QLabel()
        self.hint.setObjectName("hintLabel")
        self.hint.setWordWrap(True)
        self.words, self.is_problem = "", False  # of the hint, and whether they say what is wrong
        self.setFixedHeight(ROW_HEIGHT_PX * (2 if row.words_below else 1))
        whole = QVBoxLayout(self)
        whole.setContentsMargins(0, 0, 0, 0)
        whole.setSpacing(0)
        layout = QHBoxLayout()
        whole.addLayout(layout)
        layout.setSpacing(8)
        for box in self.boxes:
            if box.box.kind == HOUSING:
                assert isinstance(box.widget, QPushButton)
                box.widget.clicked.connect(partial(self._show_housing, box))
            elif box.box.text and box.box.kind != TICK:
                box.words = QLabel(box.box.text)
                layout.addWidget(box.words)
            layout.addWidget(box.widget)
            if box.box.kind == TEXT and box.box.unit:
                layout.addWidget(QLabel(box.box.unit))
        if row.words_below:
            layout.addStretch(1)
            self.name.setFixedHeight(ROW_HEIGHT_PX)
            self.hint.setFixedHeight(ROW_HEIGHT_PX)
            self.hint.setAlignment(Qt.AlignmentFlag.AlignTop)
            whole.addWidget(self.hint)
        else:
            layout.addWidget(self.hint, 1)
        self._switched(row.switch is not False)

    def _show_housing(self, box: _BoxWidget) -> None:
        """Show the chosen detector's sizes; one that was changed is chosen as the user's own."""
        choice = self.boxes[0]
        dialog = HousingDialog(detector_from_dict(box.value()), str(choice.name_of_choice()), self)
        if dialog.exec() == HousingDialog.DialogCode.Accepted and dialog.is_changed:
            self.set_values({choice.box.key: box.box.key, box.box.key: own_plain(dialog.detector)})

    def _switched(self, is_on: bool) -> None:
        for box in self.boxes:
            box.widget.setEnabled(is_on)

    def show_row(self, is_unfolded: bool, values: dict[str, Any]) -> None:
        """Show the row, unless it is folded away or means nothing with these values."""
        is_shown = is_unfolded and (self.row.shown is None or self.row.shown(values))
        self.setVisible(is_shown)
        self.name.setVisible(is_shown)

    def values(self) -> dict[str, Any]:
        """The values of the row's boxes, and of its switch."""
        found = {box.box.key: box.value() for box in self.boxes}
        if isinstance(self.name, QCheckBox):
            found[self.row.key] = self.name.isChecked()
        return found

    def set_values(self, values: dict[str, Any]) -> None:
        """Set those of the values that are this row's."""
        if isinstance(self.name, QCheckBox) and self.row.key in values:
            self.name.setChecked(values[self.row.key])
        for box in self.boxes:
            if box.box.key in values:
                box.set_value(values[box.box.key])

    def say(self, words: str, is_problem: bool) -> None:
        """Show these words beside the boxes, and the row's name in red where something is wrong.
        A problem that has no room beside the boxes is left to the foot of the window."""
        self.name.setStyleSheet(WRONG_STYLE if is_problem else "")
        self.hint.setStyleSheet(WRONG_STYLE if is_problem else "")
        self.words, self.is_problem = words, is_problem
        self._fit_words()

    def _fit_words(self) -> None:
        """Show as many of the words as there is room for, in two lines: the others are in the
        tooltip. What is wrong is said whole or not at all."""
        row = self.layout()
        if row is None:
            return
        row.activate()  # a box may just have come or gone
        hint = self.hint

        def fits(words: str) -> bool:
            hint.setText(words)
            return hint.heightForWidth(hint.width()) <= ROW_HEIGHT_PX

        said = shown = self.words
        while said and not fits(shown):
            said = "" if self.is_problem else said.rpartition(" ")[0].rstrip(" ,\u00b7")
            shown = f"{said}\u2026" if said else ""
        hint.setText(shown)
        hint.setToolTip("" if shown == self.words else self.words)

    def resizeEvent(self, event: QResizeEvent | None) -> None:
        """The room for the words has changed."""
        super().resizeEvent(event)
        self._fit_words()

    def changeEvent(self, event: QEvent | None) -> None:
        """Another font needs another room."""
        super().changeEvent(event)
        if event is not None and event.type() == QEvent.Type.FontChange:
            self._fit_words()

    def take_focus(self) -> None:
        """Put the keyboard in the row's first box, its number or text marked to be typed over."""
        widget = self.boxes[0].widget
        if isinstance(widget, QWidget) and widget.focusPolicy() == Qt.FocusPolicy.NoFocus:
            inside = widget.findChild(QAbstractButton)
            widget = inside if inside is not None else widget
        widget.setFocus(Qt.FocusReason.OtherFocusReason)
        if isinstance(widget, (QAbstractSpinBox, QLineEdit)):
            widget.selectAll()


class ValuesPage(QWidget):
    """The form of one search (see the module docstring).

    Signals
    -------
    ready_changed(bool)
        Whether the search can be started with the values as they are.
    sibling_wanted(str)
        The user chose another search of the same card (``SearchForm.family``): the key of its form.
    """

    ready_changed = pyqtSignal(bool)
    sibling_wanted = pyqtSignal(str)

    def __init__(self, form: SearchForm) -> None:
        super().__init__()
        self.form = form
        self.rows: dict[str, _RowWidget] = {}

        fields = QWidget()
        fields.setObjectName("searchFields")
        self.grid = QGridLayout(fields)
        self.grid.setContentsMargins(4, 0, 8, 4)
        self.grid.setHorizontalSpacing(12)
        self.grid.setVerticalSpacing(2)
        self.family_box = self._add_family(form)
        for row in form.rows:
            self._add_row(row)
        self.more_button = QPushButton("More choices")
        self.more_button.setObjectName("foldButton")
        self.more_button.setCheckable(True)
        self.more_button.setAutoDefault(False)
        self.more_button.setIconSize(QSize(FOLD_ICON_PX, FOLD_ICON_PX))
        self.more_words = QLabel()
        self.more_words.setObjectName("hintLabel")
        self.more_words.setWordWrap(True)
        line = self.grid.rowCount()
        self.grid.setRowMinimumHeight(line, 42)
        self.grid.addWidget(self.more_button, line, 0, Qt.AlignmentFlag.AlignLeft)
        self.grid.addWidget(self.more_words, line, 1)
        for row in form.more:
            self._add_row(row)
        self.grid.setRowStretch(self.grid.rowCount(), 1)
        self.grid.setColumnStretch(1, 1)

        self.scroller = QScrollArea()
        self.scroller.setObjectName("searchScroller")
        self.scroller.setWidgetResizable(True)
        self.scroller.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.scroller.setWidget(fields)

        self.sketch = SketchView()
        self.outlook = QLabel()
        self.outlook.setWordWrap(True)
        self.outlook.setTextFormat(Qt.TextFormat.RichText)
        self.outlook.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft)
        paper = QFrame()
        paper.setObjectName("searchPaper")
        beside = QVBoxLayout(paper)
        beside.setContentsMargins(16, 12, 16, 14)
        beside.setSpacing(8)
        beside.addWidget(section_label("What the values mean"))
        beside.addWidget(self.sketch, 1)
        beside.addWidget(self.outlook)

        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(18)
        layout.addWidget(self.scroller, 6)
        layout.addWidget(paper, 7)

        self.more_button.toggled.connect(self.show_more)
        self.show_more(False)
        self._changed()

    def _add_family(self, form: SearchForm) -> CurrentFirstComboBox | None:
        """Above the rows, the drop-down that goes to the other searches of the same card. It is no
        value of this one, so it always stands on this one."""
        if form.family is None:
            return None
        combo = drop_down(100)
        for key, name in form.family.choices:
            combo.addItem(name, key)
        fit_to_longest(combo)
        own = combo.findData(form.key)
        combo.setCurrentIndex(own)
        combo.setToolTip(form.family.row)

        def chosen(index: int) -> None:
            combo.setCurrentIndex(own)
            if index != own:
                self.sibling_wanted.emit(combo.itemData(index))

        combo.activated.connect(chosen)  # by the user alone
        line = self.grid.rowCount()
        self.grid.setRowMinimumHeight(line, ROW_HEIGHT_PX)
        self.grid.addWidget(QLabel(form.family.row), line, 0)
        self.grid.addWidget(combo, line, 1, Qt.AlignmentFlag.AlignLeft)
        return combo

    def _add_row(self, row: Row) -> None:
        widget = _RowWidget(row, self._changed)
        line = self.grid.rowCount()
        top = Qt.AlignmentFlag.AlignTop
        self.grid.addWidget(
            widget.name, line, 0, top if widget.row.words_below else Qt.AlignmentFlag(0)
        )
        self.grid.addWidget(widget, line, 1)
        self.rows[row.key] = widget

    def show_more(self, is_open: bool) -> None:
        """Unfold the further rows, or fold them away."""
        self.more_button.setChecked(is_open)
        self.more_button.setIcon(fold_icon(is_open))
        self.more_words.setVisible(not is_open)
        values = self.values()
        for row in self.form.more:
            self.rows[row.key].show_row(is_open, values)
        # As wide as the boxes need, which in a wide font is more than the share it would get
        self.grid.activate()
        needed = self.grid.minimumSize().width() + SCROLL_BAR_PX
        self.scroller.setMinimumWidth(min(max(needed, FORM_WIDTH_PX), WIDEST_FORM_PX))

    def values(self) -> dict[str, Any]:
        """Every value of the form."""
        found: dict[str, Any] = {}
        for row in self.rows.values():
            found.update(row.values())
        return found

    def set_values(self, values: dict[str, Any]) -> None:
        """Set these values; the others stay."""
        for row in self.rows.values():
            row.set_values(values)

    def fill(self, values: dict[str, Any]) -> bool:
        """Set the form to the values of a search that was run before. One that the form does not
        have any more is left as it starts. False if any could not be set."""
        boxes = [box for row in self.rows.values() for box in row.boxes]
        for box in boxes:
            if box.box.before is not None and box.box.key not in values:
                values = {**values, box.box.key: box.box.before(values)}
            if box.box.key in values and not box.can_be(values[box.box.key]):
                values = {key: value for key, value in values.items() if key != box.box.key}
        known = self.values().keys()
        wanted = {key: value for key, value in values.items() if key in known}
        for _ in range(FILLING_ROUNDS):  # one that is set may move another that follows it
            self.set_values(wanted)
            now = self.values()
            if _are_alike(wanted, now):
                break
        for box in boxes:
            box.settle(now)
        self._changed()
        now = self.values()
        return known == wanted.keys() and _are_alike(wanted, now)

    @property
    def is_ready(self) -> bool:
        """True if the search can be started with the values as they are."""
        return not self.form.problem(self.values())[0]

    @property
    def problem_words(self) -> str:
        """The row that is wrong and why, in one line; empty if none is. What is wrong on the bench has
        no row."""
        key, why = self.form.problem(self.values())
        name = next((row.name for row in self.form.every_row if row.key == key), "")
        return f"{name}: {why}." if name else f"{why}." if key else ""

    def look_again(self) -> None:
        """Bring the words up to date with the bench, which may have changed meanwhile."""
        self._changed()

    def _changed(self) -> None:
        """Bring the drawing and all the words up to date with the values."""
        if not hasattr(self, "sketch"):  # the first boxes are still being filled in
            return
        values = self.values()
        for row in self.rows.values():
            for box in row.boxes:
                if box.follow(values) or box.leave_refused(
                    values
                ):  # which brings everything up to date itself
                    return
            for box in row.boxes:
                box.show_if_needed(values)
            row.show_row(self.more_button.isChecked() or row.row not in self.form.more, values)
        hints = self.form.hints(values)
        wrong, why = self.form.problem(values)
        for key, row in self.rows.items():
            is_wrong = key == wrong
            beside = (row.row.held, hints.get(key, row.row.hint))
            row.say(why if is_wrong else " \u00b7 ".join(filter(None, beside)), is_wrong)
        # What is wrong in a row that is folded away is said here
        hidden = next((row.name for row in self.form.more if row.key == wrong), "")
        self.more_words.setText(f"{hidden}: {why}" if hidden else self.form.folded(values))
        self.more_words.setStyleSheet(WRONG_STYLE if hidden else "")
        self.sketch.show_sketch(self.form.sketch(values))
        self.outlook.setText(
            "".join(
                f'<p style="margin: 6px 0px 0px 0px;"><b>{heading}.</b> {words}</p>'
                for heading, words in (
                    coverage_words(self.form.key, values),
                    *self.form.outlook(values),
                )
            )
        )
        self.ready_changed.emit(not wrong)

    def go_to(self, key: str) -> None:
        """Put the keyboard in a row, unfolding it if need be."""
        if key in {row.key for row in self.form.more}:
            self.show_more(True)
        row = self.rows.get(key)
        if row is not None:
            self.scroller.ensureWidgetVisible(row)
            row.take_focus()
