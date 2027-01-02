"""The datasheet objective's drawer: its values, its limits and a diagram of it (#355, #587).

It slides over the left of Analysis (``lens_browser.CatalogueDrawer``) while the Objective tool
is on, for the objective to be placed, and while an objective on the bench is selected, for that
one. Every value is here: the focal length, NA, medium and working distance, the back aperture's
size and place, and the field limit (a front aperture, or a fall-off table). The diagram beside
them (``objective_sketch``) follows each one as it is typed.

What can be made is decided by ``raycrafter.core.objective``. A value it refuses stays in its box
with the reason below, and the objective stays as it was; the value is tried again with the next
change, so that NA 1.0 and then Water gives a water immersion objective, whichever comes first.
This module only displays; ``objective_actions`` does the work.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import replace
from typing import Any

from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtGui import QShowEvent, QValidator
from PyQt6.QtWidgets import (
    QDoubleSpinBox,
    QHBoxLayout,
    QLabel,
    QPlainTextEdit,
    QScrollArea,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from raycrafter import palette
from raycrafter.core.objective import AplanaticObjective, FieldLimitType
from raycrafter.core.objective_field_limit import (
    AutomaticFieldLimit,
    FieldFalloff,
    FrontAperture,
)
from raycrafter.gui.bar_controls import drop_down, number_box
from raycrafter.gui.custom_parts_panel import grid_form
from raycrafter.gui.drawer_page import DrawerPage
from raycrafter.gui.objective_sketch import ObjectiveSketch

DRAWER_SHARE = 0.74  # of the analysis width
NUMBER_BOX_WIDTH_PX = 70
SIZE_BOX_WIDTH_PX = 108  # holds "1000.00 mm", with room for Linux's wider serif
MEDIUM_BOX_WIDTH_PX = 74
KIND_BOX_WIDTH_PX = 140
LIMIT_HEIGHT_PX = 84  # the front aperture's boxes or the table, in the same room
FORM_MARGIN_PX = 8  # left and right; the title has it too
MESSAGE_LINES = 3  # room kept below the form, so that a message moves nothing

FOCAL_LENGTH_RANGE_MM = (0.01, 1000.0)
NA_RANGE = (0.01, 2.5)
INDEX_RANGE = (1.0, 2.5)
SIZE_RANGE_MM = (0.0, 500.0)  # 0 is "not given", which the box shows in words
FRONT_APERTURE_RANGE_MM = (0.001, 500.0)
# What an arrow press (or the wheel) adds, where the usual 1 is too much.
STEPS = {
    "numerical_aperture": 0.05,
    "object_index": 0.01,
    "working_distance_mm": 0.1,
    "field_limit": 0.1,
}
# The media of the usual objectives, with the index each is chosen at.
MEDIA = (("Air", 1.0), ("Water", 1.333), ("Oil", 1.515))
OTHER_MEDIUM = "Other"
MEDIUM_MATCH_TOLERANCE = 5e-4

# The field limit's kinds, as the drop-down lists them; each has its page of boxes.
AUTOMATIC, NO_LIMIT, FRONT_APERTURE, FALLOFF = "automatic", "none", "front aperture", "fall-off"
LIMIT_KINDS = (
    (AUTOMATIC, "Automatic"),
    (NO_LIMIT, "No field limit"),
    (FRONT_APERTURE, "Front aperture"),
    (FALLOFF, "Fall-off table"),
)
# The page of boxes each kind shows: the automatic limit is a front aperture, shown in its
# boxes, and typing in one makes it the user's own.
LIMIT_PAGES = {NO_LIMIT: 0, AUTOMATIC: 1, FRONT_APERTURE: 1, FALLOFF: 2}
SMALLEST_FIELD_MM = 0.1  # of the fall-off suggested


def medium_name(index: float) -> str:
    """The name of the usual medium whose index this is (``MEDIA``), else "Other"."""
    for name, usual_index in MEDIA:
        if abs(index - usual_index) <= MEDIUM_MATCH_TOLERANCE:
            return name
    return OTHER_MEDIUM


def falloff_text(falloff: FieldFalloff) -> str:
    """A fall-off table as the panel's text: a row of "height share" per height."""
    return "\n".join(
        f"{height:g}  {share:g}"
        for height, share in zip(falloff.heights_mm, falloff.shares, strict=True)
    )


def falloff_from_text(text: str) -> FieldFalloff:
    """The fall-off table in a block of text (``falloff_text``'s form; commas or spaces
    separate the two numbers).

    Raises
    ------
    ValueError
        If a row is not two numbers, or the table is not a valid fall-off.
    """
    heights, shares = [], []
    for row in text.splitlines():
        words = row.replace(",", " ").split()
        if not words:
            continue
        if len(words) != 2:
            raise ValueError(f'A fall-off row is a height and a share, not "{row.strip()}"')
        try:
            heights.append(float(words[0]))
            shares.append(float(words[1]))
        except ValueError:
            raise ValueError(f'"{row.strip()}" is not two numbers') from None
    if len(heights) < 2:
        raise ValueError("A fall-off table needs two rows or more")
    try:
        return FieldFalloff(tuple(heights), tuple(shares))
    except ValueError as error:  # said of the table, not of the class
        words_for = str(error).replace("FieldFalloff ", "The table's ")
        raise ValueError(words_for.replace("heights_mm", "heights")) from None


def suggested_falloff_text(objective: AplanaticObjective) -> str:
    """The fall-off table first offered: from the whole cone on the axis to none at the cone's
    own radius at the front."""
    distance_mm = objective.working_distance_mm or 0.5 * objective.front_limit_distance_mm
    field_radius_mm = max(_cone_radius_mm(objective, distance_mm), SMALLEST_FIELD_MM)
    return f"0  1\n{field_radius_mm:.3g}  0"


def _cone_radius_mm(objective: AplanaticObjective, distance_mm: float) -> float:
    """The radius of the NA cone from the axis at this distance."""
    return distance_mm * math.tan(math.asin(objective.sin_theta_max))


class ObjectivePanel(DrawerPage):
    """The values, limits and diagram of one datasheet objective.

    Signals
    -------
    objective_changed(AplanaticObjective, tuple)
        The user changed the objective: the new one, and the names of the values changed.
    """

    objective_changed = pyqtSignal(object, tuple)

    def __init__(self) -> None:
        super().__init__("Datasheet objective", "", 0)
        self.list_section.hide()  # nothing to list
        self.objective: AplanaticObjective | None = None  # as last shown or changed
        self.to_sample = False  # its light goes to the sample (#648), not from it
        # Values refused so far, by their name in ``AplanaticObjective``; tried again together.
        self.pending: dict[str, Any] = {}
        self.table_error = ""  # what is wrong with the fall-off table, which is then not applied

        self.focal_length_box = self._value_box(
            "focal_length_mm", SIZE_BOX_WIDTH_PX, FOCAL_LENGTH_RANGE_MM, "Focal length", " mm"
        )
        self.na_box = self._value_box(
            "numerical_aperture", NUMBER_BOX_WIDTH_PX, NA_RANGE, "Numerical aperture"
        )
        self.medium_box = drop_down(MEDIUM_BOX_WIDTH_PX)
        for name, index in MEDIA:
            self.medium_box.addItem(name, index)
        self.medium_box.addItem(OTHER_MEDIUM, None)
        self.medium_box.setToolTip("What the sample is in")
        self.medium_box.activated.connect(self._on_medium_chosen)
        self.index_box = self._value_box(
            "object_index",
            NUMBER_BOX_WIDTH_PX,
            INDEX_RANGE,
            "Refractive index of the medium",
            decimals=3,
        )
        self.working_distance_box = self._size_box(
            "working_distance_mm", "not stated", "Working distance, sample to front (0: not stated)"
        )
        self.pupil_diameter_box = self._size_box(
            "pupil_diameter_mm", "auto", "Back aperture diameter (0: 2 f NA)"
        )
        self.pupil_distance_box = self._size_box(
            "pupil_distance_mm", "f", "From the principal plane (0: the back focal plane)"
        )
        self._build_field_limit()

        form = QWidget()
        self.form_grid = grid_form(
            form,
            [
                [("f =", self.focal_length_box), ("NA", self.na_box)],
                [("WD =", self.working_distance_box), ("in", self.medium_box)],
                [("", QLabel()), ("n =", self.index_box)],
                [("", _heading("Back aperture"))],
                [("Ø =", self.pupil_diameter_box), ("at", self.pupil_distance_box)],
                [("", _heading("Field limit")), ("", self.kind_box)],
                [("", self.limit_pages)],
            ],
        )
        self.form_grid.setContentsMargins(FORM_MARGIN_PX, 0, FORM_MARGIN_PX, 0)
        self.form_scroll = QScrollArea()  # up and down only, on a screen too short for the form
        self.form_scroll.setWidget(form)
        self.form_scroll.setWidgetResizable(True)
        self.form_scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        self.form_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.form_scroll.setStyleSheet(
            "QScrollArea, QScrollArea > QWidget > QWidget { background: transparent; }"
        )
        self.message = QLabel()
        self.message.setWordWrap(True)
        self.message.setContentsMargins(FORM_MARGIN_PX, 0, 0, 0)
        self.message.setAlignment(Qt.AlignmentFlag.AlignTop)
        self.message.setStyleSheet(f"color: {palette.WARNING_TEXT};")
        self.message.setFixedHeight(MESSAGE_LINES * self.message.fontMetrics().lineSpacing())

        self.values = QWidget()  # as wide as the form needs (see ``showEvent``)
        value_column = QVBoxLayout(self.values)
        value_column.setContentsMargins(0, 0, 0, 0)
        value_column.setSpacing(4)
        value_column.addWidget(self.form_scroll, stretch=1)
        value_column.addWidget(self.message)
        value_column.addStretch()
        self.sketch = ObjectiveSketch()
        side_by_side = QHBoxLayout()
        side_by_side.setSpacing(8)
        side_by_side.addWidget(self.values)
        side_by_side.addWidget(self.sketch, stretch=1)
        self.content.addLayout(side_by_side)

    def showEvent(self, event: QShowEvent | None) -> None:  # noqa: N802 (Qt's name)
        """Give the form its natural size, which its labels have once the style is theirs; the
        message is then straight below it."""
        super().showEvent(event)
        form = self.form_scroll.widget()
        scroll_bar = self.form_scroll.verticalScrollBar()
        assert form is not None and scroll_bar is not None  # both are there from the start
        form.resize(form.sizeHint())
        self.form_grid.activate()
        for column in range(self.form_grid.columnCount()):  # its boxes line up with the form's
            column_px = self.form_grid.cellRect(0, column).width()
            self.front_grid.setColumnMinimumWidth(column, column_px)
        self.values.setFixedWidth(form.sizeHint().width() + scroll_bar.sizeHint().width())
        self.form_scroll.setMaximumHeight(form.sizeHint().height())

    # ------------------------------------------------------------------ building

    def _value_box(
        self,
        name: str,
        width_px: int,
        limits: tuple[float, float],
        tooltip: str,
        suffix: str = "",
        decimals: int = 2,
        edits: Callable[[float], dict[str, Any]] | None = None,
    ) -> QDoubleSpinBox:
        """A number box for the value ``name``: applied once typing is done, and drawn while it
        is typed. ``edits`` gives what a number in it changes (default: that value)."""
        edits_of = edits or (lambda value: {name: value})
        box = number_box(width_px, limits, decimals, suffix)
        box.setSingleStep(STEPS.get(name, 1.0))
        box.setToolTip(tooltip)
        box.valueChanged.connect(lambda value: self._apply(edits_of(value)))
        line_edit = box.lineEdit()
        assert line_edit is not None  # a spin box always has one
        line_edit.textEdited.connect(lambda text: self._draw_typed(box, text, edits_of))
        box.editingFinished.connect(self._show_as_it_is)
        return box

    def _size_box(self, name: str, not_given: str, tooltip: str) -> QDoubleSpinBox:
        """A box in mm for a size that may be left out: 0, shown as ``not_given``."""
        box = self._value_box(
            name,
            SIZE_BOX_WIDTH_PX,
            SIZE_RANGE_MM,
            tooltip,
            " mm",
            edits=lambda value: {name: value or None},
        )
        box.setSpecialValueText(not_given)
        return box

    def _build_field_limit(self) -> None:
        """The field limit's drop-down, and a page of settings for each kind, in the same room
        so that choosing one moves nothing."""
        self.kind_box = drop_down(KIND_BOX_WIDTH_PX)
        for kind, text in LIMIT_KINDS:
            self.kind_box.addItem(text, kind)
        self.kind_box.setToolTip("What cuts the cone of a point off the axis")
        self.kind_box.activated.connect(lambda _row: self._on_kind_chosen())

        self.front_diameter_box = self._value_box(
            "field_limit",
            SIZE_BOX_WIDTH_PX,
            FRONT_APERTURE_RANGE_MM,
            "Front aperture diameter",
            " mm",
            decimals=3,
            edits=lambda value: {"field_limit": self._front_aperture(diameter_mm=value)},
        )
        self.front_distance_box = self._value_box(
            "field_limit",
            SIZE_BOX_WIDTH_PX,
            FRONT_APERTURE_RANGE_MM,
            "Front aperture, from the sample",
            " mm",
            decimals=3,
            edits=lambda value: {"field_limit": self._front_aperture(distance_mm=value)},
        )
        front_page = QWidget()
        self.front_grid = grid_form(
            front_page, [[("Ø =", self.front_diameter_box), ("at", self.front_distance_box)]]
        )
        self.front_grid.setContentsMargins(0, 0, 0, 0)

        self.falloff_edit = QPlainTextEdit()
        self.falloff_edit.setToolTip(
            "A row per height: the height in mm, then the share of the NA cone accepted"
        )
        self.falloff_edit.textChanged.connect(self._apply_limit)
        falloff_page = QWidget()
        falloff_column = QVBoxLayout(falloff_page)
        falloff_column.setContentsMargins(0, 0, 0, 0)
        falloff_column.setSpacing(2)
        falloff_column.addWidget(QLabel("Height (mm), share of the cone"))
        falloff_column.addWidget(self.falloff_edit)

        self.limit_pages = QStackedWidget()
        for page in (QWidget(), front_page, falloff_page):  # as ``LIMIT_PAGES`` numbers them
            self.limit_pages.addWidget(page)
        self.limit_pages.setFixedHeight(LIMIT_HEIGHT_PX)

    # ------------------------------------------------------------------ showing an objective

    def show_objective(self, objective: AplanaticObjective, to_sample: bool = False) -> None:
        """Show an objective in every box and the diagram, dropping what was refused, without
        emitting ``objective_changed``. ``to_sample``: its light goes to the sample."""
        self.to_sample = to_sample
        self.objective = objective
        self.pending = {}
        self.table_error = ""
        for box, value in (
            (self.focal_length_box, objective.focal_length_mm),
            (self.na_box, objective.numerical_aperture),
            (self.index_box, objective.object_index),
            (self.working_distance_box, objective.working_distance_mm or 0.0),
            (self.pupil_diameter_box, objective.pupil_diameter_mm or 0.0),
            (self.pupil_distance_box, objective.pupil_distance_mm or 0.0),
        ):
            _set_quietly(box, value)
        if isinstance(objective.field_limit, FieldFalloff):
            self._show_table(falloff_text(objective.field_limit))
        self._show_limit(objective)
        self._show_medium(objective.object_index)
        self._show_as_it_is()

    def follow(self, objective: AplanaticObjective, to_sample: bool = False) -> None:
        """Show the objective if it is no longer the one shown (after an undo, or an agent's
        change); else leave the boxes alone, with what is being typed in them."""
        if objective != self.objective:
            self.show_objective(objective, to_sample)
        self.show_side(to_sample)

    def show_side(self, to_sample: bool) -> None:
        """Draw the objective in the diagram the way it faces now; the boxes stay as they are."""
        if to_sample != self.to_sample:
            self.to_sample = to_sample
            if self.sketch.objective is not None:
                self._draw(self.sketch.objective)

    def _show_medium(self, index: float) -> None:
        """Name the medium of this index in the drop-down."""
        self.medium_box.setCurrentIndex(self.medium_box.findText(medium_name(index)))

    def _show_limit(self, objective: AplanaticObjective) -> None:
        """Show the objective's kind of field limit, and a front aperture's numbers."""
        limit = objective.field_limit
        if isinstance(limit, AutomaticFieldLimit):
            self._show_kind(AUTOMATIC)
        elif isinstance(limit, FrontAperture):
            self._show_kind(FRONT_APERTURE)
        elif isinstance(limit, FieldFalloff):
            self._show_kind(FALLOFF)
        else:
            self._show_kind(NO_LIMIT)
        applied = objective.applied_field_limit
        if isinstance(applied, FrontAperture):
            _set_quietly(self.front_diameter_box, applied.diameter_mm)
            _set_quietly(self.front_distance_box, applied.distance_mm)

    def _show_kind(self, kind: str) -> None:
        """Show this kind of field limit and its page."""
        self.kind_box.setCurrentIndex(self.kind_box.findData(kind))
        self.limit_pages.setCurrentIndex(LIMIT_PAGES[kind])

    def _show_table(self, text: str) -> None:
        """Put this text in the fall-off table without applying it."""
        self.falloff_edit.blockSignals(True)
        self.falloff_edit.setPlainText(text)
        self.falloff_edit.blockSignals(False)

    def _show_as_it_is(self) -> None:
        """Draw the objective as it is, and say what of the boxes is refused, if anything."""
        if self.objective is None:
            return
        self._draw(self.objective)
        problem = self.table_error
        try:
            replace(self.objective, **self.pending)
        except ValueError as error:
            problem = _in_words(error)
        self.message.setText(problem)

    def _draw(self, objective: AplanaticObjective) -> None:
        self.sketch.show_objective(objective, medium_name(objective.object_index), self.to_sample)

    # ------------------------------------------------------------------ the user's changes

    def _draw_typed(
        self, box: QDoubleSpinBox, text: str, edits_of: Callable[[float], dict[str, Any]]
    ) -> None:
        """A number is being typed: draw the objective it would give, or say why it cannot be
        one. The diagram stays as it is meanwhile, and for a number not finished ("0.")."""
        if self.objective is None or box.validate(text, 0)[0] != QValidator.State.Acceptable:
            return
        try:
            typed = replace(self.objective, **{**self.pending, **edits_of(box.valueFromText(text))})
        except ValueError as error:
            self.message.setText(_in_words(error))
            return
        self.message.setText(self.table_error)
        self._draw(typed)

    def _apply(self, edits: dict[str, Any]) -> None:
        """Change the objective by these values and the ones refused before, or keep them all
        for later and say why."""
        if self.objective is None:
            return
        self.pending.update(edits)
        self._show_medium(self.pending.get("object_index", self.objective.object_index))
        try:
            changed = replace(self.objective, **self.pending)
        except ValueError:
            self._show_as_it_is()  # which says why
            return
        names = tuple(self.pending)
        self.pending = {}
        is_new = changed != self.objective
        self.objective = changed
        self._show_limit(changed)  # an automatic limit's numbers follow the other values
        self._show_as_it_is()
        if is_new:
            self.objective_changed.emit(changed, names)

    def _on_medium_chosen(self, row: int) -> None:
        """A usual medium was chosen: its index. Other: the index is for the user to type."""
        index = self.medium_box.itemData(row)
        if index is None:
            self.index_box.setFocus()
            self.index_box.selectAll()
            return
        _set_quietly(self.index_box, index)
        self._apply({"object_index": index})

    def _on_kind_chosen(self) -> None:
        """Another kind of field limit: show its page, filled for this objective, and apply it."""
        assert self.objective is not None
        kind = self.kind_box.currentData()
        limit = self.objective.field_limit
        if kind == FRONT_APERTURE and not isinstance(limit, FrontAperture):
            offered = self.objective.automatic_front_aperture
            _set_quietly(self.front_diameter_box, offered.diameter_mm)
            _set_quietly(self.front_distance_box, offered.distance_mm)
        elif kind == FALLOFF and not isinstance(limit, FieldFalloff):
            self._show_table(suggested_falloff_text(self.objective))
        self._show_kind(kind)
        self._apply_limit()

    def _apply_limit(self) -> None:
        """Apply the field limit as its page has it, or say what is wrong with the table."""
        self.table_error = ""
        try:
            limit = self.field_limit()
        except ValueError as error:
            self.table_error = str(error)
            self.pending.pop("field_limit", None)
            self._show_as_it_is()
            return
        self._apply({"field_limit": limit})

    def field_limit(self) -> FieldLimitType | None:
        """The field limit as the boxes have it.

        Raises
        ------
        ValueError
            If the fall-off table is not valid.
        """
        kind = self.kind_box.currentData()
        if kind == AUTOMATIC:
            return AutomaticFieldLimit()
        if kind == FRONT_APERTURE:
            return self._front_aperture()
        if kind == FALLOFF:
            return falloff_from_text(self.falloff_edit.toPlainText())
        return None

    def _front_aperture(
        self, diameter_mm: float | None = None, distance_mm: float | None = None
    ) -> FrontAperture:
        """The front aperture of the two boxes, or with one of its numbers as given. A box only
        rounds what the objective has: the other number is not changed by it."""
        diameter_box, distance_box = self.front_diameter_box, self.front_distance_box
        held = self.objective.applied_field_limit if self.objective is not None else None
        if isinstance(held, FrontAperture):
            if diameter_mm is None and _shows(diameter_box, held.diameter_mm):
                diameter_mm = held.diameter_mm
            if distance_mm is None and _shows(distance_box, held.distance_mm):
                distance_mm = held.distance_mm
        return FrontAperture(
            diameter_box.value() if diameter_mm is None else diameter_mm,
            distance_box.value() if distance_mm is None else distance_mm,
        )


def _shows(box: QDoubleSpinBox, value: float) -> bool:
    """Whether a box shows this value, to its number of decimals."""
    return box.value() == round(value, box.decimals())


def _heading(text: str) -> QLabel:
    """A small heading over a group of the form's rows."""
    heading = QLabel(text)
    heading.setStyleSheet(f"color: {palette.ACCENT};")
    heading.setContentsMargins(0, 4, 0, 0)
    return heading


def _set_quietly(box: QDoubleSpinBox, value: float) -> None:
    """Put a value in a box without its being taken for the user's."""
    box.blockSignals(True)
    box.setValue(value)
    box.blockSignals(False)


def _in_words(error: ValueError) -> str:
    """A refusal of the objective's, starting as a sentence does."""
    text = str(error)
    return text[:1].upper() + text[1:]
