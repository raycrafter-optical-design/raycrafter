"""The table of fields in the light editor, whose values can be edited in place (#454).

It is a list (one item per field) drawn as a table by ``FieldRowDelegate``, so that selection
and the keyboard work as in any list. It behaves like a spreadsheet: a click on a value makes
that cell current (outlined); typing a number then replaces the value, and a second click,
Enter or F2 edits it. Left and right move the current cell along the row; Tab and Shift+Tab
move on while editing. The box that opens has no arrows. With several rows selected, a click
on a value of one of them keeps the selection, and the value typed goes to all of them, as one
step to undo.
"""

from __future__ import annotations

import math
from collections.abc import Callable

from PyQt6.QtCore import QItemSelectionModel, QModelIndex, QPoint, QRect, QSize, Qt, pyqtSignal
from PyQt6.QtGui import QColor, QIcon, QKeyEvent, QMouseEvent
from PyQt6.QtWidgets import (
    QAbstractItemDelegate,
    QAbstractItemView,
    QDoubleSpinBox,
    QListWidget,
    QStyle,
    QStyledItemDelegate,
    QWidget,
)

from raycrafter import palette
from raycrafter.core import light_guide, scan_mirror, scanners
from raycrafter.core.analysis import StopSetValues
from raycrafter.core.model import OpticalModel
from raycrafter.core.state import ObjectPoint
from raycrafter.gui.undo_keys import leave_undo_keys_to_window

# Where each column starts and ends, as a share of the row's width: the name, then four
# values. The headings above the table use the same shares.
COLUMN_EDGES = (0.0, 0.24, 0.43, 0.62, 0.81, 1.0)
LAST_COLUMN = len(COLUMN_EDGES) - 2
# The first column holds the colour swatch before the name.
NAME_INSET_PX = 20
CELL_INSET_PX = 3
# The value each column shows, for beams and for object points; the name is not edited.
BEAM_ATTRIBUTES = (None, "wavelength_nm", "diameter_mm", "angle_deg", "vergence_dioptres")
OBJECT_POINT_ATTRIBUTES = (
    None,
    "wavelength_nm",
    "height_x_mm",
    "height_y_mm",
    "numerical_aperture",
)
BEAM_HEADINGS = ("Field", "Wavelength", "Width", "Angle", "Vergence")
GUIDE_HEADINGS = ("Wavelength", "", "", "", "")
OBJECT_POINT_HEADINGS = ("Field", "Wavelength", "Height x", "Height y", "NA")
# Rows the table has room for, empty or not, so that nothing below it moves as fields are
# added; more scroll.
TABLE_ROWS = 5
# Significant figures shown: 1 µm in a few mm. A script or the API can set finer values.
SHOWN_FIGURES = 3
MOST_DECIMALS = 4  # of a cell's box, to show a value set elsewhere
# Every value the table shows: the light editor shows no box for these.
TABLE_ATTRIBUTES = frozenset(BEAM_ATTRIBUTES[1:] + OBJECT_POINT_ATTRIBUTES[1:])


def shown(value: float) -> str:
    """A value as the table shows it: three significant figures, but never rounding the
    whole part (1064, not 1.06e+03)."""
    if value == 0 or not math.isfinite(value):
        return f"{value:g}"
    decimals = max(0, SHOWN_FIGURES - 1 - math.floor(math.log10(abs(value))))
    text = f"{value:.{decimals}f}"
    return text.rstrip("0").rstrip(".") if "." in text else text


def column_rect(row_rect: QRect, column: int) -> QRect:
    """The part of a row that column ``column`` is drawn in."""
    left, width = row_rect.x(), row_rect.width()
    start, end = COLUMN_EDGES[column], COLUMN_EDGES[column + 1]
    inset = NAME_INSET_PX if column == 0 else CELL_INSET_PX
    return QRect(
        left + round(start * width) + inset,
        row_rect.y(),
        max(0, round((end - start) * width) - inset - CELL_INSET_PX),
        row_rect.height(),
    )


class FieldRowDelegate(QStyledItemDelegate):
    """Draw the field list as a table, and give a number box to the value being edited."""

    def __init__(self, table: FieldTable) -> None:
        super().__init__(table)
        self.table = table
        self.open_editor: QDoubleSpinBox | None = None

    def sizeHint(self, option, index) -> QSize:  # noqa: N802
        return QSize(0, max(21, option.fontMetrics.height() + 4))

    def paint(self, painter, option, index) -> None:
        fields = self.table.model_of_bench.state.fields
        if index.row() >= len(fields):
            return
        field = fields[index.row()]
        cells = (
            (
                f"{shown(field.height_x_mm)} mm",
                f"{shown(field.height_y_mm)} mm",
                shown(field.numerical_aperture),
            )
            if isinstance(field, ObjectPoint)
            else (
                f"{shown(field.diameter_mm)} mm",
                f"{shown(field.angle_deg)}°",
                f"{shown(field.vergence_dioptres)} D",
            )
        )
        texts = [index.data(), f"{shown(field.wavelength_nm)} nm", *cells]
        if scanners.has_scanners(self.table.model_of_bench.state) and not isinstance(
            field, ObjectPoint
        ):
            texts[3] = ""  # the angle column: the scanners set the angle, so none is shown
        # What the stop sets is shown as calculated, not as stored, and greyed.
        stop_set_columns = []
        calculated = self.table.stop_set_values(index.row())
        for column in range(1, LAST_COLUMN + 1):
            attribute = self.table.attribute_of(column)
            value = getattr(calculated, attribute, None) if attribute else None
            if value is not None:
                unit = " mm" if attribute == "diameter_mm" else ""
                texts[column] = f"{shown(value)}{unit}"
                stop_set_columns.append(column)
        selected = bool(option.state & QStyle.StateFlag.State_Selected)
        painter.save()
        if selected:
            painter.fillRect(option.rect, QColor(palette.WINDOW))
            painter.fillRect(
                QRect(option.rect.x(), option.rect.y(), 2, option.rect.height()),
                QColor(palette.TEXT_SECONDARY),
            )
        elif option.state & QStyle.StateFlag.State_MouseOver:
            painter.fillRect(option.rect, QColor(palette.PANEL))
        painter.setPen(QColor(palette.TEXT))
        icon = index.data(Qt.ItemDataRole.DecorationRole)
        if isinstance(icon, QIcon):
            icon.paint(painter, QRect(option.rect.x() + 4, option.rect.center().y() - 6, 12, 12))
        table = self.table
        if index.row() == table.currentRow() and table.hasFocus():
            painter.setPen(QColor(palette.TEXT_SECONDARY))
            outline = column_rect(option.rect, table.current_column).adjusted(-6, 1, 0, -2)
            painter.drawRect(outline)
            painter.setPen(QColor(palette.TEXT))
        for column, text in enumerate(texts):
            rect = column_rect(option.rect, column)
            text = option.fontMetrics.elidedText(text, Qt.TextElideMode.ElideRight, rect.width())
            colour = palette.TEXT_SECONDARY if column in stop_set_columns else palette.TEXT
            painter.setPen(QColor(colour))
            painter.drawText(rect, Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, text)
        painter.restore()

    def createEditor(self, parent: QWidget, option, index: QModelIndex) -> QWidget:  # noqa: N802
        attribute = self.table.editing_attribute()
        editor = QDoubleSpinBox(parent)
        editor.setFrame(False)
        # No arrows, by the style sheet, as the bench's typed gap (gap_dimensions): with
        # setButtonSymbols(NoButtons) a styled box gets a text field 1 px wide.
        editor.setObjectName("fieldCellEditor")
        # The same limits, steps and decimals as the value's own box below the table.
        box = self.table.box_for(attribute)
        # With the value's own decimals and range too: a script's or a ZMX file's 486.1 nm
        # must not show, and be typed over, as 486.
        value = getattr(self.table.model_of_bench.state.fields[index.row()], attribute)
        decimals = box.decimals()
        while decimals < MOST_DECIMALS and round(value, decimals) != value:
            decimals += 1
        editor.setDecimals(decimals)
        editor.setRange(min(box.minimum(), value), max(box.maximum(), value))
        editor.setSingleStep(box.singleStep())
        # Whether anything has been typed: see setModelData.
        editor.lineEdit().textEdited.connect(lambda _: editor.setProperty("typed", True))
        leave_undo_keys_to_window(editor)
        self.open_editor = editor
        return editor

    def updateEditorGeometry(self, editor: QWidget, option, index: QModelIndex) -> None:  # noqa: N802
        editor.setGeometry(
            column_rect(option.rect, self.table.current_column).adjusted(-6, 0, 0, 0)
        )

    def setEditorData(self, editor: QWidget, index: QModelIndex) -> None:  # noqa: N802
        attribute = self.table.editing_attribute()
        editor.setValue(getattr(self.table.model_of_bench.state.fields[index.row()], attribute))
        editor.setProperty("opened_value", editor.value())
        editor.selectAll()

    def setModelData(self, editor: QWidget, model, index: QModelIndex) -> None:  # noqa: N802
        """Hand the value typed to the light editor, which sets it on the model.

        A box opened and left alone sets nothing: Qt commits it all the same, and the clicked
        row's value would be copied to every selected row.
        """
        editor.interpretText()
        if not editor.property("typed") and editor.value() == editor.property("opened_value"):
            return
        self.table.commit(index.row(), self.table.current_column, editor.value())


class FieldTable(QListWidget):
    """The fields as a table whose wavelength, width, angle and vergence (or heights and NA) can be
    edited in place, in one row or in every selected row at once.

    Parameters
    ----------
    model : OpticalModel
        The bench whose fields are shown.
    box_for : callable
        The light editor's number box for a value: the cell's box takes its limits.

    Signals
    -------
    value_edited(list, str, float)
        A value was typed: the rows it goes to, the field's attribute and the value.
    """

    value_edited = pyqtSignal(list, str, float)

    def __init__(self, model: OpticalModel, box_for: Callable[[str], QDoubleSpinBox]) -> None:
        super().__init__()
        self.model_of_bench = model
        self.box_for = box_for
        # The current cell's column: 1 to 3, the values (the name, 0, is not edited).
        self.current_column = 1
        self._editing_row = 0
        self._stop_values: list[StopSetValues | None] = []  # per row (show_stop_values)
        self.cell_delegate = FieldRowDelegate(self)
        self.setItemDelegate(self.cell_delegate)
        self.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        # Editing starts only where this class says, in the current cell.
        self.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)

    def show_stop_values(self, values: list[StopSetValues | None]) -> None:
        """Show what the aperture stop sets for each field in place of its stored values.

        ``values`` is ``FastTrace.stop_values``: empty when the stop sets nothing.
        """
        self._stop_values = list(values)
        self.viewport().update()

    def stop_set_values(self, row: int) -> StopSetValues | None:
        """What the stop sets for a row's field, if anything."""
        return self._stop_values[row] if row < len(self._stop_values) else None

    def add_row(self, text: str) -> None:
        """Add a field's row, named ``text``, whose values can be edited."""
        self.addItem(text)
        item = self.item(self.count() - 1)
        item.setFlags(item.flags() | Qt.ItemFlag.ItemIsEditable)

    def attribute_of(self, column: int) -> str | None:
        """The field's value that a column shows, or None for the name."""
        attributes = (
            OBJECT_POINT_ATTRIBUTES
            if self.model_of_bench.state.has_finite_object
            else BEAM_ATTRIBUTES
        )
        return attributes[column]

    def editing_attribute(self) -> str:
        """The field's value being edited (``edit_cell`` opens only a value's column)."""
        attribute = self.attribute_of(self.current_column)
        assert attribute is not None
        return attribute

    def may_edit(self, column: int) -> bool:
        """Whether a column's value can be typed: not the name, nor a value that the scan
        mirror, a light guide or the scanners set, nor one whose box is greyed (a width the stop sets)."""
        attribute = self.attribute_of(column)
        if attribute is None or not self.box_for(attribute).isEnabled():
            return False
        try:
            scan_mirror.check_may_set(self.model_of_bench.state, [attribute])
            light_guide.check_may_set(self.model_of_bench.state, [attribute])
        except ValueError:
            return False
        return not scanners.sets_value(self.model_of_bench.state, attribute)

    def column_at(self, x: int) -> int:
        """The column under the viewport's ``x``."""
        share = x / max(1, self.viewport().width())
        return max(
            column for column in range(LAST_COLUMN + 1) if COLUMN_EDGES[column] <= max(0.0, share)
        )

    def edit_cell(self, row: int, column: int) -> bool:
        """Open a number box on a value of a row, if it can be edited; True if it opened."""
        if not 0 <= row < self.count() or not self.may_edit(column):
            return False
        self.current_column = column
        self._editing_row = row
        self.edit(self.model().index(row, 0))  # PyQt's edit() slot returns nothing
        return self.state() == QAbstractItemView.State.EditingState

    def selected_rows(self) -> list[int]:
        """The selected rows, top to bottom."""
        return sorted(index.row() for index in self.selectedIndexes())

    def commit(self, row: int, column: int, value: float) -> None:
        """A value was typed in a row: send it on, for every selected row if this row is one of
        several selected, otherwise for this row alone. A value unchanged in every row is no
        edit."""
        attribute = self.attribute_of(column)
        selected = self.selected_rows()
        rows = selected if row in selected and len(selected) > 1 else [row]
        fields = self.model_of_bench.state.fields
        if attribute is None or all(getattr(fields[each], attribute) == value for each in rows):
            return
        self.value_edited.emit(rows, attribute, value)

    def is_editing(self) -> bool:
        """Whether a value's box is open."""
        return self.state() == QAbstractItemView.State.EditingState

    def mousePressEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        """A click on a value makes it the current cell; a click on a value of a row already
        selected edits it at once, and keeps the selection (the rows the value goes to)."""
        point: QPoint = event.position().toPoint()
        row = self.indexAt(point).row()
        column = self.column_at(point.x())
        plain = event.modifiers() == Qt.KeyboardModifier.NoModifier
        if row >= 0 and self.may_edit(column):
            self.current_column = column
            if (
                plain
                and event.button() == Qt.MouseButton.LeftButton
                and row in self.selected_rows()
            ):
                # Make the row current without touching the selection.
                self.selectionModel().setCurrentIndex(
                    self.model().index(row, 0), QItemSelectionModel.SelectionFlag.NoUpdate
                )
                self.edit_cell(row, column)
                event.accept()
                return
        super().mousePressEvent(event)
        self.viewport().update()

    def mouseDoubleClickEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        """A double-click on a value of a row not yet selected: the first click selected it."""
        point: QPoint = event.position().toPoint()
        row = self.indexAt(point).row()
        column = self.column_at(point.x())
        if row < 0 or not self.may_edit(column):
            super().mouseDoubleClickEvent(event)
        elif not self.is_editing():
            self.edit_cell(row, column)

    def keyPressEvent(self, event: QKeyEvent) -> None:  # noqa: N802
        """Left and right move the current cell; F2, Enter or Return edit it; a digit, minus
        sign or point starts a new value in it."""
        row = self.currentRow()
        if self.is_editing() or row < 0:
            super().keyPressEvent(event)
            return
        key = event.key()
        if key in (Qt.Key.Key_Left, Qt.Key.Key_Right):
            step = -1 if key == Qt.Key.Key_Left else 1
            column = self.current_column + step
            while 1 <= column <= LAST_COLUMN and not self.may_edit(column):
                column += step
            if 1 <= column <= LAST_COLUMN:
                self.current_column = column
                self.viewport().update()
            return
        if key in (Qt.Key.Key_F2, Qt.Key.Key_Return, Qt.Key.Key_Enter):
            if self.edit_cell(row, self.current_column):
                return
        text = event.text()
        if text and text in "0123456789-.,":
            if self.edit_cell(row, self.current_column):
                editor = self.cell_delegate.open_editor
                assert editor is not None  # edit_cell has just opened it
                line = editor.lineEdit()
                line.selectAll()
                line.insert(text)
                return
        super().keyPressEvent(event)

    def focusInEvent(self, event) -> None:  # noqa: N802
        super().focusInEvent(event)
        self.viewport().update()  # the current cell's outline

    def focusOutEvent(self, event) -> None:  # noqa: N802
        super().focusOutEvent(event)
        self.viewport().update()

    def closeEditor(self, editor: QWidget, hint) -> None:  # noqa: N802
        """Tab and Shift+Tab go on to the row's next or previous value, not another row."""
        row = self._editing_row
        steps = {
            QAbstractItemDelegate.EndEditHint.EditNextItem: 1,
            QAbstractItemDelegate.EndEditHint.EditPreviousItem: -1,
        }
        step = steps.get(hint)
        super().closeEditor(editor, QAbstractItemDelegate.EndEditHint.NoHint)
        if step is None:
            return
        column = self.current_column + step
        while 1 <= column <= LAST_COLUMN and not self.may_edit(column):
            column += step
        if 1 <= column <= LAST_COLUMN:
            self.edit_cell(row, column)
