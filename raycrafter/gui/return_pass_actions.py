"""Sending the light back through the same lenses, in the window (#588): the commands of the Edit menu
and of a mirror's right-click menu, and the dialog that asks how far back the light goes.

The rules are ``raycrafter.core.return_pass``'s. What it refuses is said before the dialog opens
(``send_back_problem``), and the dialog offers only the elements the light can go back through.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from PyQt6.QtCore import QPointF, QRectF, QSize, Qt
from PyQt6.QtGui import QFontMetrics, QPainter, QPainterPath, QPen, QPolygonF
from PyQt6.QtWidgets import (
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QLabel,
    QMenu,
    QMessageBox,
    QSizePolicy,
    QWidget,
)

from raycrafter import palette
from raycrafter.core import return_pass
from raycrafter.core.beam_splitter_cube import side_deg
from raycrafter.core.state import (
    AnyElement,
    BeamSplitterCube,
    OpticalState,
    PlacedLens,
    PlacedMirror,
    is_beam_splitter_cube,
    parts_light,
)
from raycrafter.gui.bar_controls import drop_down
from raycrafter.gui.current_first_combo import CurrentFirstComboBox
from raycrafter.gui.scrolling_dialog import ScrollingDialog
from raycrafter.gui.style import colour_with_alpha

if TYPE_CHECKING:
    from raycrafter.gui.main_window import MainWindow

STATUS_MESSAGE_MS = 8000
TITLE = "Send the light back"
CHOICE_WIDTH_PX = 440  # holds a cube's entry, with room for Linux's wider serif
NO_MIRROR = (
    "There is no mirror that can send the light back. Put a flat mirror behind the lenses and set its "
    "angle to 0°: the light then meets it square on."
)

# The sketch
SKETCH_SIZE = QSize(560, 160)
PART_HALF_HEIGHT_PX = 34
PLATE_HALF_WIDTH_PX = 4  # of a flat plate
OUT_OF_PLANE_RADIUS_PX = 6  # of the mark of light that leaves towards or away from the reader
LINE_OFFSET_PX = 13  # the light's way out is this far above the middle, its way back below
PALE_ALPHA = 90  # of a part the light meets only once


def parts_text(count: int) -> str:
    """ "1 part" or "3 parts"."""
    return "1 part" if count == 1 else f"{count} parts"


def _choice_box() -> CurrentFirstComboBox:
    """A drop-down of parts by name: read from the start, a long name cut at its end."""
    box = drop_down(CHOICE_WIDTH_PX)
    box.set_text_alignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
    box.list_shows_whole_entries = True
    return box


def way_out_deg(cube: BeamSplitterCube) -> float:
    """The side by which light coming back leaves a cube that parts it: 0 (+x), 90 (+y), 180 (-x)
    or 270 (-y). Turned, that side; else straight on, away from the side it went in to."""
    side = side_deg(cube)
    return side if cube.turns_back else (side + 180.0) % 360.0


class ReturnPassSketch(QWidget):
    """What the command does, not to scale: the parts in front of the mirror, the light going out
    through them above the axis and back below it as far as the chosen one.

    The parts met twice are drawn in ink, and the one in front of them, met once, pale.
    """

    def __init__(self, state: OpticalState) -> None:
        super().__init__()
        self.state = state
        self.mirror_index = self.first_index = 0
        self.setMinimumSize(SKETCH_SIZE)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)

    def sizeHint(self) -> QSize:
        """A fixed height, and at least this width."""
        return SKETCH_SIZE

    def show_choice(self, mirror_index: int, first_index: int) -> None:
        """Draw the light sent back from this mirror as far as this element."""
        self.mirror_index, self.first_index = mirror_index, first_index
        self.update()

    def paintEvent(self, _event) -> None:
        """Draw the parts, evenly spaced, then the light."""
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.fillRect(self.rect(), pen_colour(palette.PAPER))
        shown_from = max(self.first_index - 1, 0)
        indices = list(range(shown_from, self.mirror_index + 1))
        left, right, middle = 74.0, self.width() - 62.0, 72.0
        spacing = (right - left) / max(len(indices) - 1, 1)
        x_of = {index: left + spacing * place for place, index in enumerate(indices)}
        for index in indices:
            self._draw_part(painter, index, x_of[index], middle)
        self._draw_names(painter, x_of, middle + PART_HALF_HEIGHT_PX + 8, spacing)
        self._draw_light(painter, x_of, middle, has_more=shown_from > 0)

    def _draw_part(self, painter: QPainter, index: int, x: float, y: float) -> None:
        """A lens as a lens, a flat plate as one, the mirror as a hatched line, anything else as a
        plain line."""
        element = self.state.elements[index]
        met_twice = index >= self.first_index
        ink = pen_colour(palette.TOOL_INK, 255 if met_twice else PALE_ALPHA)
        painter.setPen(QPen(ink, 1.6))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        half = PART_HALF_HEIGHT_PX
        if index == self.mirror_index:
            painter.drawLine(QPointF(x, y - half), QPointF(x, y + half))
            for step in range(-half, half, 8):
                painter.drawLine(QPointF(x, y + step + 8), QPointF(x + 6, y + step))
        elif is_beam_splitter_cube(element):
            painter.drawRect(QRectF(x - 13, y - 13, 26, 26))
            painter.drawLine(QPointF(x - 13, y - 13), QPointF(x + 13, y + 13))
        elif isinstance(element, PlacedLens) and element.window is not None:  # a flat plate
            plate = QRectF(x - PLATE_HALF_WIDTH_PX, y - half, 2 * PLATE_HALF_WIDTH_PX, 2 * half)
            painter.fillRect(plate, pen_colour(palette.TOOL_BRASS, 110 if met_twice else 45))
            painter.drawRect(plate)
        elif isinstance(element, PlacedLens) and element.thickness > 0.0:
            path = QPainterPath(QPointF(x, y - half))
            path.quadTo(x + 15, y, x, y + half)
            path.quadTo(x - 15, y, x, y - half)
            painter.fillPath(path, pen_colour(palette.TOOL_BRASS, 110 if met_twice else 45))
            painter.drawPath(path)
        elif isinstance(element, PlacedMirror):  # a fold, drawn unfolded
            painter.drawLine(QPointF(x - 9, y + half), QPointF(x + 9, y - half))
        else:
            painter.drawLine(QPointF(x, y - half), QPointF(x, y + half))

    def _draw_names(
        self, painter: QPainter, x_of: dict[int, float], y: float, spacing: float
    ) -> None:
        """The parts' names in two rows by turns, each cut to its room."""
        metrics = QFontMetrics(painter.font())
        room = min(1.9 * spacing, 190.0) if len(x_of) > 1 else 190.0
        for place, (index, x) in enumerate(x_of.items()):
            painter.setPen(
                pen_colour(palette.TEXT if index >= self.first_index else palette.TEXT_MUTED)
            )
            name = metrics.elidedText(
                self.state.elements[index].name, Qt.TextElideMode.ElideRight, int(room)
            )
            width = metrics.horizontalAdvance(name) + 2
            left = min(max(x - 0.5 * width, 2.0), self.width() - width - 2.0)
            row_y = y + (place % 2) * metrics.height()
            painter.drawText(QRectF(left, row_y, width, metrics.height()), name)

    def _draw_way_out(self, painter: QPainter, start: QPointF, middle: float) -> None:
        """The light leaving a cube's side: up or down (+y, -y) as in the side view; else the mark
        of an arrow seen from behind (away) or from in front (towards), and which in words."""
        element = self.state.elements[self.first_index]
        assert isinstance(element, PlacedLens) and element.cube is not None
        side = way_out_deg(element.cube)
        if side in (90.0, 270.0):
            up = 1.0 if side == 90.0 else -1.0
            tip = QPointF(start.x(), middle - up * (PART_HALF_HEIGHT_PX + 4.0))
            painter.drawLine(start, tip)
            back = [tip + QPointF(-4.0, up * 9.0), tip + QPointF(4.0, up * 9.0)]
            painter.drawPolygon(QPolygonF([tip, *back]))
            return
        radius = OUT_OF_PLANE_RADIUS_PX
        painter.setBrush(pen_colour(palette.PAPER))
        painter.drawEllipse(start, radius, radius)
        painter.setBrush(pen_colour(palette.RAY))
        if side == 0.0:  # +x, away: a cross
            arm = 0.6 * radius
            for across in (arm, -arm):
                painter.drawLine(start + QPointF(-arm, -across), start + QPointF(arm, across))
        else:  # -x, towards: a dot
            painter.drawEllipse(start, 2.0, 2.0)
        words = "away from you" if side == 0.0 else "towards you"
        width = QFontMetrics(painter.font()).horizontalAdvance(words) + 2
        left = max(start.x() - 0.5 * width, 2.0)
        painter.setPen(pen_colour(palette.TEXT))
        painter.drawText(QPointF(left, start.y() + radius + 14.0), words)

    def _draw_light(
        self, painter: QPainter, x_of: dict[int, float], middle: float, has_more: bool
    ) -> None:
        """Out above the axis to the mirror, and back below it past the last part met again."""
        out_y, back_y = middle - LINE_OFFSET_PX, middle + LINE_OFFSET_PX
        mirror_x, start_x = x_of[self.mirror_index], 8.0
        leaves_by_the_side = parts_light(self.state.elements[self.first_index])  # a cube's (#592)
        end_x = x_of[self.first_index] - (0.0 if leaves_by_the_side else 30.0)
        painter.setPen(QPen(pen_colour(palette.RAY), 2.0))
        painter.setBrush(pen_colour(palette.RAY))
        painter.drawLine(QPointF(start_x, out_y), QPointF(mirror_x, out_y))
        painter.drawLine(QPointF(mirror_x, out_y), QPointF(mirror_x, back_y))
        painter.drawLine(QPointF(mirror_x, back_y), QPointF(end_x, back_y))
        middle_x = 0.5 * (x_of[max(self.mirror_index - 1, self.first_index)] + mirror_x)
        arrow_head(painter, middle_x, out_y, 1.0)
        arrow_head(painter, middle_x, back_y, -1.0)
        if leaves_by_the_side:
            self._draw_way_out(painter, QPointF(end_x, back_y), middle)
        else:
            arrow_head(painter, end_x, back_y, -1.0)
        if has_more:
            painter.setPen(pen_colour(palette.TEXT_MUTED))
            painter.drawText(QPointF(12.0, out_y - 8.0), "\u2026")


def pen_colour(colour: str, alpha: int = 255):
    """A palette colour, paler with a lower ``alpha`` (0 to 255)."""
    return colour_with_alpha(colour, alpha)


def arrow_head(painter: QPainter, x: float, y: float, direction: float) -> None:
    """A small filled arrow head with its tip at ``x``, pointing right (+1) or left (-1)."""
    back = x - 9.0 * direction
    painter.drawPolygon(QPolygonF([QPointF(x, y), QPointF(back, y - 4.0), QPointF(back, y + 4.0)]))


class SendBackDialog(ScrollingDialog):
    """Asks how far back the light goes, and shows what the command will do.

    Parameters
    ----------
    parent : QWidget or None
        The window it belongs to.
    state : OpticalState
        The bench, which is not changed.
    mirrors : list of int
        The mirrors that can send the light back (``return_pass.send_back_problem``); with more
        than one the dialog asks which.
    """

    def __init__(self, parent: QWidget | None, state: OpticalState, mirrors: list[int]) -> None:
        super().__init__(parent)
        self.setWindowTitle(TITLE)
        self.state = state
        self.mirror_box = _choice_box()
        for index in mirrors:
            self.mirror_box.addItem(f"{index}: {state.elements[index].name}", index)
        self.mirror_box.setCurrentIndex(len(mirrors) - 1)
        self.first_box = _choice_box()
        self.first_box.setToolTip("The last part the light meets on its way back")
        self.sketch = ReturnPassSketch(state)
        self.limit_note = QLabel()
        self.limit_note.setObjectName("hintLabel")
        self.limit_note.setWordWrap(True)
        explanation = QLabel(
            "The bench shows the way back behind the mirror. It stays the mirror image of the way "
            "there: change a part, and both follow. What stands behind the mirror now, and the image "
            "plane, move to behind the way back."
        )
        explanation.setWordWrap(True)

        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Cancel)
        accept = buttons.addButton(TITLE, QDialogButtonBox.ButtonRole.AcceptRole)
        assert accept is not None
        accept.setDefault(True)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)

        layout = QFormLayout()
        layout.addRow(self.sketch)
        if len(mirrors) > 1:
            layout.addRow("From the mirror", self.mirror_box)
        layout.addRow("Back through", self.first_box)
        layout.addRow(self.limit_note)
        layout.addRow(explanation)
        self.lay_out(layout, buttons)
        self.mirror_box.currentIndexChanged.connect(self._mirror_chosen)
        self.first_box.currentIndexChanged.connect(self._first_chosen)
        self._mirror_chosen()

    def _mirror_chosen(self) -> None:
        """Offer the parts the light can go back through from this mirror."""
        mirror = self.mirror_index
        reachable, problem = return_pass.how_far_back(self.state, mirror)
        self.first_box.blockSignals(True)
        self.first_box.clear()
        for index in reachable:
            count = mirror - index
            name = self.state.elements[index].name
            text = f"{name} only" if count == 1 else f"{parts_text(count)}, as far as {name}"
            self.first_box.addItem(text, index)
        try:
            usual = return_pass.default_first_element(self.state, mirror)
        except ValueError:  # no lens there: an iris, say, or a window
            usual = reachable[0]
        self.first_box.setCurrentIndex(self.first_box.findData(usual))
        self.first_box.blockSignals(False)
        self.limit_note.setText(f"No further than that: {problem}." if problem else "")
        self._first_chosen()

    def _first_chosen(self) -> None:
        self.sketch.show_choice(self.mirror_index, self.first_index)

    @property
    def mirror_index(self) -> int:
        """The mirror that is to send the light back."""
        return int(self.mirror_box.currentData())

    @property
    def first_index(self) -> int:
        """The element the light goes back as far as."""
        return int(self.first_box.currentData())


class ReturnPassActions:
    """Carries the commands out on the window's design.

    Parameters
    ----------
    window : MainWindow
        The window whose design is changed.
    """

    def __init__(self, window: MainWindow) -> None:
        self.window = window

    def add_menu_actions(self, menu: QMenu) -> None:
        """The command of the Edit menu. It can always be chosen, and says why where it
        cannot be carried out: a menu bar shows no tooltips on macOS."""
        menu.addSeparator()
        self.send_action = menu.addAction(f"{TITLE}\u2026")
        self.send_action.triggered.connect(lambda _checked=False: self.ask())

    def add_mirror_entries(self, menu: QMenu, mirror_index: int) -> None:
        """A mirror's own entry, to send the light back, greyed with the reason where it cannot.
        The mirror that already does has none: deleting it, or undo, ends the return pass."""
        places = return_pass.layout(self._state)
        if places is not None and places.mirror == mirror_index:
            return
        action = menu.addAction(f"{TITLE}\u2026")
        problem = return_pass.send_back_problem(self._state, mirror_index)
        action.setEnabled(problem is None)
        action.setToolTip(problem or "Through the same lenses, from this mirror")
        action.triggered.connect(lambda _checked=False: self.ask(mirror_index))
        menu.setToolTipsVisible(True)

    def add_way_back_heading(self, menu: QMenu, element: AnyElement, element_index: int) -> None:
        """Say at the top of a return element's menu that its entries are the part's own."""
        heading = menu.addAction(f"{element.name}, met again on the way back")
        heading.setEnabled(False)
        action = menu.addAction("Select it on the way there")
        action.triggered.connect(
            lambda _checked=False: self.window.side_view.set_selected_element(element_index)
        )
        menu.addSeparator()

    @property
    def _state(self) -> OpticalState:
        return self.window.model.state

    def _mirrors(self) -> list[int]:
        """The mirrors on the bench that can send the light back."""
        return [
            index
            for index in range(len(self._state.elements))
            if return_pass.send_back_problem(self._state, index) is None
        ]

    def why_not(self) -> str | None:
        """Why no mirror on the bench can send the light back, for the Edit menu; None if one can."""
        if self._mirrors():
            return None
        state = self._state
        square = [
            index
            for index, element in enumerate(state.elements)
            if isinstance(element, PlacedMirror) and return_pass.mirror_problem(element) is None
        ]
        if not square and not state.return_passes:
            return NO_MIRROR
        return return_pass.send_back_problem(state, square[-1])

    def ask(self, mirror_index: int | None = None) -> None:
        """Open the dialog for this mirror, or for the selected one or any that can do it, and do
        what is chosen."""
        problem = (
            self.why_not()
            if mirror_index is None
            else return_pass.send_back_problem(self._state, mirror_index)
        )
        if problem is not None:
            QMessageBox.information(self.window, TITLE, problem)
            return
        mirrors = self._mirrors() if mirror_index is None else [mirror_index]
        selected = self.window.side_view.selected_index
        if selected in mirrors:
            mirrors = [selected]
        dialog = SendBackDialog(self.window, self._state, mirrors)
        if dialog.exec() == QDialog.DialogCode.Accepted:
            self.send(dialog.mirror_index, dialog.first_index)

    def send(self, mirror_index: int, first_index: int) -> None:
        """Send the light back, as one undo step."""
        try:
            places = self.window.model.send_light_back(mirror_index, first_index)
        except ValueError as error:  # black boxes beside a medium, for example
            QMessageBox.information(self.window, TITLE, str(error))
            return
        self._redraw(
            f"The light goes back through {parts_text(places.count)}",
            "Change a part on either side of the mirror, and the other follows",
        )

    def _redraw(self, message: str, detail: str) -> None:
        """Draw the new bench, and say what was done: ``detail`` in the message's tooltip."""
        self.window.side_view.rebuild_element_graphics()
        self.window.request_update()
        status_bar = self.window.statusBar()
        status_bar.showMessage(message, STATUS_MESSAGE_MS)
        status_bar.setToolTip(detail)

        def forget(shown: str) -> None:  # the tooltip goes with its message
            if shown != message:
                status_bar.setToolTip("")
                status_bar.messageChanged.disconnect(forget)

        status_bar.messageChanged.connect(forget)
