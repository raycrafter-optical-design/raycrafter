"""The gap dimensions on the side view, and the box in which a new gap is typed.

Each air gap is drawn along the bottom of the view as a line with arrowheads between the two
vertices it runs between, labelled with its length. Labels are kept inside the view: one whose
gap's middle is too near an edge, or off it, is moved in from the edge (#303). Labels that would
overlap are raised to another row; once every row is taken, a label is moved along beside the
one before it, with a dotted leader back to its gap (``place_labels``). A label is coloured by
whether the gap can be typed; a locked gap's label is also boxed. Where a plane is on a lens's
focal point, or close to it, the label says so ("= F", or on an orange ground "9.2 off F"; "scan
plane" for a scanner before a black-box scan lens; see ``core.focal_links``).
``GapDimensions.update`` runs on every change, including each step of a drag, so
all the lines are one plot item and a label's text is set only when it changes.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np
import pyqtgraph as pg
from PyQt6.QtCore import QEvent, QPointF, Qt, pyqtSignal
from PyQt6.QtGui import QFocusEvent, QKeyEvent, QWheelEvent
from PyQt6.QtWidgets import QDoubleSpinBox, QWidget

from raycrafter import palette
from raycrafter.core.focal_links import GapNote
from raycrafter.core.gaps import AirGap
from raycrafter.gui.style import colour_with_alpha, join_with_gaps, scaled_font

BOTTOM_MARGIN_PX = 4  # from the bottom of the plot to the lowest dimension line
ROW_HEIGHT_PX = 16  # between one row of dimensions and the next
LABEL_MARGIN_PX = 1  # around the text; kept small so the lowest row stays clear of the lenses
ROW_COUNT = 3  # labels that would overlap are spread over at most this many rows
LABEL_SPACE_PX = 4  # smallest space between two labels in a row
VIEW_EDGE_MARGIN_PX = 2  # between a label and the left or right edge of the view
ARROW_LENGTH_PX = 6
ARROW_HALF_HEIGHT_PX = 3
LABEL_FONT_SCALE = 0.85
LABEL_Z_VALUE = 70  # above the lenses, their drag regions and the image line
MAX_TYPED_GAP_MM = 100000.0
EDITOR_WIDTH_PX = 100

# How a gap's label is drawn.
EDITABLE = "editable"  # can be typed
FIXED = "fixed"  # cannot be typed (e.g. "Lock focus" sets it)
LOCKED = "locked"  # locked by the user, or inside a Plossl pair
LABEL_COLOURS = {
    EDITABLE: palette.GAP_EDITABLE,
    FIXED: palette.GAP_FIXED,
    LOCKED: palette.GAP_LOCKED,
}


def place_labels(
    middles_px: list[float],
    widths_px: list[float],
    view_left_px: float,
    view_right_px: float,
    clear_right_px: Sequence[float] = (np.inf,) * ROW_COUNT,
) -> list[tuple[float, int]]:
    """Where each gap label goes: its centre (px along the view) and its row (0 lowest).

    The labels are given in order along the axis, each by the middle of its gap and its
    width, in pixels on one scale with the view's edges. A label is centred on its gap where
    it fits inside the view, and moved in from the edge where it does not (#303). It takes the
    lowest row in which it clears the label before it and the buttons in the view's corner,
    which start at ``clear_right_px`` in each row. Once every row is taken, it moves left of the
    buttons if there is room, else beside the label that ends furthest left, unless that would push it out of the view. Only then may
    two labels overlap, or a button cover one.
    """
    row_right_edges_px = [-np.inf] * ROW_COUNT
    places = []
    for middle_px, width_px in zip(middles_px, widths_px):
        half_width_px = 0.5 * width_px
        lowest_px = view_left_px + VIEW_EDGE_MARGIN_PX + half_width_px
        highest_px = view_right_px - VIEW_EDGE_MARGIN_PX - half_width_px
        if lowest_px > highest_px:  # wider than the view: centre it there
            centre_px = 0.5 * (view_left_px + view_right_px)
        else:
            centre_px = min(max(middle_px, lowest_px), highest_px)

        free_rows = [
            row
            for row, right_edge in enumerate(row_right_edges_px)
            if centre_px - half_width_px >= right_edge + LABEL_SPACE_PX
            and centre_px + half_width_px <= clear_right_px[row]
        ]
        # Moved left, just clear of the buttons, by row
        beside_buttons = [
            (clear_px - half_width_px, row)
            for row, (right_edge, clear_px) in enumerate(zip(row_right_edges_px, clear_right_px))
            if np.isfinite(clear_px)
            and clear_px - half_width_px < centre_px
            and clear_px - width_px >= max(right_edge + LABEL_SPACE_PX, lowest_px - half_width_px)
        ]
        if free_rows:
            row = free_rows[0]
        elif beside_buttons:
            centre_px, row = beside_buttons[0]
        else:  # every row is taken here: beside the label that ends furthest left
            row = int(np.argmin(row_right_edges_px))
            beside_px = row_right_edges_px[row] + LABEL_SPACE_PX + half_width_px
            centre_px = max(centre_px, min(beside_px, max(highest_px, lowest_px)))
        row_right_edges_px[row] = centre_px + half_width_px
        places.append((centre_px, row))
    return places


def gap_text(width_mm: float) -> str:
    """The label of a gap, e.g. ``"47.30 mm"``."""
    return f"{width_mm + 0.0:.2f} mm".replace("-0.00 ", "0.00 ")


class GapDimensions:
    """The plot items that dimension every air gap.

    Parameters
    ----------
    plot_item : pyqtgraph.PlotItem
        The side view's plot.
    """

    def __init__(self, plot_item: pg.PlotItem) -> None:
        self.plot_item = plot_item
        self.gaps: list[AirGap] = []  # those drawn, in the order of the labels
        self.labels: list[pg.TextItem] = []  # a pool: only the first len(gaps) are shown
        # The width and height (px) that buttons take of the view's bottom-right corner.
        self.buttons_px: Callable[[], tuple[float, float]] = lambda: (0.0, 0.0)
        # False while zoomed in: the labels of all the gaps out of view would pile up at its edges.
        self.shows_gaps_out_of_view = True

        # Faint lines dropping from each vertex on the axis to its dimension line.
        self.extension_curve = pg.PlotCurveItem(
            pen=pg.mkPen(palette.FAINT, width=1, style=Qt.PenStyle.DotLine), connect="finite"
        )
        self.line_curve = pg.PlotCurveItem(
            pen=pg.mkPen(palette.GAP_LINE, width=1), connect="finite"
        )
        # From a label that had to be moved off its gap back to the gap's dimension line.
        self.leader_curve = pg.PlotCurveItem(
            pen=pg.mkPen(palette.GAP_LINE, width=1, style=Qt.PenStyle.DotLine), connect="finite"
        )
        for curve in (self.extension_curve, self.line_curve, self.leader_curve):
            curve.setZValue(-5)  # above the grid, behind the lenses and rays
            plot_item.addItem(curve, ignoreBounds=True)

    def update(
        self,
        gaps: list[AirGap],
        label_style: Callable[[AirGap], str],
        notes: dict[int, GapNote],
    ) -> None:
        """Draw these gaps.

        ``label_style`` gives each gap's look: EDITABLE, FIXED or LOCKED. ``notes`` are what
        to add about focal points, by the gap's index.
        """
        self.gaps = gaps
        while len(self.labels) < len(gaps):
            self.labels.append(self._new_label())
        for label in self.labels[len(gaps) :]:
            label.hide()
        for gap, label in zip(gaps, self.labels):
            self._set_label_text(
                label, gap.width_mm, label_style(gap), notes.get(gap.element_index)
            )
        self.place()

    def place(self) -> None:
        """Put the gaps' dimensions where they go at the current size and axis ranges."""
        view_box = self.plot_item.vb
        mm_per_px_z, mm_per_px_y = view_box.viewPixelSize()
        (view_left_z, view_right_z), (bottom_y, _top_y) = view_box.viewRange()

        shown: list[tuple[AirGap, pg.TextItem]] = []
        for gap, label in zip(self.gaps, self.labels):
            in_view = gap.end_z >= view_left_z and gap.start_z <= view_right_z
            is_shown = bool(in_view or self.shows_gaps_out_of_view)  # not numpy's, for Qt
            label.setVisible(is_shown)
            if is_shown:
                shown.append((gap, label))
            else:  # at the edge its gap is beyond, for the box if this gap is being typed
                label.setPos(min(max(gap.start_z, view_left_z), view_right_z), bottom_y)
        buttons_width_px, buttons_height_px = self.buttons_px()
        beside_buttons_px = view_right_z / mm_per_px_z - buttons_width_px
        # A label goes on the middle of the part of its gap that is in view.
        places = place_labels(
            [
                0.5
                * float(np.clip((gap.start_z, gap.end_z), view_left_z, view_right_z).sum())
                / mm_per_px_z
                for gap, _label in shown
            ],
            [label.boundingRect().width() for _gap, label in shown],
            view_left_z / mm_per_px_z,
            view_right_z / mm_per_px_z,
            [
                beside_buttons_px
                if BOTTOM_MARGIN_PX + row * ROW_HEIGHT_PX < buttons_height_px
                else np.inf
                for row in range(ROW_COUNT)
            ],
        )

        lines_z, lines_y, extensions_z, extensions_y = [], [], [], []
        leaders_z, leaders_y = [], []
        for (gap, label), (centre_px, row) in zip(shown, places):
            line_y = bottom_y + (BOTTOM_MARGIN_PX + row * ROW_HEIGHT_PX) * mm_per_px_y
            centre_z = centre_px * mm_per_px_z
            label.setPos(centre_z, line_y)

            # A leader where the label no longer stands over any visible part of its gap.
            half_width_z = 0.5 * label.boundingRect().width() * mm_per_px_z
            shown_start_z = max(gap.start_z, view_left_z)
            shown_end_z = min(gap.end_z, view_right_z)
            if shown_start_z <= shown_end_z:
                if centre_z - half_width_z > shown_end_z:
                    leaders_z.append([shown_end_z, centre_z - half_width_z])
                    leaders_y.append([line_y, line_y])
                elif centre_z + half_width_z < shown_start_z:
                    leaders_z.append([centre_z + half_width_z, shown_start_z])
                    leaders_y.append([line_y, line_y])

            for end_z in (gap.start_z, gap.end_z):
                extensions_z.append([end_z, end_z])
                extensions_y.append([0.0, line_y])
            lines_z.append([gap.start_z, gap.end_z])
            lines_y.append([line_y, line_y])

            # Arrowheads pointing outwards at the two ends, if the gap has room for both.
            arrow_z = ARROW_LENGTH_PX * mm_per_px_z
            arrow_y = ARROW_HALF_HEIGHT_PX * mm_per_px_y
            if gap.width_mm >= 2.0 * arrow_z:
                for tip_z, inwards in ((gap.start_z, 1.0), (gap.end_z, -1.0)):
                    base_z = tip_z + inwards * arrow_z
                    lines_z.append([base_z, tip_z, base_z])
                    lines_y.append([line_y + arrow_y, line_y, line_y - arrow_y])

        self._set_curve(self.line_curve, lines_z, lines_y)
        self._set_curve(self.extension_curve, extensions_z, extensions_y)
        self._set_curve(self.leader_curve, leaders_z, leaders_y)

    def gap_at(self, scene_position: QPointF) -> AirGap | None:
        """The gap whose label is under the pointer, if any."""
        for gap, label in zip(self.gaps, self.labels):
            if label.isVisible() and label.sceneBoundingRect().contains(scene_position):
                return gap
        return None

    def label_scene_centre(self, element_index: int) -> QPointF:
        """Where the label of the gap behind this lens is, in scene coordinates.

        ``element_index`` is SOURCE_GAP_INDEX for the gap from the source plane.
        """
        position = [gap.element_index for gap in self.gaps].index(element_index)
        return self.labels[position].sceneBoundingRect().center()

    def _new_label(self) -> pg.TextItem:
        label = pg.TextItem(anchor=(0.5, 1), fill=colour_with_alpha(palette.PAPER, 220))
        label.setFont(scaled_font(label.textItem.font(), LABEL_FONT_SCALE))
        label.textItem.document().setDocumentMargin(LABEL_MARGIN_PX)
        label.setZValue(LABEL_Z_VALUE)
        label.shown_as = None  # (text, style) last set, to avoid laying text out again
        self.plot_item.addItem(label, ignoreBounds=True)
        return label

    @staticmethod
    def _set_label_text(
        label: pg.TextItem, width_mm: float, style: str, note: GapNote | None
    ) -> None:
        text = gap_text(width_mm)
        if note is not None:
            text += f"  {note.text}"
        warning = note is not None and note.is_warning
        if label.shown_as == (text, style, warning):
            label.setToolTip("" if note is None else note.explanation)
            return
        colour = LABEL_COLOURS[style]
        # A warning is light text on a filled ground: a colour alone is easy to miss.
        label.setText(text, color=palette.PAPER if warning else colour)
        # pyqtgraph keeps the pen and brush in ``label.border`` and ``label.fill`` and draws
        # them in ``paint``.
        label.fill = pg.mkBrush(
            palette.KEY_PLANE if warning else colour_with_alpha(palette.PAPER, 220)
        )
        label.border = pg.mkPen(colour if style == LOCKED else None)
        label.setToolTip("" if note is None else note.explanation)
        label.update()
        label.shown_as = (text, style, warning)

    @staticmethod
    def _set_curve(curve: pg.PlotCurveItem, segments_z: list, segments_y: list) -> None:
        if segments_z:
            curve.setData(*join_with_gaps(segments_z, segments_y))
        else:
            curve.setData([], [])


class GapEditor(QDoubleSpinBox):
    """A number box laid over a gap's label, for typing the new length.

    Enter, or clicking elsewhere, accepts the value; Escape abandons it. Tab and Shift+Tab
    accept it too, and ask for the next or the previous gap's box (#303). The box removes
    itself in every case.

    Signals
    -------
    accepted(int, float)
        A different value was entered for the gap behind this lens: (lens index, mm).
    closed
        The box has gone, whether or not a value was accepted.
    step_requested(int, int)
        Tab (+1) or Shift+Tab (-1) was pressed in the box of the gap behind this lens:
        (lens index, step). Sent after the value is accepted and the box has closed.
    """

    accepted = pyqtSignal(int, float)
    closed = pyqtSignal()
    step_requested = pyqtSignal(int, int)

    def __init__(self, gap: AirGap, centre: QPointF, parent: QWidget) -> None:
        super().__init__(parent)
        self.element_index = gap.element_index
        self.is_open = True
        # No arrows, by the style sheet (#gapEditor). Not setButtonSymbols(NoButtons): a styled
        # box then gets a text field 1 px wide, and what is typed cannot be seen.
        self.setObjectName("gapEditor")
        self.setDecimals(3)
        self.setRange(0.0, MAX_TYPED_GAP_MM)
        self.setSuffix(" mm")
        self.setValue(gap.width_mm)
        self.initial_value = self.value()  # the gap as shown, rounded to the box's decimals

        self.move_to(centre)
        self.show()
        self.setFocus()
        self.selectAll()

    def move_to(self, centre: QPointF) -> None:
        """Put the box over this point of the view, kept inside it."""
        view = self.parentWidget()
        height = self.sizeHint().height()
        left = min(max(centre.x() - EDITOR_WIDTH_PX / 2, 0), view.width() - EDITOR_WIDTH_PX)
        top = min(max(centre.y() - height / 2, 0), view.height() - height)
        self.setGeometry(int(left), int(top), EDITOR_WIDTH_PX, height)

    def accept_value(self) -> None:
        """Close the box and report its value, unless it is the one it started with."""
        if not self.is_open:
            return
        self.interpretText()
        value = self.value()
        self.close_editor()
        if value != self.initial_value:  # re-entering the rounded value must not move lenses
            self.accepted.emit(self.element_index, value)

    def close_editor(self) -> None:
        """Remove the box without applying anything."""
        if not self.is_open:
            return
        self.is_open = False  # first: hiding a focused box sends it a focus-out
        self.hide()
        self.deleteLater()
        self.closed.emit()

    def event(self, event: QEvent) -> bool:
        """Keep Escape for this box; the window also uses it as a shortcut. Tab and Shift+Tab
        step to the next or previous gap; caught here, as Qt would otherwise move the focus."""
        if event.type() == QEvent.Type.ShortcutOverride and event.key() == Qt.Key.Key_Escape:
            event.accept()
            return True
        if event.type() == QEvent.Type.KeyPress and event.key() in (
            Qt.Key.Key_Tab,
            Qt.Key.Key_Backtab,
        ):
            backwards = event.key() == Qt.Key.Key_Backtab or bool(
                event.modifiers() & Qt.KeyboardModifier.ShiftModifier
            )
            element_index = self.element_index
            self.accept_value()
            self.step_requested.emit(element_index, -1 if backwards else 1)
            return True
        return super().event(event)

    def keyPressEvent(self, event: QKeyEvent) -> None:
        """Enter accepts and Escape abandons."""
        if event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            self.accept_value()
        elif event.key() == Qt.Key.Key_Escape:
            self.close_editor()
        else:
            super().keyPressEvent(event)

    def wheelEvent(self, event: QWheelEvent) -> None:
        """Leave Cmd/Ctrl and scroll to the view, which zooms with it: the pointer is over this
        box after the click that opened it, and Qt would step the gap by 10 mm a notch."""
        if event.modifiers() & Qt.KeyboardModifier.ControlModifier:
            event.ignore()
        else:
            super().wheelEvent(event)

    def focusOutEvent(self, event: QFocusEvent) -> None:
        """Clicking elsewhere accepts; switching application or opening a menu does not."""
        super().focusOutEvent(event)
        temporary = (Qt.FocusReason.ActiveWindowFocusReason, Qt.FocusReason.PopupFocusReason)
        if event.reason() not in temporary:
            self.accept_value()
