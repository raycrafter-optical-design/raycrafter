"""The context bar's building blocks, so that every page of the bar looks the same.

Build a page's controls with these rather than with plain Qt widgets:

- ``number_box`` and ``drop_down`` are ``BOX_HEIGHT_PX`` high, with their text right-aligned.
- ``group`` holds a label and the controls it names. A label sits ``LABEL_GAP_PX`` from its
  control, controls in a group ``CONTROL_GAP_PX`` apart.
- ``page_row`` lays the groups out ``GROUP_GAP_PX`` apart, so that a label is plainly closer to
  its own control than to the control before it.

Show or hide a whole group, not its label and control one by one, so the spacing stays even.
Colours, corners and fonts are in the style sheet (``raycrafter.gui.style``).
"""

from __future__ import annotations

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (
    QDoubleSpinBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSizePolicy,
    QWidget,
)

from raycrafter.gui.current_first_combo import CurrentFirstComboBox
from raycrafter.gui.style import CONTEXT_BAR_BOX_HEIGHT_PX

BOX_HEIGHT_PX = CONTEXT_BAR_BOX_HEIGHT_PX  # every number box, drop-down and word button
# Marks the boxes made here, so that the style sheet gives them the slim padding their height
# needs wherever they are (in a dialog too, where the general padding would clip a "g" or "µ").
SLIM_PROPERTY = "slim"
LABEL_GAP_PX = 3  # from a label to the control it names
CONTROL_GAP_PX = 6  # between the controls of one group
GROUP_GAP_PX = 12  # between groups
RIGHT_ALIGNED = Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter

HALF_TURN_DEG = 180.0  # after which a direction without front or back is itself again


def number_box(
    width_px: int,
    limits: tuple[float, float],
    decimals: int,
    suffix: str = "",
    box: QDoubleSpinBox | None = None,
) -> QDoubleSpinBox:
    """A number box for the context bar: right-aligned, applied once typing is done.

    Parameters
    ----------
    width_px : int
        Width of the box.
    limits : tuple of float
        Smallest and largest value.
    decimals : int
        Decimal places shown.
    suffix : str, optional
        Unit after the number, e.g. " mm".
    box : QDoubleSpinBox, optional
        A box of a subclass to set up (e.g. one that shows "flat" for 0); else a new one.
    """
    box = QDoubleSpinBox() if box is None else box
    box.setRange(*limits)
    box.setDecimals(decimals)
    box.setSuffix(suffix)
    box.setAlignment(RIGHT_ALIGNED)
    box.setKeyboardTracking(False)  # a number being typed is applied once, when done
    box.setFixedSize(width_px, BOX_HEIGHT_PX)
    box.setProperty(SLIM_PROPERTY, True)
    return box


def rounded_button(text: str = "") -> QPushButton:
    """A button of the shape and size of Bench and 3D: ``BOX_HEIGHT_PX`` high, rounded all round.

    Text size, padding and corners are the style sheet's for ``modeButton[position="alone"]``,
    so that the Analysis row's buttons and the 3D view's cannot drift apart.
    """
    button = QPushButton(text)
    button.setObjectName("modeButton")
    button.setProperty("position", "alone")
    button.setFixedHeight(BOX_HEIGHT_PX)
    button.setAutoDefault(False)  # in a dialog, Enter must not press it
    return button


class DirectionBox(QDoubleSpinBox):
    """A box for a direction without front or back (a plate's axis, linear light), in degrees.

    180 can be typed, and is shown as the 0 it is. So one step below 0 is one step below 180: Qt's
    own wrapping goes to 180, which is 0 again, and the arrows would never leave it.
    """

    def __init__(self) -> None:
        super().__init__()
        self.setWrapping(True)  # both arrows work at either end

    def stepBy(self, steps: int) -> None:  # noqa: N802
        self.setValue((self.value() + steps * self.singleStep()) % HALF_TURN_DEG)
        self.selectAll()  # as Qt does, so that typing replaces the number


def drop_down(width_px: int) -> CurrentFirstComboBox:
    """A drop-down for the context bar, its text right-aligned like the number boxes'."""
    box = CurrentFirstComboBox()
    box.set_text_alignment(RIGHT_ALIGNED)
    box.setFixedSize(width_px, BOX_HEIGHT_PX)
    box.setProperty(SLIM_PROPERTY, True)
    return box


def show_coating(box: CurrentFirstComboBox, coating: str, offered_count: int) -> None:
    """Show a coating by its key. One that is not among the ``offered_count`` first (a catalogue
    part's own, #592) goes behind them, in place of the one added before."""
    while box.count() > offered_count:
        box.removeItem(box.count() - 1)
    if box.findData(coating) < 0:
        box.addItem(coating, coating)
    box.setCurrentIndex(box.findData(coating))


def group(*widgets: QWidget | str) -> QWidget:
    """A label and the controls it names, held together; a string becomes a label.

    A label is ``LABEL_GAP_PX`` from the control after it; other widgets are
    ``CONTROL_GAP_PX`` apart.
    """
    holder = QWidget()
    # Never wider than its contents: spare room on the page would otherwise stretch the label
    # and move it away from its control.
    holder.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
    layout = QHBoxLayout(holder)
    layout.setContentsMargins(0, 0, 0, 0)
    layout.setSpacing(0)
    for position, widget in enumerate(widgets):
        if isinstance(widget, str):
            widget = QLabel(widget)
        if position > 0:
            follows_label = isinstance(layout.itemAt(layout.count() - 1).widget(), QLabel)
            layout.addSpacing(LABEL_GAP_PX if follows_label else CONTROL_GAP_PX)
        layout.addWidget(widget)
    return holder


def page_row(page: QWidget) -> QHBoxLayout:
    """The layout of a page (or part of one) of the context bar: groups in a row,
    ``GROUP_GAP_PX`` apart, with no margins."""
    layout = QHBoxLayout(page)
    layout.setContentsMargins(0, 0, 0, 0)
    layout.setSpacing(GROUP_GAP_PX)
    return layout
