"""Dialogs that fit any screen: what they hold scrolls, and their buttons are always in reach.

A laptop of 1366 x 768 at 150 % has 911 x 512 of Qt's pixels, less than many a dialog needs. Every
dialog that may be larger is a ``ScrollingDialog``: with room for it, it looks as if there were no
scroll area. ``ContentScroller`` is the area alone, for a window that lays itself out.

Qt opens a dialog at no more than two thirds of the screen's height, which squeezed those of
word-wrapped text until its lines were cut; a ``ScrollingDialog`` takes the size its text needs.
"""

from __future__ import annotations

from PyQt6.QtCore import QEvent, QObject, QSize, Qt
from PyQt6.QtWidgets import (
    QAbstractSpinBox,
    QApplication,
    QComboBox,
    QDialog,
    QFormLayout,
    QFrame,
    QLayout,
    QScrollArea,
    QSlider,
    QVBoxLayout,
    QWidget,
)

from raycrafter.gui.app import TITLE_BAR_ALLOWANCE_PX

VALUE_BOXES = (QAbstractSpinBox, QComboBox, QSlider)  # what the wheel would change
TAKES_WHEEL_PROPERTY = "takesFocusFromTheWheel"  # on a box that did before it was in a scroller
LEAST_SIZE = QSize(240, 120)  # of the part that scrolls


def form_between(intro: QWidget, form: QFormLayout, note: QWidget | None = None) -> QVBoxLayout:
    """A form with a text above it, and perhaps one below. As rows of the form, two wrapped texts can
    get each other's height, which cuts the lines of one."""
    rows = QVBoxLayout()
    rows.addWidget(intro)
    rows.addLayout(form)
    if note is not None:
        rows.addWidget(note)
    return rows


class Shrinkable(QWidget):
    """Content with a part that may shrink, as a plot: it scrolls only below its least height.
    With wrapped text beside the plot, Qt would ask for the plot's usual height instead.

    Parameters
    ----------
    content : QLayout
        What it holds, in a layout that has no parent yet.
    """

    def __init__(self, content: QLayout) -> None:
        super().__init__()
        content.setContentsMargins(0, 0, 0, 0)
        inside = _NoHeightForWidth()
        inside.setLayout(content)
        around = QVBoxLayout(self)  # a scroll area asks its widget's layout, not the widget
        around.setContentsMargins(0, 0, 0, 0)
        around.addWidget(inside)


class _NoHeightForWidth(QWidget):
    def hasHeightForWidth(self) -> bool:  # noqa: N802  (Qt's name)
        return False


class ContentScroller(QScrollArea):
    """A scroll area without a frame that asks for all the room its content needs.

    Parameters
    ----------
    content : QWidget
        What scrolls once there is less room than its least size.
    """

    def __init__(self, content: QWidget) -> None:
        super().__init__()
        self.setFrameShape(QFrame.Shape.NoFrame)
        self.setWidgetResizable(True)
        # Else it, not the first box, would be ready for typing in a dialog that has just opened
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.setWidget(content)
        for each in (self.viewport(), content):  # the window's own background shows through
            each.setAutoFillBackground(False)

    def minimumSizeHint(self) -> QSize:  # noqa: N802  (Qt's name)
        """Small: the content scrolls."""
        return LEAST_SIZE

    def sizeHint(self) -> QSize:  # noqa: N802  (Qt's name)
        """The size at which the content is whole, the lines of its wrapped text too."""
        content = self.widget()
        content.ensurePolished()
        size = content.sizeHint().expandedTo(content.minimumSizeHint())
        size = size.expandedTo(content.minimumSize()).boundedTo(content.maximumSize())
        if content.hasHeightForWidth():
            size.setHeight(max(size.height(), content.heightForWidth(size.width())))
        return size

    def settle(self) -> None:
        """Bring the content's sizes up to date with what it holds and with the font."""
        for each in self.widget().findChildren(QWidget):
            each.ensurePolished()
        layout = self.widget().layout()
        for each in (*self.widget().findChildren(QLayout), layout):
            each.invalidate()  # a size asked for before is kept
        layout.activate()

    def keep_whole_width(self) -> None:
        """Ask for the content's least width, beside the upright bar: it then only scrolls down.
        To be called again when the content has changed."""
        self.settle()
        self.setMinimumWidth(self._whole_width())

    def is_too_narrow(self) -> bool:
        """True if the content has come to need more than ``keep_whole_width`` asked for."""
        return self._whole_width() > self.minimumWidth()

    def _whole_width(self) -> int:
        bar_px = self.verticalScrollBar().sizeHint().width()
        return self.widget().minimumSizeHint().width() + bar_px

    def scroll_past_boxes(self) -> None:
        """Let the wheel scroll over a number box or a drop-down that has not been clicked, where
        it would otherwise change a value unseen."""
        for kind in VALUE_BOXES:
            for box in self.widget().findChildren(kind):
                if box.focusPolicy() == Qt.FocusPolicy.WheelFocus:
                    # Else Qt gives it the focus just before ``eventFilter`` asks whether it has it
                    box.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
                    box.setProperty(TAKES_WHEEL_PROPERTY, True)
                box.removeEventFilter(self)
                box.installEventFilter(self)

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:  # noqa: N802  (Qt's name)
        if event.type() == QEvent.Type.Wheel and isinstance(watched, VALUE_BOXES):
            if not watched.hasFocus():
                if self.verticalScrollBar().maximum() > 0:
                    QApplication.sendEvent(self.viewport(), event)
                    return True
                if watched.property(TAKES_WHEEL_PROPERTY):  # nothing to scroll: as any box
                    watched.setFocus(Qt.FocusReason.MouseFocusReason)
        return super().eventFilter(watched, event)


class ScrollingDialog(QDialog):
    """A dialog whose content scrolls above its row of buttons on a screen too small for it."""

    scroller: ContentScroller
    own_size: QSize | None = None  # what it gave itself; another is the user's choice

    def lay_out(
        self,
        content: QLayout,
        footer: QLayout | QWidget,
        margins: tuple[int, int, int, int] = (12, 12, 12, 12),
        spacing: int = 8,
    ) -> None:
        """Fill the dialog.

        Parameters
        ----------
        content : QLayout
            All but the buttons, in a layout that has no parent yet.
        footer : QLayout or QWidget
            The buttons, and what stands beside them: always in view.
        margins : tuple of int
            Left, top, right and bottom (px).
        spacing : int
            Between the content and the footer (px).
        """
        holder = QWidget()
        holder.setLayout(content)
        for form in (content, *content.findChildren(QFormLayout)):
            if isinstance(form, QFormLayout):
                # On a Mac a form keeps its fields to the width they ask for, but reckons the height
                # of wrapped text by the width of the whole column: its lines were cut
                form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        content.setContentsMargins(0, 0, 0, 0)
        self.scroller = ContentScroller(holder)
        holder.installEventFilter(self)
        rows = QVBoxLayout(self)
        rows.setContentsMargins(*margins)
        rows.setSpacing(spacing)
        rows.addWidget(self.scroller, 1)
        if isinstance(footer, QWidget):
            rows.addWidget(footer)
        else:
            rows.addLayout(footer)

    def size_within(self, room: QSize) -> QSize:
        """The size to open at: what the content needs, or as much of it as ``room`` has."""
        for each in (self, *self.findChildren(QWidget)):  # else the sizes are of another font
            each.ensurePolished()
        self.scroller.settle()
        self.layout().invalidate()
        self.layout().activate()
        wanted = self.layout().totalSizeHint()
        bar_px = self.scroller.verticalScrollBar().sizeHint().width()
        if wanted.height() > room.height():
            wanted += QSize(bar_px, 0)  # else the upright bar would call for the other one
        if wanted.width() > room.width():
            wanted += QSize(0, bar_px)
        return wanted.boundedTo(room)

    def _room(self) -> QSize | None:
        """The largest size it may have on its screen."""
        screen = self.screen()
        if screen is None:
            return None
        return screen.availableGeometry().size() - QSize(0, TITLE_BAR_ALLOWANCE_PX)

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:  # noqa: N802  (Qt's name)
        if event.type() == QEvent.Type.LayoutRequest and watched is self.scroller.widget():
            self._grow_with_content()
        return super().eventFilter(watched, event)

    def _grow_with_content(self) -> None:
        """Stay large enough to show all, where it did until a choice made the content larger."""
        bars = (self.scroller.verticalScrollBar(), self.scroller.horizontalScrollBar())
        room = self._room()
        if room is None or self.size() != self.own_size or any(bar.maximum() for bar in bars):
            return
        shown = self.scroller.viewport().size()
        content = self.scroller.widget()
        needed = content.minimumSizeHint().expandedTo(shown)
        if content.hasHeightForWidth():
            needed.setHeight(max(needed.height(), content.heightForWidth(needed.width())))
        if needed != shown:
            self.own_size = (self.size() + needed - shown).boundedTo(room)
            self.resize(self.own_size)

    def setVisible(self, visible: bool) -> None:  # noqa: N802  (Qt's name)
        """Take the right size when first shown."""
        if visible and not self.testAttribute(Qt.WidgetAttribute.WA_Resized):
            self.scroller.scroll_past_boxes()
            room = self._room()
            if room is not None:
                self.own_size = self.size_within(room)
                self.resize(self.own_size)
        super().setVisible(visible)
