"""The pills in the bottom-right corner of the side view (#498).

``ViewButtons`` puts them over the stack that holds the side view and the folded side view, so
they stay while one view replaces the other:

- **y/z** (or **x/z**): names the section the side view shows; clicking it shows the other
  (``gui.section_switch``). Greyed while folded, if a fold leaves the other section.
- **1:1** / **Fit**: to its left. 1:1 draws the bench at the same scale along and across, Fit goes back
  to the whole of it, also from a zoomed view (``gui.bench_zoom``). Greyed over the folded view, which
  is always at one scale.
- **Fold** / **Unfold**: left of that, only while the design has fold mirrors (most designs have
  none, and show nothing there). It does what View > Folded side view does, and the two always
  agree.

The first two are anchored to the corner and never move; Fold pops in and out beside them
(CLAUDE.md "A control appearing or disappearing moves nothing else").
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from PyQt6.QtCore import QEvent, QObject, QPointF
from PyQt6.QtWidgets import QPushButton, QWidget

if TYPE_CHECKING:
    from raycrafter.gui.main_window import MainWindow

CORNER_GAP_PX = 6  # from the corner of the plot's data area
PILL_GAP_PX = 4  # between two pills
FOLD_WIDTH_PX = 52  # wide enough for "Unfold"; the pill never resizes
FOLD_TIP = "Draw the bench folded"  # brief labels (CLAUDE.md "Tooltips")
UNFOLD_TIP = "Draw the bench straight"
FIT_WIDTH_PX = 38  # as the y/z pill
FIT_TIP = "Show the whole bench"
TRUE_SCALE_TIP = "Same scale along and across; scroll to move"
FOLDED_SCALE_TIP = "The folded bench is always 1:1"


class ViewButtons(QObject):
    """The y/z pill and the Fold pill, placed over the side view's stack.

    Parameters
    ----------
    window : MainWindow
        Its ``side_view`` (whose ``section_switch`` owns the y/z pill) and ``folded`` (the
        stack and the View > Folded side view item) are used.
    """

    def __init__(self, window: MainWindow) -> None:
        super().__init__(window)
        self.window = window
        self.stack = window.folded.stack
        self.section_button = window.side_view.section_switch.button
        self.section_button.setParent(self.stack)  # from the side view's viewport
        self.fold_button = QPushButton("Fold", self.stack)
        self.fold_button.setObjectName("viewPill")
        self.fold_button.setFixedWidth(FOLD_WIDTH_PX)
        self.fold_button.setToolTip(FOLD_TIP)
        policy = self.fold_button.sizePolicy()
        policy.setRetainSizeWhenHidden(True)
        self.fold_button.setSizePolicy(policy)
        self.fold_button.hide()
        self.fold_button.clicked.connect(window.folded.action.toggle)
        window.folded.action.toggled.connect(self._label_fold_button)
        self.fit_button = QPushButton("1:1", self.stack)
        self.fit_button.setObjectName("viewPill")
        self.fit_button.setFixedWidth(FIT_WIDTH_PX)
        self.fit_button.clicked.connect(self._change_scale)
        window.side_view.zoom.zoomed_changed.connect(self._label_fit_button)
        for plot in (window.side_view.getPlotItem(), window.folded.view.getPlotItem()):
            plot.vb.sigResized.connect(self.place)
        self.stack.currentChanged.connect(self.place)
        self.stack.currentChanged.connect(self._label_fit_button)
        self.stack.installEventFilter(self)  # the stack's own resizes
        self.section_button.show()
        self._label_fit_button()
        window.side_view.gap_dimensions.buttons_px = self.room_px
        self.place()

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:
        """Place the pills again when the stack is resized."""
        if watched is self.stack and event.type() == QEvent.Type.Resize:
            self.place()
        return False

    def refresh(self) -> None:
        """After each redraw: show Fold where the design has fold mirrors (the menu item is
        enabled exactly then), and name what it will do."""
        was_shown = not self.fold_button.isHidden()
        self.fold_button.setVisible(self.window.folded.action.isEnabled())
        self._label_fold_button(self.window.folded.action.isChecked())
        self.place()
        if was_shown == self.fold_button.isHidden():
            self.window.side_view.gap_dimensions.place()  # clear of the pill, or back

    def _change_scale(self) -> None:
        """Fit a zoomed or true-scale view; else show true scale, about the selected element."""
        view = self.window.side_view
        if view.zoom.is_zoomed:
            view.zoom.fit()
            return
        elements, selected = self.window.model.state.elements, view.selected_index
        if selected is None or selected >= len(elements):
            view.zoom.show_true_scale()
        else:
            element = elements[selected]
            view.zoom.show_true_scale(0.5 * (element.z + element.back_z))

    def _label_fit_button(self, *_args) -> None:
        """Name what the pill will do."""
        folded = self.window.folded.is_shown()
        fits = self.window.side_view.zoom.is_zoomed and not folded
        self.fit_button.setText("Fit" if fits else "1:1")
        tip = FIT_TIP if fits else TRUE_SCALE_TIP
        self.fit_button.setToolTip(FOLDED_SCALE_TIP if folded else tip)
        self.fit_button.setEnabled(not folded)

    def _label_fold_button(self, folded: bool) -> None:
        self.fold_button.setText("Unfold" if folded else "Fold")
        self.fold_button.setToolTip(UNFOLD_TIP if folded else FOLD_TIP)

    def room_px(self) -> tuple[float, float]:
        """The width and height that the pills take of the data area's bottom-right corner."""
        left = (self.fit_button if self.fold_button.isHidden() else self.fold_button).x()
        right = self.section_button.x() + self.section_button.width()
        return right - left + CORNER_GAP_PX, self.section_button.height() + CORNER_GAP_PX

    def place(self, *_args) -> None:
        """Put the y/z pill just inside the bottom-right corner of the plot's data area (that of
        the view shown), 1:1 or Fit to its left, and the Fold pill left of that."""
        plot_widget: QWidget = self.stack.currentWidget()
        data_area = plot_widget.getPlotItem().vb.geometry()
        corner = QPointF(data_area.right() - CORNER_GAP_PX, data_area.bottom() - CORNER_GAP_PX)
        on_screen = plot_widget.mapTo(
            self.stack, plot_widget.mapFromScene(plot_widget.getPlotItem().mapToScene(corner))
        )
        right, bottom = on_screen.x(), on_screen.y()
        section = self.section_button
        section.move(right - section.width(), bottom - section.height())
        fit = self.fit_button
        fit.move(section.x() - PILL_GAP_PX - fit.width(), bottom - fit.height())
        fold = self.fold_button
        fold.move(fit.x() - PILL_GAP_PX - fold.width(), bottom - fold.height())
        section.raise_()
        fold.raise_()
        fit.raise_()
