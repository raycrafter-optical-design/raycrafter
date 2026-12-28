"""The bench list and the 3D view, docked in place of the middle and right plots (#499).

``DockedViews`` (``MainWindow.docked``) holds the two views and the buttons Bench and 3D
beside the analysis modes that show and hide them (``DockedViewButtons``; clicking the lit one
brings the plots back; Ctrl+B clicks Bench). They stand apart and in dark blue, unlike the joined
analysis modes beside them, of which one is always on (#514). One view is shown at a time.
It covers the middle and right panes of plots; the left pane, which holds the spot in most
analysis modes, stays. While the illumination editor holds the right column, the view covers
the middle pane only. Hidden again, the plots come back as they were and are brought up to
date. The views were separate windows before (#52, the 3D view; the bench viewer), which a
laptop screen had no room for beside the main window.

What each costs (CLAUDE.md, "Responsiveness first"): a view that is not shown is never
updated. While shown, the bench list is refreshed on every change, as the separate window
was (it only rewrites the text of its rows); the 3D view gets a new scene only on the slow
path, never during a drag, as before (building a scene traces the design). The 3D view is
made, and OpenGL loaded, only when it is first shown.

Which view is shown is remembered between sessions (``SHOWN_KEY``).
"""

from __future__ import annotations

from enum import Enum
from typing import TYPE_CHECKING

from PyQt6.QtCore import QEvent, QObject, Qt, QTimer, pyqtSignal
from PyQt6.QtGui import QKeySequence
from PyQt6.QtWidgets import (
    QHBoxLayout,
    QPushButton,
    QStackedWidget,
    QTabWidget,
    QWidget,
)

from raycrafter.gui import analysis_modes
from raycrafter.gui.bar_controls import BOX_HEIGHT_PX, CONTROL_GAP_PX
from raycrafter.gui.bench_viewer import BenchViewer

if TYPE_CHECKING:
    from raycrafter.gui.main_window import MainWindow
    from raycrafter.gui.view_3d import View3D

SHOWN_KEY = "view/docked"  # QSettings key: the value of the DockedView last shown


class DockedView(Enum):
    """What the area of the middle and right plots shows."""

    PLOTS = "plots"
    BENCH = "bench"
    VIEW_3D = "3d"


BUTTON_TEXTS = {DockedView.BENCH: "Bench", DockedView.VIEW_3D: "3D"}
BUTTON_TIPS = {DockedView.BENCH: "Bench view", DockedView.VIEW_3D: "3D view"}
BUTTON_SHORTCUTS = {DockedView.BENCH: "Ctrl+B", DockedView.VIEW_3D: None}


PANEL_GAP_PX = 14  # between an instrument's panel and the view beside it


class DockedViews(QObject):
    """The bench list and the 3D view, shown one at a time in place of the right-hand plots.

    Parameters
    ----------
    window : MainWindow
        The main window. ``place_over`` lays the views over its middle and right panes, once
        they exist.
    """

    def __init__(self, window: MainWindow) -> None:
        super().__init__(window)
        self.window = window
        self.shown = DockedView.PLOTS
        self.bench_viewer: BenchViewer | None = None  # each made when first shown
        self.view_3d: View3D | None = None

        # The views' area: paper behind them, so the plots' column rules do not show through.
        self.area = QStackedWidget()
        self.area.setObjectName("dockedViews")
        self.area.setAttribute(Qt.WidgetAttribute.WA_StyledBackground)
        self.area.hide()
        self.buttons = DockedViewButtons()
        self.buttons.toggled.connect(self.set_shown)

    # ------------------------------------------------------------------ building

    def place_over(self, covered: list[QWidget]) -> None:
        """Lay the views' area over the ``covered`` widgets: the middle pane, the rule after
        it and the right column. They keep their room in the layout while hidden, and the area
        is not in the layout at all but follows their place (``fit_area``): put in the grid,
        it shifted the columns' widths, moving the left pane."""
        for widget in covered:
            policy = widget.sizePolicy()
            policy.setRetainSizeWhenHidden(True)
            widget.setSizePolicy(policy)
            widget.installEventFilter(self)  # see eventFilter

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:
        """Follow the covered panes when the layout moves or resizes them."""
        # The event's type first: while a window closes, the area may already be deleted.
        kind = event.type()
        following = (QEvent.Type.Resize, QEvent.Type.Move)
        settling = (QEvent.Type.LayoutRequest, QEvent.Type.Show)
        if kind not in following + settling or not self.area.isVisible():
            return False
        if kind in following:
            self.fit_area()
        else:
            # The panes' places are settled only after the layout has run: at start-up the
            # view is restored before that, and the panes (hidden) get no Move or Resize.
            QTimer.singleShot(0, self.fit_area)
        return False

    def fit_area(self) -> None:
        """Put the views' area where the middle and right panes are; over the middle pane
        alone while the illumination editor holds the right column."""
        window = self.window
        middle = window.middle_tabs.geometry()
        if self.editor_open():
            right_edge = middle.right()
        else:
            right_edge = window.bottom_right.geometry().right()
        left_edge = middle.left()
        drawer = window.instrument_drawer
        if not drawer.isHidden():  # the view stands beside the instrument's panel (#605)
            parent = self.area.parentWidget()
            panel_right = parent.mapFrom(window, drawer.pos()).x() + drawer.body_width()
            left_edge = max(left_edge, panel_right + PANEL_GAP_PX)
        self.area.setGeometry(left_edge, middle.top(), right_edge - left_edge + 1, middle.height())
        self.area.raise_()

    def make_room(self) -> None:
        """Fit the view shown to the room there is, once an instrument's panel opens or closes."""
        if self.area.isVisible():
            self.fit_area()

    def editor_open(self) -> bool:
        """True while the illumination editor holds the right column."""
        return self.window.bottom_right.currentWidget() is self.window.editor_scroll

    def restore(self) -> None:
        """Show the view shown at the end of the last session, if any."""
        value = analysis_modes.window_settings().value(SHOWN_KEY, DockedView.PLOTS.value)
        try:
            view = DockedView(value)
        except ValueError:  # a value from a later version: show the plots
            view = DockedView.PLOTS
        self.show_view(view)

    def _view_widget(self, view: DockedView) -> QWidget:
        """The widget of a view, made on first use."""
        if view is DockedView.BENCH:
            if self.bench_viewer is None:
                window = self.window
                self.bench_viewer = BenchViewer(window.model)
                self.bench_viewer.highlight_requested.connect(window.side_view.set_highlight)
                self.bench_viewer.delete_element_requested.connect(window.delete_element)
                self.bench_viewer.delete_fields_requested.connect(window.delete_fields)
                self.bench_viewer.name_requested.connect(window.name_element)
                self.area.addWidget(self.bench_viewer)
            return self.bench_viewer
        if self.view_3d is None:
            # Imported on first use: loading OpenGL would slow every start-up.
            from raycrafter.gui.view_3d import View3D

            self.view_3d = View3D()
            self.area.addWidget(self.view_3d)
        return self.view_3d

    # ------------------------------------------------------------------ showing and hiding

    def set_shown(self, view: DockedView, shown: bool) -> None:
        """Show ``view``, or the plots if ``shown`` is False and ``view`` is the one shown
        (the buttons)."""
        if shown:
            self.show_view(view)
        elif self.shown is view:
            self.show_view(DockedView.PLOTS)

    def show_view(self, view: DockedView) -> None:
        """Show one view in place of the right-hand plots, or the plots again (PLOTS)."""
        if view is self.shown:
            self._show_choice()
            return
        if self.shown is DockedView.BENCH and self.bench_viewer is not None:
            self.bench_viewer.hide()  # its hideEvent takes the highlight off the side view
        self.shown = view
        if view is not DockedView.PLOTS:
            widget = self._view_widget(view)
            self.area.setCurrentWidget(widget)
            # Shown again by hand: hidden above when it was left, and already the stack's
            # current widget if nothing else was shown since, it would stay hidden.
            widget.show()
        self.arrange()
        self._show_choice()
        analysis_modes.window_settings().setValue(SHOWN_KEY, view.value)
        window = self.window
        if view is DockedView.PLOTS:
            # They were not kept up to date while covered.
            window.update_pane(window.middle_tabs)
            window.update_pane(window.right_tabs)
        else:
            self.refresh_bench()
            self.refresh_3d()

    def _show_choice(self) -> None:
        """Light the button of the view shown, and no other."""
        self.buttons.show_view(self.shown)

    def arrange(self) -> None:
        """Show the views' area or the panes it covers, as ``shown`` says. Called again when the
        illumination editor opens or closes in the right column, which the area then leaves
        to it."""
        window = self.window
        editor_open = self.editor_open()
        covering = self.shown is not DockedView.PLOTS
        window.middle_tabs.setVisible(not covering)
        right_column_shown = editor_open or not covering
        window.bottom_right.setVisible(right_column_shown)
        window.editor_rule.setVisible(right_column_shown)
        if covering:
            # Over the panes, in their parent (set by the time a view is shown).
            if self.area.parentWidget() is not window.middle_tabs.parentWidget():
                self.area.setParent(window.middle_tabs.parentWidget())
                window.middle_tabs.parentWidget().installEventFilter(self)  # see eventFilter
            self.fit_area()
        self.area.setVisible(covering)

    def covers(self, pane: QTabWidget) -> bool:
        """True if a docked view is shown over this pane of plots."""
        window = self.window
        return self.shown is not DockedView.PLOTS and (
            pane is window.middle_tabs or pane is window.right_tabs
        )

    # ------------------------------------------------------------------ updating

    def refresh_bench(self) -> None:
        """Bring the bench list up to date, if it is shown (on every change: it is quick)."""
        if self.shown is DockedView.BENCH and self.bench_viewer is not None:
            side_view = self.window.side_view
            self.bench_viewer.refresh(
                side_view.highlighted_element_index, side_view.highlighted_field_index
            )

    def frame_next_scene(self) -> None:
        """A different design is on the bench: the 3D view's next scene gets the opening view
        again, fitted to it, wherever the camera was left for the design before."""
        if self.view_3d is not None:
            self.view_3d.frame_next_scene()

    def refresh_3d(self) -> None:
        """Bring the 3D view up to date, if it is shown. Not for the fast path (it traces)."""
        if self.shown is DockedView.VIEW_3D and self.view_3d is not None:
            switched_on = self.window.side_view.cube_ways.switched_on
            self.view_3d.show_scene(self.window.model.build_scene(switched_on))


class DockedViewButtons(QWidget):
    """The buttons Bench and 3D, beside the analysis modes: apart from each other and dark blue
    (the style sheet's ``modeButton[docked="true"]``), as each is switched on and off (#514).

    Each shows its view in place of the right-hand plots; clicking the lit one brings the
    plots back. ``toggled(DockedView, bool)`` is emitted when one is clicked.
    """

    toggled = pyqtSignal(object, bool)

    def __init__(self) -> None:
        super().__init__()
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(CONTROL_GAP_PX)
        self.buttons: dict[DockedView, QPushButton] = {}
        for view, text in BUTTON_TEXTS.items():
            button = QPushButton(text)
            button.setObjectName("modeButton")
            button.setProperty("position", "alone")  # rounded all round
            button.setProperty("docked", True)  # dark blue, unlike the analysis modes
            button.setCheckable(True)
            button.setFixedHeight(BOX_HEIGHT_PX)
            button.setToolTip(BUTTON_TIPS[view])
            if BUTTON_SHORTCUTS[view] is not None:
                button.setShortcut(QKeySequence(BUTTON_SHORTCUTS[view]))
            button.clicked.connect(lambda checked, view=view: self.toggled.emit(view, checked))
            layout.addWidget(button)
            self.buttons[view] = button

    def show_view(self, shown: DockedView) -> None:
        """Light the button of the view shown (none for the plots)."""
        for view, button in self.buttons.items():
            button.setChecked(view is shown)
