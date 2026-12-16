"""The look of the GUI: the Qt style sheet, the app icon and small plotting helpers.

Colours come from ``raycrafter.palette``, shared with the HTML report.
"""

from __future__ import annotations

import tempfile
from pathlib import Path
from string import Template

import numpy as np
import pyqtgraph as pg
from PyQt6 import sip
from PyQt6.QtCore import QEvent, QObject, QPointF, QRectF, Qt
from PyQt6.QtGui import (
    QBrush,
    QColor,
    QFontDatabase,
    QIcon,
    QPainter,
    QPainterPath,
    QPalette,
    QPen,
    QPixmap,
    QPolygonF,
)
from PyQt6.QtWidgets import QApplication

from raycrafter import palette

# Serif faces for lettering that should look printed; the first one installed is used.
SERIF_FAMILIES = ("EB Garamond", "Baskerville", "Palatino Linotype", "Palatino", "Georgia")
PLOT_BOTTOM_GAP_PX = 5  # space between each plot's bottom axis label and its border
LEGEND_MARGINS_PX = (3, 1, 3, 1)  # inside a legend's border: left, top, right, bottom
PLOT_RIGHT_GAP_PX = 16  # space right of each plot, so a tick label on its right edge is not cut
PLOT_MIN_SIZE_PX = (280, 260)  # smallest size of each analysis plot
CONTEXT_BAR_BOX_HEIGHT_PX = 22  # the context bar's number boxes, drop-downs and word buttons
MEDALLION_BUTTON_SIZE_PX = 32  # the context bar's round buttons (see tool_icons)

# A $name stands for the colour of that name in raycrafter.palette (lower case there, upper
# case here); $down_arrow and $up_arrow for generated images. style_sheet fills them in.
STYLE_SHEET = """
QWidget { font-size: 13px; }
QMainWindow, QDialog { background: $window; }
QStatusBar { background: $window; color: $text; border-top: 1px solid $border_soft; }
QMenu { background: $paper; color: $text; border: 1px solid $border; border-radius: 6px;
        padding: 4px; }
QMenu::item { padding: 4px 22px; border-radius: 4px; }
QMenu::item:selected { background: $accent; color: $paper; }
QMenu::item:disabled { color: $text_disabled; background: transparent; }
QMenu::separator { height: 1px; background: $border_soft; margin: 4px 6px; }
QToolTip { background: $paper; color: $text; border: 1px solid $border; }
QFrame#controls { background: $panel; border: 1px solid $border; border-radius: 8px; }
QFrame#controls QLabel { border: none; background: transparent; }
/* The aberrations panel beside the side view (#323): framed as the side view's plot is. */
QFrame#aberrationPanel { background: $paper; border: 1px solid $border; border-radius: 6px; }
QFrame#aberrationPanel QScrollArea, QWidget#aberrationContent { background: transparent; }
QCheckBox#aberrationTitle { font-weight: 600; color: $text; }
QToolButton#closeButton { border: none; border-radius: 4px; padding: 2px; }
QToolButton#closeButton:hover { background: $accent_tint; }
QPushButton#slimButton { padding: 0px 10px; border-radius: 6px; }
QPushButton { background: $paper; border: 1px solid $border; border-radius: 4px; padding: 6px 10px; }
QPushButton:hover { background: $accent_tint; }
QPushButton:disabled { color: $text_disabled; background: $window; }
/* The analysis modes (gui.analysis_modes): joined buttons, the outer ends rounded, the mode in
   use latched. */
QPushButton#modeButton { padding: 0px 9px; border-radius: 0px; border-left-width: 0px;
    background: $panel; color: $text_secondary; }
QPushButton#modeButton[position="first"] { border-left-width: 1px;
    border-top-left-radius: 6px; border-bottom-left-radius: 6px; }
QPushButton#modeButton[position="last"] { border-top-right-radius: 6px;
    border-bottom-right-radius: 6px; }
QPushButton#modeButton:hover { background: $accent_tint; color: $text; }
QPushButton#modeButton:checked { background: $pressed; color: $text; }
QPushButton#modeButton:disabled { background: $window; color: $text_disabled; }
QFrame#lessonBar { background: $accent_tint; border: 1px solid $accent; border-radius: 6px; }
QFrame#lessonBar QLabel { background: transparent; font-weight: 600; color: $accent_dark; }
QPushButton#switchToLessonButton { background: $accent; color: $paper;
    border: 1px solid $accent_dark;
    font-weight: 600; }
QPushButton#switchToLessonButton:hover { background: $accent_dark; }
QComboBox { background: $paper; border: 1px solid $border; border-radius: 4px; padding: 4px 8px; }
QComboBox::drop-down { subcontrol-origin: padding; subcontrol-position: center right; width: 24px;
                       border: none; border-left: 1px solid $border_soft; }
QComboBox::down-arrow { image: url($down_arrow); width: 10px; height: 10px; }
QComboBox QAbstractItemView {
    background: $paper; color: $text; border: 1px solid $border; outline: 0;
    selection-background-color: $accent; selection-color: $paper;
}
QComboBox QAbstractItemView::item { padding: 4px 8px; }
QComboBox QAbstractItemView::item:hover, QComboBox QAbstractItemView::item:selected {
    background: $accent; color: $paper;
}
QLineEdit { background: $paper; border: 1px solid $border; border-radius: 4px; padding: 4px 6px; }
QLineEdit:focus { border: 1px solid $accent; }
QTreeView { background: $paper; border: 1px solid $border; border-radius: 4px; outline: 0; }
QTreeView::item { padding: 2px 0px; }
QTreeView#lensTree { font-size: 12px; }  /* the lens browser: 90% of the usual size */
QTreeView::item:selected { background: $accent; color: $paper; }
QHeaderView::section { background: $panel; color: $text_secondary; border: none;
                       border-bottom: 1px solid $border_soft; padding: 4px 6px; }
/* The bench viewer: faint rules and alternate rows (more rules in gui.bench_viewer). */
QTreeView#benchTree { alternate-background-color: $row_alternate; }
QTreeView#benchTree QHeaderView::section { border-right: 1px solid $table_rule; }
QToolButton#deleteButton { border: none; border-radius: 4px; padding: 2px; }
QToolButton#deleteButton:hover { background: $accent_tint; }
QLabel#sliderLabel { color: $text_secondary; }
QLabel#hintLabel { color: $text_muted; font-size: 11px; }
QTabWidget::pane { border: none; }
QTabWidget::tab-bar { alignment: left; }
QTabBar { font-size: 11px; }
QTabBar::tab { background: transparent; color: $text_muted; padding: 1px 7px 2px 7px; min-width: 64px;
               margin-right: 2px; border-bottom: 2px solid transparent; }
/* The analysis panes: Summary's middle pane has six tabs to fit side by side (#345). */
QTabWidget#analysisPane QTabBar::tab { min-width: 28px; padding: 1px 5px 2px 5px; }
QTabBar::tab:hover { color: $text; }
QTabBar::tab:selected { color: $text; border-bottom: 2px solid $accent; }
QTabBar::tab:disabled { color: $text_disabled; }

/* The tool palette and the context bar: compact and flat, as in a graphics editor. */
QToolBar#contextBar { background: $bar; border: none; border-bottom: 1px solid $border;
                      spacing: 6px; }
QToolBar#contextBar::separator { width: 1px; background: $border; margin: 12px 2px; }
QToolBar#toolPalette { background: $bar; border: none; border-right: 1px solid $border;
                       spacing: 1px; padding: 4px 3px; }
QToolBar QToolButton { border: none; border-radius: 5px; padding: 3px; color: $text; }
QToolBar QToolButton:hover { background: $hover; }
QToolBar QToolButton:checked { background: $pressed; }
/* Labelled round icons; the chosen tool sits on a framed tab. */
QToolBar#toolPalette::separator { height: 1px; background: $border; margin: 4px 12px; }
QToolBar#toolPalette QToolButton { font-family: "$serif_family"; font-size: 12px; min-width: 56px;
    max-width: 56px; padding: 3px 1px 2px 1px; border: 1px solid transparent; border-radius: 8px;
    background: transparent; }
QToolBar#toolPalette QToolButton:hover { background: $panel; }
QToolBar#toolPalette QToolButton:checked { background: $panel; border-color: $border; }
/* The context bar is lettered in serif, like the tool labels. */
QToolBar#contextBar QLabel, QToolBar#contextBar QToolButton, QToolBar#contextBar QPushButton,
QToolBar#contextBar QComboBox, QToolBar#contextBar QDoubleSpinBox,
QToolBar#contextBar QCheckBox {
    font-family: "$serif_family"; font-size: 13px; }
QToolBar#contextBar QLabel, QToolBar#contextBar QCheckBox { color: $text_secondary; }
/* The min-height is room for the f's tail: where the font lacks the glyph (Linux) another draws
   it, deeper than the label would be, and its foot was cut off. */
QToolBar#contextBar QLabel#italicF { font-family: 'Times New Roman'; font-style: italic;
                                     font-size: 20px; color: $text; min-height: 34px; }
QToolBar#contextBar QLabel#diameterSign { font-size: 15px; color: $text; }
QToolBar#contextBar QLabel#documentTitle { font-size: 15px; font-style: italic;
                                           color: $text_muted; padding: 0px 4px; }
/* Buttons with words are pills. */
QToolBar#contextBar QToolButton, QToolBar#contextBar QPushButton { border: 1px solid $border;
    border-radius: 11px; background: $panel; padding: 0px 2px; min-height: 20px;
    max-height: 20px; }
/* Room inside a pill's ends for its words ("Remove" was cramped against them, Rob 261209). */
QToolBar#contextBar QPushButton { padding: 0px 9px; }
QToolBar#contextBar QToolButton:hover, QToolBar#contextBar QPushButton:hover {
    background: $paper; border-color: $medallion_ring; }
QToolBar#contextBar QToolButton:pressed, QToolBar#contextBar QToolButton:checked {
    background: $pressed; }
QToolBar#contextBar QToolButton:disabled { color: $text_disabled; background: transparent; }
QToolBar#contextBar QToolButton::menu-indicator { image: none; }
/* Round buttons: the medallion is the whole button, and its drawing shows the state. */
QToolBar#contextBar QToolButton#signButton, QToolBar#contextBar QToolButton#lensSignButton,
QToolBar#contextBar QToolButton#lockFocusButton { border: none; background: transparent;
    padding: 0px; min-width: 32px; max-width: 32px; min-height: 32px; max-height: 32px;
    border-radius: 16px; }
QToolBar#contextBar QToolButton#signButton:hover,
QToolBar#contextBar QToolButton#lensSignButton:hover,
QToolBar#contextBar QToolButton#lockFocusButton:hover { background: $paper; }
/* Their height is set in code (gui.bar_controls.BOX_HEIGHT_PX): slim, as Rob asked. */
QToolBar QDoubleSpinBox, QToolBar QComboBox, QDoubleSpinBox[slim="true"],
QComboBox[slim="true"] { padding: 0px 6px; border-radius: 6px; }
/* combobox-popup: 0 drops an ordinary list below the box, tall enough for every item: the
   macOS style otherwise lays the popup over the box and showed only one row. */
QToolBar QComboBox { combobox-popup: 0; }
QToolBar QComboBox::drop-down, QComboBox[slim="true"]::drop-down { width: 16px; border: none; }
QToolBar QComboBox::down-arrow, QComboBox[slim="true"]::down-arrow { width: 9px; height: 9px; }
QToolBar QComboBox QAbstractItemView { font-family: "$serif_family"; font-size: 13px; }
QToolBar QComboBox QAbstractItemView::item { padding: 0px 8px; height: 24px; }
/* The field editor's number boxes too (sized: ``field_editor._size_box``, Rob 261209): the native macOS box is about
   21 px high and is cut off when made taller. Spin box arrows drawn in the right-hand padding,
   so the text field keeps its width: Qt's macOS style otherwise collapses a styled spin box's
   text field to 1 px. They sit inside the border (origin: padding), with corners 1 px tighter
   than the box's, so that the rounded corners do not clip them. */
QToolBar QDoubleSpinBox, QFrame#aberrationPanel QDoubleSpinBox,
QAbstractSpinBox[sized="true"] {
    background: $paper; border: 1px solid $border; border-radius: 6px; padding-right: 18px; }
QToolBar QDoubleSpinBox::up-button, QFrame#aberrationPanel QDoubleSpinBox::up-button,
QAbstractSpinBox[sized="true"]::up-button {
    subcontrol-origin: padding; subcontrol-position: top right;
    width: 15px; border: none; border-left: 1px solid $border_soft; border-top-right-radius: 5px; }
QToolBar QDoubleSpinBox::down-button, QFrame#aberrationPanel QDoubleSpinBox::down-button,
QAbstractSpinBox[sized="true"]::down-button {
    subcontrol-origin: padding; subcontrol-position: bottom right; width: 15px; border: none;
    border-left: 1px solid $border_soft; border-bottom-right-radius: 5px; }
QToolBar QDoubleSpinBox::up-button:hover, QToolBar QDoubleSpinBox::down-button:hover,
QFrame#aberrationPanel QDoubleSpinBox::up-button:hover,
QAbstractSpinBox[sized="true"]::up-button:hover,
QFrame#aberrationPanel QDoubleSpinBox::down-button:hover,
QAbstractSpinBox[sized="true"]::down-button:hover { background: $accent_tint; }
QToolBar QDoubleSpinBox::up-arrow, QFrame#aberrationPanel QDoubleSpinBox::up-arrow,
QAbstractSpinBox[sized="true"]::up-arrow {
    image: url($up_arrow); width: 7px; height: 7px; }
QToolBar QDoubleSpinBox::down-arrow, QFrame#aberrationPanel QDoubleSpinBox::down-arrow,
QAbstractSpinBox[sized="true"]::down-arrow {
    image: url($down_arrow); width: 7px; height: 7px; }
QSlider::groove:horizontal { height: 3px; background: $border; border-radius: 1px; }
QSlider::sub-page:horizontal { background: $accent; border-radius: 1px; }
QSlider::handle:horizontal { background: $medallion; border: 1px solid $medallion_ring;
    width: 11px; height: 11px; margin: -5px 0px; border-radius: 6px; }
QSlider::handle:horizontal:hover { border-color: $accent; }
QSlider::sub-page:horizontal:disabled { background: $border; }
QSlider::handle:horizontal:disabled { background: $window; border-color: $border; }
QProgressBar#agentBusyBar { background: $paper; border: 1px solid $border; border-radius: 4px;
    max-height: 8px; }
QProgressBar#agentBusyBar::chunk { background: $accent; border-radius: 3px; width: 20px; }
"""


def colour_with_alpha(colour: str, alpha: int) -> QColor:
    """A QColor from a hex string with the given alpha (0-255)."""
    qt_colour = pg.mkColor(colour)
    qt_colour.setAlpha(alpha)
    return qt_colour


def make_app_icon() -> QIcon:
    """A biconvex lens with three converging rays on a rounded tile, drawn in code.

    Set on the QApplication, this replaces the generic Python rocket in the macOS Dock and
    the window icon elsewhere, without shipping an image file.
    """
    size = 512
    pixmap = QPixmap(size, size)
    pixmap.fill(QColor(0, 0, 0, 0))
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)

    # Rounded tile, with the usual margin macOS icons leave round the edge.
    margin = size * 0.06
    tile = QRectF(margin, margin, size - 2 * margin, size - 2 * margin)
    painter.setPen(QPen(QColor(palette.BORDER), 4))
    painter.setBrush(QBrush(QColor(palette.PANEL)))
    painter.drawRoundedRect(tile, size * 0.2, size * 0.2)

    centre_x, centre_y = size * 0.40, size * 0.5
    half_height, half_width = size * 0.30, size * 0.12

    # Converging rays: parallel on the left, meeting at a point to the right of the lens.
    focus_x = size * 0.84
    painter.setPen(QPen(QColor(palette.RAY), 11, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
    for ray_offset in (-0.19, 0.0, 0.19):
        ray_y = centre_y + size * ray_offset
        painter.drawLine(QPointF(size * 0.14, ray_y), QPointF(centre_x, ray_y))
        painter.drawLine(QPointF(centre_x, ray_y), QPointF(focus_x, centre_y))

    # The lens: two arcs bulging outwards, filled translucent blue with a solid outline.
    lens_path = QPainterPath()
    lens_path.moveTo(centre_x, centre_y - half_height)
    lens_path.quadTo(centre_x + 2 * half_width, centre_y, centre_x, centre_y + half_height)
    lens_path.quadTo(centre_x - 2 * half_width, centre_y, centre_x, centre_y - half_height)
    lens_pen = QPen(
        QColor(palette.LENS),
        16,
        Qt.PenStyle.SolidLine,
        Qt.PenCapStyle.RoundCap,
        Qt.PenJoinStyle.RoundJoin,
    )
    painter.setPen(lens_pen)
    painter.setBrush(QBrush(colour_with_alpha(palette.LENS, 90)))
    painter.drawPath(lens_path)

    # Focus point.
    painter.setPen(Qt.PenStyle.NoPen)
    painter.setBrush(QBrush(QColor(palette.IMAGE)))
    painter.drawEllipse(QPointF(focus_x, centre_y), 15, 15)
    painter.end()
    return QIcon(pixmap)


def write_arrow_image(pointing_up: bool = False) -> str:
    """Draw a small flat chevron to a PNG in the temp folder and return its path.

    The native macOS combo-box arrow is drawn with shading (dark right and bottom edges), and
    a styled spin box loses its arrows. A style sheet can only replace them with image files,
    so these are generated here.
    """
    size = 20
    pixmap = QPixmap(size, size)
    pixmap.fill(QColor(0, 0, 0, 0))
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    chevron_pen = QPen(
        QColor(palette.TEXT_SECONDARY),
        2.4,
        Qt.PenStyle.SolidLine,
        Qt.PenCapStyle.RoundCap,
        Qt.PenJoinStyle.RoundJoin,
    )
    painter.setPen(chevron_pen)
    if pointing_up:
        painter.drawPolyline(QPolygonF([QPointF(4, 13), QPointF(10, 7), QPointF(16, 13)]))
    else:
        painter.drawPolyline(QPolygonF([QPointF(4, 7), QPointF(10, 13), QPointF(16, 7)]))
    painter.end()

    file_name = "raycrafter_up_arrow.png" if pointing_up else "raycrafter_combo_arrow.png"
    arrow_path = Path(tempfile.gettempdir()) / file_name
    pixmap.save(str(arrow_path))
    return arrow_path.as_posix()


def force_light_colour_scheme(app: QApplication) -> None:
    """Make Qt use its light palette whatever the operating system's light/dark setting is.

    The style sheet paints light backgrounds but leaves most text colours to the palette. With
    Windows 11 in dark mode the palette gives white text, so buttons became white on white.
    The whole design is light, so we pin the scheme instead of following the system.
    """
    app.styleHints().setColorScheme(Qt.ColorScheme.Light)


def app_palette() -> QPalette:
    """Qt's palette in RayCrafter's colours, for what the style sheet leaves to the palette
    (check boxes, dialogs, scroll bars, most text)."""
    roles = QPalette.ColorRole
    colours = {
        roles.Window: palette.WINDOW,
        roles.WindowText: palette.TEXT,
        roles.Base: palette.PAPER,
        roles.AlternateBase: palette.PANEL,
        roles.Text: palette.TEXT,
        roles.PlaceholderText: palette.TEXT_MUTED,
        roles.Button: palette.PANEL,
        roles.ButtonText: palette.TEXT,
        roles.ToolTipBase: palette.PAPER,
        roles.ToolTipText: palette.TEXT,
        roles.Highlight: palette.ACCENT,
        roles.HighlightedText: palette.PAPER,
        roles.Accent: palette.ACCENT,
        roles.Link: palette.ACCENT_DARK,
        # The shades Qt bevels its own controls with, lightest to darkest.
        roles.Light: palette.PAPER,
        roles.Midlight: palette.BORDER_SOFT,
        roles.Mid: palette.BORDER,
        roles.Dark: palette.TEXT_MUTED,
        roles.Shadow: palette.TEXT_SECONDARY,
    }
    qt_palette = QPalette()
    for role, colour in colours.items():
        qt_palette.setColor(role, QColor(colour))
    for role in (roles.WindowText, roles.Text, roles.ButtonText):
        qt_palette.setColor(QPalette.ColorGroup.Disabled, role, QColor(palette.TEXT_DISABLED))
    return qt_palette


def serif_family() -> str:
    """The first of ``SERIF_FAMILIES`` that this computer has, else Qt's name for any serif."""
    installed = set(QFontDatabase.families())
    return next((family for family in SERIF_FAMILIES if family in installed), "serif")


def style_sheet() -> str:
    """The application style sheet, with the colours and generated arrow images filled in."""
    values = {name.lower(): value for name, value in vars(palette).items() if name.isupper()}
    values["serif_family"] = serif_family()
    values["down_arrow"] = write_arrow_image()
    values["up_arrow"] = write_arrow_image(pointing_up=True)
    return Template(STYLE_SHEET).substitute(values)


def join_with_gaps(x_segments: list, y_segments: list) -> tuple[np.ndarray, np.ndarray]:
    """Concatenate several polylines into one pair of arrays, separated by NaN.

    pyqtgraph draws a single curve much faster than many, and ``connect="finite"`` breaks
    the line at each NaN, so all rays (or outlines) can live in one curve item.
    """
    x_parts, y_parts = [], []
    for x_values, y_values in zip(x_segments, y_segments):
        x_parts += [np.asarray(x_values, dtype=float), [np.nan]]
        y_parts += [np.asarray(y_values, dtype=float), [np.nan]]
    return np.concatenate(x_parts), np.concatenate(y_parts)


class WheelIgnorer(QObject):
    """Event filter that swallows mouse-wheel and trackpad scroll events.

    A plot is a QGraphicsView, which scrolls its contents on a wheel event even though its
    scrollbars are hidden. The scroll range is a few pixels, so a two-finger swipe over a plot
    visibly shifts the whole picture. Plots do not zoom or pan, so the wheel does nothing here.
    """

    def eventFilter(self, watched_object: QObject, event: QEvent) -> bool:
        """Return True for wheel events, so Qt never scrolls the plot; pass other events on."""
        return event.type() == QEvent.Type.Wheel


class TitleWidthCap(QObject):
    """Event filter that keeps a plot's title from making the plot wider than its panel.

    A long title (an "unavailable" reason) sets the plot's minimum width. The plot then spills
    past the panel's edge, and the legend, last tick label and axis label are cut off (#297).
    The title is capped at what is left of the panel's width instead, and its own overflow is clipped.
    """

    def __init__(self, widget: pg.PlotWidget) -> None:
        super().__init__(widget)
        self.widget = widget
        widget.installEventFilter(self)
        # The y axis gets wider when its tick labels do (a result arrives after the panel is
        # shown, and a wider font gives wider ticks), which leaves less room for the title.
        widget.getPlotItem().getAxis("left").geometryChanged.connect(self.cap_title)

    def eventFilter(self, watched_object: QObject, event: QEvent) -> bool:
        """Cap the title at the panel's width when the panel is resized; never swallow events."""
        if event.type() == QEvent.Type.Resize:
            self.cap_title()
        return False

    def cap_title(self) -> None:
        """Limit the title's width to the panel's inside width less the y axis and right gap."""
        plot = self.widget.getPlotItem()
        axis = plot.getAxis("left")
        # The axis's geometryChanged also fires while the plot is being torn down, after Qt has
        # deleted the axis or the plot: there is nothing to cap then.
        if sip.isdeleted(axis) or sip.isdeleted(plot.titleLabel):
            return
        beside_title = axis.width() + PLOT_RIGHT_GAP_PX
        room = max(1, self.widget.contentsRect().width() - beside_title)
        if plot.titleLabel.maximumWidth() != room:
            plot.titleLabel.setMaximumWidth(room)
            # The plot item shrinks only when told to fit the view again: a smaller minimum
            # width does not shrink it by itself.
            self.widget.centralWidget.setGeometry(self.widget.range)


def style_plot(
    widget: pg.PlotWidget, x_label: str = "", y_label: str = "", zoomable: bool = False
) -> None:
    """Give a plot widget the shared look: no mouse interaction, light grid, labelled axes.

    The wheel is also switched off, so a trackpad swipe cannot move the plot. A ``zoomable``
    plot keeps both: the wheel zooms it and dragging pans it.
    """
    widget.setStyleSheet(
        f"QGraphicsView {{ border: 1px solid {palette.CANVAS_BORDER}; border-radius: 4px; }}"
    )
    plot = widget.getPlotItem()
    plot.setMouseEnabled(zoomable, zoomable)
    plot.hideButtons()
    plot.setMenuEnabled(False)
    # Lifts the x label off the border, and keeps the last tick label (half of it sticks out
    # beyond the axis) inside the widget.
    plot.layout.setContentsMargins(0, 0, PLOT_RIGHT_GAP_PX, PLOT_BOTTOM_GAP_PX)
    plot.showGrid(x=True, y=True, alpha=0.15)
    plot.setLabel("bottom", x_label)
    plot.setLabel("left", y_label)
    # Never let pyqtgraph rescale an axis and add "(x0.001)" to its label: the labels give the unit.
    for axis_name in ("bottom", "left"):
        plot.getAxis(axis_name).enableAutoSIPrefix(False)
    TitleWidthCap(widget)  # a long title must not widen the plot past its panel (#297)
    # Wheel events are sent to the viewport, so the filter goes there. It is parented to the
    # viewport so that it lives as long as the plot does.
    if not zoomable:
        widget.viewport().installEventFilter(WheelIgnorer(widget.viewport()))


def add_legend(plot: pg.PlotItem, **options) -> pg.LegendItem:
    """A plot's legend (``PlotItem.addLegend`` and its options) with a tight border.

    Every legend is made here: pyqtgraph's own pads it by 12 px all round (Rob 261214).
    """
    legend = plot.addLegend(**options)
    legend.layout.setContentsMargins(*LEGEND_MARGINS_PX)
    return legend


def scaled_font(font, scale: float):
    """A copy of a QFont, scaled in whichever unit (pixels or points) it is specified in."""
    scaled = type(font)(font)
    if scaled.pixelSize() > 0:
        scaled.setPixelSize(max(1, round(scaled.pixelSize() * scale)))
    else:
        scaled.setPointSizeF(scaled.pointSizeF() * scale)
    return scaled


class SquareView(QObject):
    """Event filter that keeps a plot's inside square, centred, with the axes against it: for a
    square picture drawn with its aspect locked, which would otherwise leave gaps to the axes."""

    def __init__(self, widget: pg.PlotWidget) -> None:
        super().__init__(widget)
        self.widget = widget
        widget.installEventFilter(self)
        for axis_name in ("left", "bottom"):  # their tick labels change their size
            widget.getPlotItem().getAxis(axis_name).geometryChanged.connect(self.fit)

    def eventFilter(self, watched_object: QObject, event: QEvent) -> bool:
        """Fit again when the plot is resized; never swallow events."""
        if event.type() == QEvent.Type.Resize:
            self.fit()
        return False

    def fit(self) -> None:
        """Share the room the square does not take between the margins round it."""
        plot = self.widget.getPlotItem()
        inside = self.widget.contentsRect()
        title_px = plot.titleLabel.maximumHeight() if plot.titleLabel.isVisible() else 0
        room_x = inside.width() - plot.getAxis("left").width() - PLOT_RIGHT_GAP_PX
        room_y = inside.height() - plot.getAxis("bottom").height() - PLOT_BOTTOM_GAP_PX - title_px
        side = max(1, min(room_x, room_y))
        spare_x, spare_y = max(0, room_x - side), max(0, room_y - side)
        margins = (
            spare_x // 2,
            spare_y // 2,
            PLOT_RIGHT_GAP_PX + spare_x - spare_x // 2,
            PLOT_BOTTOM_GAP_PX + spare_y - spare_y // 2,
        )
        if plot.layout.getContentsMargins() != margins:
            plot.layout.setContentsMargins(*margins)


def label_axes_inside(
    widget: pg.PlotWidget,
    x_label: str,
    y_label: str,
    colour: str = palette.TEXT,
    fill: str | None = palette.PAPER,
) -> None:
    """Put the axes' names inside the plot, at the far end of each axis (x bottom right, y top
    left, turned along its axis), in place of the usual labels beside the axes, so that the plot gains their room
    (Rob 261213, for the field of view plot). They stay at the corners as the plot is resized."""
    plot = widget.getPlotItem()
    for axis_name in ("bottom", "left"):
        plot.getAxis(axis_name).showLabel(False)
    view = plot.getViewBox()
    x_text = pg.TextItem(x_label, color=colour, anchor=(1, 1), fill=fill)
    # The y name turned a quarter turn anticlockwise, along its axis, so it reads bottom to top
    # as usual (Rob 261213). Its anchor is its own top right (its end), so it hangs down inside.
    y_text = pg.TextItem(y_label, color=colour, anchor=(1, 0), fill=fill, angle=90)
    for text in (x_text, y_text):
        text.setParentItem(view)  # in the view's pixels, not the data: it does not pan or zoom
        text.setZValue(10)

    def place() -> None:
        rect = view.boundingRect()
        x_text.setPos(rect.right() - 2, rect.bottom() - 2)
        y_text.setPos(rect.left() + 2, rect.top() + 2)

    view.sigResized.connect(place)
    place()
