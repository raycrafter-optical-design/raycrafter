"""The analysis plots below the side view: spot, through-focus, MTF, ray fan, and the field
curvature with the distortion beside it.

Each panel has a ``show_result`` method that draws one result object from
``raycrafter.core.analysis`` (or ``raycrafter.core.distortion``). Most panels are a single
pyqtgraph plot widget. The panels do no optics themselves.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pyqtgraph as pg
from PyQt6.QtCore import QPoint, QSize, Qt, pyqtSignal
from PyQt6.QtGui import QColor, QIcon, QPainter, QPen, QPixmap
from PyQt6.QtWidgets import (
    QButtonGroup,
    QCheckBox,
    QFrame,
    QHBoxLayout,
    QMenu,
    QPushButton,
    QTabBar,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from raycrafter import palette
from raycrafter.core.analysis import FastTrace, RayFanResult
from raycrafter.core.beam_profile import airy_name
from raycrafter.core.distortion import DistortionResult
from raycrafter.core.field_names import field_name, titled
from raycrafter.core.focus_curves import FieldCurvatureResult, ThroughFocusResult
from raycrafter.core.height_colours import NO_CLASS, fan_points_by_class, spot_ray_classes
from raycrafter.core.light_guide_image import CoreImage
from raycrafter.core.mtf import MtfResult
from raycrafter.core.plot_geometry import (
    MAPPING_NAMES,
    distortion_limit_percent,
    field_curvature_axis,
    largest_magnitude,
    ray_fan_limit_um,
    rms_radius_text,
    spot_view_half_width_um,
)
from raycrafter.core.rim_diffraction import is_rim_note
from raycrafter.core.spots import AiryRing
from raycrafter.gui.elided_label import WholeLabel
from raycrafter.gui.style import (
    PLOT_MIN_SIZE_PX,
    add_legend,
    check_box,
    label_axes_inside,
    notes_tooltip,
    plot_choices,
    style_plot,
)

TITLE_SIZE = "11pt"
HEIGHT_DOT_SIZE_PX = 8  # the ray fan's points of the rays coloured by height (#360)


# Plot keys whose export illustration has a different name.
_PREVIEWS = {
    "spot": "spot_diagram",
    "field_of_view": "footprint",
    "quality": "rms_vs_field",
}


def _preview(key: str, checked: bool) -> QIcon:
    """Reuse export art, with small star sketches for the telescope-only plots."""
    picture = QPixmap(72, 72)
    picture.fill(QColor(palette.PAPER))
    painter = QPainter(picture)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
    painter.setPen(QPen(QColor(palette.ACCENT_DARK), 2))
    if key == "star_field":
        for x, y, r in [
            (12, 18, 2),
            (38, 14, 3),
            (25, 32, 5),
            (47, 42, 2),
            (59, 23, 3),
            (14, 54, 3),
            (34, 60, 2),
        ]:
            painter.drawLine(x - r, y, x + r, y)
            painter.drawLine(x, y - r, x, y + r)
    elif key == "star_test":
        for x in (14, 58):
            for radius in (5, 10):
                painter.drawEllipse(QPoint(x, 36), radius, radius)
        painter.setBrush(QColor(palette.ACCENT_DARK))
        painter.drawEllipse(QPoint(36, 36), 3, 3)
    elif key == "alignment_card":  # a card with its crosshair and rings, and a spot on it
        painter.setBrush(QColor(palette.CARD))
        painter.drawRoundedRect(8, 8, 56, 56, 6, 6)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.setPen(QPen(QColor(palette.CARD_PRINT), 1))
        painter.drawLine(8, 36, 64, 36)
        painter.drawLine(36, 8, 36, 64)
        for radius in (8, 16, 24):
            painter.drawEllipse(QPoint(36, 36), radius, radius)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(palette.wavelength_colour(633.0)))
        painter.drawEllipse(QPoint(36, 36), 9, 9)
    elif key == "eyepiece_view":  # the round field with a double star in it
        painter.drawEllipse(QPoint(36, 36), 28, 28)
        painter.setBrush(QColor(palette.ACCENT_DARK))
        painter.drawEllipse(QPoint(31, 39), 4, 4)
        painter.drawEllipse(QPoint(43, 31), 2, 2)
    else:
        folder = Path(__file__).parent / "assets" / "svg_thumbnails"
        painter.drawPixmap(picture.rect(), QPixmap(str(folder / f"{_PREVIEWS.get(key, key)}.png")))
    if checked:
        painter.setPen(QPen(QColor(palette.ACCENT_DARK), 4))
        painter.drawLine(49, 60, 56, 66)
        painter.drawLine(56, 66, 69, 51)
    painter.end()
    return QIcon(picture)


class _PlotMenu(QMenu):
    """Keep the thumbnail on paper and mark the hovered row at its right edge."""

    def paintEvent(self, event) -> None:  # noqa: N802
        super().paintEvent(event)
        action = self.activeAction()
        if action is not None and action.isEnabled():
            row = self.actionGeometry(action)
            painter = QPainter(self)
            painter.setRenderHint(QPainter.RenderHint.Antialiasing)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(palette.ACCENT))
            painter.drawRoundedRect(row.right() - 5, row.center().y() - 11, 3, 23, 1.5, 1.5)


class PlotHeading(QTabBar):
    """One printed heading over a pane. Qt still owns its tabs and shortcuts."""

    def __init__(self, pane: QTabWidget) -> None:
        super().__init__(pane)
        self.pane = pane
        self.setUsesScrollButtons(False)
        self.setDrawBase(False)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.selector = QPushButton()
        self.selector.setObjectName("plotSelector")
        self.selector.setCursor(Qt.CursorShape.PointingHandCursor)
        self.choices = _PlotMenu(self.selector)
        self.choices.setObjectName("plotMenu")
        self.choices.setToolTipsVisible(True)
        self.choices.aboutToShow.connect(self.populate)
        self.controls: QWidget | None = None
        self.controls_owner: QWidget | None = None
        self.options = QPushButton("Options…")
        self.options.setObjectName("slimButton")
        self.options.clicked.connect(self.show_options)
        self.popup = QFrame(self, Qt.WindowType.Popup)
        self.popup.setObjectName("plotOptions")
        QHBoxLayout(self.popup)
        self.value = WholeLabel()  # part of a number would read as another number
        self.value.setTextFormat(Qt.TextFormat.PlainText)
        self.value.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self.value.setObjectName("panelValue")
        layout = QHBoxLayout(self)
        layout.setContentsMargins(1, 0, 7, 0)
        layout.addWidget(self.selector)
        layout.addWidget(self.value, stretch=1)
        layout.setSpacing(4)
        layout.addWidget(self.options)
        self.options.hide()
        self.pane.currentChanged.connect(self.refresh)

    def show_options(self) -> None:
        """Open the same controls in a narrow pane without adding another row."""
        self.popup.adjustSize()
        corner = QPoint(self.options.width() - self.popup.width(), self.options.height())
        self.popup.move(self.options.mapToGlobal(corner))
        self.popup.show()

    def resizeEvent(self, event) -> None:  # noqa: N802
        super().resizeEvent(event)
        self.fit_controls()

    def fit_controls(self) -> None:
        """Keep the heading one line tall, even for long surface names."""
        available = self.width() - self.selector.sizeHint().width() - 17
        if self.controls is None:
            self.options.hide()
            self.give_value_room(available)
            return
        narrow = self.controls.minimumSizeHint().width() > available
        parent = self.popup if narrow else self
        if self.controls.parentWidget() is not parent:
            self.popup.hide()
            parent.layout().addWidget(self.controls)
            self.controls.show()
        self.options.setVisible(narrow)
        if narrow:
            caption = self.controls.toolTip()
            self.options.setToolTip(caption)
            self.options.setText(
                self.options.fontMetrics().elidedText(
                    caption or "Options…", Qt.TextElideMode.ElideRight, max(70, available - 24)
                )
            )
        beside = self.options.sizeHint() if narrow else self.controls.minimumSizeHint()
        self.give_value_room(available - beside.width() - self.layout().spacing())

    def give_value_room(self, available_px: int) -> None:
        """Let the value have its full width before a control beside it gets more than its least;
        with less than that (``available_px``) it is left out."""
        wanted_px = self.value.full_width() if self.value.full_text else 1
        self.value.setMinimumWidth(wanted_px if wanted_px <= available_px else 1)

    def sizeHint(self) -> QSize:  # noqa: N802
        return QSize(self.pane.width(), 32)

    def minimumSizeHint(self) -> QSize:  # noqa: N802
        return QSize(1, 32)

    def paintEvent(self, event) -> None:  # noqa: N802
        """The child controls replace the native tab strip."""

    def mouseDoubleClickEvent(self, event) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton:
            self.tabBarDoubleClicked.emit(self.currentIndex())

    def mousePressEvent(self, event) -> None:  # noqa: N802
        """A click beside the selector must not select an invisible tab."""
        event.accept()

    def populate(self) -> None:
        """Build from live tab state, including disabled reasons and lesson notes."""
        self.choices.clear()
        for index in range(self.count()):
            action = self.choices.addAction(self.tabText(index))
            key = self.pane.widget(index).property("plotKey")
            if key:
                action.setIcon(_preview(key, index == self.currentIndex()))
                action.setIconVisibleInMenu(True)  # macOS hides menu icons by default.
            action.setCheckable(True)
            action.setChecked(index == self.currentIndex())
            action.setEnabled(self.isTabEnabled(index))
            action.setToolTip(self.tabToolTip(index))
            action.triggered.connect(lambda checked=False, i=index: self.choose(i))

    def choose(self, index: int) -> None:
        self.tabBarClicked.emit(index)
        self.pane.setCurrentIndex(index)

    def refresh(self) -> None:
        index = self.currentIndex()
        self.selector.setText(self.tabText(index))
        multiple = self.count() > 1
        if multiple != (self.selector.menu() is not None):
            self.selector.setMenu(self.choices if multiple else None)
        self.selector.setEnabled(multiple)
        self.selector.setCursor(
            Qt.CursorShape.PointingHandCursor if multiple else Qt.CursorShape.ArrowCursor
        )
        self.selector.setToolTip(self.tabToolTip(index))
        panel = self.pane.widget(index)
        controls = getattr(panel, "heading_controls", None)
        if controls is not self.controls:
            self.popup.hide()
            if self.controls is not None and self.controls.parentWidget() in (self, self.popup):
                self.controls.hide()
                self.controls.setParent(self.controls_owner)
            self.controls = controls
            self.controls_owner = panel
        text = panel.property("headingValue") if panel is not None else ""
        self.value.set_full_text(text or "")
        self.value.setToolTip(text or "")
        self.fit_controls()


class AnalysisPane(QTabWidget):
    """A compact plot selector above the current analysis."""

    def __init__(self) -> None:
        super().__init__()
        self.heading = PlotHeading(self)
        self.setTabBar(self.heading)


def make_tabs(tabs: list[tuple[str, QWidget]]) -> AnalysisPane:
    """A tab widget from (label, plot widget) pairs, with the minimum plot size set."""
    tab_widget = AnalysisPane()
    for label, plot_widget in tabs:
        plot_widget.setMinimumSize(*PLOT_MIN_SIZE_PX)
        tab_widget.addTab(plot_widget, label)
    return tab_widget


def grey_out_tabs(tab_widget: QTabWidget, reasons: dict[QWidget, str]) -> None:
    """Grey out the tabs of these plots that have a reason (shown as the tab's tooltip), and
    enable those with none. If the tab in front is greyed out, the first enabled one comes
    to the front."""
    shown = tab_widget.currentWidget()
    # Qt moves off a tab as it is disabled, so the choice is made afterwards, and quietly.
    tab_widget.blockSignals(True)
    for plot_widget, reason in reasons.items():
        index = tab_widget.indexOf(plot_widget)
        if index >= 0:
            tab_widget.setTabEnabled(index, not reason)
            tab_widget.setTabToolTip(index, reason)
    enabled = [index for index in range(tab_widget.count()) if tab_widget.isTabEnabled(index)]
    front = tab_widget.indexOf(shown)
    if front not in enabled and enabled:
        front = enabled[0]
    tab_widget.setCurrentIndex(front)
    tab_widget.blockSignals(False)
    if tab_widget.currentWidget() is not shown:
        tab_widget.currentChanged.emit(front)  # so the newly shown plot is computed


def airy_note_item() -> pg.TextItem:
    """An empty label for the bottom left corner of a face-on plot with an Airy circle."""
    return pg.TextItem(color=palette.AIRY, anchor=(0, 1))


def show_airy_note(item: pg.TextItem, note: str, half_width: float) -> None:
    """Name the circle "Equivalent Airy circle" if it is the equivalent one (``airy_note`` not
    "", see ``beam_profile``; "" for nothing) in the bottom left corner of a plot that reaches
    ``half_width`` from its centre."""
    item.setText("Equivalent Airy circle" if note else "")
    item.setPos(-half_width, -half_width)


class SpotPanel(pg.PlotWidget):
    """Spot diagram of every field, each centred on its own centroid and drawn in the field's
    colour, with the selected field's Airy disk dashed.

    The selected field's spot is drawn on top, so it is never hidden by the others.
    """

    # What a field is called in the titles; the main window puts in the name with scan angles
    # (``field_names.field_title``, #645).
    field_title = staticmethod(field_name)

    def __init__(self) -> None:
        super().__init__()
        style_plot(self)
        label_axes_inside(self, "x (µm)", "y (µm)")  # more room for the spot
        plot = self.getPlotItem()
        plot.setAspectLocked(True)
        plot.addLine(x=0, pen=pg.mkPen(palette.ZERO_LINE))
        plot.addLine(y=0, pen=pg.mkPen(palette.ZERO_LINE))
        self.airy_curve = pg.PlotCurveItem(
            pen=pg.mkPen(palette.AIRY, width=1.2, style=Qt.PenStyle.DashLine)
        )
        plot.addItem(self.airy_curve)
        self.airy_note = airy_note_item()
        plot.addItem(self.airy_note, ignoreBounds=True)
        self.field_scatters: list[pg.ScatterPlotItem] = []  # one per field

    def show_result(
        self,
        fast_trace: FastTrace,
        colours: list[str],
        airy_note: str = "",
        by_height: bool = False,
        airy: AiryRing | None = None,
    ) -> None:
        """Draw every field's spot (micrometres about its centroid), the Airy disk and RMS.

        Parameters
        ----------
        fast_trace : FastTrace
            The spots, one per field.
        colours : list of str
            Each field's hex colour (``core.field_colours.field_colours``).
        airy_note : str, optional
            What to say of the Airy circle (``core.beam_profile.airy_note``).
        by_height : bool, optional
            Colour the rings of a single spot by their height in the pupil ("Colour rays by
            height", ``core.height_colours``), the others faint.
        airy : AiryRing or None, optional
            The selected field's first dark ring (``core.spots.airy_ring``): a circle, or an
            ellipse with a cylindrical lens; None draws none.
        """
        self._match_scatter_count(len(fast_trace.spots))
        selected_index = fast_trace.selected_field_index
        for index, (spot, colour, scatter) in enumerate(
            zip(fast_trace.spots, colours, self.field_scatters)
        ):
            if by_height and len(fast_trace.spots) == 1 and spot.drawn_pupil_radius is not None:
                self._show_by_height(scatter, spot.x, spot.y, spot.drawn_pupil_radius)
            else:
                scatter.setData(spot.x * 1000.0, spot.y * 1000.0, brush=pg.mkBrush(colour))
            scatter.setZValue(10 if index == selected_index else 5)

        spot = fast_trace.spot
        if airy is None:
            self.airy_curve.setData([], [])
        else:
            angles = np.linspace(0.0, 2.0 * np.pi, 120)
            self.airy_curve.setData(
                airy.x_mm * 1000.0 * np.cos(angles), airy.y_mm * 1000.0 * np.sin(angles)
            )

        half_width = spot_view_half_width_um(fast_trace.spots, spot)
        plot = self.getPlotItem()
        plot.setRange(xRange=(-half_width, half_width), yRange=(-half_width, half_width), padding=0)
        show_airy_note(self.airy_note, airy_note if airy is not None else "", half_width)

        # With several fields, the title names the selected one, in its colour.
        if not spot.has_light:
            title = "No light reaches the image plane"
        else:
            title = f"RMS radius {rms_radius_text(spot)}"
        if len(colours) > 1:
            colour = colours[selected_index]
            title = f'<span style="color:{colour}">{titled(self.field_title(selected_index), title)}</span>'
        plot.setTitle(title, size="10pt")
        self.setProperty("headingValue", f"RMS  {rms_radius_text(spot)}" if spot.has_light else "")
        if spot.has_light:
            plot.setTitle(None)

    def show_core_image(self, image: CoreImage, colour_of: dict[float, str], note: str) -> None:
        """Draw a light guide's core as imaged (#330): every ray in its place about the image's
        centroid, in its wavelength's colour (``colour_of``, by nm), with its RMS radius. There
        is no Airy disk: the core is not a point. ``note`` follows the title (e.g. that the
        image is a quick one of a few of its points)."""
        wavelengths = sorted(colour_of)
        self._match_scatter_count(len(wavelengths))
        for wavelength, scatter in zip(wavelengths, self.field_scatters, strict=True):
            mine = image.wavelength_nm == wavelength
            scatter.setData(
                image.x_um[mine], image.y_um[mine], brush=pg.mkBrush(colour_of[wavelength])
            )
            scatter.setZValue(5)
        self.airy_curve.setData([], [])
        show_airy_note(self.airy_note, "", 1.0)
        if image.has_light:
            reach = float(np.max(np.hypot(image.x_um, image.y_um))) if image.x_um.size else 1.0
            half_width = max(reach * 1.1, 1.0)
            title = f"Image of the core: RMS radius {image.rms_radius_um:.4g} µm"
        else:
            half_width = 1.0
            title = "No light reaches the image plane"
        plot = self.getPlotItem()
        plot.setRange(xRange=(-half_width, half_width), yRange=(-half_width, half_width), padding=0)
        self.setProperty("headingValue", "")
        plot.setTitle(f"{title}{note}", size="10pt")

    @staticmethod
    def _show_by_height(
        scatter: pg.ScatterPlotItem, x_mm: np.ndarray, y_mm: np.ndarray, radius: np.ndarray
    ) -> None:
        """Draw a spot's rays in the colour of their height in the pupil, those between the
        coloured rings faint and underneath."""
        classes = spot_ray_classes(radius)
        order = np.argsort(classes != NO_CLASS, kind="stable")  # faint ones first, underneath
        brushes = [pg.mkBrush(palette.HEIGHT_OTHER)] + [
            pg.mkBrush(colour) for colour in palette.HEIGHT_COLOURS
        ]
        scatter.setData(
            x_mm[order] * 1000.0,
            y_mm[order] * 1000.0,
            brush=[brushes[height_class + 1] for height_class in classes[order]],
        )

    def _match_scatter_count(self, field_count: int) -> None:
        """Add or remove scatter items so there is one per field."""
        plot = self.getPlotItem()
        while len(self.field_scatters) < field_count:
            scatter = pg.ScatterPlotItem(size=5, pen=None)
            plot.addItem(scatter)
            self.field_scatters.append(scatter)
        while len(self.field_scatters) > field_count:
            plot.removeItem(self.field_scatters.pop())


class ThroughFocusPanel(pg.PlotWidget):
    """RMS spot radius of the selected field against image plane position.

    Green is the current image plane, the dotted blue line the best focus and the dashed
    grey line the Airy radius. With no focus to show, the title says why (hover for it).
    """

    def __init__(self) -> None:
        super().__init__()
        style_plot(self, "image plane offset (mm)", "RMS radius (µm)")
        plot = self.getPlotItem()
        self.image_line = plot.addLine(x=0, pen=pg.mkPen(palette.IMAGE, width=2))
        self.best_focus_line = plot.addLine(
            x=0, pen=pg.mkPen(palette.TANGENTIAL, width=1, style=Qt.PenStyle.DotLine)
        )
        self.airy_line = plot.addLine(
            y=0,
            pen=pg.mkPen(palette.AIRY, width=1.2, style=Qt.PenStyle.DashLine),
            label="Airy radius",
            # Anchored by its left end: centred on its position, its start ran off the plot.
            labelOpts={"position": 0.02, "anchors": [(0, 1), (0, 1)], "color": palette.AIRY},
        )
        self.current_curve = plot.plot(pen=pg.mkPen(palette.TANGENTIAL, width=2))

    def show_result(self, result: ThroughFocusResult) -> None:
        """Draw RMS radius against offset, with the best focus and the Airy radius marked."""
        plot = self.getPlotItem()
        reason = result.unavailable_reason
        _show_availability(self, reason, "No focus (hover for why)")
        for line in (self.image_line, self.best_focus_line):
            line.setVisible(not reason)
        if reason:
            self.current_curve.setData([], [])
            self.airy_line.setVisible(False)
            return
        rms_current_um = result.rms_current * 1000.0
        self.current_curve.setData(result.offsets, rms_current_um, connect="finite")
        curve_maximum_um = largest_magnitude(rms_current_um) or 1.0  # no light: any range

        self.best_focus_line.setValue(result.best_offset)

        # Show the Airy radius line unless it is far above the curve.
        y_maximum_um = curve_maximum_um
        self.airy_line.setVisible(result.airy_radius is not None)
        if result.airy_radius is not None:
            airy_um = result.airy_radius * 1000.0
            self.airy_line.setValue(airy_um)
            self.airy_line.label.setFormat(airy_name(result.airy_note))
            y_maximum_um = max(curve_maximum_um, min(airy_um, 3.0 * curve_maximum_um))

        plot.setXRange(result.offsets[0], result.offsets[-1], padding=0)
        plot.setYRange(0, y_maximum_um * 1.08, padding=0)


# The MTF tab's two views (#551): the heading's buttons, in this order.
MTF_VIEWS = ("Diffraction", "Geometric")
# The line at the foot of a geometric MTF: asked for, or given in the diffraction MTF's place.
GEOMETRIC_LINE = "Too high near the diffraction limit"
INSTEAD_LINE = "Too aberrated for diffraction"
# Where the line goes: right-aligned under the legend, where falling curves rarely are.
NOTE_HEIGHT = 0.75


class MtfPanel(pg.PlotWidget):
    """Tangential and sagittal MTF, with the diffraction limit of the light that gets through
    (one dashed curve where the two axes agree, else one for each).

    Two buttons in the heading choose the diffraction or the geometric MTF (#551); where the
    aberrations are too large for the diffraction MTF, the geometric one is shown anyway. A
    geometric MTF says so in its curves' names and in a short line under the legend.
    ``settings_changed`` is emitted when the choice changes, for the window to compute it."""

    settings_changed = pyqtSignal()

    def __init__(self) -> None:
        super().__init__()
        style_plot(self, "spatial frequency (cycles/mm)", "modulation")
        plot = self.getPlotItem()
        plot.setYRange(0, 1.02, padding=0)
        add_legend(plot, offset=(-5, 5))
        self.view_buttons = QButtonGroup(self)
        # The plot heading shows these (``PlotHeading``); until then they are kept, hidden.
        self.heading_controls = plot_choices(self.view_buttons, MTF_VIEWS)
        self.heading_controls.setParent(self)
        self.heading_controls.hide()
        self.view_buttons.idToggled.connect(
            lambda _number, chosen: self.settings_changed.emit() if chosen else None
        )
        # What a geometric MTF is, in one line under the legend (room inside the plot, so that
        # nothing moves when it comes and goes).
        self.note = pg.TextItem(color=palette.TEXT_MUTED, anchor=(1, 0))
        plot.addItem(self.note, ignoreBounds=True)
        self.limit_curve = plot.plot(
            pen=pg.mkPen(palette.AIRY, width=1.2, style=Qt.PenStyle.DashLine),
            name="diffraction limit",
        )
        self.sagittal_limit_curve = plot.plot(
            pen=pg.mkPen(palette.SAGITTAL, width=1.2, style=Qt.PenStyle.DashLine),
            name="sagittal limit",
        )
        self.tangential_curve = plot.plot(
            pen=pg.mkPen(palette.TANGENTIAL, width=2), name="tangential"
        )
        self.sagittal_curve = plot.plot(pen=pg.mkPen(palette.SAGITTAL, width=2), name="sagittal")

    @property
    def geometric_chosen(self) -> bool:
        """True if the Geometric button is chosen."""
        return self.view_buttons.checkedId() == MTF_VIEWS.index("Geometric")

    def show_result(self, mtf: MtfResult, field_position: str) -> None:
        """Draw the MTF curves (or say why there are none).

        ``field_position`` says where the field is, e.g. "+2.5 deg" or "y = +0.50 mm" (see
        ``plot_geometry.field_position_text``).
        """
        # Where the axes agree, one limit in the neutral colour says it all.
        agree = mtf.limits_agree
        limit_colour = palette.AIRY if agree else palette.TANGENTIAL
        self.limit_curve.setPen(pg.mkPen(limit_colour, width=1.2, style=Qt.PenStyle.DashLine))
        self.getPlotItem().legend.getLabel(self.limit_curve).setText(
            "diffraction limit" if agree else "tangential limit"
        )
        self.limit_curve.setData(mtf.frequency, mtf.limit_tangential)
        self.sagittal_limit_curve.setData(
            np.empty(0) if agree else mtf.frequency, np.empty(0) if agree else mtf.limit_sagittal
        )
        legend = self.getPlotItem().legend
        legend.removeItem(self.sagittal_limit_curve)  # does nothing if it is not there
        if not agree:
            legend.addItem(self.sagittal_limit_curve, "sagittal limit")
        self.tangential_curve.setData(mtf.frequency, mtf.tangential)
        self.sagittal_curve.setData(mtf.frequency, mtf.sagittal)
        plot = self.getPlotItem()
        self.setProperty("headingValue", "" if mtf.unavailable_reason else field_position)
        # The long reason as a title would make the plot wider than its panel, pushing the
        # legend's text out of view (#297); it is the tooltip.
        _show_availability(self, mtf.unavailable_reason, "No MTF (hover for why)")
        if not mtf.unavailable_reason:  # a rim whose own diffraction is left out (#581)
            self.setToolTip(notes_tooltip(note for note in mtf.notes if is_rim_note(note)))
        # A curve that stops short (NaN, a cylindrical lens's, #400) says so in the legend, not
        # over the curves; MtfResult.notes say where and why (report, scripts).
        for name, curve, values in (
            ("tangential", self.tangential_curve, mtf.tangential),
            ("sagittal", self.sagittal_curve, mtf.sagittal),
        ):
            legend.getLabel(curve).setText(curve_name(name, values, mtf.geometric))
        # A geometric MTF: why it is shown, or its caveat (#551; MtfResult.notes say more).
        line = INSTEAD_LINE if mtf.instead_of_diffraction else GEOMETRIC_LINE
        self.note.setText(line if mtf.geometric else "")
        if mtf.unavailable_reason:
            return
        plot.setXRange(0, mtf.frequency[-1], padding=0)
        self.note.setPos(mtf.frequency[-1], NOTE_HEIGHT)


def curve_name(name: str, values: np.ndarray, geometric: bool = False) -> str:
    """An MTF curve's name in the legend, saying if it is geometric (#551) and if it stops
    short (NaN, #400)."""
    if geometric:
        name = f"{name} (geometric)"
    return f"{name} (stops short)" if np.isnan(values).any() else name


class RayFanPanel(pg.PlotWidget):
    """Image-plane error against pupil coordinate for the tangential and sagittal fans."""

    def __init__(self) -> None:
        super().__init__()
        style_plot(self, "pupil coordinate", "image plane error (µm)")
        plot = self.getPlotItem()
        plot.setXRange(-1, 1, padding=0.02)
        add_legend(plot, offset=(-5, 5))
        plot.addLine(y=0, pen=pg.mkPen(palette.FAINT))
        self.tangential_curve = plot.plot(
            pen=pg.mkPen(palette.TANGENTIAL, width=2), name="tangential"
        )
        self.sagittal_curve = plot.plot(
            pen=pg.mkPen(palette.SAGITTAL, width=2, style=Qt.PenStyle.DashLine), name="sagittal"
        )
        # The points of the rays coloured by height (#360), on top of the lines.
        self.height_dots = pg.ScatterPlotItem(size=HEIGHT_DOT_SIZE_PX, pen=pg.mkPen("w"))
        self.height_dots.setZValue(10)
        plot.addItem(self.height_dots)
        # A fan moved off a spider vane says so in the bottom left corner (#394).
        self.note = pg.TextItem(color=palette.TEXT, anchor=(0, 1))
        plot.addItem(self.note, ignoreBounds=True)

    def show_result(self, fan: RayFanResult, field_position: str, by_height: bool = False) -> None:
        """Draw the ray fan (micrometres) of the field at ``field_position`` (as for the MTF);
        with ``by_height``, a dot in its colour at each height of the rays coloured by height
        (``core.height_colours``)."""
        # Blocked rays are NaN; connect="finite" leaves gaps there instead of failing.
        self.tangential_curve.setData(fan.pupil, fan.tangential_error * 1000.0, connect="finite")
        self.sagittal_curve.setData(
            fan.pupil if fan.sagittal_pupil is None else fan.sagittal_pupil,
            fan.sagittal_error * 1000.0,
            connect="finite",
        )
        self._show_height_dots(fan if by_height else None)
        plot = self.getPlotItem()
        self.setProperty("headingValue", field_position)

        largest_error_mm = largest_magnitude(fan.tangential_error, fan.sagittal_error)
        limit_um = ray_fan_limit_um(largest_error_mm)
        plot.setYRange(-limit_um, limit_um, padding=0)
        self.note.setText(fan.note)
        self.note.setPos(-1.0, -limit_um)

    def _show_height_dots(self, fan: RayFanResult | None) -> None:
        """Draw the dots of the rays coloured by height on a fan; none for None."""
        if fan is None:
            self.height_dots.setData([], [])
            return
        pupils, errors_um, brushes = [], [], []
        for colour, (pupil, error_mm) in zip(palette.HEIGHT_COLOURS, fan_points_by_class(fan)):
            shown = np.isfinite(error_mm)
            pupils.append(pupil[shown])
            errors_um.append(error_mm[shown] * 1000.0)
            brushes += [pg.mkBrush(colour)] * int(shown.sum())
        self.height_dots.setData(np.concatenate(pupils), np.concatenate(errors_um), brush=brushes)


LEGEND_OFFSET_PX = 5  # a legend's gap from the corner of its plot
# The share of a narrow plot's width and height a two-line legend of short names covers.
LEGEND_SHARE = (0.35, 0.3)


def corner_away_from_data(
    curves: list[tuple[np.ndarray, np.ndarray]],
    x_range: tuple[float, float],
    y_range: tuple[float, float],
) -> tuple[int, int]:
    """A legend's offset (pyqtgraph's sign convention: + left / top, - right / bottom) for the
    corner of the plot with the fewest of the curves' points under it; the top right first,
    then top left, bottom right, bottom left of equals."""
    x = np.concatenate([np.asarray(xs, float) for xs, _ys in curves] or [np.empty(0)])
    y = np.concatenate([np.asarray(ys, float) for _xs, ys in curves] or [np.empty(0)])
    found = np.isfinite(x) & np.isfinite(y)
    x, y = x[found], y[found]
    width, height = x_range[1] - x_range[0], y_range[1] - y_range[0]
    right = x > x_range[1] - LEGEND_SHARE[0] * width
    left = x < x_range[0] + LEGEND_SHARE[0] * width
    top = y > y_range[1] - LEGEND_SHARE[1] * height
    bottom = y < y_range[0] + LEGEND_SHARE[1] * height
    corners = {
        (-LEGEND_OFFSET_PX, LEGEND_OFFSET_PX): right & top,
        (LEGEND_OFFSET_PX, LEGEND_OFFSET_PX): left & top,
        (-LEGEND_OFFSET_PX, -LEGEND_OFFSET_PX): right & bottom,
        (LEGEND_OFFSET_PX, -LEGEND_OFFSET_PX): left & bottom,
    }
    return min(corners, key=lambda corner: int(corners[corner].sum()))


class FieldCurvaturePanel(pg.PlotWidget):
    """Best-focus shift against field angle, relative to the image plane, or with
    ``set_zero_on_axis`` to where the curves start on the axis. Narrow, beside the distortion:
    its legend is T and S (tangential, sagittal), in the corner away from the curves."""

    def __init__(self) -> None:
        super().__init__()
        style_plot(self, "focus shift (µm)", "field angle (deg)")
        plot = self.getPlotItem()

        self.legend = add_legend(plot, offset=(-LEGEND_OFFSET_PX, LEGEND_OFFSET_PX))
        self.image_line = plot.addLine(x=0, pen=pg.mkPen(palette.IMAGE, width=2))
        self.zero_on_axis = False
        self.result: FieldCurvatureResult | None = None  # the one drawn
        self.current_angle_line = plot.addLine(
            y=0, pen=pg.mkPen(palette.FAINT, style=Qt.PenStyle.DashLine)
        )
        self.tangential_curve = plot.plot(
            pen=pg.mkPen(palette.TANGENTIAL, width=2),
            symbol="o",
            symbolSize=5,
            symbolBrush=palette.TANGENTIAL,
            symbolPen=None,
            name="T",
        )
        self.sagittal_curve = plot.plot(
            pen=pg.mkPen(palette.SAGITTAL, width=2, style=Qt.PenStyle.DashLine),
            symbol="s",
            symbolSize=5,
            symbolBrush=palette.SAGITTAL,
            symbolPen=None,
            name="S",
        )

    def show_result(self, curvature: FieldCurvatureResult, field_angle: float) -> None:
        """Draw the curves; a dashed line marks the selected field's angle.

        ``field_angle`` is the angle of the field's chief ray in degrees (for an object point,
        see ``fields.chief_ray_angle_deg``).
        """
        _show_availability(
            self,
            curvature.unavailable_reason,
            "No field curvature (hover for why)",
        )
        if not curvature.unavailable_reason and curvature.note:  # a section with no focus (#401)
            self.getPlotItem().setTitle(curvature.note, size=TITLE_SIZE)
        elif not curvature.unavailable_reason and curvature.scan_line:
            self.getPlotItem().setTitle(curvature.scan_line, size=TITLE_SIZE)
        self.current_angle_line.setVisible(not curvature.unavailable_reason)
        self.current_angle_line.setValue(abs(field_angle))
        self.result = curvature
        self._draw_curves(curvature)
        plot = self.getPlotItem()
        plot.setLabel("left", curvature.angle_label)
        if curvature.angles.size:  # 0 to the design's most oblique field, as Zemax's
            plot.setYRange(0, curvature.max_angle_deg, padding=0.02)

    def set_zero_on_axis(self, zero_on_axis: bool) -> None:
        """Measure the shifts from the on-axis focus (``axial_shift_mm``) instead of the image
        plane, so that an offset from the image plane does not hide the curvature."""
        self.zero_on_axis = zero_on_axis
        if self.result is not None:
            self._draw_curves(self.result)

    def _draw_curves(self, curvature: FieldCurvatureResult) -> None:
        """Draw a result's curves and image plane along the focus shift axis."""
        zero_mm = curvature.axial_shift_mm if self.zero_on_axis else 0.0
        tangential = curvature.tangential_shift - zero_mm
        sagittal = curvature.sagittal_shift - zero_mm
        largest_shift = largest_magnitude(tangential, sagittal)
        scale, unit, half_range = field_curvature_axis(largest_shift)
        self.image_line.setValue(-zero_mm * scale)  # may be off the plot
        # Angles with too little light are NaN; connect="finite" leaves gaps there.
        self.tangential_curve.setData(tangential * scale, curvature.angles, connect="finite")
        self.sagittal_curve.setData(sagittal * scale, curvature.angles, connect="finite")
        plot = self.getPlotItem()
        # From the image surface, or from the on-axis focus.
        name = "from axial focus" if self.zero_on_axis else "focus shift"
        plot.setLabel("bottom", f"{name} ({unit})")
        plot.setXRange(-half_range, half_range, padding=0)
        if curvature.angles.size:
            self.legend.setOffset(
                corner_away_from_data(
                    [
                        (tangential * scale, curvature.angles),
                        (sagittal * scale, curvature.angles),
                    ],
                    (-half_range, half_range),
                    (0.0, curvature.max_angle_deg),
                )
            )


def _show_availability(panel: pg.PlotWidget, reason: str, short: str) -> None:
    """Title a plot, or where there is a ``reason`` it shows nothing, say so briefly in the
    title and give the reason on hovering."""
    panel.getPlotItem().setTitle(short if reason else None, size=TITLE_SIZE)
    panel.setToolTip(reason)


class DistortionCurvePanel(pg.PlotWidget):
    """Distortion (%, x) against field angle or object height (y), as Zemax draws it beside
    the field curvature. For beams a curve for each rule of the undistorted image (f-tan θ,
    f-θ); a dashed line marks the selected field. With nothing to show, the title says why."""

    def __init__(self) -> None:
        super().__init__()
        style_plot(self, "distortion (%)", "field angle (deg)")
        plot = self.getPlotItem()

        plot.addLine(x=0, pen=pg.mkPen(palette.FAINT))
        self.selected_line = plot.addLine(
            y=0, pen=pg.mkPen(palette.FAINT, style=Qt.PenStyle.DashLine)
        )
        self.legend = add_legend(plot, offset=(LEGEND_OFFSET_PX, LEGEND_OFFSET_PX))
        self.curve = plot.plot(
            pen=pg.mkPen(palette.TANGENTIAL, width=2),
            symbol="o",
            symbolSize=4,
            symbolBrush=palette.TANGENTIAL,
            symbolPen=None,
        )
        # The second curve of beams, against f-θ.
        self.theta_curve = plot.plot(
            pen=pg.mkPen(palette.SAGITTAL, width=2, style=Qt.PenStyle.DashLine)
        )

    def show_result(self, result: DistortionResult, selected_value: float) -> None:
        """Draw the curves; ``selected_value`` is the selected field's angle (degrees) or
        height (mm)."""
        angle_field = result.is_angle_field
        self.legend.clear()
        first = result.f_tan_percent if angle_field else result.height_distortion_percent
        self.curve.setData(first, result.curve_values, connect="finite")
        theta_values = result.curve_values if angle_field else np.empty(0)
        self.theta_curve.setData(result.f_theta_percent, theta_values, connect="finite")
        if angle_field:
            self.legend.addItem(self.curve, MAPPING_NAMES["f-tan"])
            self.legend.addItem(self.theta_curve, MAPPING_NAMES["f-theta"])
        self.selected_line.setVisible(result.has_grid)
        self.selected_line.setValue(selected_value)
        plot = self.getPlotItem()
        reason = "" if result.has_grid else result.unavailable_reason
        _show_availability(self, reason, "No distortion (hover for why)")
        if not reason and result.scan_line:
            self.getPlotItem().setTitle(result.scan_line, size=TITLE_SIZE)
        plot.setLabel("left", result.curve_label)
        limit = distortion_limit_percent(result)
        plot.setXRange(-limit, limit, padding=0)
        if result.has_grid:
            plot.setYRange(0, result.curve_values[-1], padding=0.02)
            curves = [(first, result.curve_values), (result.f_theta_percent, theta_values)]
            top = float(result.curve_values[-1])
            self.legend.setOffset(corner_away_from_data(curves, (-limit, limit), (0.0, top)))


def _plot_with_choice(tab: QWidget, checkbox: QCheckBox, plot: pg.PlotWidget) -> None:
    """Lay out a tab of one plot with its checkbox in the heading above it."""
    checkbox.setFocusPolicy(Qt.FocusPolicy.NoFocus)  # keys stay with the bench
    controls = QHBoxLayout()
    controls.setContentsMargins(0, 0, 0, 0)
    controls.addStretch()
    controls.addWidget(checkbox)
    heading = QWidget()
    heading.setLayout(controls)
    layout = QVBoxLayout(tab)
    layout.setContentsMargins(0, 0, 0, 0)
    layout.setSpacing(2)
    layout.addWidget(heading)
    layout.addWidget(plot, stretch=1)
    tab.heading_controls = heading
    tab.plots = (plot,)


class FieldCurvatureTab(QWidget):
    """The "Field curv." tab: best focus against field angle. "Zero on axial focus" measures
    its shifts from where its curves start instead of from the image plane."""

    def __init__(self) -> None:
        super().__init__()
        self.field_curvature = FieldCurvaturePanel()
        self.zero_checkbox = check_box("Zero on axial focus")
        self.zero_checkbox.setToolTip("Curvature from its on-axis focus, not the image plane")
        self.zero_checkbox.toggled.connect(self.field_curvature.set_zero_on_axis)
        _plot_with_choice(self, self.zero_checkbox, self.field_curvature)


class DistortionTab(QWidget):
    """The "Distortion" tab. "Spot centroid" locates the image points by spot centroid instead
    of chief ray, here and in the "Field of view" tab's title; ``settings_changed`` is emitted
    when it is used (the distortion must be computed again)."""

    settings_changed = pyqtSignal()

    def __init__(self) -> None:
        super().__init__()
        self.distortion = DistortionCurvePanel()
        self.centroid_checkbox = check_box("Spot centroid")
        self.centroid_checkbox.setToolTip("Distortion of the spots' centroids, not chief rays")
        self.centroid_checkbox.toggled.connect(lambda _checked: self.settings_changed.emit())
        _plot_with_choice(self, self.centroid_checkbox, self.distortion)

    @property
    def reference(self) -> str:
        """How the image points are located for the distortion: ``"chief_ray"`` or
        ``"centroid"``."""
        return "centroid" if self.centroid_checkbox.isChecked() else "chief_ray"
