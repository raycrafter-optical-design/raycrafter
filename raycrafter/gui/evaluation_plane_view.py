"""The evaluation plane in the window (#245): its line on the side view, its control row above
the plots, and the caption on every plot worked out there.

- ``SideEvaluationPlane``: a dashed line in ``palette.EVALUATION_PLANE``, captioned
  "evaluation", drawn only while the plane is separate. It is dragged like the image plane, and
  snaps to the focal points of each lens or assembly and to the selected field's foci
  (``key_planes.evaluation_plane_targets``, through the side view's ``PlaneGuide``; Alt drags
  freely). A drag is part of ``MainWindow.is_dragging``. Behind the image plane, faint ghost
  rays run on from the image plane to it. Held at or beyond the right-hand edge of the view, it
  carries the edge along, faster the further out the pointer is.
- ``EvaluationPlaneBar``: the row above the plots: "Evaluation plane" (ticked: separate from the
  image plane), its z, and "Nearest focus" (puts it on the real focus nearest it; the image plane
  stays).
- ``EvaluationCaptions``: while the plane is separate, a caption in the bottom-left corner of every plot that
  follows it, "at the evaluation plane, z = 212.4 mm", so that no one takes it for the image
  plane. The plots that do not follow it (detector, footprint diagram, back aperture) get none.

The rules are those of ``raycrafter.core.evaluation_plane``; nothing here decides where the plane
may go.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import pyqtgraph as pg
from PyQt6.QtCore import QEvent, QObject, QPointF, QSize, Qt, QTimer, pyqtSignal
from PyQt6.QtGui import QCursor
from PyQt6.QtWidgets import QCheckBox, QLabel, QPushButton, QWidget

from raycrafter import palette
from raycrafter.core.analysis import RayPaths
from raycrafter.core.evaluation_plane import allowed_evaluation_z
from raycrafter.core.plot_geometry import ray_extensions
from raycrafter.gui.bar_controls import BOX_HEIGHT_PX, group, number_box, page_row
from raycrafter.gui.style import join_with_gaps
from raycrafter.gui.tag_labels import PlaneLabel
from raycrafter.gui.tool_icons import nearest_focus_icon

if TYPE_CHECKING:
    from raycrafter.core.model import OpticalModel
    from raycrafter.gui.main_window import MainWindow
    from raycrafter.gui.side_view import SideView

Z_BOX_WIDTH_PX = 96  # holds "1234.5 mm"
Z_LIMITS_MM = (-1e5, 1e5)  # the box's own; the model says where the plane may go
CAPTION_MARGIN_PX = 4
STATUS_MESSAGE_MS = 5000  # a refusal stays in the status bar this long, as the window's
GHOST_RAY_WIDTH_PX = 1.0  # thin, solid and not antialiased: redrawn on every drag event
# Dragging the plane off the right-hand edge: within EDGE_FRACTION of the view's width of the
# edge, or beyond it, the axis grows every GROWTH_INTERVAL_MS by GROWTH_PER_STEP of its length
# at the zone's far side (the edge itself), in proportion to how far into or beyond it the
# pointer is, up to MAX_GROWTH_SPEED times that.
EDGE_FRACTION = 0.06
GROWTH_INTERVAL_MS = 30
GROWTH_PER_STEP = 0.01
MAX_GROWTH_SPEED = 4.0
SEPARATE_TIP = (
    "Work out the spot, PSF, MTF, ray fan and the other image-plane plots at a plane of your "
    "choice instead of the image plane (the detector, footprint diagram and back aperture stay "
    "where they are). Drag the dashed plane in the side view, or type its z."
)
NEAREST_FOCUS_ICON_PX = 18  # fits the 22 px row with a margin
NEAREST_FOCUS_TIP = (
    "Move the evaluation plane to the nearest focus: the selected field's real focus nearest it. "
    "The image plane does not move"
)


class SideEvaluationPlane:
    """The evaluation plane on the side view.

    Parameters
    ----------
    view : SideView
        The side view: its model, plot and plane guide are used, and its ``changed`` and
        ``drag_finished`` signals emitted.
    """

    def __init__(self, view: SideView) -> None:
        self.view = view
        plot = view.getPlotItem()
        self.line = pg.InfiniteLine(
            angle=90,
            movable=True,
            pen=pg.mkPen(palette.EVALUATION_PLANE, width=2, style=Qt.PenStyle.DashLine),
            hoverPen=pg.mkPen(palette.EVALUATION_PLANE, width=3),
        )
        self.line.setZValue(30)
        plot.addItem(self.line)
        self.label = PlaneLabel(plot, "evaluation", palette.EVALUATION_PLANE)
        self.ghost_curves: list[pg.PlotCurveItem] = []  # one per field
        self.field_paths: list[RayPaths] = []  # of the last trace, for the ghost rays
        self.field_colours: list[str] = []
        self.growth_timer = QTimer(view)
        self.growth_timer.setInterval(GROWTH_INTERVAL_MS)
        self.growth_timer.timeout.connect(self.on_growth_timer)
        self.line.sigPositionChanged.connect(self.on_dragged)
        self.line.sigPositionChangeFinished.connect(lambda _line: self.on_released())
        self.update()

    def update(self) -> None:
        """Show the plane where the model has it in use, or hide it while it is the image
        plane."""
        z_mm = self.view.model.evaluation_z()
        shown = z_mm is not None
        self.line.setVisible(shown)
        self.label.setVisible(shown)
        if z_mm is None:
            return
        self.line.blockSignals(True)
        self.line.setValue(z_mm)
        self.line.blockSignals(False)
        self.label.set_plane_z(z_mm)

    def draw_ghost_rays(self, field_paths: list[RayPaths], colours: list[str]) -> None:
        """Run the rays of the last trace on, faint, from the image plane to the evaluation
        plane, while that is behind it."""
        self.field_paths, self.field_colours = field_paths, colours
        plot = self.view.getPlotItem()
        while len(self.ghost_curves) < len(field_paths):
            curve = pg.PlotCurveItem(connect="finite", antialias=False)
            curve.setZValue(-1)  # under the rays
            plot.addItem(curve, ignoreBounds=True)
            self.ghost_curves.append(curve)
        while len(self.ghost_curves) > len(field_paths):
            plot.removeItem(self.ghost_curves.pop())
        z_mm = self.view.model.evaluation_z()
        if z_mm is not None and z_mm <= self.view.model.state.image_z:
            z_mm = None  # not behind the image plane: nothing to run on
        for paths, colour, curve in zip(field_paths, colours, self.ghost_curves):
            segments = [] if z_mm is None else ray_extensions(paths, z_mm)
            if not segments:
                curve.setData([], [])
                continue
            faint = pg.mkColor(colour)
            faint.setAlphaF(palette.GHOST_RAY_ALPHA)
            curve.setPen(pg.mkPen(faint, width=GHOST_RAY_WIDTH_PX))
            curve.setData(*join_with_gaps([z for z, _ in segments], [y for _, y in segments]))

    def grow_towards(self, scene_position: QPointF) -> None:
        """One step of carrying the right-hand edge along with the plane, if the pointer (in
        the side view's scene) is at or beyond it."""
        view_box = self.view.getPlotItem().vb
        rectangle = view_box.sceneBoundingRect()
        fraction = (scene_position.x() - rectangle.left()) / rectangle.width()
        speed = min((fraction - (1.0 - EDGE_FRACTION)) / EDGE_FRACTION, MAX_GROWTH_SPEED)
        if speed <= 0.0:
            return
        z_min, z_max = self.view.z_range
        self.view.extend_z_range(z_max + (z_max - z_min) * GROWTH_PER_STEP * speed)
        self.line.setValue(view_box.mapSceneToView(scene_position).x())  # reports a drag

    def on_growth_timer(self) -> None:
        """While the plane is held, the edge follows even a pointer that rests."""
        if not self.line.moving:
            self.growth_timer.stop()
            return
        view = self.view
        self.grow_towards(view.mapToScene(view.viewport().mapFromGlobal(QCursor.pos())))

    def is_dragging(self) -> bool:
        """True while the mouse holds the plane."""
        return bool(self.line.moving)

    def on_dragged(self) -> None:
        """Move the plane where it was dragged to, snapped to a key plane within reach, and
        no further than it may go."""
        model = self.view.model
        if model.evaluation_z() is None:
            return
        guide = self.view.guide
        assert guide is not None  # made with the plot
        guide.start_plane_drag("evaluation")
        if self.line.moving and not self.growth_timer.isActive():
            self.growth_timer.start()
        # Never out of sight: a pointer beyond the edge brings the edge to it (grow_towards).
        wanted_z = guide.snapped(min(float(self.line.value()), self.view.image_max_z()))
        z_mm = allowed_evaluation_z(model.state, wanted_z)
        guide.arrived(wanted_z, z_mm)
        model.set_evaluation_plane(z_mm)
        self.label.set_plane_z(z_mm)
        self.view.changed.emit()

    def on_released(self) -> None:
        """The drag is over: no more snapping; the slow plots catch up."""
        self.growth_timer.stop()
        self.view.stop_guide()
        self.update()  # onto the z in use, if the pointer went beyond where it may go
        self.view.drag_finished.emit()


class EvaluationPlaneBar(QWidget):
    """The row above the plots: whether the evaluation plane is separate, its z, and "Nearest
    focus".

    Signals
    -------
    separate_toggled(bool)
        The box was ticked (separate) or unticked (back to the image plane).
    z_chosen(float)
        A z (mm) was typed.
    nearest_focus_requested()
        "Nearest focus" was pressed.
    """

    separate_toggled = pyqtSignal(bool)
    z_chosen = pyqtSignal(float)
    nearest_focus_requested = pyqtSignal()

    def __init__(self) -> None:
        super().__init__()
        layout = page_row(self)
        self.separate_box = QCheckBox("Evaluation plane")
        self.separate_box.setToolTip(SEPARATE_TIP)
        layout.addWidget(self.separate_box)
        self.z_box = number_box(Z_BOX_WIDTH_PX, Z_LIMITS_MM, 1, " mm")
        self.z_box.setToolTip("z of the evaluation plane along the axis")
        self.nearest_button = QPushButton()
        self.nearest_button.setIcon(nearest_focus_icon(NEAREST_FOCUS_ICON_PX))
        self.nearest_button.setIconSize(QSize(NEAREST_FOCUS_ICON_PX, NEAREST_FOCUS_ICON_PX))
        self.nearest_button.setToolTip(NEAREST_FOCUS_TIP)
        self.nearest_button.setAccessibleName("Nearest focus")
        self.nearest_button.setFixedSize(BOX_HEIGHT_PX + 6, BOX_HEIGHT_PX)
        self.settings = group(QLabel("z ="), self.z_box, self.nearest_button)
        self.settings.setEnabled(False)  # always shown, so ticking the box moves nothing
        layout.addWidget(self.settings)
        layout.addStretch(1)
        self.separate_box.toggled.connect(self.settings.setEnabled)
        self.separate_box.toggled.connect(self.separate_toggled.emit)
        self.z_box.valueChanged.connect(self.z_chosen.emit)
        self.nearest_button.clicked.connect(lambda _checked: self.nearest_focus_requested.emit())

    def show_model(self, model: OpticalModel) -> None:
        """Show whether the plane is separate and where, without reporting it as a change.
        While it is not, the greyed z box shows the image plane's z: that is where the
        evaluation is then."""
        z_mm = model.evaluation_z()
        shown_mm = model.state.image_z if z_mm is None else z_mm
        for widget in (self.separate_box, self.z_box):
            widget.blockSignals(True)
        self.separate_box.setChecked(z_mm is not None)
        self.separate_box.setEnabled(bool(model.state.lenses))
        if round(shown_mm, 1) != round(self.z_box.value(), 1):
            self.z_box.setValue(shown_mm)
        for widget in (self.separate_box, self.z_box):
            widget.blockSignals(False)
        self.settings.setEnabled(z_mm is not None)


class EvaluationCaptions(QObject):
    """A caption in the bottom-left corner of each plot that follows the evaluation plane, shown
    only while it is separate. (At the top it would cover the plots' titles and controls.)

    Parameters
    ----------
    panels : list of QWidget
        The plots (or panels holding them) to caption.
    """

    def __init__(self, panels: list[QWidget]) -> None:
        super().__init__()
        self.captions: dict[QWidget, QLabel] = {}
        for panel in panels:
            caption = QLabel(panel)
            caption.setObjectName("evaluationCaption")
            caption.setStyleSheet(
                f"color: {palette.EVALUATION_PLANE}; background: {palette.PAPER};"
                " padding: 0px 4px; border-radius: 4px; font-size: 11px;"
            )
            caption.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
            caption.hide()
            self.captions[panel] = caption
            panel.installEventFilter(self)

    def show_text(self, text: str) -> None:
        """Show ``text`` on every plot (nothing for "")."""
        for panel, caption in self.captions.items():
            if caption.text() != text:
                caption.setText(text)
                caption.adjustSize()
            caption.setVisible(bool(text))
            self._place(panel, caption)

    def text_of(self, panel: QWidget) -> str:
        """What a plot's caption says now ("" if none is shown)."""
        caption = self.captions[panel]
        return caption.text() if not caption.isHidden() else ""

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:
        """Keep a caption in the bottom-left corner of its plot as the plot is resized."""
        if event.type() == QEvent.Type.Resize and watched in self.captions:
            self._place(watched, self.captions[watched])  # type: ignore[arg-type]
        return False

    @staticmethod
    def _place(panel: QWidget, caption: QLabel) -> None:
        caption.move(
            CAPTION_MARGIN_PX, max(0, panel.height() - caption.height() - CAPTION_MARGIN_PX)
        )
        caption.raise_()


# --------------------------------------------------------------------- the window's actions


def set_separate(window: MainWindow, separate: bool) -> None:
    """Make the evaluation plane separate (where it last was) or the image plane again."""
    try:
        if separate:
            window.model.separate_evaluation_plane()
        else:
            window.model.couple_evaluation_plane()
    except ValueError as error:
        window.statusBar().showMessage(str(error), STATUS_MESSAGE_MS)
    window.request_update()


def set_z(window: MainWindow, z_mm: float) -> None:
    """Put the evaluation plane at a typed z, or say why it cannot go there."""
    try:
        window.model.set_evaluation_plane(z_mm)
    except ValueError as error:
        window.statusBar().showMessage(str(error), STATUS_MESSAGE_MS)
    window.request_update(undo_merge_key="evaluation z")  # a run of steps undoes at once


def move_to_nearest_focus(window: MainWindow) -> None:
    """Put the evaluation plane on the real focus nearest it, or say why there is none."""
    try:
        window.model.move_evaluation_plane_to_nearest_focus()
    except ValueError as error:
        window.statusBar().showMessage(str(error), STATUS_MESSAGE_MS)
        return
    window.request_update()
