"""The evaluation plane in the window (#245): its line on the side view, its control row above
the plots, and the caption on every plot worked out there.

- ``SideEvaluationPlane``: a dashed line in ``palette.EVALUATION_PLANE``, captioned
  "evaluation", drawn only while the plane is separate. It is dragged like the image plane, and
  snaps to the focal points of each lens or assembly and to the selected field's foci
  (``key_planes.evaluation_plane_targets``, through the side view's ``PlaneGuide``; Alt drags
  freely). A drag is part of ``MainWindow.is_dragging``.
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
from PyQt6.QtCore import QEvent, QObject, Qt, pyqtSignal
from PyQt6.QtWidgets import QCheckBox, QLabel, QPushButton, QWidget

from raycrafter import palette
from raycrafter.core.evaluation_plane import allowed_evaluation_z
from raycrafter.gui.bar_controls import BOX_HEIGHT_PX, group, number_box, page_row
from raycrafter.gui.tag_labels import PlaneLabel

if TYPE_CHECKING:
    from raycrafter.core.model import OpticalModel
    from raycrafter.gui.main_window import MainWindow
    from raycrafter.gui.side_view import SideView

Z_BOX_WIDTH_PX = 96  # holds "1234.5 mm"
Z_LIMITS_MM = (-1e5, 1e5)  # the box's own; the model says where the plane may go
CAPTION_MARGIN_PX = 4
STATUS_MESSAGE_MS = 5000  # a refusal stays in the status bar this long, as the window's
SEPARATE_TIP = (
    "Work out the spot, PSF, MTF, ray fan and the other image-plane plots at a plane of your "
    "choice instead of the image plane (the detector, footprint diagram and back aperture stay "
    "where they are). Drag the dashed plane in the side view, or type its z."
)
NEAREST_FOCUS_TIP = (
    "Put the evaluation plane on the selected field's real focus nearest it; the image plane "
    "does not move"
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
        wanted_z = guide.snapped(float(self.line.value()))
        z_mm = allowed_evaluation_z(model.state, wanted_z)
        guide.arrived(wanted_z, z_mm)
        model.set_evaluation_plane(z_mm)
        self.label.set_plane_z(z_mm)
        self.view.changed.emit()

    def on_released(self) -> None:
        """The drag is over: no more snapping; the slow plots catch up."""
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
        self.nearest_button = QPushButton("Nearest focus")
        self.nearest_button.setToolTip(NEAREST_FOCUS_TIP)
        self.nearest_button.setFixedHeight(BOX_HEIGHT_PX)
        self.settings = group(QLabel("z ="), self.z_box, self.nearest_button)
        layout.addWidget(self.settings)
        layout.addStretch(1)
        self.separate_box.toggled.connect(self.separate_toggled.emit)
        self.z_box.valueChanged.connect(self.z_chosen.emit)
        self.nearest_button.clicked.connect(lambda _checked: self.nearest_focus_requested.emit())

    def show_model(self, model: OpticalModel) -> None:
        """Show whether the plane is separate and where, without reporting it as a change."""
        z_mm = model.evaluation_z()
        for widget in (self.separate_box, self.z_box):
            widget.blockSignals(True)
        self.separate_box.setChecked(z_mm is not None)
        self.separate_box.setEnabled(bool(model.state.lenses))
        if z_mm is not None and round(z_mm, 1) != round(self.z_box.value(), 1):
            self.z_box.setValue(z_mm)
        for widget in (self.separate_box, self.z_box):
            widget.blockSignals(False)
        self.settings.setVisible(z_mm is not None)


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
