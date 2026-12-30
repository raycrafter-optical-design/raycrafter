"""The status bar's readout of the light that reaches the detector: of the light the objective collects
from the object field, or of all that a light guide sends ("Light delivered", #301,
``core.collection``); of the light a beam brings ("On the detector", #592,
``core.light_on_target``). Pressing it opens the breakdown (``light_delivered_dialog``, #429)."""

from __future__ import annotations

from collections.abc import Sequence

from PyQt6.QtCore import QSize, Qt
from PyQt6.QtGui import QColor, QPainter
from PyQt6.QtWidgets import QPushButton, QWidget

from raycrafter import palette
from raycrafter.core.collection import (
    REPLICATES,
    CollectionResult,
    objective_element_index,
    with_polarisation,
)
from raycrafter.core.light_on_target import (
    LightOnTarget,
    all_but_polarisation,
    follow_polarisation,
    readout_text,
    says_something,
    share_rows,
)
from raycrafter.core.model import OpticalModel
from raycrafter.core.polarisation import is_followed
from raycrafter.core.transmission import (
    objective_losses_note,
    objective_to_leave_out,
    objectives_not_known,
)
from raycrafter.gui.light_delivered_dialog import LightDeliveredDialog
from raycrafter.gui.status_readouts import StatusReadouts, footer_width, paint_readouts
from raycrafter.report.collection_report import delivered_text

TOOLTIP = "Where the light goes"
DIVIDER_ROOM_PX = 8  # at its right end, for the line between it and the glass readout


def window_replicates(model: OpticalModel) -> int:
    """How many samplings the window traces: all of them, as the report does, unless the
    objective holds a black box, whose rays cost about 70 us each (then one, a quarter of the
    rays: the first trace through the box takes about 0.9 s, not 4)."""
    state = model.state
    objective = state.elements[: objective_element_index(state) + 1]
    has_box = any(getattr(element, "is_black_box", False) for element in objective)
    return 1 if has_box else REPLICATES


def target_tooltip(light: LightOnTarget) -> str:
    """The shares that make up the number, a line each."""
    return "\n".join([f"{name}: {text}" for name, text in share_rows(light)] + [*light.notes])


class CollectionReadout(QPushButton):
    """ "Light delivered 92.0%" for object points, "On the detector 77%" for a beam: a flat button beside
    the glass readout. ``refresh`` traces, so the window calls it only once nothing is being
    dragged (about 80 ms for a collection path behind an ideal objective).
    ``refresh_polarisation`` does not: the number follows every step of a plate being turned.

    Attributes
    ----------
    dialog : LightDeliveredDialog
        The breakdown, kept up to date with the number.
    """

    def __init__(
        self, model_source, parent: QWidget | None = None, line: StatusReadouts | None = None
    ) -> None:
        """``model_source`` returns the window's model when asked. ``line`` is the line of readouts
        that shares the status bar, whose warnings go first (``_crowds_out_a_warning``)."""
        super().__init__(parent)
        self.setObjectName("collectionReadout")
        self.setFlat(True)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)  # keys stay with the bench
        self.setToolTip(TOOLTIP)
        self._model_source = model_source
        self._line = line
        self.dialog = LightDeliveredDialog(self)
        # The last light delivered, with all it depends on but the polarisation
        self._delivered: tuple[CollectionResult, tuple] | None = None
        self.clicked.connect(self.show_dialog)
        self.hide()

    def sizeHint(self) -> QSize:  # noqa: N802
        """Allow for the heavier values and divider."""
        return QSize(footer_width(self) + DIVIDER_ROOM_PX, super().sizeHint().height())

    def paintEvent(self, event) -> None:  # noqa: N802
        """The number, and a divider from the glass readout beside it."""
        paint_readouts(self)
        x, y = self.width() - 1, self.contentsRect().center().y()
        painter = QPainter(self)
        painter.setPen(QColor(palette.BORDER))
        painter.drawLine(x, y - 8, x, y + 8)

    def refresh(self) -> None:
        """Recompute the share from the design as it is now. With a tissue phantom, the
        phantom's light is shown instead (``show_phantom``), so this leaves the label alone."""
        model: OpticalModel = self._model_source()
        state = model.state
        self._delivered = None
        if state.tissue_phantom is not None:
            return
        if says_something(state):
            self._show_target(model.compute_light_on_target())
            return
        if not state.focusing_elements or not state.fields or not state.has_finite_object:
            self.hide()
            self.dialog.hide()
            return
        result = model.compute_collection(window_replicates(model))
        self._delivered = (result, all_but_polarisation(state))
        self._show_delivered(result)

    def refresh_polarisation(self) -> None:
        """Bring the number up to date if the polarisation is all that has changed, for the window to
        call on every change: no ray is traced."""
        state = self._model_source().state
        if not self.isVisible() or not is_followed(state) or state.tissue_phantom is not None:
            return
        if not state.has_finite_object:
            light = follow_polarisation(state)
            if light is not None:
                self._show_target(light)
        elif self._delivered is not None and self._delivered[1] == all_but_polarisation(state):
            result = with_polarisation(self._delivered[0], state)
            if result is not None:
                self._show_delivered(result)

    def _show_target(self, light: LightOnTarget) -> None:
        """Show a beam's light on the detector or image plane."""
        self.setText(readout_text(light))
        self.setToolTip(target_tooltip(light))
        if self.dialog.isVisible():
            self._fill_dialog(light)
        self.setVisible(not self._crowds_out_a_warning())

    def _crowds_out_a_warning(self) -> bool:
        """Whether a warning in the line beside it would be cut off, in a narrow window. Only the
        number at the image plane gives way: with a detector it is what the design is for."""
        if self._line is None or self._model_source().state.detector is not None:
            return False
        room = self._line.width() + (self.width() if self.isVisible() else 0)
        return room - self.sizeHint().width() < self._line.warnings_width()

    def _fill_dialog(self, light: LightOnTarget) -> None:
        """Show a beam's light in the breakdown, with what each lens loses."""
        model: OpticalModel = self._model_source()
        glass = model.compute_transmission(objective_to_leave_out(model.state))
        self.dialog.show_target(light, glass)

    def _show_delivered(self, result: CollectionResult) -> None:
        """Show the light delivered from object points or a light guide."""
        unknown = objectives_not_known(self._model_source().state)
        said = [f"{objective_losses_note(unknown)}."] if unknown else []
        self.setToolTip("\n".join([TOOLTIP, *said]))
        self.dialog.show_collection(result)
        if result.unavailable_reason:
            self.setText("Light delivered -")
            self.show()
            return
        self.setText(f"Light delivered {delivered_text(result)}")
        self.show()

    def show_phantom(
        self,
        text: str,
        heading: str = "",
        collected: Sequence[tuple[str, str]] = (),
        emitted: Sequence[tuple[str, str]] = (),
    ) -> None:
        """Show the tissue phantom's light (``gui.phantom_results``) in place of the share, and in
        the breakdown ``heading`` over its rows (``LightDeliveredDialog.show_phantom``)."""
        self.setText(text)
        self.dialog.show_phantom(heading or text, collected, emitted)
        self.show()

    def show_dialog(self) -> None:
        """Open the breakdown, or bring it to the front."""
        state = self._model_source().state
        if state.fields and not state.has_finite_object and state.tissue_phantom is None:
            self._fill_dialog(self._model_source().compute_light_on_target())
        self.dialog.show()
        self.dialog.raise_()
        self.dialog.activateWindow()
