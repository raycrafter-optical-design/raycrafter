"""The status bar's readout of the light delivered (#301): of the light the objective collects
from the object field, or of all that a light guide sends, the share that reaches the detector
(``core.collection``). Pressing it opens the breakdown (``light_delivered_dialog``, #429)."""

from __future__ import annotations

from collections.abc import Sequence

from PyQt6.QtCore import QSize, Qt
from PyQt6.QtWidgets import QPushButton, QWidget

from raycrafter.core.collection import REPLICATES, objective_element_index
from raycrafter.core.model import OpticalModel
from raycrafter.gui.light_delivered_dialog import LightDeliveredDialog
from raycrafter.gui.status_readouts import footer_width, paint_readouts
from raycrafter.report.collection_report import delivered_text

TOOLTIP = "Where the light goes"


def window_replicates(model: OpticalModel) -> int:
    """How many samplings the window traces: all of them, as the report does, unless the
    objective holds a black box, whose rays cost about 70 us each (then one, a quarter of the
    rays: the first trace through the box takes about 0.9 s, not 4)."""
    state = model.state
    objective = state.elements[: objective_element_index(state) + 1]
    has_box = any(getattr(element, "is_black_box", False) for element in objective)
    return 1 if has_box else REPLICATES


class CollectionReadout(QPushButton):
    """ "Light delivered 92.0%", a flat button beside the glass readout. Shown only for a design whose fields
    are object points; ``refresh`` traces, so the window calls it only once nothing is being
    dragged (about 80 ms for a collection path behind an ideal objective).

    Attributes
    ----------
    dialog : LightDeliveredDialog
        The breakdown, kept up to date with the number.
    """

    def __init__(self, model_source, parent: QWidget | None = None) -> None:
        """``model_source`` returns the window's model when asked."""
        super().__init__(parent)
        self.setObjectName("collectionReadout")
        self.setFlat(True)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)  # keys stay with the bench
        self.setToolTip(TOOLTIP)
        self._model_source = model_source
        self.dialog = LightDeliveredDialog(self)
        self.clicked.connect(self.show_dialog)
        self.hide()

    def sizeHint(self) -> QSize:  # noqa: N802
        """Allow for the heavier values and divider."""
        return QSize(footer_width(self), super().sizeHint().height())

    def paintEvent(self, event) -> None:  # noqa: N802
        paint_readouts(self)

    def refresh(self) -> None:
        """Recompute the share from the design as it is now. With a tissue phantom, the
        phantom's light is shown instead (``show_phantom``), so this leaves the label alone."""
        model: OpticalModel = self._model_source()
        state = model.state
        if state.tissue_phantom is not None:
            return
        if not state.focusing_elements or not state.fields or not state.has_finite_object:
            self.hide()
            self.dialog.hide()
            return
        result = model.compute_collection(window_replicates(model))
        self.dialog.show_collection(result)
        if result.unavailable_reason:
            self.setText("Light delivered -")
            self.show()
            return
        self.setText(f"Light delivered {delivered_text(result)}")
        self.show()

    def show_phantom(
        self, text: str, heading: str = "", rows: Sequence[tuple[str, str]] = ()
    ) -> None:
        """Show the tissue phantom's light (``gui.phantom_results``) in place of the share, and
        ``heading`` over ``rows`` (a place and the share reaching it) in the breakdown."""
        self.setText(text)
        self.dialog.show_phantom(heading or text, rows)
        self.show()

    def show_dialog(self) -> None:
        """Open the breakdown, or bring it to the front."""
        self.dialog.show()
        self.dialog.raise_()
        self.dialog.activateWindow()
