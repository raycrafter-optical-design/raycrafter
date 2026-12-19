"""The status bar's readout of the light delivered (#301): of the light the objective collects
from the object field, the share that reaches the detector (``core.collection``)."""

from __future__ import annotations

from PyQt6.QtCore import QSize
from PyQt6.QtWidgets import QLabel, QWidget

from raycrafter.core.collection import REPLICATES, objective_element_index
from raycrafter.core.model import OpticalModel
from raycrafter.core.plot_geometry import percent_text
from raycrafter.gui.status_readouts import footer_width, paint_readouts
from raycrafter.report.collection_report import headline_text, losses_text, uncertainty_text


def window_replicates(model: OpticalModel) -> int:
    """How many samplings the window traces: all of them, as the report does, unless the
    objective holds a black box, whose rays cost about 70 us each (then one, a quarter of the
    rays: the first trace through the box takes about 0.9 s, not 4)."""
    state = model.state
    objective = state.elements[: objective_element_index(state) + 1]
    has_box = any(getattr(element, "is_black_box", False) for element in objective)
    return 1 if has_box else REPLICATES


class CollectionReadout(QLabel):
    """ "Light delivered 92.0%", beside the glass readout. Shown only for a design whose fields
    are object points; ``refresh`` traces, so the window calls it only once nothing is being
    dragged (about 80 ms for a collection path behind an ideal objective)."""

    def __init__(self, model_source, parent: QWidget | None = None) -> None:
        """``model_source`` returns the window's model when asked."""
        super().__init__(parent)
        self.setObjectName("collectionReadout")
        self._model_source = model_source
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
            return
        result = model.compute_collection(window_replicates(model))
        if result.unavailable_reason:
            self.setText("Light delivered -")
            self.setToolTip(result.unavailable_reason)
            self.show()
            return
        self.setText(f"Light delivered {percent_text(result.delivered)}")
        lines = [headline_text(result)]
        uncertainty = uncertainty_text(result)
        if uncertainty:
            lines[0] += f" ({uncertainty})"
        for each in result.wavelengths:
            where = "" if len(result.wavelengths) == 1 else f"At {each.wavelength_nm:g} nm: "
            lines.append(f"{where}lost: {losses_text(each.losses)}")
        lines += result.notes
        self.setToolTip("\n".join(lines))
        self.show()

    def show_phantom(self, text: str, tooltip: str) -> None:
        """Show the tissue phantom's light (``gui.phantom_results``) in place of the share."""
        self.setText(text)
        self.setToolTip(tooltip)
        self.show()
