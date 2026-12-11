"""The readout at the right of the status bar: what the glass and coatings transmit along the
central ray (#88; not what rims and apertures stop, which ``collection_readout`` gives, #301) and
the GDD the glass adds (#87), for the selected field. Pressing it opens the window of numbers."""

from __future__ import annotations

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import QPushButton, QWidget

from raycrafter import palette
from raycrafter.core import linearised_refraction
from raycrafter.core.model import OpticalModel
from raycrafter.core.plot_geometry import gdd_text, percent_text
from raycrafter.gui.glass_dialog import GlassDialog


class GlassReadout(QPushButton):
    """A flat button holding one number each for the whole system.

    Hidden while the design has no lens of real glass. While Teaching > Linearised lenses is
    on it says so instead, in red (#343). ``refresh`` takes a trace, so the
    window calls it only once nothing is being dragged.

    Attributes
    ----------
    dialog : GlassDialog or None
        Made when the readout is first pressed.
    """

    def __init__(self, model_source, parent: QWidget | None = None) -> None:
        """``model_source`` returns the window's model when asked."""
        super().__init__(parent)
        self.setObjectName("glassReadout")
        self.setFlat(True)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)  # keys stay with the bench
        self.normal_tooltip = (
            "Transmission of the lenses' glass and coatings (reflection and absorption along "
            "the selected field's central ray; light stopped by rims and apertures is not "
            "counted) and their group delay dispersion. Press for each lens and for pulse "
            "durations."
        )
        self.setToolTip(self.normal_tooltip)
        self._model_source = model_source
        self.dialog: GlassDialog | None = None
        self.clicked.connect(self.show_dialog)
        self.hide()

    def refresh(self) -> None:
        """Recompute the numbers from the design as it is now."""
        if linearised_refraction.is_enabled():  # Teaching > Linearised lenses (#343)
            self.setText("Linearised lenses")
            self.setStyleSheet(f"color: {palette.WARNING_TEXT};")
            self.setToolTip("Refraction without the sine")
            self.setVisible(True)
            return
        self.setStyleSheet("")
        model: OpticalModel = self._model_source()
        lenses = model.state.lenses
        has_glass = any(not lens.is_paraxial for lens in lenses)
        self.setVisible(has_glass)
        dialog_open = self.dialog is not None and self.dialog.isVisible()
        if not has_glass and not dialog_open:
            return
        transmission = model.compute_transmission()
        dispersion = model.compute_dispersion()
        # Each number on its own: a black box gives the GDD from its surrogate, but no
        # transmission (#289). Say why a "-" is one, in the tooltip and beside it for a box.
        reasons = [r for r in (transmission.unavailable_reason, dispersion.unavailable_reason) if r]
        transmitted = percent_text(transmission.total)
        if transmission.unavailable_reason and any(lens.is_black_box for lens in lenses):
            transmitted += " (black box)"
        self.setText(f"Glass/coatings {transmitted}   GDD {gdd_text(dispersion.gdd_fs2)}")
        if reasons:
            self.setToolTip("\n".join(dict.fromkeys(reasons)))
        elif transmission.black_boxes:  # what a box passes and where that comes from (#289)
            self.setToolTip("\n".join([self.normal_tooltip, *transmission.notes]))
        else:
            self.setToolTip(self.normal_tooltip)
        if self.dialog is not None:
            self.dialog.show_results(transmission, dispersion)

    def show_dialog(self) -> None:
        """Open the window of numbers, or bring it to the front."""
        if self.dialog is None:
            self.dialog = GlassDialog(self.window())
        self.dialog.show()
        self.refresh()
        self.dialog.raise_()
        self.dialog.activateWindow()
