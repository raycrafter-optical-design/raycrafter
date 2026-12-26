"""The readout at the right of the status bar: what the glass and coatings transmit along the
central ray (#88; not what rims and apertures stop, which ``collection_readout`` gives, #301), the
share that polarising parts leave (#592) and the GDD the glass adds (#87), for the selected field.
Pressing it opens the window of numbers."""

from __future__ import annotations

from PyQt6.QtCore import QSize, Qt
from PyQt6.QtWidgets import QPushButton, QWidget

from raycrafter.core.dispersion import GlassDispersion
from raycrafter.core.model import OpticalModel
from raycrafter.core.plot_geometry import gdd_text, percent_text
from raycrafter.core.polarisation import share_words
from raycrafter.core.transmission import objective_to_leave_out
from raycrafter.gui.glass_dialog import GlassDialog
from raycrafter.gui.status_readouts import footer_width, paint_readouts

POLARISATION_TOOLTIP = (
    "Polarisation: how much of the selected field's light is left behind the wave plates, polarisers "
    "and beam splitter cubes. Press for the light behind each part."
)


class GlassReadout(QPushButton):
    """A flat button holding one number each for the whole system.

    Hidden while the design has no lens of real glass. ``refresh`` takes a trace, so the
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
            "the selected field's central ray, every face met head-on; light stopped by rims "
            "and apertures is not counted) and their group delay dispersion. Press for each "
            "lens and for pulse durations."
        )
        self.setToolTip(self.normal_tooltip)
        self._model_source = model_source
        self.dialog: GlassDialog | None = None
        self.clicked.connect(self.show_dialog)
        self.hide()

    def sizeHint(self) -> QSize:  # noqa: N802
        """Allow for the heavier values and divider."""
        return QSize(footer_width(self), super().sizeHint().height())

    def paintEvent(self, event) -> None:  # noqa: N802
        paint_readouts(self)

    def refresh(self) -> list[GlassDispersion]:
        """Return the same per-piece results for the bench engraving."""
        model: OpticalModel = self._model_source()
        lenses = model.state.lenses
        has_glass = any(not lens.is_paraxial for lens in lenses)
        self.setVisible(has_glass)
        dialog_open = self.dialog is not None and self.dialog.isVisible()
        if not has_glass and not dialog_open:
            return []
        # Without a microscope objective's own losses, as the design report has it (#527).
        objective = objective_to_leave_out(model.state)
        transmission = model.compute_transmission(objective)
        dispersion = model.compute_dispersion()
        # Each number on its own: a black box gives the GDD from its surrogate, but no
        # transmission (#289). Say why a "-" is one, in the tooltip and beside it for a box.
        reasons = [r for r in (transmission.unavailable_reason, dispersion.unavailable_reason) if r]
        transmitted = percent_text(transmission.glass_and_coatings)
        if transmission.unavailable_reason:
            transmitted = percent_text(transmission.total)
        # Its own readout, as it changes with a turn of a plate and the glass does not (#592)
        polarised = model.compute_polarisation()
        share = ""
        if polarised:  # as in the total, without what is left out of that
            ours = transmission.polarisation or polarised[0]
            share = f"   Polarisation {share_words(ours.share, ours.share_range)} left"
        if transmission.unavailable_reason and any(lens.is_black_box for lens in lenses):
            transmitted += " (black box)"
        elif objective:
            transmitted += " (objective not counted)"
        self.setText(f"Glass/coatings {transmitted}{share}   GDD {gdd_text(dispersion.gdd_fs2)}")
        if reasons:
            self.setToolTip("\n".join(dict.fromkeys(reasons)))
        elif transmission.black_boxes:  # what a box passes and where that comes from (#289)
            self.setToolTip("\n".join([self.normal_tooltip, *transmission.notes]))
        else:
            self.setToolTip(self.normal_tooltip)
        if polarised:
            warned = dict.fromkeys(each for result in polarised for each in result.warnings)
            self.setToolTip("\n".join([*warned, POLARISATION_TOOLTIP, self.toolTip()]))
        if self.dialog is not None:
            self.dialog.show_results(transmission, dispersion, polarised)
        return dispersion.pieces

    def show_dialog(self) -> None:
        """Open the window of numbers, or bring it to the front."""
        if self.dialog is None:
            self.dialog = GlassDialog(self.window())
        self.dialog.show()
        self.refresh()
        self.dialog.raise_()
        self.dialog.activateWindow()
