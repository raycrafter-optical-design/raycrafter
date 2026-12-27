"""The readout at the right of the status bar: what the glass and coatings transmit along the
central ray (#88; not what rims and apertures stop, which ``collection_readout`` gives, #301), the
share that polarising parts leave (#592) and the GDD the glass adds (#87), for the selected field.
Pressing it opens the window of numbers."""

from __future__ import annotations

from PyQt6.QtCore import QSize, Qt
from PyQt6.QtWidgets import QPushButton, QWidget

from raycrafter.core.dispersion import GlassDispersion, objective_not_counted_note
from raycrafter.core.model import OpticalModel
from raycrafter.core.plot_geometry import gdd_text, percent_text
from raycrafter.core.polarisation import (
    PolarisationResult,
    compute_polarisation,
    is_followed,
    share_words,
)
from raycrafter.core.state import PlacedLens
from raycrafter.core.transmission import objective_losses_note, objective_to_leave_out
from raycrafter.core.windows import is_window
from raycrafter.gui.glass_dialog import GlassDialog
from raycrafter.gui.status_readouts import footer_width, paint_readouts

POLARISATION_TOOLTIP = (
    "Polarisation: how much of the selected field's light is left behind the wave plates, polarisers "
    "and beam splitter cubes. Press for the light behind each part."
)


class GlassReadout(QPushButton):
    """A flat button holding one number each for the whole system.

    Hidden while the design has no lens of real glass and no polarised light. ``refresh`` takes a trace, so the
    window calls it only once nothing is being dragged. ``refresh_polarisation`` takes none: the
    share follows every step of a plate or polariser being turned (#592).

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
        self._glass_text, self._gdd_text = "", ""  # what stands on either side of the share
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
        # Polarised light counts without any glass too: mirrors and polarising parts act on it (#592)
        shown = has_glass or is_followed(model.state)
        self.setVisible(shown)
        dialog_open = self.dialog is not None and self.dialog.isVisible()
        if not shown and not dialog_open:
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
        gdd = gdd_text(dispersion.gdd_fs2)
        lead = ""
        uncounted = dispersion.objectives_not_counted  # datasheet objectives: GDD not known
        without = bool(objective or transmission.objectives_not_counted)  # the transmission is
        if transmission.unavailable_reason and any(lens.is_black_box for lens in lenses):
            transmitted += " (black box)"
        elif without and uncounted and not _leaves_out_known_glass(model, objective):
            lead = "Objective not counted:   "  # said once, ahead of both numbers
            uncounted = []
        elif without:
            transmitted += " (objective not counted)"
        if uncounted:
            gdd += " (objective not counted)"
        self._glass_text = f"{lead}Glass/coatings {transmitted}   " if has_glass else ""
        self._gdd_text = f"   GDD {gdd}" if has_glass else ""
        # As in the total, without what is left out of that
        self._show_text((transmission.polarisation or polarised[0]) if polarised else None)
        if reasons and has_glass:
            self.setToolTip("\n".join(dict.fromkeys(reasons)))
        elif not has_glass:
            self.setToolTip("")
        elif transmission.black_boxes:  # what a box passes and where that comes from (#289)
            self.setToolTip("\n".join([self.normal_tooltip, *transmission.notes]))
        else:
            self.setToolTip(self.normal_tooltip)
        if has_glass:
            for names, note in (
                (transmission.objectives_not_counted, objective_losses_note),
                (dispersion.objectives_not_counted, objective_not_counted_note),
            ):
                if names and note(names) not in self.toolTip():
                    self.setToolTip(f"{self.toolTip()}\n{note(names)}.")
        if polarised:
            warned = dict.fromkeys(each for result in polarised for each in result.warnings)
            self.setToolTip("\n".join([*warned, POLARISATION_TOOLTIP, self.toolTip()]).strip())
        if self.dialog is not None:
            self.dialog.show_results(transmission, dispersion, polarised)
        return dispersion.pieces

    def refresh_polarisation(self) -> None:
        """Bring the share alone up to date, for the window to call on every change (no ray is
        traced: under a millisecond, or about 10 where a coating's phase gives it a range)."""
        model: OpticalModel = self._model_source()
        if self.isVisible() and is_followed(model.state):
            objective = objective_to_leave_out(model.state)
            self._show_text(compute_polarisation(model.state, leave_out=objective))

    def _show_text(self, polarised: PolarisationResult | None) -> None:
        """The readout's line, with the share of the selected field's light if one is polarised."""
        share = ""
        if polarised is not None:
            share = f"Polarisation {share_words(polarised.share, polarised.share_range)} left"
        self.setText(f"{self._glass_text}{share}{self._gdd_text}".replace(" " * 6, " " * 3).strip())

    def show_dialog(self) -> None:
        """Open the window of numbers, or bring it to the front."""
        if self.dialog is None:
            self.dialog = GlassDialog(self.window())
        self.dialog.show()
        self.refresh()
        self.dialog.raise_()
        self.dialog.activateWindow()


def _leaves_out_known_glass(model: OpticalModel, left_out: frozenset[int]) -> bool:
    """True if the transmission leaves out, by choice, glass whose GDD is counted (the Cousa, or a
    lens up to the back aperture): "not counted" would then be wrong said ahead of the GDD."""
    return any(
        isinstance(element, PlacedLens) and not element.is_paraxial and not is_window(element)
        for index, element in enumerate(model.state.elements)
        if index in left_out
    )
