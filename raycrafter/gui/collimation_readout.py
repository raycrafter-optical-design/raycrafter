"""The status bar's readout of a collimated output (``raycrafter.core.collimation``)."""

from __future__ import annotations

from PyQt6.QtWidgets import QLabel

from raycrafter.core.model import OpticalModel
from raycrafter.core.plot_geometry import collimation_text

READOUT_TOOLTIP = (
    "The light leaving the last lens, for the selected field: RMS divergence (and the "
    "diffraction angle of a beam that wide), diameter (and output over input), and angular "
    "magnification. Shown when the output is collimated; spots and other image-plane plots "
    "then say little."
)


class CollimationReadout(QLabel):
    """Shows the collimation readouts while the output is collimated, and nothing otherwise.

    ``refresh`` traces the design again, so the main window calls it only once changes have
    settled.
    """

    def __init__(self) -> None:
        super().__init__()
        self.setToolTip(READOUT_TOOLTIP)
        self.hide()

    def refresh(self, model: OpticalModel) -> None:
        """Measure the model's output and show it if it is collimated."""
        result = model.compute_collimation()
        if result.is_collimated:
            self.setText(f"Output {collimation_text(result)} · image-plane plots say little")
        self.setVisible(result.is_collimated)
