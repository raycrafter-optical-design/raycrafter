"""The question asked before File > Export > Export STEP: which rays to put in the file."""

from __future__ import annotations

from PyQt6.QtWidgets import QDialog, QDialogButtonBox, QFormLayout, QWidget

from raycrafter.core.step_export import rays_per_field
from raycrafter.gui.current_first_combo import CurrentFirstComboBox

RAY_RING_CHOICES = [0, 1, 2, 3]  # more rays are possible from a script, but crowd a CAD view


class StepExportDialog(QDialog):
    """Asks how many rays to export for each field.

    Parameters
    ----------
    parent : QWidget or None
        The window the dialog belongs to.
    ray_rings : int
        The choice to start with (``step_export.export_step``'s ``ray_rings``).
    """

    def __init__(self, parent: QWidget | None, ray_rings: int) -> None:
        super().__init__(parent)
        self.setWindowTitle("Export STEP")
        self.rays = CurrentFirstComboBox()
        for rings in RAY_RING_CHOICES:
            label = f"{rays_per_field(rings)} for each field" if rings else "None"
            self.rays.addItem(label, rings)
        self.rays.setCurrentIndex(max(self.rays.findData(ray_rings), 0))

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout = QFormLayout(self)
        layout.addRow("Rays", self.rays)
        layout.addRow(buttons)

    @classmethod
    def ask(cls, parent: QWidget, ray_rings: int) -> int | None:
        """Show the dialog; the chosen number of ray rings, or None if cancelled."""
        dialog = cls(parent, ray_rings)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return None
        return dialog.rays.currentData()
