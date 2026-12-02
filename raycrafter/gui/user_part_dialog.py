"""The questions asked when one lens is saved as a user part: its name, vendor and number."""

from __future__ import annotations

from PyQt6.QtWidgets import QDialog, QDialogButtonBox, QFormLayout, QLineEdit, QWidget

from raycrafter.core.state import PlacedLens

BOX_MIN_WIDTH_PX = 260


class UserPartDialog(QDialog):
    """Asks what to call a lens saved as a user part, and who makes it.

    Parameters
    ----------
    parent : QWidget or None
        The window the dialog belongs to.
    lens : PlacedLens
        The lens being saved; its part number and vendor fill the boxes to start with.
    """

    def __init__(self, parent: QWidget | None, lens: PlacedLens) -> None:
        super().__init__(parent)
        self.setWindowTitle("Save as user part")
        self.name_box = QLineEdit(lens.part_number)
        self.name_box.setMinimumWidth(BOX_MIN_WIDTH_PX)
        self.vendor_box = QLineEdit(lens.vendor or "")
        self.vendor_box.setPlaceholderText("Who makes it (optional)")
        self.part_number_box = QLineEdit(lens.part_number)

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout = QFormLayout(self)
        layout.addRow("Name", self.name_box)
        layout.addRow("Vendor", self.vendor_box)
        layout.addRow("Part number", self.part_number_box)
        layout.addRow(buttons)

    def answers(self) -> tuple[str, str, str]:
        """The name, vendor and part number as they stand in the boxes."""
        return self.name_box.text(), self.vendor_box.text(), self.part_number_box.text()

    @classmethod
    def ask(cls, parent: QWidget | None, lens: PlacedLens) -> tuple[str, str, str] | None:
        """Show the dialog; the (name, vendor, part number) entered, or None if cancelled."""
        dialog = cls(parent, lens)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return None
        return dialog.answers()
