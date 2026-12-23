"""Import ZMX: the small box that asks which configuration of a Zemax file to import (#524).

A file with several configurations (a zoom lens's positions, a camera lens focused at two
distances) holds several systems, and a RayCrafter design is one. File > Import ZMX asks which
one to import, the file's active one chosen to start with. A file whose configurations are a
scan is not asked about: its scan is imported whole (``zmx_configurations``).
"""

from __future__ import annotations

from PyQt6.QtWidgets import QDialog, QDialogButtonBox, QLabel, QVBoxLayout, QWidget

from raycrafter.core.zmx_configurations import ZmxConfigurations
from raycrafter.gui.current_first_combo import CurrentFirstComboBox


class ConfigurationDialog(QDialog):
    """Asks which of a file's configurations to import.

    Parameters
    ----------
    configurations : ZmxConfigurations
        The file's configurations.
    file_name : str
        The file's name, to show.
    parent : QWidget, optional
        The window it belongs to.
    """

    def __init__(
        self, configurations: ZmxConfigurations, file_name: str, parent: QWidget | None = None
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Import ZMX")
        label = QLabel(f"{file_name} has {configurations.count} configurations. Import which one?")
        label.setWordWrap(True)

        self.choice = CurrentFirstComboBox()
        self.choice.setToolTip("Configuration to import")
        for number in range(1, configurations.count + 1):
            text = f"Configuration {number}"
            if number == configurations.active:
                text += " (as saved)"
            self.choice.addItem(text, number)
        self.choice.setCurrentIndex(configurations.active - 1)

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)

        layout = QVBoxLayout(self)
        layout.addWidget(label)
        layout.addWidget(self.choice)
        layout.addWidget(buttons)

    def configuration(self) -> int:
        """The configuration chosen (from 1)."""
        return int(self.choice.currentData())


def ask_configuration(
    configurations: ZmxConfigurations, file_name: str, parent: QWidget | None = None
) -> int | None:
    """The configuration the user chooses to import (from 1), or None if they cancel."""
    dialog = ConfigurationDialog(configurations, file_name, parent)
    if dialog.exec() != QDialog.DialogCode.Accepted:
        return None
    return dialog.configuration()
