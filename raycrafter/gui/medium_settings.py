"""The context bar's controls for an immersion medium (#186): the next one, or a gap's.

With the Immersion tool, the medium chosen here fills the gap the user clicks. With Move, a
filled gap that is clicked shows its medium here, and changing it changes that gap (and the
gaps joined to it across open apertures, ``media.joined_gaps``). Air is not offered: a gap is
emptied as other things are removed, by selecting it and pressing Delete (Rob's choice, as
choosing Air made the selected medium vanish with no way back from the drop-down).
"""

from __future__ import annotations

from PyQt6.QtCore import pyqtSignal
from PyQt6.QtWidgets import QHBoxLayout, QLabel, QWidget

from raycrafter.core.materials import AIR, IMMERSION_MEDIA, WATER
from raycrafter.gui.material_choice import MaterialChoice

DEFAULT_MEDIUM = WATER  # what the Immersion tool fills with until another is chosen
FILLING_MEDIA = tuple(medium for medium in IMMERSION_MEDIA if medium.name != AIR)


class MediumSettings(QWidget):
    """The medium of the next gap to fill, or of the selected one.

    Signals
    -------
    medium_changed(str)
        The user chose a medium, or changed a custom one: its name.
    """

    medium_changed = pyqtSignal(str)

    def __init__(self) -> None:
        super().__init__()
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)
        self.label = QLabel("Medium")
        layout.addWidget(self.label)
        self.material_choice = MaterialChoice(
            FILLING_MEDIA,
            "What fills the gap: water, an immersion oil, glycerol or a custom medium. "
            "To empty a gap, select it and press Delete.",
        )
        self.material_choice.material_changed.connect(self.medium_changed.emit)
        layout.addWidget(self.material_choice)
        self.show_medium(DEFAULT_MEDIUM)

    def medium(self) -> str:
        """The medium shown."""
        return self.material_choice.material()

    def show_medium(self, medium: str, for_gap: bool = False) -> None:
        """Show a medium without emitting ``medium_changed``: the next one to fill a gap
        with, or (``for_gap``) the selected gap's."""
        self.label.setText("Gap medium" if for_gap else "Fill with")
        self.material_choice.show_material(medium)
