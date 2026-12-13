"""The status bar's line naming the design's tissue phantom (2p_tissue_phantom #16): read only,
shown only while the design has one (``core.phantom_settings``); the phantom and its emitter in
full, and what to watch for, in its tooltip. The window has no controls for the phantom: scripts
and agents set it."""

from __future__ import annotations

from PyQt6.QtWidgets import QLabel, QWidget

from raycrafter.core.model import OpticalModel
from raycrafter.core.phantom_settings import phantom_summary


class PhantomReadout(QLabel):
    """ "Tissue phantom: Zinter 2011 l_s 100", left of the light delivered. Text only (no trace),
    so it is cheap; the window refreshes it once changes settle."""

    def __init__(self, model_source, parent: QWidget | None = None) -> None:
        """``model_source`` returns the window's model when asked."""
        super().__init__(parent)
        self.setObjectName("phantomReadout")
        self._model_source = model_source
        self.hide()

    def refresh(self) -> None:
        """Show the design's phantom, or hide if it has none."""
        model: OpticalModel = self._model_source()
        text = phantom_summary(model.state)
        self.setText(text)
        phantom = model.state.tissue_phantom
        name = "" if phantom is None else phantom.name
        self.setToolTip(name)  # a brief label; the values are in the Field panel's phantom tab
        self.setVisible(bool(text))
