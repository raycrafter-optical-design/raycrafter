"""The side view's switch between the y-z section and the x-z section (#449).

A small pill that names the section shown, "y/z" or "x/z" (Rob 261222: it replaced the axis
glyph); clicking it shows the other. x/z turns the bench to be seen from above: what is drawn
then is ``core.section_view``'s, the elements cut by the x-z plane and a fan of rays along x.
The pill is greyed, with the reason as its tooltip, for a design the x-z section is not drawn
for (``section_view.x_section_refusal``), and the view goes back to y-z then. Where the pill
sits (with the fold button, over the side view and the folded view) is ``gui.view_buttons``'s.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from PyQt6.QtCore import QObject, pyqtSignal
from PyQt6.QtWidgets import QPushButton

from raycrafter.core.section_view import X_SECTION, Y_SECTION, x_section_refusal
from raycrafter.core.state import OpticalState

if TYPE_CHECKING:
    from raycrafter.gui.side_view import SideView

SWITCH_TIP = "Switch to x/z"  # a brief label (CLAUDE.md "Tooltips")
BACK_TIP = "Switch to y/z"
PILL_WIDTH_PX = 38


class SectionSwitch(QObject):
    """The pill and which section the side view shows.

    Parameters
    ----------
    view : SideView
        The side view: the pill is a child of its viewport until ``ViewButtons`` takes it.
    """

    changed = pyqtSignal()  # the section shown has changed: redraw

    def __init__(self, view: SideView) -> None:
        super().__init__(view)
        self.view = view
        self.section = Y_SECTION
        self.button = QPushButton(view.viewport())
        self.button.setObjectName("viewPill")
        self.button.setFixedWidth(PILL_WIDTH_PX)  # "y/z" and "x/z" alike: it never resizes
        self.button.clicked.connect(self.toggle)
        self._label()

    def toggle(self) -> None:
        """Show the other section."""
        self.set_section(X_SECTION if self.section == Y_SECTION else Y_SECTION)

    def set_section(self, section: str, quietly: bool = False) -> None:
        """Show ``section`` (Y_SECTION or X_SECTION); if that is a change, ``changed`` asks for
        a redraw, unless ``quietly`` (the caller is redrawing already)."""
        if section == self.section:
            return
        self.section = section
        self._label()
        if not quietly:
            self.changed.emit()

    def refresh(self, state: OpticalState) -> None:
        """Before each redraw: grey the pill out for a design whose x-z section is not drawn,
        and go back to y-z (quietly, as the redraw follows)."""
        refusal = x_section_refusal(state)
        self.button.setEnabled(not refusal)
        if refusal:
            self.set_section(Y_SECTION, quietly=True)
            self.button.setToolTip(refusal)
        else:
            self._label()

    def _label(self) -> None:
        showing_x = self.section == X_SECTION
        self.button.setText("x/z" if showing_x else "y/z")
        self.button.setToolTip(BACK_TIP if showing_x else SWITCH_TIP)
