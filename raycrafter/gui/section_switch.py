"""The side view's switch between the y-z section and the x-z section (#449).

A small pill that names the section shown, "y/z" or "x/z" (Rob 261222: it replaced the axis
glyph); clicking it shows the other. x/z turns the bench to be seen from above: what is drawn
then is ``core.section_view``'s, the elements cut by the x-z plane and a fan of rays along x.

A design opened that scans only in x is first shown in x/z (``SectionSwitch.show_opened``).

The straight side view shows either section of any design. The folded one draws a section only if
every fold stays in its plane (``section_view.folded_refusal``): while folded, the pill is greyed,
with the reason as its tooltip, if the other section cannot be drawn; and if only the other one
can, that one is shown, until the bench is drawn straight again. Where the pill sits (with the
fold button, over the side view and the folded view) is ``gui.view_buttons``'s.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from PyQt6.QtCore import QObject, pyqtSignal
from PyQt6.QtWidgets import QPushButton

from raycrafter.core.scan_view import opening_section
from raycrafter.core.section_view import X_SECTION, Y_SECTION, folded_refusal, other_section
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
        # The section to go back to once straight, if folding changed it; else None
        self.straight_section: str | None = None
        self.turned_for_design = False  # shown from above by ``show_opened``, not the user
        self.button = QPushButton(view.viewport())
        self.button.setObjectName("viewPill")
        self.button.setFixedWidth(PILL_WIDTH_PX)  # "y/z" and "x/z" alike: it never resizes
        self.button.clicked.connect(self.toggle)
        self._label()

    def toggle(self) -> None:
        """Show the other section."""
        self.straight_section = None  # the user's own choice stays
        self.turned_for_design = False
        self.set_section(other_section(self.section))

    def set_section(self, section: str, quietly: bool = False) -> None:
        """Show ``section`` (Y_SECTION or X_SECTION); if that is a change, ``changed`` asks for
        a redraw, unless ``quietly`` (the caller is redrawing already)."""
        if section == self.section:
            return
        self.section = section
        self._label()
        if not quietly:
            self.changed.emit()

    def show_opened(self, state: OpticalState) -> None:
        """For a design just opened: seen from above if all it scans is in x
        (``scan_view.opening_section``), as from the side its scan would not show. A section
        turned to here is turned back for the next design; one the user chose stays. Quiet, as
        a redraw follows. Nothing else turns the view: not an edit, an undo or a scanner placed."""
        wanted = opening_section(state)
        self.straight_section = None  # that was for the design before
        if wanted == X_SECTION and self.section != X_SECTION:
            self.set_section(X_SECTION, quietly=True)
            self.turned_for_design = True
        elif wanted != X_SECTION and self.turned_for_design:
            self.set_section(Y_SECTION, quietly=True)
            self.turned_for_design = False

    def refresh(self, state: OpticalState, folded: bool) -> bool:
        """Before each redraw, and when the bench is drawn straight again: show a section that
        can be drawn (quietly, as a redraw follows), and grey the pill if the other cannot be.

        Parameters
        ----------
        state : OpticalState
            The design.
        folded : bool
            Whether the folded side view is shown.

        Returns
        -------
        bool
            True if the section shown has changed.
        """
        before = self.section
        refusal = ""
        if folded:
            other = other_section(self.section)
            refusal = folded_refusal(state, other)
            if not refusal and folded_refusal(state, self.section):
                if self.straight_section is None:
                    self.straight_section = self.section
                self.set_section(other, quietly=True)
                refusal = folded_refusal(state, before)
        elif self.straight_section is not None:
            self.set_section(self.straight_section, quietly=True)
            self.straight_section = None
        self.button.setEnabled(not refusal)
        self._label()
        if refusal:
            self.button.setToolTip(refusal)
        return self.section != before

    def _label(self) -> None:
        showing_x = self.section == X_SECTION
        self.button.setText("x/z" if showing_x else "y/z")
        self.button.setToolTip(BACK_TIP if showing_x else SWITCH_TIP)
