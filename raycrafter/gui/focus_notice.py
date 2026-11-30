"""The bar above the side view that says an edit moved a plane off a focal point (#57), and
offers to move it back (``raycrafter.core.focal_links``)."""

from __future__ import annotations

from typing import TYPE_CHECKING

from PyQt6.QtWidgets import QFrame, QHBoxLayout, QLabel, QPushButton

from raycrafter import palette
from raycrafter.core.focal_links import IMAGE, FocalLink, FocusWatch, planes_matter

if TYPE_CHECKING:
    from raycrafter.gui.main_window import MainWindow

STATUS_MESSAGE_MS = 5000


class FocusNotice(QFrame):
    """Hidden until there is something to say; then one line for each plane, with "Move back"
    and "Dismiss" buttons.

    Parameters
    ----------
    window : MainWindow
        The window whose model, side view and status bar are used.
    """

    def __init__(self, window: MainWindow) -> None:
        super().__init__()
        self.window = window
        self.watch = FocusWatch()
        self.links: list[FocalLink] = []  # those the bar is about

        self.setObjectName("focusNotice")
        self.setStyleSheet(
            f"QFrame#focusNotice {{ background: {palette.LOCK_TINT}; "
            f"border: 1px solid {palette.KEY_PLANE}; border-radius: 4px; }}"
        )
        self.label = QLabel()
        self.label.setWordWrap(True)
        self.label.setMinimumWidth(1)  # a long line wraps and never widens the window
        self.move_button = QPushButton("Move back")
        self.move_button.clicked.connect(self.move_back)
        dismiss_button = QPushButton("Dismiss")
        dismiss_button.clicked.connect(self.dismiss)

        layout = QHBoxLayout(self)
        layout.setContentsMargins(10, 4, 6, 4)
        layout.addWidget(self.label, stretch=1)
        layout.addWidget(self.move_button)
        layout.addWidget(dismiss_button)
        self.hide()

    def refresh(self, output_is_collimated: bool) -> None:
        """Look at the bench after a settled change (not during a drag); also tell the side
        view whether to point out planes that are close to a focal point."""
        state = self.window.model.state
        matter = planes_matter(state, output_is_collimated)
        self.window.side_view.set_point_out_off_focus(matter)
        # "Lock focus" decides where the image plane goes, so it is not reported then.
        include_image = matter and not self.window.lock_focus_button.isChecked()
        self._show(self.watch.update(state, include_image))

    def _show(self, links: list[FocalLink]) -> None:
        self.links = links
        lines = [
            f"{link.plane_name} was on {link.side}; it is now {link.where_text}." for link in links
        ]
        self.label.setText("\n".join(lines))
        tip = "Move each plane named here onto that focal point"
        if any(link.plane != IMAGE for link in links):
            tip += ", even in a locked gap"
        self.move_button.setToolTip(tip)
        self.setVisible(bool(links))

    def move_back(self) -> None:
        """Put every plane the bar names back on its focal point, or say why it cannot be."""
        state = self.window.model.state
        lens_z = state.first_lens_z()
        lens_to_image_mm = state.image_z - lens_z
        image_named = any(link.plane == IMAGE for link in self.links)
        # A plane that cannot get there must not keep the others from moving.
        problems = []
        try:
            self.window.model.put_back_on_focus([link.key for link in self.links])
        except ValueError:
            for link in self.links:
                try:
                    self.window.model.put_back_on_focus([link.key])
                except ValueError as error:
                    problems.append(str(error))
        # Say what else had to move to make room for an aperture.
        messages = list(problems)
        if state.first_lens_z() > lens_z + 1e-9:
            messages.append("The design was moved along to make room")
        stretched = state.image_z - state.first_lens_z() > lens_to_image_mm + 1e-9
        if stretched and not image_named:
            messages.append("The image plane was moved back to make room")
        if messages:
            self.window.statusBar().showMessage("; ".join(messages), STATUS_MESSAGE_MS)
        self.window.side_view.rebuild_element_graphics()  # an aperture may have moved
        self.window.request_update()

    def dismiss(self) -> None:
        """Close the bar; what it said is not repeated."""
        self.watch.dismiss()
        self._show([])
