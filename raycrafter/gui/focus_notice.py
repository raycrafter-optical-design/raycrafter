"""The bars above the side view about planes and focal points (``raycrafter.core.focal_links``):
``FocusNotice`` says an edit moved a plane off a focal point (#57) and offers to move it back;
``SourceFocusOffer`` says why autofocus refused when the source plane, or the scanner in front
of the lenses, is off the first lens's front focal point (for a scanner, a black-box scan lens's
scan plane), and offers to put it there (#279)."""

from __future__ import annotations

from typing import TYPE_CHECKING

from PyQt6.QtWidgets import QFrame, QHBoxLayout, QLabel, QPushButton

from raycrafter import palette
from raycrafter.core.focal_links import (
    APERTURE,
    IMAGE,
    SCANNER,
    SOURCE,
    FocalLink,
    FocusWatch,
    planes_matter,
    put_source_on_focus_text,
    source_link,
)

if TYPE_CHECKING:
    from raycrafter.gui.main_window import MainWindow

STATUS_MESSAGE_MS = 5000


def _style_as_bar(bar: QFrame, name: str) -> None:
    """Give a bar the notice look: the lock tint with a key plane coloured border."""
    bar.setObjectName(name)
    bar.setStyleSheet(
        f"QFrame#{name} {{ background: {palette.LOCK_TINT}; "
        f"border: 1px solid {palette.KEY_PLANE}; border-radius: 4px; }}"
    )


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

        _style_as_bar(self, "focusNotice")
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
            f"{link.plane_name} was on {self.watch.was_on(link)}; it is now {link.where_text}."
            for link in links
        ]
        self.label.setText("\n".join(lines))
        tip = "Move each plane named here onto that focal point"
        if any(link.is_scan_plane for link in links):
            tip = "Move each plane named here back into place"
        if any(link.plane in (SOURCE, APERTURE) for link in links):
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


class SourceFocusOffer(QFrame):
    """Hidden until autofocus refuses because the source plane, or the scanner in front of the
    lenses, is off the front focal point of the first lens; then the reason and a button that
    puts it there, and "Dismiss".

    It stays while that is still so, and goes when the plane is on the focal point (or the
    focal point is gone), or on Dismiss.

    Parameters
    ----------
    window : MainWindow
        The window whose model, side view and status bar are used.
    """

    def __init__(self, window: MainWindow) -> None:
        super().__init__()
        self.window = window
        _style_as_bar(self, "sourceFocusOffer")
        self.label = QLabel()
        self.label.setWordWrap(True)
        self.label.setMinimumWidth(1)  # a long line wraps and never widens the window
        self.put_button = QPushButton()
        self.put_button.clicked.connect(self.put_on_focus)
        self.dismiss_button = QPushButton("Dismiss")
        self.dismiss_button.clicked.connect(self.hide)

        layout = QHBoxLayout(self)
        layout.setContentsMargins(10, 4, 6, 4)
        layout.addWidget(self.label, stretch=1)
        layout.addWidget(self.put_button)
        layout.addWidget(self.dismiss_button)
        self.hide()

    def offer(self, reason: str) -> bool:
        """Show the bar with ``reason`` if the plane can be put on the focal point; returns
        whether it is shown."""
        text = put_source_on_focus_text(self.window.model.state)
        if text is None:
            return False
        self.label.setText(reason)
        self.put_button.setText(text)
        link = source_link(self.window.model.state)
        assert link is not None  # there is a text for the button
        if link.plane == SCANNER:
            moved = "the scanner"
        elif self.window.model.state.tissue_phantom is not None:
            moved = "the emitter, with its tissue,"
        else:
            moved = "the source plane"
        self.put_button.setToolTip(f"Move {moved} to {link.target_name}")
        self.show()
        return True

    def refresh(self) -> None:
        """After a settled change: close the bar if its offer no longer applies."""
        if self.isVisible() and put_source_on_focus_text(self.window.model.state) is None:
            self.hide()

    def put_on_focus(self) -> None:
        """Put the source plane or scanner on the focal point, or say in the status bar why it
        cannot go."""
        try:
            self.window.model.put_source_on_focus()
        except ValueError as error:
            self.window.statusBar().showMessage(str(error), STATUS_MESSAGE_MS)
            return
        self.hide()
        self.window.side_view.rebuild_element_graphics()  # a scanner may have passed a mirror
        self.window.request_update()
