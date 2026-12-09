"""Tells the user a newer RayCrafter has been released, and updates it on request (#329).

``UpdateChecker`` asks PyPI (``raycrafter.updates``) at start-up, at most once a day, in a
background thread so that the window never waits for the network. When there is a newer release
it shows ``UpdateNotice`` in the status bar: a link to the release notes on GitHub and an
"Update and restart" button. Help has "Check for updates now" and a switch for the start-up check.
"""

from __future__ import annotations

import threading
from collections.abc import Callable
from datetime import datetime, timedelta

from PyQt6.QtCore import QObject, QSettings, pyqtSignal
from PyQt6.QtWidgets import (
    QApplication,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMenu,
    QPushButton,
)

import raycrafter
from raycrafter import palette, updates

CHECK_INTERVAL = timedelta(days=1)
STATUS_MESSAGE_MS = 5000
ORGANISATION = "RayCrafter"  # QSettings names, so the settings have one stable place

# QSettings keys
ENABLED_KEY = "updates/check_at_startup"
LAST_CHECK_KEY = "updates/last_check"  # ISO date and time of the last answer from PyPI
LATEST_SEEN_KEY = "updates/latest_seen"  # the version that answer named


def close_and_run(window: QMainWindow, command: list[str] | None, task: str) -> bool:
    """Close ``window`` (which asks about unsaved changes), then hand over to the script that
    runs ``command`` and reopens RayCrafter. If the user cancels the close, nothing happens.

    Returns True if RayCrafter is on its way out.
    """
    if command is None:
        return False
    window.close()
    if window.isVisible():
        return False  # the user chose Cancel when asked about unsaved changes
    updates.run_and_restart(command, task)
    QApplication.quit()
    return True


class UpdateNotice(QFrame):
    """A line in the status bar: the new version, a release-notes link, "Update and restart" and
    "Dismiss". Hidden until ``show_release`` is called.

    Where the update cannot be run from here (``uvx``, or ``uv`` not on the PATH) there is no
    button, and the line gives the command to type instead.
    """

    update_requested = pyqtSignal()

    def __init__(self, parent: QFrame | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("updateNotice")
        self.setStyleSheet(
            f"QFrame#updateNotice {{ background: {palette.LOCK_TINT}; "
            f"border: 1px solid {palette.KEY_PLANE}; border-radius: 4px; }}"
        )
        self.label = QLabel()
        self.label.setOpenExternalLinks(True)  # the release notes open in the web browser
        self.update_button = QPushButton("Update and restart")
        self.update_button.clicked.connect(self.update_requested)
        dismiss_button = QPushButton("Dismiss")
        dismiss_button.clicked.connect(self.hide)

        layout = QHBoxLayout(self)
        layout.setContentsMargins(10, 2, 6, 2)
        layout.addWidget(self.label)
        layout.addWidget(self.update_button)
        layout.addWidget(dismiss_button)
        self.hide()

    def show_release(
        self, version: str, installed: str, kind: updates.InstallKind, can_update: bool
    ) -> None:
        """Announce ``version``; offer the button if ``can_update``, else the command to type."""
        notes = updates.release_notes_url(version)
        text = (
            f"RayCrafter {version} is available (you have {updates.short_version(installed)}). "
            f'<a href="{notes}">Release notes</a>'
        )
        if not can_update:
            text += (
                f". To update, close RayCrafter and run: <b>{updates.manual_update_text(kind)}</b>"
            )
        self.label.setText(text)
        self.update_button.setVisible(can_update)
        self.show()


class _Fetcher(QObject):
    """Asks PyPI for the newest release in a thread; ``fetched`` carries the version (or None)."""

    fetched = pyqtSignal(object)

    def start(self, fetch: Callable[[], str | None]) -> None:
        """Run ``fetch`` in a daemon thread, so that a slow network never holds up quitting."""
        threading.Thread(target=lambda: self.fetched.emit(fetch()), daemon=True).start()


class UpdateChecker(QObject):
    """The start-up check, the status-bar notice and the Help menu entries.

    Parameters
    ----------
    window : QMainWindow
        The main window; the notice goes in its status bar and the entries in its Help menu.
    settings : QSettings, optional
        Where the choices and the time of the last check are kept; the user's by default.
    fetch : callable, optional
        Returns the newest release as a string, or None; ``updates.latest_release`` by default.
    installed : str, optional
        The running version; ``raycrafter.__version__`` by default.
    kind : updates.InstallKind, optional
        How this copy was installed; worked out by default.
    """

    def __init__(
        self,
        window: QMainWindow,
        settings: QSettings | None = None,
        fetch: Callable[[], str | None] = updates.latest_release,
        installed: str | None = None,
        kind: updates.InstallKind | None = None,
    ) -> None:
        super().__init__(window)
        self.window = window
        self.settings = settings or QSettings(ORGANISATION, ORGANISATION)
        self.fetch = fetch
        self.installed = raycrafter.__version__ if installed is None else installed
        self.kind = updates.detect_install() if kind is None else kind
        self.can_update = updates.upgrade_command(self.kind) is not None
        self.manual_check = False  # the last check was asked for, so say how it came out
        self.fetcher = _Fetcher(self)
        self.fetcher.fetched.connect(self._on_fetched)
        self.notice = UpdateNotice()
        self.notice.update_requested.connect(self.update_and_restart)
        window.statusBar().addPermanentWidget(self.notice)

    @property
    def enabled(self) -> bool:
        """Whether the check at start-up is switched on (it is, until the user turns it off)."""
        return self.settings.value(ENABLED_KEY, True, type=bool)

    def add_menu_entries(self, help_menu: QMenu) -> None:
        """Add "Check for updates now" and the start-up switch to Help."""
        help_menu.addSeparator()
        help_menu.addAction("Check for updates now", self.check_now)
        switch = help_menu.addAction("Check for updates at start-up")
        switch.setCheckable(True)
        switch.setChecked(self.enabled)
        switch.toggled.connect(lambda on: self.settings.setValue(ENABLED_KEY, on))

    def start(self) -> None:
        """At start-up: show a release already known to be newer, and ask PyPI if a day has
        passed since it was last asked. Does nothing if the user has switched this off."""
        if not self.enabled:
            return
        self._announce_if_newer(self.settings.value(LATEST_SEEN_KEY, "", type=str))
        if datetime.now() - self._last_check() >= CHECK_INTERVAL:
            self.fetcher.start(self.fetch)

    def check_now(self) -> None:
        """Help > Check for updates now: ask PyPI and say what it answered."""
        self.manual_check = True
        self.window.statusBar().showMessage("Checking for updates...", STATUS_MESSAGE_MS)
        self.fetcher.start(self.fetch)

    def update_and_restart(self) -> None:
        """The notice's button: update RayCrafter and reopen it (see ``close_and_run``)."""
        close_and_run(self.window, updates.upgrade_command(self.kind), "Updating RayCrafter")

    def _last_check(self) -> datetime:
        text = self.settings.value(LAST_CHECK_KEY, "", type=str)
        try:
            return datetime.fromisoformat(text)
        except ValueError:
            return datetime.min

    def _on_fetched(self, latest: str | None) -> None:
        manual, self.manual_check = self.manual_check, False
        status_bar = self.window.statusBar()
        if latest is None:
            if manual:
                status_bar.showMessage(
                    "Could not reach PyPI to check for updates", STATUS_MESSAGE_MS
                )
            return
        self.settings.setValue(LAST_CHECK_KEY, datetime.now().isoformat())
        self.settings.setValue(LATEST_SEEN_KEY, latest)
        if not self._announce_if_newer(latest) and manual:
            status_bar.showMessage(
                f"RayCrafter {self.installed} is the latest release", STATUS_MESSAGE_MS
            )

    def _announce_if_newer(self, latest: str) -> bool:
        """Show the notice if ``latest`` is newer than the running version; say whether it is."""
        if not updates.is_newer(latest, self.installed):
            return False
        self.notice.show_release(latest, self.installed, self.kind, self.can_update)
        return True
