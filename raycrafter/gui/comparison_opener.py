"""Build the page that compares designs, and open it in the web browser (#81, #593).

``ComparisonOpener`` is used by the design bar (the designs kept with the project) and by the
search window (designs that a search found). The page is built in a separate process, as the
report is, from a thread that waits for it, so the window carries on meanwhile. It is served from
this computer (``raycrafter.report.page_server``), so the opener knows when the browser has shown
it. ``stage`` says how far it is, or why it failed.
"""

from __future__ import annotations

import contextlib
import threading
import webbrowser

from PyQt6.QtCore import QObject, QTimer, pyqtSignal

from raycrafter.core.collection_scene import CollectionScene
from raycrafter.core.image_scene import ImageScene
from raycrafter.report.comparison import ComparedDesign, comparison_request
from raycrafter.report.comparison_metrics import is_detector_design
from raycrafter.report.page_server import PageServer
from raycrafter.report.report_process import ReportProcess

SHOW_TIMEOUT_MS = 30000  # give up waiting for the browser to show the comparison after this
BUILD_FAILED = "error: "  # starts what the building thread sends back when it failed
BUILDING_TEXT, OPENING_TEXT = "Building\u2026", "Opening\u2026"  # on the button meanwhile
SLOW_TEXT = ": this takes about a minute"  # behind "Building ...", for detector designs
SHOWN = "Comparison shown in your web browser"


class ComparisonOpener(QObject):
    """Opens comparisons, one at a time.

    Signals
    -------
    stage(str, object)
        A message for the user, and what the Compare button says meanwhile; None once it is over.
    """

    stage = pyqtSignal(str, object)
    _finished = pyqtSignal(str)  # from the building thread: the page, or "error: ..."
    _fetched = pyqtSignal()
    _shown = pyqtSignal()

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self.running = False
        self.page_server: PageServer | None = None
        self.give_up_timer = QTimer(self)  # if the browser never shows the page
        self.give_up_timer.setSingleShot(True)
        self.give_up_timer.timeout.connect(self.not_shown)
        self._finished.connect(self._on_finished)
        self._fetched.connect(self._on_fetched)
        self._shown.connect(self._on_shown)

    def open(
        self,
        designs: list[ComparedDesign],
        searched_for: str = "",
        scene: CollectionScene | ImageScene | None = None,
    ) -> None:
        """Build the page of these designs, a column each, then open it in the web browser.
        ``searched_for`` is the name of the search that found them, if one did, and ``scene`` what a
        search for a phantom's collection path was asked for."""
        request = comparison_request(designs, searched_for, scene)
        words = f"Building the comparison page of {len(designs)} designs"
        # The light each delivers is traced again, which is slow (65 to 80 s for four)
        slow = any(is_detector_design(each.state) for each in designs)
        self._tell(words + (SLOW_TEXT if slow else "\u2026"), BUILDING_TEXT)

        def build() -> None:
            builder = ReportProcess()
            try:
                outcome = builder(request)
            except (OSError, RuntimeError) as error:
                outcome = f"{BUILD_FAILED}{error}"
            finally:
                builder.close()
            with contextlib.suppress(RuntimeError):  # the window may be gone by now
                self._finished.emit(outcome)

        threading.Thread(target=build, daemon=True).start()

    def stop(self) -> None:
        """Stop serving the last comparison (when its window closes for good)."""
        self.give_up_timer.stop()
        if self.page_server is not None:
            self.page_server.stop()
            self.page_server = None

    def not_shown(self) -> None:
        """The browser has taken too long: say where the page is."""
        if self.running:
            address = self.page_server.url if self.page_server is not None else ""
            self._tell(f"The browser has not shown the comparison yet; it is at {address}", None)

    def _tell(self, message: str, button_text: str | None) -> None:
        self.running = button_text is not None
        self.stage.emit(message, button_text)

    def _on_finished(self, outcome: str) -> None:
        """The page is built (or failed): serve it and open it in the browser."""
        if outcome.startswith(BUILD_FAILED):
            self._tell(f"The comparison failed: {outcome.removeprefix(BUILD_FAILED)}", None)
            return
        if self.page_server is not None:
            self.page_server.stop()  # the last comparison's page stays open, as it was
        self.page_server = PageServer(outcome, self._fetched.emit, self._shown.emit)
        try:
            self.page_server.start()
        except OSError as error:
            self._tell(f"The comparison could not be served: {error}", None)
            return
        self._tell("Sending the comparison to your web browser\u2026", OPENING_TEXT)
        webbrowser.open(self.page_server.url)
        self.give_up_timer.start(SHOW_TIMEOUT_MS)

    def _on_fetched(self) -> None:
        if self.running:
            self._tell("Your web browser is drawing the comparison\u2026", OPENING_TEXT)

    def _on_shown(self) -> None:
        self.give_up_timer.stop()
        self._tell(SHOWN, None)
