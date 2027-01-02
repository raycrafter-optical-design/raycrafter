"""The part of the live report that takes long to work out, and comes after the rest (#649).

It is the card of simulated two-photon images (``two_photon_images_report``): some 15 seconds, in a
report that is built anew after every edit in about one. ``LatePanel`` works it out on a thread of its
own, which hands it to a process of its own (``report_process.ReportProcess.panel``), one at a time.

Each design has a *key*, which is the same for designs whose panel is the same. The report comes with
room for the panel, marked with its key, and the page asks for the panel by it
(``assets/late_panel.js``, through ``live_server``). That starts the work: nothing is worked out that no
page shows. When the design changes to one of another key, the work is stopped; the panels worked
out last are kept, so that after an edit that does not matter to it, or is undone, it is there at once.

It has no Qt code.
"""

from __future__ import annotations

import html
import re
import threading
from collections.abc import Callable

from raycrafter.report.two_photon_images_report import PENDING_ENDS, pending_html

KEPT = 4  # panels, of at most 2 MB each
_KEY = re.compile(r'<div class="late-panel" data-key="([0-9a-f]+)">')


def waiting_key(report: str) -> str:
    """The key of the panel a report leaves room for, or "" if it leaves none."""
    found = _KEY.search(report)
    return found.group(1) if found else ""


def filled_in(report: str, key: str, panel: str) -> str:
    """A report with its panel in the room left for it."""
    before, opening, rest = report.partition(
        pending_html(key).removesuffix(f"</div>{PENDING_ENDS}")
    )
    if not opening:
        return report
    return f"{before}<div>{panel}</div>{rest.partition(PENDING_ENDS)[2]}"


class LatePanel:
    """Works out the latest design's panel once asked for. Any thread may call its methods.

    Parameters
    ----------
    build : callable
        ``build(state_data)`` returns the panel (HTML) of a design given as ``state_to_dict`` data.
        It is called on this object's thread, one call at a time.
    cancel : callable
        Makes a ``build`` under way end soon, with any exception. It is called on another thread.
    """

    def __init__(self, build: Callable[[dict], str], cancel: Callable[[], None]) -> None:
        self._build = build
        self._cancel = cancel
        self._changed = threading.Condition()  # guards everything below
        self._key = ""  # of the latest design; "": it has no panel
        self._design: dict = {}
        self._asked_for = False  # the latest design's
        self._running_key = ""
        self._done: dict[str, str] = {}  # by key, the newest last
        self._failed: dict[str, str] = {}  # likewise; worked out anew when asked for again
        self._cancelled = False  # the work under way
        self._stopping = False
        self._thread = threading.Thread(target=self._build_when_asked, daemon=True)
        self._thread.start()

    def set_design(self, key: str, design: dict) -> None:
        """Say what the design now is. Work on one of another key is stopped."""
        with self._changed:
            if key == self._key:
                return
            self._key, self._design, self._asked_for = key, design, False
            # While the lock is held the thread cannot go from that work to the next, so it is not
            # the next that is stopped
            if self._running_key and self._running_key != key:
                self._cancelled = True
                self._cancel()
            self._changed.notify_all()

    def finished(self, key: str) -> str | None:
        """The panel with this key, if it is worked out."""
        with self._changed:
            return self._done.get(key)

    def ask_for(self, key: str, timeout_s: float) -> str | None:
        """The panel with this key, waiting up to ``timeout_s`` for it; None if it is not ready then.

        Raises
        ------
        KeyError
            If the design has changed, so that this panel is not worked out any more.
        """
        with self._changed:
            if key == self._key and key not in self._done:
                self._failed.clear()
                self._asked_for = True
                self._changed.notify_all()
            self._changed.wait_for(
                lambda: (
                    key in self._done or key in self._failed or key != self._key or self._stopping
                ),
                timeout_s,
            )
            if key in self._failed:
                return self._failed[key]
            if key not in self._done and key != self._key:
                raise KeyError(key)
            return self._done.get(key)

    def stop(self) -> None:
        """Work nothing more out, and release anyone waiting."""
        with self._changed:
            self._stopping = True
            if self._running_key:
                self._cancel()
            self._changed.notify_all()

    def _is_wanted(self) -> bool:
        return self._asked_for and bool(self._key) and self._key not in self._done

    def _build_when_asked(self) -> None:
        """The thread: wait until the latest design's panel is asked for, work it out, keep it."""
        while True:
            with self._changed:
                self._changed.wait_for(lambda: self._stopping or self._is_wanted())
                if self._stopping:
                    return
                key, design = self._key, self._design
                self._running_key, self._cancelled = key, False
            try:
                panel = self._build(design)
            except Exception as error:  # shown in the panel, unless it was stopped
                text = html.escape(f"Could not work it out: {error}")
                panel = f'<p class="late-wait">{text}</p>'
                failed = True
            else:
                failed = False
            with self._changed:
                self._running_key = ""
                if failed:
                    # Not kept: the process may have run out of memory, and do it the next time
                    if not self._cancelled and key == self._key:
                        self._failed, self._asked_for = {key: panel}, False
                        self._changed.notify_all()
                    continue
                self._done.pop(key, None)
                self._done[key] = panel
                while len(self._done) > KEPT:
                    del self._done[next(iter(self._done))]
                self._changed.notify_all()
