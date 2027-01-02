"""One page served to the browsers of this computer, which tells RayCrafter when it is shown.

A page opened from a file cannot say whether the browser has shown it. Served from
``PageServer`` instead, at an address with a random token (so that other web pages cannot
read it), it can: the server sees the browser fetch it, and a small script in the page asks
for ``shown`` once the browser has drawn it. The comparison of named designs uses it, so that
the window can say when the page is up (``raycrafter.gui.design_bar``).

The served page has a Save button, which gives the page as one file that needs no server
(``assets/save_copy.js``). It has no Qt code.
"""

from __future__ import annotations

import threading
from collections.abc import Callable
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from secrets import token_urlsafe
from urllib.parse import urlsplit

from raycrafter.report.live_server import (
    LOCAL_ADDRESS,
    _send,
    download_name,
    with_save_button,
)
from raycrafter.report.viewer_3d import read_asset

# Added to the page: once the browser has drawn it, tell the server.
SHOWN_SCRIPT = (
    "<script>window.addEventListener('load', function () "
    "{ fetch('shown', {method: 'POST'}).catch(function () {}); });</script>"
)


def with_file_save_button(page: str) -> str:
    """A page that is opened from a file, with a Save button in its top bar that saves a copy
    (``assets/save_file.js``). The copy is named after the page's title and today's date."""
    name = download_name(page, datetime.now())
    script = f'<script data-name="{name}">{read_asset("save_file.js")}</script>\n'
    # Before the page's first script at the end of the body: none has changed the page yet.
    first_script = '<script id="explanation-data"'
    return with_save_button(page).replace(first_script, script + first_script, 1)


class PageServer:
    """Serves one page until stopped; calls ``on_fetched`` and ``on_shown`` as the browser
    fetches and then shows it (from the server's thread).

    Parameters
    ----------
    page : str
        The HTML page.
    on_fetched, on_shown : callable
        Called with no arguments, each the first time it happens.
    """

    def __init__(
        self, page: str, on_fetched: Callable[[], None], on_shown: Callable[[], None]
    ) -> None:
        self.saved_copy = page  # without the button and the scripts that need the server
        before, end_of_body, after = with_save_button(page).rpartition("</body>")
        name = download_name(page, datetime.now())
        save_script = f'<script data-name="{name}">{read_asset("save_copy.js")}</script>'
        self.page = f"{before}{SHOWN_SCRIPT}{save_script}{end_of_body}{after}"
        self.token = token_urlsafe(16)
        self._callbacks = {"fetched": on_fetched, "shown": on_shown}
        self._called: set[str] = set()
        self._http_server: ThreadingHTTPServer | None = None

    @property
    def url(self) -> str:
        """The page's address; only while the server is running."""
        if self._http_server is None:
            raise RuntimeError("The page server is not running")
        return f"http://{LOCAL_ADDRESS}:{self._http_server.server_address[1]}/{self.token}/"

    def start(self) -> None:
        """Start listening, in a background thread."""
        server = self

        class RequestHandler(BaseHTTPRequestHandler):
            def do_GET(self) -> None:  # noqa: N802 (name fixed by http.server)
                server._answer(self, "GET")

            def do_POST(self) -> None:  # noqa: N802
                server._answer(self, "POST")

            def log_message(self, format, *args) -> None:  # silence the per-request log lines
                pass

        self._http_server = ThreadingHTTPServer((LOCAL_ADDRESS, 0), RequestHandler)
        self._http_server.daemon_threads = True
        threading.Thread(target=self._http_server.serve_forever, daemon=True).start()

    def stop(self) -> None:
        """Stop listening; the page stays open in the browser."""
        if self._http_server is not None:
            self._http_server.shutdown()
            self._http_server.server_close()
            self._http_server = None

    def _answer(self, request: BaseHTTPRequestHandler, method: str) -> None:
        """Send the page, or note that it is shown."""
        path = urlsplit(request.path).path
        try:
            if method == "GET" and path == f"/{self.token}/":
                _send(request, "text/html", self.page)
                self._happened("fetched")
            elif method == "GET" and path == f"/{self.token}/copy":
                _send(request, "text/html", self.saved_copy)
            elif method == "POST" and path == f"/{self.token}/shown":
                _send(request, "text/plain", "ok")
                self._happened("shown")
            else:
                request.send_error(404)
        except ConnectionError:
            pass  # the browser went away before the answer was written

    def _happened(self, event: str) -> None:
        if event not in self._called:
            self._called.add(event)
            self._callbacks[event]()
