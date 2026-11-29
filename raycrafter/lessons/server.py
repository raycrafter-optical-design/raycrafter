"""Serving the lessons to the web browser of this computer, and passing on what the student
asks for (#92).

``LessonServer`` listens on 127.0.0.1 only, at addresses that start with a random token, as
the live report does, so that pages from other sites cannot read the lessons or drive the
app. A request whose ``Origin`` is another site is refused as well.

- ``GET /<token>/``: the list of lessons;
- ``GET /<token>/<lesson>/``: a lesson, one step at a time (``pages.lesson_player_html``);
- ``GET /<token>/<lesson>/progress``: the step to start at (``progress``);
- ``POST /<token>/<lesson>/step/<N>``: show step N in the app (also to reset it);
- ``POST /<token>/end``: end the lesson, putting back the student's own design.

The app is told through the callbacks given to the server, from the server's thread; the
window passes them on to its own thread. It has no Qt code.
"""

from __future__ import annotations

import json
import threading
from collections.abc import Callable
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from secrets import token_urlsafe
from urllib.parse import urlsplit

from raycrafter.lessons import progress
from raycrafter.lessons.lesson import available_lessons, load_lesson
from raycrafter.lessons.pages import lesson_player_html, lessons_index_html
from raycrafter.report.live_server import LOCAL_ADDRESS, _send


class LessonServer:
    """Serves the lessons until stopped.

    Parameters
    ----------
    show_step : callable
        ``show_step(lesson_name, step_number)``: put that step's design in the app.
    end_lesson : callable
        ``end_lesson()``: put the student's own design back.
    """

    def __init__(
        self, show_step: Callable[[str, int], None], end_lesson: Callable[[], None]
    ) -> None:
        self.show_step = show_step
        self.end_lesson = end_lesson
        self.token = token_urlsafe(16)
        self._pages: dict[str, str] = {}  # built once each: drawing the pictures takes time
        self._http_server: ThreadingHTTPServer | None = None

    @property
    def url(self) -> str:
        """The address of the list of lessons; only while the server is running."""
        if self._http_server is None:
            raise RuntimeError("The lesson server is not running")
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
        """Stop listening."""
        if self._http_server is not None:
            self._http_server.shutdown()
            self._http_server.server_close()
            self._http_server = None

    def lesson_url(self, name: str) -> str:
        """The address of one lesson."""
        return f"{self.url}{name}/"

    def _answer(self, request: BaseHTTPRequestHandler, method: str) -> None:
        try:
            self._route(request, method)
        except ConnectionError:
            pass  # the browser went away before the answer was written

    def _route(self, request: BaseHTTPRequestHandler, method: str) -> None:
        """Check the token and where the request comes from, then answer it."""
        prefix = f"/{self.token}/"
        path = urlsplit(request.path).path
        origin = request.headers.get("Origin")
        own_origin = self._http_server is not None and origin in (
            None,
            f"http://{LOCAL_ADDRESS}:{self._http_server.server_address[1]}",
        )
        if not path.startswith(prefix) or not own_origin:
            request.send_error(404)
            return
        parts = [part for part in path.removeprefix(prefix).split("/") if part]
        lessons = available_lessons()

        if method == "GET" and not parts:
            _send(request, "text/html", lessons_index_html(lessons, link_suffix="/"))
        elif method == "GET" and len(parts) == 1 and parts[0] in lessons:
            _send(request, "text/html", self._lesson_page(parts[0]))
        elif method == "GET" and parts[1:] == ["progress"] and parts[0] in lessons:
            _send(request, "application/json", json.dumps(progress.lesson_progress(parts[0])))
        elif method == "POST" and parts == ["end"]:
            self.end_lesson()
            _send(request, "application/json", "{}")
        elif method == "POST" and len(parts) == 3 and parts[0] in lessons and parts[1] == "step":
            name = parts[0]
            if not parts[2].isdigit() or not 1 <= int(parts[2]) <= len(load_lesson(name).steps):
                request.send_error(404)
                return
            progress.record_step(name, int(parts[2]))
            self.show_step(name, int(parts[2]))
            _send(request, "application/json", "{}")
        else:
            request.send_error(404)

    def _lesson_page(self, name: str) -> str:
        if name not in self._pages:
            self._pages[name] = lesson_player_html(load_lesson(name))
        return self._pages[name]
