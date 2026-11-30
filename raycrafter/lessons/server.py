"""Serving the lessons to the web browser of this computer, and passing on what the student
asks for (#92).

``LessonServer`` listens on 127.0.0.1 only, at addresses that start with a random token, as
the live report does, so that pages from other sites cannot read the lessons or drive the
app. A request whose ``Origin`` is another site is refused as well.

- ``GET /<token>/``: the list of lessons;
- ``GET /<token>/<lesson>/``: a lesson, one step at a time (``pages.lesson_player_html``);
- ``GET /<token>/<lesson>/progress``: the step to start at (``progress``);
- ``GET /<token>/<lesson>/listen``: held open for up to WAIT_S, and the page asks again at
  once (a "long poll"), so the app knows whether the lesson is open in a browser, and the
  page learns when RayCrafter has gone;
- ``POST /<token>/<lesson>/step/<N>``: put step N's design in the app (also to reset it);
- ``POST /<token>/<lesson>/open/<N>``: the same, but a step already there is left as the
  student has it (a page that is opened or reloaded);
- ``POST /<token>/<lesson>/show-app/<N>``: as "open", and bring the app's window forward
  ("Switch to RayCrafter");
- ``POST /<token>/end``: end the lesson, putting back the student's own design.

The app is told through the callbacks given to the server, from the server's thread; the
window passes them on to its own thread. It has no Qt code.
"""

from __future__ import annotations

import json
import socket
import threading
import time
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from secrets import token_urlsafe
from urllib.parse import urlsplit

from raycrafter.lessons import progress
from raycrafter.lessons.lesson import available_lessons, load_lesson
from raycrafter.lessons.pages import lesson_player_html, lessons_index_html
from raycrafter.report.live_server import (
    CHECK_S,
    LOCAL_ADDRESS,
    WAIT_S,
    _send,
    closed_by_browser,
)

# A page asks to listen again as soon as an answer arrives; it still counts as open this long
# after its last request ended.
BETWEEN_LISTENS_S = 2.0
STEP_ACTIONS = ("step", "open", "show-app")


@dataclass(frozen=True)
class LessonCallbacks:
    """What the app does when a lesson page asks. Each is called on the server's thread.

    Attributes
    ----------
    load_step : callable
        ``load_step(lesson_name, step_number)``: put that step's design in the app.
    open_step : callable
        As ``load_step``, but leave the bench alone if it already shows that step.
    show_app : callable
        As ``open_step``, and bring the app's window to the front.
    end_lesson : callable
        ``end_lesson()``: put the student's own design back.
    """

    load_step: Callable[[str, int], None]
    open_step: Callable[[str, int], None]
    show_app: Callable[[str, int], None]
    end_lesson: Callable[[], None]


class LessonServer:
    """Serves the lessons until stopped.

    Parameters
    ----------
    callbacks : LessonCallbacks
        What the app does when a page asks.
    """

    def __init__(self, callbacks: LessonCallbacks) -> None:
        self.callbacks = callbacks
        self.token = token_urlsafe(16)
        self._pages: dict[str, str] = {}  # built once each: drawing the pictures takes time
        self._http_server: ThreadingHTTPServer | None = None
        self._stopping = threading.Event()
        self._listening: Counter[str] = Counter()  # requests held now, by lesson
        self._last_listened: dict[str, float] = {}  # when the last one ended
        self._listening_lock = threading.Lock()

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

        self._stopping.clear()
        self._http_server = ThreadingHTTPServer((LOCAL_ADDRESS, 0), RequestHandler)
        self._http_server.daemon_threads = True
        threading.Thread(target=self._http_server.serve_forever, daemon=True).start()

    def stop(self) -> None:
        """Stop listening."""
        self._stopping.set()
        if self._http_server is not None:
            self._http_server.shutdown()
            self._http_server.server_close()
            self._http_server = None

    def lesson_url(self, name: str) -> str:
        """The address of one lesson."""
        return f"{self.url}{name}/"

    def page_is_open(self, name: str) -> bool:
        """True while a browser has this lesson's page open."""
        with self._listening_lock:
            if self._listening[name] > 0:
                return True
            last = self._last_listened.get(name)
        return last is not None and time.monotonic() - last < BETWEEN_LISTENS_S

    def _hold(self, name: str, connection: socket.socket) -> None:
        """Hold a page's "listen" request until the browser goes, we stop, or WAIT_S."""
        with self._listening_lock:
            self._listening[name] += 1
        closed = False
        try:
            deadline = time.monotonic() + WAIT_S
            while time.monotonic() < deadline and not closed:
                if self._stopping.wait(CHECK_S):
                    break
                closed = closed_by_browser(connection)
        finally:
            with self._listening_lock:
                self._listening[name] -= 1
                if closed:  # the tab was closed: it is not about to ask again
                    self._last_listened.pop(name, None)
                else:
                    self._last_listened[name] = time.monotonic()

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
        elif method == "GET" and parts[1:] == ["listen"] and parts[0] in lessons:
            self._hold(parts[0], request.connection)
            _send(request, "application/json", "{}")
        elif method == "POST" and parts == ["end"]:
            self.callbacks.end_lesson()
            _send(request, "application/json", "{}")
        elif method == "POST" and len(parts) == 3 and parts[0] in lessons:
            name, action, number = parts
            if action not in STEP_ACTIONS or not self._is_a_step(name, number):
                request.send_error(404)
                return
            progress.record_step(name, int(number))
            tell_app = {
                "step": self.callbacks.load_step,
                "open": self.callbacks.open_step,
                "show-app": self.callbacks.show_app,
            }[action]
            tell_app(name, int(number))
            _send(request, "application/json", "{}")
        else:
            request.send_error(404)

    def _is_a_step(self, name: str, number: str) -> bool:
        """True if ``number`` (as text, from an address) is a step of the lesson."""
        return number.isdecimal() and 1 <= int(number) <= len(load_lesson(name).steps)

    def _lesson_page(self, name: str) -> str:
        if name not in self._pages:
            self._pages[name] = lesson_player_html(load_lesson(name))
        return self._pages[name]
