"""The part of the live report that comes after the rest (``report.late_panel``, #649)."""

import threading
import time
import urllib.error
import urllib.request

import pytest

from raycrafter.core.state import OpticalState
from raycrafter.report import live_server
from raycrafter.report.html_report import LATE_PANEL_KEY
from raycrafter.report.late_panel import KEPT, LatePanel, filled_in, waiting_key
from raycrafter.report.live_report import LiveReport
from raycrafter.report.live_server import LiveReportServer
from raycrafter.report.two_photon_images_report import late_key_of_state, pending_html

from .test_live_report import wait_until
from .test_two_photon_images import scan_bench

A, B = "a1", "b2"


class FakeWork:
    """Stands in for the process: works until told to finish, or cancelled."""

    def __init__(self) -> None:
        self.started: list[str] = []
        self.cancelled = 0
        self.may_finish = threading.Event()
        self.killed = threading.Event()

    def build(self, design: dict) -> str:
        self.killed.clear()
        self.started.append(design["name"])
        while not self.may_finish.wait(0.005):
            if self.killed.is_set():
                raise RuntimeError("stopped")
        return f"images of {design['name']}"

    def cancel(self) -> None:
        self.cancelled += 1
        self.killed.set()


@pytest.fixture
def work():
    return FakeWork()


@pytest.fixture
def panel(work):
    late_panel = LatePanel(work.build, work.cancel)
    yield late_panel
    work.may_finish.set()
    late_panel.stop()


def test_nothing_is_worked_out_until_a_page_asks_and_then_once(panel, work):
    panel.set_design(A, {"name": "A"})
    time.sleep(0.05)
    assert work.started == []
    assert panel.ask_for(A, 0.05) is None and panel.finished(A) is None  # not yet
    work.may_finish.set()
    assert panel.ask_for(A, 5.0) == panel.ask_for(A, 5.0) == "images of A"
    assert work.started == ["A"]


def test_work_on_a_design_that_has_changed_is_stopped(panel, work):
    panel.set_design(A, {"name": "A"})
    panel.ask_for(A, 0.0)
    wait_until(lambda: work.started == ["A"])
    panel.set_design(B, {"name": "B"})
    assert work.cancelled == 1
    with pytest.raises(KeyError):
        panel.ask_for(A, 1.0)
    panel.ask_for(B, 0.0)
    wait_until(lambda: work.started == ["A", "B"])
    work.may_finish.set()
    assert panel.ask_for(B, 5.0) == "images of B" and panel.finished(A) is None


def test_a_change_that_does_not_matter_stops_nothing_and_an_undone_one_finds_the_old(panel, work):
    panel.set_design(A, {"name": "A"})
    panel.ask_for(A, 0.0)
    wait_until(lambda: work.started == ["A"])
    panel.set_design(A, {"name": "A with a label"})
    work.may_finish.set()
    assert panel.ask_for(A, 5.0) == "images of A" and work.cancelled == 0
    panel.set_design(B, {"name": "B"})
    panel.ask_for(B, 5.0)
    panel.set_design(A, {"name": "A"})
    assert panel.ask_for(A, 0.0) == "images of A"
    assert work.started == ["A", "B"]


def test_only_the_last_few_are_kept(panel, work):
    work.may_finish.set()
    keys = [f"{number:x}" for number in range(KEPT + 1)]
    for key in keys:
        panel.set_design(key, {"name": key})
        panel.ask_for(key, 5.0)
    assert [panel.finished(key) is not None for key in keys] == [False] + [True] * KEPT


def test_what_went_wrong_is_said_in_the_panel():
    def fail(design: dict) -> str:
        raise RuntimeError("no <glass>")

    late_panel = LatePanel(fail, lambda: None)
    late_panel.set_design(A, {})
    assert "Could not work it out: no &lt;glass&gt;" in late_panel.ask_for(A, 5.0)
    late_panel.stop()


def test_a_failure_is_not_kept():
    """Its process may have run out of memory: asked for again, it is worked out again."""
    outcomes = ["out of memory", None]

    def build(design: dict) -> str:
        wrong = outcomes.pop(0)
        if wrong:
            raise RuntimeError(wrong)
        return "images"

    late_panel = LatePanel(build, lambda: None)
    late_panel.set_design(A, {})
    assert "out of memory" in (late_panel.ask_for(A, 5.0) or "")
    assert late_panel.finished(A) is None
    assert late_panel.ask_for(A, 5.0) == "images"
    late_panel.stop()


def test_work_that_was_stopped_is_no_failure_of_a_design_come_back_to():
    """A to B and back to A before the stopped work has ended."""
    started, go_on = [], threading.Event()

    def build(design: dict) -> str:
        started.append(design["name"])
        if len(started) == 1:
            go_on.wait(5.0)
            raise RuntimeError("stopped")
        return "images"

    late_panel = LatePanel(build, lambda: None)
    late_panel.set_design(A, {"name": "A"})
    late_panel.ask_for(A, 0.0)
    wait_until(lambda: started == ["A"])
    late_panel.set_design(B, {"name": "B"})
    late_panel.set_design(A, {"name": "A"})
    threading.Timer(0.1, go_on.set).start()
    assert late_panel.ask_for(A, 5.0) == "images"
    late_panel.stop()


def test_the_room_for_it_is_found_and_filled():
    report = f"<body>{pending_html(A, '<div>black</div>')}<p>after</p></body>"
    assert waiting_key(report) == A and waiting_key("<body></body>") == ""
    assert filled_in(report, A, "images") == "<body><div>images</div><p>after</p></body>"


# ---------------------------------------------------------------------------- as it is served


def fetched(url: str) -> tuple[int, str]:
    with urllib.request.urlopen(url, timeout=10.0) as answer:
        return answer.status, answer.read().decode("utf-8")


@pytest.fixture
def served(work, monkeypatch):
    """A live report whose builder leaves room for the panel, as the real one does."""
    monkeypatch.setattr(live_server, "WAIT_S", 0.3)
    requests: list[dict] = []

    def build(design: dict) -> str:
        requests.append(design)
        room = pending_html(key) if design.get(LATE_PANEL_KEY) else ""
        return f"<html><body>{room}</body></html>"

    def named_build(design: dict) -> str:
        return work.build({"name": "the scan"})

    key = late_key_of_state(scan_bench())
    live_report = LiveReport(build, 0.0, LatePanel(named_build, work.cancel))
    live_report.set_design(scan_bench())
    server = LiveReportServer(live_report)
    server.start()
    wait_until(lambda: live_report.latest()[0] == 1)
    yield server, live_report, key, requests
    work.may_finish.set()
    server.stop()
    live_report.stop()


def test_the_page_comes_first_and_its_panel_when_it_is_ready(served, work):
    server, _live_report, key, requests = served
    assert requests[0][LATE_PANEL_KEY] is True
    _status, page = fetched(server.url)
    assert pending_html(key) in page and "panel?key=" in page
    assert fetched(f"{server.url}panel?key={key}") == (204, "")  # not yet
    work.may_finish.set()
    assert fetched(f"{server.url}panel?key={key}") == (200, "images of the scan")
    _status, page = fetched(server.url)  # opened again, or reloaded: it is in the page
    assert "images of the scan" in page and "panel?key=" not in page
    with pytest.raises(urllib.error.HTTPError, match="404"):
        fetched(f"{server.url}panel?key=0123")  # of another design


def test_a_saved_copy_waits_for_the_panel(served, work):
    server, _live_report, key, _requests = served
    threading.Timer(0.5, work.may_finish.set).start()
    _status, saved = fetched(f"{server.url}download")
    assert "images of the scan" in saved and pending_html(key) not in saved


def test_a_design_without_one_leaves_no_room_for_it(work):
    late_panel = LatePanel(work.build, work.cancel)
    live_report = LiveReport(lambda design: "<body></body>", 0.0, late_panel)
    live_report.set_design(OpticalState())
    assert late_key_of_state(OpticalState()) == ""
    assert late_panel.ask_for("", 0.05) is None and work.started == []
    live_report.stop()
