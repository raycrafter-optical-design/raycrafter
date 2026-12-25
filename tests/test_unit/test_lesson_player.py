"""The lesson player's Qt-free parts (#92): the session, progress and the server."""

import json
import socket
import time
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest

from raycrafter.core.model import OpticalModel
from raycrafter.lessons import lesson as lessons
from raycrafter.lessons import progress
from raycrafter.lessons.lesson import load_lesson
from raycrafter.lessons.pages import lesson_player_html
from raycrafter.lessons.server import LessonCallbacks, LessonServer
from raycrafter.lessons.session import LessonSession

LESSON = "camera_lenses"


@pytest.fixture(autouse=True)
def progress_file(tmp_path, monkeypatch):
    path = tmp_path / "lessons.json"
    monkeypatch.setenv(progress.PROGRESS_FILE_VARIABLE, str(path))
    return path


def focal_length(model: OpticalModel) -> float:
    return model.state.elements[0].paraxial_focal_length_mm


def test_moving_between_steps_restores_the_intended_design_after_edits():
    model, session = OpticalModel(), LessonSession()
    session.show_step(model, LESSON, 2)
    assert focal_length(model) == 50.0 and not model.has_unsaved_changes()
    model.state.elements[0].z += 30.0  # the student moves the lens
    session.show_step(model, LESSON, 3)
    session.show_step(model, LESSON, 2)
    assert model.state.elements[0].z == 100.0
    assert model.current_design() == "Step 2: A 50 mm lens"
    assert [each.name for each in model.named_designs][2] == "Step 3: A 250 mm lens"


def test_leaving_a_lesson_restores_the_users_design(tmp_path):
    model, session = OpticalModel(), LessonSession()
    model.add_named_design("Mine")
    model.state.fields[0].angle_deg = 1.5
    model.record_undo_step()
    model.project_path = Path(tmp_path / "mine.raycrafter")
    before = (model.state, model.named_designs, model.has_unsaved_changes(), model.history)

    session.show_step(model, LESSON, 3)
    assert model.project_path is None  # Save cannot write the lesson over the user's file
    model.state.elements[0].z += 10.0
    session.end(model)
    assert not session.active
    assert model.state is before[0] and model.named_designs is before[1]
    assert model.has_unsaved_changes() == before[2] and model.history is before[3]
    assert model.project_path == tmp_path / "mine.raycrafter"
    assert model.state.fields[0].angle_deg == 1.5
    session.end(model)  # nothing happens without a lesson


def test_the_window_does_not_build_again_what_the_page_was_drawn_from(monkeypatch):
    """Building a lesson's designs on the window's thread froze it (#131)."""
    monkeypatch.setattr(lessons, "_built_designs", {})
    built = []
    build = lessons.built_bench
    monkeypatch.setattr(lessons, "built_bench", lambda step: built.append(step) or build(step))
    lesson_player_html(load_lesson(LESSON))  # as the server's thread does for the page
    step_count = len(built)
    model, session = OpticalModel(), LessonSession()

    session.show_step(model, LESSON, 2)
    model.state.elements[0].z += 30.0  # the student's edit must not reach what is kept
    session.end(model)
    session.show_step(model, LESSON, 2)

    assert step_count == len(load_lesson(LESSON).steps) and len(built) == step_count
    assert model.state.elements[0].z == 100.0


def test_the_session_knows_which_step_is_on_the_bench():
    model, session = OpticalModel(), LessonSession()
    assert not session.is_showing(model, LESSON, 2)
    session.show_step(model, LESSON, 2)
    assert session.is_showing(model, LESSON, 2)
    assert not session.is_showing(model, LESSON, 3) and not session.is_showing(
        model, "real_lenses", 1
    )
    session.end(model)
    assert not session.is_showing(model, LESSON, 2)


def test_a_step_that_does_not_exist_is_refused():
    model, session = OpticalModel(), LessonSession()
    with pytest.raises(IndexError):
        session.show_step(model, LESSON, 9)
    with pytest.raises(ValueError):
        session.show_step(model, "nonsense", 1)
    assert not session.active and focal_length(model) is None


def test_progress_is_kept_and_survives_a_bad_file(progress_file):
    assert progress.lesson_progress(LESSON) == {"step": 1, "seen": []}
    progress.record_step(LESSON, 2)
    progress.record_step(LESSON, 3)
    assert progress.lesson_progress(LESSON) == {"step": 3, "seen": [2, 3]}
    progress_file.write_text("not json")
    assert progress.lesson_progress(LESSON) == {"step": 1, "seen": []}


@pytest.fixture
def server():
    calls = []

    def told(action):
        return lambda name, number: calls.append((action, name, number))

    callbacks = LessonCallbacks(
        load_step=told("load"),
        open_step=told("open"),
        show_app=told("show"),
        end_lesson=lambda: calls.append("end"),
    )
    lesson_server = LessonServer(callbacks)
    lesson_server.start()
    lesson_server.calls = calls
    yield lesson_server
    lesson_server.stop()


def post(url: str, origin: str | None = None) -> int:
    headers = {} if origin is None else {"Origin": origin}
    try:
        return urlopen(Request(url, method="POST", headers=headers)).status
    except HTTPError as error:
        with error:
            return error.code


def test_the_server_plays_a_lesson(server):
    index = urlopen(server.url).read().decode()
    assert f'href="{LESSON}/"' in index
    page = urlopen(server.lesson_url(LESSON)).read().decode()
    assert 'id="next"' in page and page.count('class="step"') == 4
    assert json.loads(urlopen(server.lesson_url(LESSON) + "progress").read()) == {
        "step": 1,
        "seen": [],
    }
    assert post(server.lesson_url(LESSON) + "step/2") == 200
    assert post(server.url + "end") == 200
    assert server.calls == [("load", LESSON, 2), "end"]
    assert progress.lesson_progress(LESSON)["step"] == 2


def test_opening_a_page_and_switching_to_the_app_are_passed_on(server):
    assert post(server.lesson_url(LESSON) + "open/1") == 200
    assert post(server.lesson_url(LESSON) + "show-app/3") == 200
    assert server.calls == [("open", LESSON, 1), ("show", LESSON, 3)]


def test_the_server_knows_whether_a_lesson_page_is_open(server):
    port = int(server.url.split(":")[2].split("/")[0])
    assert not server.page_is_open(LESSON)
    path = f"/{server.token}/{LESSON}/listen"
    with socket.create_connection(("127.0.0.1", port)) as page:  # a page, listening
        page.sendall(f"GET {path} HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n".encode())
        wait_until(lambda: server.page_is_open(LESSON))
        assert not server.page_is_open("real_lenses")
    wait_until(lambda: not server.page_is_open(LESSON))  # the tab was closed


def wait_until(condition, timeout_s: float = 5.0) -> None:
    deadline = time.monotonic() + timeout_s
    while not condition():
        assert time.monotonic() < deadline
        time.sleep(0.02)


@pytest.mark.parametrize("path", ["step/0", "step/9", "step/x", "nothing"])
def test_requests_that_make_no_sense_are_refused(server, path):
    assert post(server.lesson_url(LESSON) + path) == 404
    assert server.calls == []


def test_only_the_lessons_own_pages_may_drive_the_app(server):
    wrong_token = server.url.replace(server.token, "guess")
    assert post(wrong_token + f"{LESSON}/step/1") == 404
    assert post(server.lesson_url(LESSON) + "step/1", origin="https://example.com") == 404
    own_origin = server.url.split(f"/{server.token}")[0]
    assert post(server.lesson_url(LESSON) + "step/1", origin=own_origin) == 200
    assert server.calls == [("load", LESSON, 1)]
