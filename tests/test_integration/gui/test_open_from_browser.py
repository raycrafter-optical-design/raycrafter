"""GUI tests: Open in RayCrafter from the evaluation site (#292)."""

import threading
import time
import urllib.error
import urllib.request

from PyQt6.QtCore import QUrl
from PyQt6.QtGui import QDesktopServices

from raycrafter.control import design_download
from raycrafter.gui import agent_link as agent_link_module
from raycrafter.gui.about_dialog import EVALUATION_URL
from raycrafter.gui.agent_link import AgentLink
from raycrafter.gui.main_window import MainWindow
from tests.act508 import act508_model

PATH = "designs/from_raycrafter/act508/act508.raycrafter"


def browser_get(application, link, query):
    """GET /open from a thread, as the browser does, while Qt runs its events."""
    outcome = {}

    def request():
        url = f"http://127.0.0.1:{link.server.port}/open?{query}"
        try:
            with urllib.request.urlopen(url, timeout=30) as response:
                outcome["status"], outcome["body"] = response.status, response.read().decode()
        except urllib.error.HTTPError as error:
            with error:
                outcome["status"], outcome["body"] = error.code, error.read().decode()

    thread = threading.Thread(target=request)
    thread.start()
    while thread.is_alive():
        application.processEvents()
        time.sleep(0.005)
    thread.join()
    return outcome["status"], outcome["body"]


def saved_design_bytes(tmp_path):
    model = act508_model()
    model.add_field()  # something the start-up design does not have
    model.save_project(tmp_path / "design.raycrafter")
    return (tmp_path / "design.raycrafter").read_bytes(), len(model.state.fields)


def test_a_request_with_the_browser_token_opens_the_design_in_the_window(
    application, tmp_path, monkeypatch
):
    data, field_count = saved_design_bytes(tmp_path)
    downloaded = []
    monkeypatch.setattr(
        agent_link_module, "download_design", lambda file: downloaded.append(file) or data
    )
    window = MainWindow(act508_model())
    window.show()
    link = AgentLink(window, tmp_path / "agent_link.json")
    link.start()
    try:
        window.model.add_lens("AC254-050-A")  # unsaved work: the fixture answers "Discard"
        status, body = browser_get(
            application, link, f"token={link.server.browser_token}&file={PATH}"
        )
        assert status == 200
        assert "Opened act508.raycrafter in RayCrafter. You can close this tab." in body
        assert downloaded == [PATH]
        assert len(window.model.state.fields) == field_count
        assert window.model.project_path is None  # Save asks where to put it
        assert not window.model.has_unsaved_changes()
    finally:
        link.stop()
        window.close()


def test_a_wrong_token_opens_nothing(application, tmp_path, monkeypatch):
    monkeypatch.setattr(
        agent_link_module, "download_design", lambda file: (_ for _ in ()).throw(AssertionError)
    )
    window = MainWindow(act508_model())
    link = AgentLink(window, tmp_path / "agent_link.json")
    link.start()
    try:
        lens_count = len(window.model.state.lenses)
        status, _body = browser_get(application, link, f"token={link.server.token}&file={PATH}")
        assert status == 403  # the agent's token is not the browser's
        assert len(window.model.state.lenses) == lens_count
    finally:
        link.stop()
        window.close()


def test_a_refused_path_and_a_damaged_file_are_explained_and_leave_the_bench_alone(
    application, tmp_path, monkeypatch
):
    monkeypatch.setattr(agent_link_module, "download_design", lambda file: b"not a project")
    window = MainWindow(act508_model())
    link = AgentLink(window, tmp_path / "agent_link.json")
    link.start()
    try:
        token = link.server.browser_token
        before = window.model.state.fields
        status, body = browser_get(application, link, f"token={token}&file=../x.raycrafter")
        assert status == 400 and "Only a .raycrafter file" in body
        status, body = browser_get(application, link, f"token={token}&file={PATH}")
        assert status == 400 and "could not open act508.raycrafter" in body
        assert window.model.state.fields == before
    finally:
        link.stop()
        window.close()


def test_the_help_item_hands_the_site_the_port_and_browser_token(
    application, tmp_path, monkeypatch
):
    opened_urls = []
    monkeypatch.setattr(QDesktopServices, "openUrl", lambda url: opened_urls.append(url.toString()))
    window = MainWindow(act508_model())
    link = AgentLink(window, tmp_path / "agent_link.json")
    link.start()
    try:
        window.open_evaluation()
        port, token = link.server.port, link.server.browser_token
        assert opened_urls == [f"{EVALUATION_URL}#raycrafter={port}:{token}"]
        assert QUrl(opened_urls[0]).fragment().startswith("raycrafter=")
        assert link.server.token not in opened_urls[0]  # the agent's token stays in its file
    finally:
        link.stop()
        window.close()


def test_the_site_is_fetched_from_the_fixed_address_unless_a_test_overrides_it(monkeypatch):
    monkeypatch.delenv(design_download.BASE_OVERRIDE_VARIABLE, raising=False)
    assert design_download.evaluation_base_url() == design_download.EVALUATION_SITE_URL
