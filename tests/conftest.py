"""Shared test fixtures."""

import pytest

from raycrafter.control.link import ENDPOINT_FILE_VARIABLE
from raycrafter.core import OpticalModel
from raycrafter.core.saved_searches import SAVED_SEARCHES_VARIABLE
from raycrafter.core.work_sharing import CORES_VARIABLE
from tests.act508 import act508_model

# On CI: the suite in parts, and a log of the memory
pytest_plugins = ["tests.ci_plugin"]


@pytest.fixture(scope="session", autouse=True)
def hide_open_windows(tmp_path_factory):
    """Keep every test away from a RayCrafter window that happens to be open.

    The MCP server and ``Bench.connect`` look for a window through its endpoint file. Pointing
    them at a file that does not exist stops a test run editing the design someone is working on.
    """
    absent_endpoint_path = tmp_path_factory.mktemp("no_window") / "agent_link.json"
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv(ENDPOINT_FILE_VARIABLE, str(absent_endpoint_path))
        yield


@pytest.fixture(scope="session", autouse=True)
def one_core_each():
    """Share no work between cores: the tests themselves run several at once. Those of the sharing
    ask for workers."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv(CORES_VARIABLE, "1")
        yield


@pytest.fixture(autouse=True)
def private_saved_searches(monkeypatch, tmp_path):
    """Keep each test's past searches to itself, and out of the user's own. Returns their folder,
    which is not there yet."""
    folder = tmp_path / "saved searches"
    monkeypatch.setenv(SAVED_SEARCHES_VARIABLE, str(folder))
    return folder


@pytest.fixture(autouse=True)
def private_trash(monkeypatch, tmp_path):
    """Keep what tests remove out of the user's own Trash. Returns the folder that stands for it."""
    folder = tmp_path / "trash"

    def move(path):
        folder.mkdir(exist_ok=True)
        path.rename(folder / path.name)
        return True

    monkeypatch.setattr("raycrafter.gui.trash.move_to_trash", move)
    monkeypatch.setattr("raycrafter.gui.trash.THERE_IS_ONE", True)
    return folder


@pytest.fixture
def focused_model() -> OpticalModel:
    """A bench with one ACT508-200-A (f = 200 mm), a 10 mm collimated beam, autofocused."""
    model = act508_model()
    model.autofocus()
    return model
