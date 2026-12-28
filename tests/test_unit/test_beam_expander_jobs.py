"""The search for a beam expander (#593) as agents use it: a background job over MCP. The jobs
themselves are the tube lens search's (``test_tube_lens_jobs``)."""

import json
import time

import anyio
import pytest
from mcp.server.mcpserver.exceptions import ToolError

from raycrafter.core.model import OpticalModel
from raycrafter.mcp_server.beam_expander_tools import BEAM_EXPANDER_TOOL_NAMES
from raycrafter.mcp_server.server import build_server

ASKED = {"beam_in_mm": 4.0, "ratio": 3.0, "most_lenses": 2, "designs": 1, "as_built": False}


def call(server, name: str, arguments: dict) -> dict:
    result = anyio.run(server.call_tool, name, arguments)
    return json.loads(result.content[0].text)


@pytest.fixture
def server():
    built = build_server(OpticalModel(empty=True))
    yield built
    built.beam_expander_jobs.close()
    built.tube_lens_jobs.close()
    built.gap_search_jobs.close()
    built.tolerance_jobs.close()


def test_the_description_says_what_to_ask(server):
    tools = {tool.name: tool for tool in anyio.run(server.list_tools)}
    assert set(BEAM_EXPANDER_TOOL_NAMES) <= set(tools)
    start = tools["start_beam_expander_search"]
    assert start.input_schema["required"] == ["beam_in_mm"]
    for word in ("ratio", "focus", "one_spacing", "largest_gdd_fs2", "load_project", "job_id"):
        assert word in start.description


def test_a_job_finds_a_design_that_load_project_opens(server, tmp_path):
    started = call(server, "start_beam_expander_search", {**ASKED, "save_folder": str(tmp_path)})
    deadline = time.monotonic() + 240
    status = started
    while status["state"] == "running" and time.monotonic() < deadline:
        time.sleep(0.5)
        status = call(server, "beam_expander_search_status", {"job_id": started["job_id"]})
    assert status["state"] == "done", status
    result = call(server, "beam_expander_search_result", {"job_id": started["job_id"]})
    (design,) = result["designs"]
    assert design["lenses"] == 2 and design["in_words"].startswith("It makes the beam")
    assert result["simple_pair"]["expander"]["kind"] == "no focus"
    opened = call(server, "load_project", {"file_path": design["project_file"]})
    assert len(opened["elements"]) == 2


def test_what_cannot_be_done_is_refused_at_once(server):
    with pytest.raises(ToolError, match="from 2 to 3"):
        call(server, "start_beam_expander_search", {**ASKED, "most_lenses": 4})
    with pytest.raises(ToolError, match="Give the beam diameter behind"):
        call(server, "start_beam_expander_search", {"beam_in_mm": 4.0})
    with pytest.raises(ToolError, match="no beam expander search job .nothing."):
        call(server, "beam_expander_search_status", {"job_id": "nothing"})


def test_a_job_can_be_cancelled(server):
    started = call(server, "start_beam_expander_search", ASKED)
    assert (
        call(server, "finish_beam_expander_search", {"job_id": started["job_id"]})["state"]
        == "running"
    )
    cancelled = call(server, "cancel_beam_expander_search", {"job_id": started["job_id"]})
    assert cancelled["state"] == "cancelled"
