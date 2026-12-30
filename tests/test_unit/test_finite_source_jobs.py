"""The agent tools that search for a collimator and for imaging lenses in the background (#618)."""

import json
import time
from dataclasses import asdict

import anyio
import pytest
from mcp.server.mcpserver.exceptions import ToolError

from raycrafter.control.tube_lens_worker import request_from_plain
from raycrafter.core.collimator_request import CollimatorRequest
from raycrafter.core.imaging_request import ImagingRequest
from raycrafter.core.model import OpticalModel
from raycrafter.mcp_server.server import build_server

QUICK = {"most_lenses": 1, "as_built": False, "suppliers": ["Thorlabs"]}
ASKED = {
    "collimator": {
        "numerical_aperture": 0.1,
        "beam_diameter_mm": 10.0,
        "wavelengths_nm": [1040.0],
        **QUICK,
    },
    "imaging_lens": {
        "object_mm": 1.0,
        "numerical_aperture": 0.05,
        "magnification": 2.0,
        "wavelengths_nm": [550.0],
        "longest_mm": 300.0,
        "designs": 2,
        **QUICK,
    },
}


def call(server, name: str, arguments: dict) -> dict:
    result = anyio.run(server.call_tool, name, arguments)
    return json.loads(result.content[0].text)


@pytest.fixture
def server():
    built = build_server(OpticalModel(empty=True))
    yield built
    for jobs in (built.collimator_jobs, built.imaging_lens_jobs):
        jobs.close()


@pytest.mark.parametrize("kind", list(ASKED))
def test_a_job_finds_designs_that_load_project_opens_with_their_source(server, tmp_path, kind):
    started = call(server, f"start_{kind}_search", {**ASKED[kind], "save_folder": str(tmp_path)})
    status, deadline = started, time.monotonic() + 240
    while status["state"] == "running" and time.monotonic() < deadline:
        time.sleep(0.3)
        status = call(server, f"{kind}_search_status", {"job_id": started["job_id"]})
    assert status["state"] == "done", status
    result = call(server, f"{kind}_search_result", {"job_id": started["job_id"]})
    asked = result["request"]
    assert asked["numerical_aperture"] == ASKED[kind]["numerical_aperture"]
    design = result["designs"][0]
    opened = call(server, "load_project", {"file_path": design["project_file"]})
    (lens,) = opened["elements"]
    assert lens["part_number"] == design["parts"][0]["part_number"]
    model = OpticalModel(empty=True)
    model.load_project(design["project_file"])
    state = model.state
    assert state.has_finite_object
    distance_mm = state.elements[0].z - state.source_z
    assert distance_mm == pytest.approx(design["pupil_distance_mm"], abs=0.01)


def test_a_request_goes_to_the_worker_and_back_unchanged():
    for request in (
        CollimatorRequest(0.1, 10.0, (550.0,)),
        ImagingRequest(1.0, 0.1, 2.0, (550.0,), 300.0),
    ):
        plain = json.loads(json.dumps(asdict(request)))
        assert request_from_plain(plain, type(request)) == request


@pytest.mark.parametrize(
    ("kind", "changes", "words"),
    [
        ("collimator", {"numerical_aperture": 0.9}, "NA of the source"),
        ("collimator", {"source_mm": 80.0}, "0.001 to 50 mm wide"),
        ("collimator", {"wavelengths_nm": []}, "at least one wavelength"),
        ("collimator", {"free_space_mm": 20.0}, "at least 2 lenses"),
        ("imaging_lens", {"most_lenses": 4}, "from 1 to 3"),
        ("imaging_lens", {"magnification": 0.0}, "magnification"),
    ],
)
def test_what_cannot_be_done_is_refused_at_once(server, kind, changes, words):
    with pytest.raises(ToolError, match=words):
        call(server, f"start_{kind}_search", {**ASKED[kind], **changes})


@pytest.mark.parametrize("kind", list(ASKED))
def test_a_job_can_be_cancelled(server, kind):
    started = call(server, f"start_{kind}_search", {**ASKED[kind], "most_lenses": 3})
    job = {"job_id": started["job_id"]}
    assert call(server, f"finish_{kind}_search", job)["state"] == "running"
    assert call(server, f"cancel_{kind}_search", job)["state"] == "cancelled"
