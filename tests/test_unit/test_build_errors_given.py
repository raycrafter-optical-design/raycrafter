"""How far parts may be off in the simulated builds, given by a script or an agent (#624)."""

from __future__ import annotations

import inspect
import math
from dataclasses import asdict

import pytest

from raycrafter import Bench
from raycrafter.core.build_limits import (
    FROM_OBJECT,
    FROM_SOURCE,
    SCANNER_LIMITS,
    BuildLimits,
    limits_given,
)
from raycrafter.core.collimator_adapter import _as_values, _complete
from raycrafter.core.collimator_request import CollimatorRequest
from raycrafter.core.imaging_request import ImagingRequest
from raycrafter.mcp_server import (
    beam_expander_tools,
    collimator_tools,
    imaging_lens_tools,
    scan_lens_tools,
    scan_relay_tools,
    tube_lens_tools,
)

COLOUR = {"wavelengths_nm": [587.6]}
CALLS = {
    "tube_lens": {"focal_length_mm": 200.0, "beam_diameter_mm": 10.0, "field_deg": 1.0, **COLOUR},
    "scan_lens": {"focal_length_mm": 50.0},
    "scan_relay": {"back_aperture_mm": 12.0},
    "beam_expander": {"beam_in_mm": 2.0, "ratio": 3.0},
    "collimator": {"numerical_aperture": 0.1, "beam_diameter_mm": 10.0, **COLOUR},
    "imaging_lens": {
        "object_mm": 2.0,
        "numerical_aperture": 0.05,
        "magnification": 2.0,
        "longest_mm": 300.0,
        **COLOUR,
    },
}
TOOLS = {
    "tube_lens": tube_lens_tools.tube_lens_job_tools,
    "scan_lens": scan_lens_tools.scan_lens_job_tools,
    "scan_relay": scan_relay_tools.scan_relay_job_tools,
    "beam_expander": beam_expander_tools.beam_expander_job_tools,
    "collimator": collimator_tools.collimator_job_tools,
    "imaging_lens": imaging_lens_tools.imaging_lens_job_tools,
}


class Jobs:
    """Stands for the jobs: keeps what a tool asks for."""

    def start(self, request, _save_folder=None):
        self.request = request
        return "a"

    def status(self, _job_id):
        return {}


@pytest.mark.parametrize("name", TOOLS)
def test_every_tool_passes_them_on(name):
    jobs = Jobs()
    start = TOOLS[name](jobs)[0]
    start(**CALLS[name], build_errors={"lens_along_mm": 0.1, "source_mm": 0.4})
    limits = jobs.request.build_limits
    assert (limits.lens_along_mm, limits.source_mm, limits.lens_mm) == (0.1, 0.4, 0.15)
    again = type(jobs.request)(**asdict(jobs.request))  # as it goes to the search's own process
    assert again.build_limits == limits
    with pytest.raises(ValueError, match="has no 'lens'"):
        start(**CALLS[name], build_errors={"lens": 0.1})


def test_every_method_takes_them():
    finds = {
        name: inspect.signature(getattr(Bench, name)).parameters
        for name in dir(Bench)
        if name.startswith("find_")
    }
    judged_as_built = {name for name, given in finds.items() if "as_built" in given}
    assert len(judged_as_built) >= 5
    for name in judged_as_built | {"find_collimator"}:
        assert "build_errors" in finds[name], name


@pytest.mark.parametrize("value", [-0.1, math.nan, math.inf, "much", True, None, 6.0])
def test_what_is_no_distance_is_refused(value):
    with pytest.raises(ValueError, match="must be 0 to"):
        limits_given({"lens_mm": value}, BuildLimits())


def test_what_is_left_out_keeps_its_start_and_the_source_its_name():
    assert limits_given(None, SCANNER_LIMITS) is SCANNER_LIMITS
    assert limits_given({"lens_mm": 0.05}, SCANNER_LIMITS).source_mm == 1.0
    collimator = CollimatorRequest(0.1, 10.0, (587.6,))
    # A collimator's builds are made with the source itself off its place (``turned_design.to_judge``)
    assert _complete(*_as_values(collimator))[1].build_limits.source_name == FROM_SOURCE
    assert ImagingRequest(2.0, 0.05, 2.0, (587.6,), 300.0).build_limits.source_name == FROM_OBJECT
