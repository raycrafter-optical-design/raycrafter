"""Running an agent's analyses in a separate process, so that the window does not freeze (#127).

Calls over the link to the open window are run on the window's own thread, which can do
nothing else meanwhile. Some analyses take tens of seconds (a large image simulation), so
those in ``BACKGROUND_TOOL_NAMES`` are run instead on a copy of the design, in a worker process
(see ``raycrafter.worker_process``, also for why it is not a thread). They only read the
design, so a copy gives the same answer; what is changed in the window while one runs does not
affect it.

``ToolProcess`` is the window's end, used by ``raycrafter.gui.agent_link``.
"""

from __future__ import annotations

import threading
import time
from typing import TextIO

from raycrafter.control.link import decode_result, encode_result
from raycrafter.control.tool_names import BACKGROUND_TOOL_NAMES
from raycrafter.control.tools import DesignTools
from raycrafter.core.model import OpticalModel
from raycrafter.core.named_designs import NamedDesign
from raycrafter.core.state import state_from_dict, state_to_dict
from raycrafter.worker_process import WorkerProcess, answer_requests, run_worker, worker_command

WORKER_COMMAND = worker_command("raycrafter.control.tool_process")


def design_snapshot(model: OpticalModel) -> dict:
    """What the background tools read of a model, as JSON-friendly data: the bench and the
    named designs. It is a copy, so it stays as it is while the model is edited."""
    return {
        "state": state_to_dict(model.state),
        "named_designs": [
            {"name": design.name, "note": design.note, "state": state_to_dict(design.state)}
            for design in model.named_designs
        ],
    }


class ToolProcess:
    """Runs background tools in a worker process, one at a time.

    ``call`` and ``close`` may be called from any thread. ``call`` waits for the answer, so
    the window's thread must not call it.
    """

    def __init__(self) -> None:
        self._worker = WorkerProcess(WORKER_COMMAND, "The process that runs analyses stopped")
        self._turn = threading.Lock()  # held by the call the worker is busy with
        self._closed = False

    def call(self, tool_name: str, arguments: dict, design: dict, timeout_s: float) -> object:
        """Run a tool on a design (``design_snapshot`` data) and return its result.

        Raises
        ------
        ValueError
            If the tool reports a problem, or there is no answer within ``timeout_s``
            seconds (counting any wait for an earlier call to finish).
        RuntimeError
            If the tool failed, or the worker stopped.
        """
        too_long = ValueError(
            f"{tool_name} did not finish within {timeout_s:.0f} s and was given up: ask for "
            "less (e.g. fewer pixels or points), or wait for earlier calls to finish"
        )
        deadline = time.monotonic() + timeout_s
        if not self._turn.acquire(timeout=timeout_s):
            raise too_long
        try:
            if self._closed:
                raise RuntimeError("The RayCrafter window is closing")
            request = {"tool": tool_name, "arguments": arguments, "design": design}
            reply = self._worker.exchange(request, max(deadline - time.monotonic(), 0.0))
        except TimeoutError as error:
            raise too_long from error
        finally:
            self._turn.release()
        if "refused" in reply:
            raise ValueError(reply["refused"])
        if "error" in reply:
            raise RuntimeError(reply["error"])
        return decode_result(reply["result"])

    def close(self) -> None:
        """Stop the worker, even in the middle of a call, and start no more."""
        self._closed = True
        self._worker.close()


def run_tool(tools: DesignTools, request: dict) -> dict:
    """The worker's reply to one request: put the design on ``tools``' model and run the tool."""
    if request["tool"] not in BACKGROUND_TOOL_NAMES:
        raise ValueError(f"{request['tool']!r} is not run in the background")
    design = request["design"]
    tools.model.state = state_from_dict(design["state"])
    tools.model.named_designs = [
        NamedDesign(each["name"], each["note"], state_from_dict(each["state"]))
        for each in design["named_designs"]
    ]
    try:
        result = getattr(tools, request["tool"])(**request["arguments"])
    except ValueError as error:  # a request that makes no sense; the message is for the agent
        return {"refused": str(error)}
    return {"result": encode_result(result)}


def serve(requests: TextIO, replies: TextIO) -> None:
    """The worker's loop: answer each line of ``requests``, until they end."""
    tools = DesignTools(OpticalModel(empty=True))
    answer_requests(requests, replies, lambda request: run_tool(tools, request))


if __name__ == "__main__":
    run_worker(serve)
