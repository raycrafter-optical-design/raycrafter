"""A second Python process that does slow work, so that the window is not slowed (#68, #127).

A background *thread* would not do: Python runs only one thread's code at a time, so the
window's redraws during a drag stalled for up to 100 ms while a thread was working. A
separate process runs on its own, and leaves them as they were.

``WorkerProcess`` is RayCrafter's end: it starts one worker (a module run with ``python -m``)
when first asked for something, and keeps it, as starting one takes a couple of seconds (it
loads Optiland). A request goes to the worker's standard input as a line of JSON, and the reply
comes back on its standard output as another. ``run_worker`` is the worker's end. The worker
ends when its input does, so it does not outlive RayCrafter, even if RayCrafter is killed.
(``multiprocessing`` is not used: it runs the program's main script again in the worker, and
its pool workers are left behind when the program is killed.)

The users are ``raycrafter.report.report_process`` (reports) and
``raycrafter.control.tool_process`` (agents' analyses), and ``raycrafter.control.background_jobs``
(tolerance analyses for agents, and searches for the best gaps).
"""

from __future__ import annotations

import contextlib
import json
import os
import subprocess
import sys
import threading
from collections.abc import Callable
from typing import TextIO

CLOSE_TIMEOUT_S = 5.0  # how long to wait for a killed worker to be gone
PROGRESS_PREFIX = '{"progress": '  # how a progress line starts (``progress_line``)


def worker_command(module_name: str) -> list[str]:
    """The command that runs a module as a worker."""
    # "-P" keeps the current folder off the worker's import path, as it is off RayCrafter's own.
    return [sys.executable, "-P", "-m", module_name]


class WorkerProcess:
    """Sends requests to a worker process, one at a time.

    ``exchange`` is meant to be called from one thread at a time, which waits for the reply
    without holding Python up. ``close`` may be called from any thread.

    Parameters
    ----------
    command : list of str
        The command that starts the worker (see ``worker_command``).
    stopped_message : str
        What to say if the worker stops before it has replied.
    """

    def __init__(self, command: list[str], stopped_message: str) -> None:
        self.command = command
        self.stopped_message = stopped_message
        self._process: subprocess.Popen[str] | None = None

    def exchange(
        self,
        request: dict,
        timeout_s: float | None = None,
        on_progress: Callable[[dict], None] | None = None,
    ) -> dict:
        """The worker's reply to a request; both are JSON-friendly dictionaries.

        A worker that takes long may send lines with a ``"progress"`` key before its reply
        (``progress_line``); each is given to ``on_progress``, if there is one, on this thread.

        Raises
        ------
        TimeoutError
            If there is no reply within ``timeout_s`` seconds. The worker is stopped.
        RuntimeError
            If the worker stopped. A new one is started for the next request.
        """
        self.start()
        process = self._process
        if process is None:  # closed by another thread at this very moment
            raise RuntimeError(self.stopped_message)
        assert process.stdin is not None and process.stdout is not None

        timed_out = threading.Event()

        def give_up() -> None:
            timed_out.set()
            process.kill()  # which ends the wait for its reply below

        timer = None
        if timeout_s is not None:
            timer = threading.Timer(timeout_s, give_up)
            timer.start()
        try:
            process.stdin.write(json.dumps(request) + "\n")
            process.stdin.flush()
            answer = process.stdout.readline()
            while answer.startswith(PROGRESS_PREFIX):
                if on_progress is not None:
                    on_progress(json.loads(answer))
                answer = process.stdout.readline()
        except (OSError, ValueError):  # the pipe broke, or was closed while in use
            answer = ""
        finally:
            if timer is not None:
                timer.cancel()
        if not answer.endswith("\n"):  # the output ended: the worker has gone
            self.close()
            if timed_out.is_set():
                raise TimeoutError(f"No reply within {timeout_s:g} s")
            raise RuntimeError(self.stopped_message)
        return json.loads(answer)

    def start(self) -> None:
        """Start the worker process now, if none runs, so that it is ready (it takes seconds to
        load Optiland) by the first request. It is not waited for."""
        if not self.is_running:
            self.close()
            self._start()

    @property
    def is_running(self) -> bool:
        """True if there is a worker process, and it has not ended."""
        return self._process is not None and self._process.poll() is None

    def close(self) -> None:
        """Stop the worker process, if there is one, even in the middle of a request."""
        process, self._process = self._process, None
        if process is None:
            return
        process.kill()
        process.wait(CLOSE_TIMEOUT_S)
        for pipe in (process.stdin, process.stdout):
            if pipe is not None:
                with contextlib.suppress(OSError):  # unsent text cannot be flushed to it
                    pipe.close()

    def _start(self) -> subprocess.Popen[str]:
        """Start a worker process with pipes to it."""
        self._process = subprocess.Popen(
            self.command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True
        )
        return self._process


def progress_line(fraction: float, text: str, **extra: object) -> str:
    """A line a worker sends before its reply to say how far it has got (0 to 1, and what it
    is doing), with any ``extra`` news (JSON-friendly); ``WorkerProcess.exchange`` tells it
    from the reply by its start."""
    return json.dumps({"progress": fraction, "text": text, **extra}) + "\n"


def answer_requests(requests: TextIO, replies: TextIO, answer: Callable[[dict], dict]) -> None:
    """The worker's loop: reply to each line of ``requests`` with ``answer`` of it, until they
    end. An exception becomes the reply ``{"error": message}``."""
    for line in requests:
        try:
            reply = answer(json.loads(line))
        except Exception as error:  # reported to RayCrafter; the worker carries on
            reply = {"error": f"{type(error).__name__}: {error}"}
        replies.write(json.dumps(reply) + "\n")
        replies.flush()


def run_worker(serve: Callable[[TextIO, TextIO], None]) -> None:
    """Run as a worker: ``serve(requests, replies)`` talks to RayCrafter on standard input
    and output."""
    # Keep the real standard output for the replies, and send anything a library prints to
    # standard error instead, where it cannot be mistaken for one.
    replies = os.fdopen(os.dup(sys.stdout.fileno()), "w")
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
    try:
        serve(sys.stdin, replies)
    except BrokenPipeError:
        pass  # RayCrafter has gone
