"""Shares slow work between the cores of the computer (#644), for searches and tolerance analyses.

``in_order(function, context, items)`` gives ``function(context, item)`` for each item, in the order of
the items, as a plain loop would. Inside ``with between_cores():`` the items are worked on by a few
worker processes; outside it, in a worker, or where the computer has no core or memory to spare, they
are worked on one after another in this process. The results are the same in either case, so what a
search finds does not depend on the computer.

**Processes, not threads**: on an Apple M2 blocks of traced rays took 1/2.2 of the time with three
processes, and with four threads 1/1.6, as Python runs only one thread's own code at a time.
A whole relay search of up to six lenses took 347 s with three workers and 691 s with none.

**How many** (``workers_wanted``): a fast core stays free for the window, and each worker needs
``MEMORY_EACH`` of memory that is free when the work starts. ``RAYCRAFTER_CORES`` in the environment
sets the number of cores to use instead (1: no workers).

A worker is ``python -m raycrafter.core.sharing_worker``, fed by pickles through its standard input. It
ends when that does, so it does not outlive this process even if this is killed (why not
``multiprocessing``: see ``raycrafter.worker_process``). If one is lost, what is left is done here.
"""

from __future__ import annotations

import contextlib
import itertools
import os
import pickle
import queue
import subprocess
import sys
import time
from collections import deque
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from contextvars import ContextVar
from typing import IO, Any, TypeVar

import psutil

CORES_VARIABLE = "RAYCRAFTER_CORES"
WORKER_VARIABLE = "RAYCRAFTER_IS_WORKER"
GIGABYTE = 1024**3
MEMORY_EACH = 0.5 * GIGABYTE  # measured: 0.35 tracing rays, up to 0.53 simulating builds
MEMORY_KEPT_FREE = 0.5 * GIGABYTE
MOST_WORKERS = 12  # what is not shared out takes most of the time long before this
WORTH_STARTING_S = 6.0  # work shorter than this is not worth starting workers for (some 2 s)
AHEAD_PER_WORKER = 2  # items handed out before the results of those before them are asked for

Context = TypeVar("Context")
Item = TypeVar("Item")
Result = TypeVar("Result")


class WorkerLost(Exception):
    """A worker process ended before it had answered."""


def fast_cores() -> int:
    """The cores worth a worker each: no slow ("efficiency") cores of an Apple chip, and no second
    thread of a core, and only those that this process may use."""
    count = psutil.cpu_count(logical=False) or os.cpu_count() or 1
    if sys.platform == "darwin":
        with contextlib.suppress(OSError, ValueError, subprocess.SubprocessError):
            asked = ["/usr/sbin/sysctl", "-n", "hw.perflevel0.physicalcpu"]
            said = subprocess.run(asked, capture_output=True, text=True, timeout=5, check=True)
            count = int(said.stdout)
    if hasattr(os, "sched_getaffinity"):  # a container or a batch queue may allow fewer
        count = min(count, len(os.sched_getaffinity(0)))
    return max(count, 1)


def is_worker() -> bool:
    """True in a worker process, whose neighbours use the other cores."""
    return bool(os.environ.get(WORKER_VARIABLE))


def workers_wanted() -> int:
    """How many worker processes to start now; 0 to do the work here."""
    if is_worker():
        return 0
    asked = os.environ.get(CORES_VARIABLE, "")
    if asked.isdecimal():
        return int(asked) if int(asked) > 1 else 0
    spare = psutil.virtual_memory().available - MEMORY_KEPT_FREE
    workers = min(fast_cores() - 1, int(spare // MEMORY_EACH), MOST_WORKERS)
    return workers if workers > 1 else 0  # one alone gains nothing


def send(pipe: IO[bytes], message: bytes) -> None:
    pipe.write(len(message).to_bytes(8, "big") + message)
    pipe.flush()


def receive(pipe: IO[bytes]) -> bytes | None:
    """The next message, or None once the other end has gone."""
    length = pipe.read(8)
    if len(length) < 8:
        return None
    message = pipe.read(int.from_bytes(length, "big"))
    return message if len(message) == int.from_bytes(length, "big") else None


class _Worker:
    """One worker process, and which context it has."""

    def __init__(self) -> None:
        # One thread each: together they use the cores already
        one = dict.fromkeys(
            (
                "OMP_NUM_THREADS",
                "OPENBLAS_NUM_THREADS",
                "MKL_NUM_THREADS",
                "VECLIB_MAXIMUM_THREADS",
            ),
            "1",
        )
        self.process = subprocess.Popen(
            [sys.executable, "-P", "-m", "raycrafter.core.sharing_worker"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            env={**os.environ, **one, WORKER_VARIABLE: "1"},
        )
        self.context_number = -1

    def answer(self, number: int, shared: bytes, item: bytes) -> Any:
        """``function(context, item)``, worked out there. What it raises is raised here."""
        assert self.process.stdin is not None and self.process.stdout is not None
        try:
            if number != self.context_number:
                send(self.process.stdin, b"c" + shared)
                self.context_number = number
            send(self.process.stdin, b"i" + item)
            reply = receive(self.process.stdout)
        except (OSError, ValueError) as error:  # the pipe broke, or was closed while in use
            raise WorkerLost from error
        if reply is None:
            raise WorkerLost
        is_result, value = pickle.loads(reply)
        if not is_result:
            raise value
        return value

    def close(self) -> None:
        self.process.kill()
        self.process.wait(5.0)
        for pipe in (self.process.stdin, self.process.stdout):
            if pipe is not None:
                with contextlib.suppress(OSError):  # unsent bytes cannot be flushed to it
                    pipe.close()


class _Pool:
    """The workers of one ``between_cores``; they are started when first worth it."""

    def __init__(self) -> None:
        self.workers: list[_Worker] = []
        self.is_usable = True  # until it turns out that there are none, or one is lost
        self._idle: queue.SimpleQueue[_Worker] = queue.SimpleQueue()
        self._threads: ThreadPoolExecutor | None = None
        self._numbers = itertools.count()

    def start(self) -> bool:
        """True if there are workers, started now if need be."""
        if self.is_usable and not self.workers:
            try:
                for _ in range(workers_wanted()):
                    self.workers.append(_Worker())
            except OSError:  # no more processes allowed
                self.is_usable = False
            self.is_usable = self.is_usable and bool(self.workers)
            if self.is_usable:
                for worker in self.workers:
                    self._idle.put(worker)
                self._threads = ThreadPoolExecutor(len(self.workers), "work-sharing")
        return self.is_usable

    def next_number(self) -> int:
        return next(self._numbers)

    def submit(self, number: int, shared: bytes, item: bytes) -> Future:
        assert self._threads is not None
        return self._threads.submit(self._ask, number, shared, item)

    def _ask(self, number: int, shared: bytes, item: bytes) -> Any:
        if not self.is_usable:
            raise WorkerLost
        worker = self._idle.get()
        try:
            return worker.answer(number, shared, item)
        except WorkerLost:
            self.is_usable = False
            raise
        finally:
            self._idle.put(worker)

    def close(self) -> None:
        self.is_usable = False
        for worker in self.workers:
            worker.close()
        if self._threads is not None:
            self._threads.shutdown(cancel_futures=True)


_pool: ContextVar[_Pool | None] = ContextVar("work_sharing_pool", default=None)


@contextlib.contextmanager
def between_cores() -> Iterator[None]:
    """Within this, ``in_order`` shares its items between worker processes. They end with it. Inside
    another one it changes nothing."""
    if _pool.get() is not None:
        yield
        return
    pool = _Pool()
    token = _pool.set(pool)
    try:
        yield
    finally:
        _pool.reset(token)
        pool.close()


def is_sharing() -> bool:
    """True if ``in_order`` has worker processes at hand here. (None are started before work that is
    worth it.)"""
    pool = _pool.get()
    return pool is not None and pool.is_usable and bool(pool.workers)


def in_order(
    function: Callable[[Context, Item], Result], context: Context, items: Iterable[Item]
) -> Iterator[Result]:
    """``function(context, item)`` for each of ``items``, in their order (module docstring).

    Some items are worked on before the results before them are taken, so leave the loop to give the
    rest up. What the function raises is raised when its result would be next.

    Parameters
    ----------
    function : callable
        At the top level of a module, so that a worker can import it. It must change nothing that
        is used elsewhere: in a worker it has copies.
    context : object
        What is the same for all items; it is sent to each worker once.
    items : iterable
        Worth some 50 ms of work each, or more.
    """
    waiting = list(items)
    pool = _pool.get()
    done = 0
    if pool is not None and not pool.workers and pool.is_usable:
        started = (
            time.monotonic()
        )  # the first tells whether the others are worth starting workers for
        while done < len(waiting):
            yield function(context, waiting[done])
            done += 1
            each_s = (time.monotonic() - started) / done
            if each_s * (len(waiting) - done) > WORTH_STARTING_S:
                break
    if pool is None or len(waiting) - done < 2 or not pool.workers and not pool.start():
        for item in waiting[done:]:
            yield function(context, item)
        return
    yield from _shared(pool, function, context, waiting[done:])


def _shared(
    pool: _Pool, function: Callable[[Any, Any], Any], context: Any, items: list[Any]
) -> Iterator[Any]:
    number, shared = pool.next_number(), pickle.dumps((function, context), pickle.HIGHEST_PROTOCOL)
    ahead = AHEAD_PER_WORKER * len(pool.workers)
    handed_out: deque[Future] = deque()
    place = 0
    try:
        for item in items:
            while len(handed_out) < ahead and place < len(items):
                packed = pickle.dumps(items[place], pickle.HIGHEST_PROTOCOL)
                handed_out.append(pool.submit(number, shared, packed))
                place += 1
            try:
                result = handed_out.popleft().result()
            except WorkerLost:
                result = function(context, item)
            yield result
    finally:
        for each in handed_out:
            each.cancel()
