"""Work shared between worker processes (#644): the same results in the same order, whatever happens."""

import os
import subprocess
import sys
import time
from collections import namedtuple
from dataclasses import replace

import numpy as np
import psutil
import pytest

from raycrafter.core import work_sharing
from raycrafter.core.relay_search import find_scan_relays
from raycrafter.core.tolerance_analyses import run_tolerance_analysis
from raycrafter.core.tolerances import with_tolerances
from raycrafter.core.work_sharing import between_cores, in_order, workers_wanted
from tests.small_relay_table import small_relay_catalog
from tests.test_unit.test_relay_search import ASKED
from tests.test_unit.test_tolerance_analyses import doublet_pair_state


def times(factor, number):
    """An item that takes a while, the first ones longest, so that they are not done in order."""
    time.sleep(0.02 * (number % 3 == 0))
    return factor * number, os.getpid()


def refuse_three(_context, number):
    if number == 3:
        raise ValueError("not three")
    return number


def die_in_a_worker(_context, number):
    if work_sharing.is_worker() and number == 2:
        os._exit(1)
    return number


@pytest.fixture
def two_workers(monkeypatch):
    """Two workers, started for any work however short."""
    monkeypatch.setenv(work_sharing.CORES_VARIABLE, "2")
    monkeypatch.setattr(work_sharing, "WORTH_STARTING_S", -1.0)
    with between_cores():
        yield


def test_results_come_in_order_and_from_both_workers(two_workers):
    found = list(in_order(times, 10, range(12)))
    assert [value for value, _ in found] == [10 * number for number in range(12)]
    assert len({process for _, process in found[1:]} - {os.getpid()}) == 2
    # Another context afterwards: none of the first is left
    assert [value for value, _ in in_order(times, 7, range(5))] == [0, 7, 14, 21, 28]


def test_what_an_item_raises_is_raised_in_its_place(two_workers):
    results = in_order(refuse_three, None, range(8))
    assert [next(results) for _ in range(3)] == [0, 1, 2]
    with pytest.raises(ValueError, match="not three"):
        next(results)
    assert list(in_order(refuse_three, None, [4, 5, 6])) == [4, 5, 6]  # the workers go on


def test_a_loop_may_be_left_early(two_workers):
    for value, _ in in_order(times, 1, range(50)):
        if value == 4:
            break
    assert [value for value, _ in in_order(times, 2, range(4))] == [0, 2, 4, 6]


def test_when_a_worker_is_lost_the_rest_is_done_here(two_workers):
    assert list(in_order(die_in_a_worker, None, range(9))) == list(range(9))
    assert list(in_order(die_in_a_worker, None, range(5))) == list(range(5))


def test_without_sharing_it_is_a_plain_loop():
    assert {process for _, process in in_order(times, 1, range(4))} == {os.getpid()}


def test_short_work_starts_no_workers(monkeypatch):
    monkeypatch.setenv(work_sharing.CORES_VARIABLE, "4")
    with between_cores():
        assert {process for _, process in in_order(times, 1, range(6))} == {os.getpid()}


Memory = namedtuple("Memory", "available")


@pytest.mark.parametrize(
    ("cores", "free_gb", "expected"),
    [
        (4, 32.0, 3),  # a core is left for the window
        (16, 64.0, work_sharing.MOST_WORKERS),
        (16, 3.0, 5),  # as many as the free memory holds
        (4, 1.0, 0),  # one worker alone gains nothing
        (2, 32.0, 0),
        (1, 32.0, 0),
    ],
)
def test_the_number_of_workers_follows_the_cores_and_the_free_memory(
    monkeypatch, cores, free_gb, expected
):
    monkeypatch.delenv(work_sharing.CORES_VARIABLE, raising=False)
    monkeypatch.setattr(work_sharing, "fast_cores", lambda: cores)
    free = Memory(free_gb * work_sharing.GIGABYTE)
    monkeypatch.setattr(psutil, "virtual_memory", lambda: free)
    assert workers_wanted() == expected


def test_the_number_can_be_asked_for_and_a_worker_has_none(monkeypatch):
    monkeypatch.setenv(work_sharing.CORES_VARIABLE, "5")
    assert workers_wanted() == 5
    monkeypatch.setenv(work_sharing.CORES_VARIABLE, "1")
    assert workers_wanted() == 0
    monkeypatch.setenv(work_sharing.CORES_VARIABLE, "5")
    monkeypatch.setenv(work_sharing.WORKER_VARIABLE, "1")
    assert workers_wanted() == 0
    assert work_sharing.fast_cores() >= 1


def test_a_worker_ends_when_this_process_is_killed():
    """In the middle of an item too: it must not go on by itself."""
    code = (
        "from raycrafter.core import work_sharing as sharing\n"
        "pool = sharing._Pool(); pool.start(); sharing._pool.set(pool)\n"
        "print(*[each.process.pid for each in pool.workers], flush=True)\n"
        "list(sharing.in_order(exec, 'import time; time.sleep(60)', [{}, {}, {}]))\n"
    )
    parent = subprocess.Popen(
        [sys.executable, "-c", code],
        stdout=subprocess.PIPE,
        text=True,
        env={**os.environ, work_sharing.CORES_VARIABLE: "2"},
    )
    assert parent.stdout is not None
    workers = [int(each) for each in parent.stdout.readline().split()]
    time.sleep(3.0)  # until they are at work
    assert all(map(psutil.pid_exists, workers)) and len(workers) == 2
    parent.kill()
    parent.wait()
    parent.stdout.close()
    until = time.monotonic() + 20.0
    while any(map(psutil.pid_exists, workers)) and time.monotonic() < until:
        time.sleep(0.1)
    assert not any(map(psutil.pid_exists, workers))


def _figures(result):
    """All that a search found, but for the time it took."""
    plain = result.to_plain()
    plain.pop("seconds", None)
    return plain


def test_a_relay_search_finds_the_same_with_and_without_workers(monkeypatch):
    asked = replace(
        ASKED,
        wavelengths_nm=[900.0, 1000.0],
        most_lenses=4,
        as_built=True,
        as_built_builds=10,
    )
    alone = _figures(find_scan_relays(asked, small_relay_catalog()))
    monkeypatch.setenv(work_sharing.CORES_VARIABLE, "3")
    monkeypatch.setattr(work_sharing, "WORTH_STARTING_S", -1.0)
    assert _figures(find_scan_relays(asked, small_relay_catalog())) == alone


def test_a_tolerance_analysis_gives_the_same_with_and_without_workers(monkeypatch):
    state = with_tolerances(doublet_pair_state(), {"monte_carlo_builds": 8})
    alone = run_tolerance_analysis(state)
    monkeypatch.setenv(work_sharing.CORES_VARIABLE, "3")
    monkeypatch.setattr(work_sharing, "WORTH_STARTING_S", -1.0)
    shared = run_tolerance_analysis(state)
    assert shared.monte_carlo is not None and alone.monte_carlo is not None
    np.testing.assert_array_equal(shared.monte_carlo.strehls, alone.monte_carlo.strehls)
    assert [repr(row) for row in shared.sensitivity] == [repr(row) for row in alone.sensitivity]
    assert [repr(each) for each in shared.holder_limits] == [repr(e) for e in alone.holder_limits]
    assert repr(shared.adjustments) == repr(alone.adjustments)
