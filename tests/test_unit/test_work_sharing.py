"""Work shared between worker processes (#644): the same results in the same order, whatever happens."""

import os
import subprocess
import sys
import time
from collections import namedtuple
from dataclasses import replace
from pathlib import Path

import numpy as np
import psutil
import pytest

from raycrafter.core import work_sharing
from raycrafter.core.expander_search import find_beam_expanders
from raycrafter.core.relay_search import find_scan_relays
from raycrafter.core.tolerance_analyses import run_tolerance_analysis
from raycrafter.core.tolerances import with_tolerances
from raycrafter.core.work_sharing import between_cores, in_order, workers_wanted
from tests.small_expander_table import small_expander_catalog
from tests.small_relay_table import small_relay_catalog
from tests.test_unit.test_beam_expander_search import ASKED as EXPANDER_ASKED
from tests.test_unit.test_relay_search import ASKED
from tests.test_unit.test_tolerance_analyses import doublet_pair_state


def times(factor, number):
    """An item that takes a while, the first ones longest, so that they are not done in order."""
    time.sleep(0.02 * (number % 3 == 0))
    return factor * number, os.getpid()


def rest(_context, seconds):
    time.sleep(seconds)
    return seconds


def refuse_three(_context, number):
    if number == 3:
        raise ValueError("not three")
    return number


def die_in_a_worker(_context, number):
    if work_sharing.is_worker() and number == 2:
        os._exit(1)
    return number


@pytest.fixture(autouse=True)
def tests_on_the_path(monkeypatch):
    """A worker imports these tests' functions, and not every installation has the repository on its
    path."""
    monkeypatch.setenv("PYTHONPATH", str(Path(__file__).parents[2]), prepend=os.pathsep)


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


def test_after_a_worker_is_lost_the_others_end(two_workers):
    here = psutil.Process()
    before = len(here.children())
    assert list(in_order(die_in_a_worker, None, range(9))) == list(range(9))
    assert work_sharing.workers_at_work() == 0 and len(here.children()) == before


def test_workers_end_with_the_block(monkeypatch):
    monkeypatch.setenv(work_sharing.CORES_VARIABLE, "2")
    monkeypatch.setattr(work_sharing, "WORTH_STARTING_S", -1.0)
    here = psutil.Process()
    before = len(here.children())
    with between_cores():
        results = in_order(times, 1, range(40))
        assert [next(results)[0] for _ in range(3)] == [0, 1, 2]
        assert len(here.children()) == before + 2
    assert len(here.children()) == before
    assert [value for value, _ in results] == list(range(3, 40))  # the rest is done here


def test_a_stop_ends_the_wait_for_a_result(two_workers):
    began = time.monotonic()
    results = in_order(rest, None, [0.0, 0.0, 30.0, 30.0], lambda: time.monotonic() > began + 6.0)
    assert list(results) == [0.0, 0.0]
    assert time.monotonic() - began < 15.0


def test_workers_with_other_code_are_not_used(two_workers, monkeypatch):
    """The files were changed after this process had read them."""
    now = work_sharing.made_with_now()
    monkeypatch.setattr(work_sharing, "made_with_now", lambda: replace(now, code="older"))
    found = list(in_order(times, 10, range(6)))
    assert found == [(10 * number, os.getpid()) for number in range(6)]


def test_free_memory_is_looked_at_again_later(monkeypatch):
    monkeypatch.delenv(work_sharing.CORES_VARIABLE, raising=False)
    monkeypatch.setattr(work_sharing, "WORTH_STARTING_S", -1.0)
    monkeypatch.setattr(work_sharing, "fast_cores", lambda: 3)
    monkeypatch.setattr(work_sharing, "free_memory", lambda: 0.0)
    with between_cores():
        list(in_order(times, 1, range(3)))
        monkeypatch.setattr(work_sharing, "free_memory", lambda: 8.0 * work_sharing.GIGABYTE)
        list(in_order(times, 1, range(3)))
        assert work_sharing.workers_at_work() == 0  # not every time: it takes a moment
        monkeypatch.setattr(work_sharing, "LOOK_AGAIN_S", 0.0)
        work_sharing._pool.get()._look_again = 0.0
        list(in_order(times, 1, range(3)))
        assert work_sharing.workers_at_work() == 2


def test_the_limits_of_a_container_count(monkeypatch, tmp_path):
    monkeypatch.setattr(work_sharing, "CONTROL_GROUP", tmp_path)
    cores, free = work_sharing.fast_cores(), work_sharing.free_memory()
    assert cores >= 1 and free > 0
    (tmp_path / "cpu.max").write_text("max 100000\n")
    (tmp_path / "memory.max").write_text("max\n")
    (tmp_path / "memory.current").write_text("200\n")
    assert work_sharing.fast_cores() == cores
    (tmp_path / "cpu.max").write_text("100000 100000\n")
    (tmp_path / "memory.max").write_text("1200\n")
    assert work_sharing.fast_cores() == 1 and work_sharing.free_memory() == 1000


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


def _assert_same(found, expected, where="result"):
    """The same but for rounding: a worker may add up a matrix product in another order than this
    process does, with fewer threads, which changes the tenth digit on some machines."""
    if isinstance(expected, dict):
        assert found.keys() == expected.keys(), where
        for key, value in expected.items():
            _assert_same(found[key], value, f"{where}.{key}")
    elif isinstance(expected, (list, tuple)):
        assert len(found) == len(expected), where
        for number, value in enumerate(expected):
            _assert_same(found[number], value, f"{where}[{number}]")
    elif isinstance(expected, float):
        assert found == pytest.approx(expected, rel=1e-7, abs=1e-10, nan_ok=True), where
    else:
        assert found == expected, where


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
    _assert_same(_figures(find_scan_relays(asked, small_relay_catalog())), alone)


def test_a_beam_expander_search_finds_the_same_with_and_without_workers(monkeypatch):
    asked = replace(EXPANDER_ASKED, as_built=True, as_built_builds=10)
    alone = _figures(find_beam_expanders(asked, small_expander_catalog()))
    monkeypatch.setenv(work_sharing.CORES_VARIABLE, "3")
    monkeypatch.setattr(work_sharing, "WORTH_STARTING_S", -1.0)
    _assert_same(_figures(find_beam_expanders(asked, small_expander_catalog())), alone)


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
