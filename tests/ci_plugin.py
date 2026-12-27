"""What the tests need on GitHub's machines (CI) only: a part of the suite, and a memory log.

- ``RAYCRAFTER_TEST_PART=2/4`` runs the second of four parts of the test files. Every file is in exactly
  one part, so the four parts together are the whole suite.
- With ``CI`` set, the memory that is left and the largest processes are printed about every half
  minute. A machine that runs out of memory stops without a word, and this shows what filled it.
"""

from __future__ import annotations

import os
import time
from collections.abc import Sequence
from pathlib import Path

PART_VARIABLE = "RAYCRAFTER_TEST_PART"
SECONDS_BETWEEN_LINES = 30.0


def files_of_part(files: Sequence[str], part: str) -> set[str]:
    """The files of one part, e.g. "2/4": every fourth file, from the second on. Neighbours in the
    alphabet, which often test the same slow thing, go to different parts.

    Raises
    ------
    ValueError
        If ``part`` is not such a text.
    """
    number, _, count = part.partition("/")
    if not (number.isdigit() and count.isdigit() and 1 <= int(number) <= int(count)):
        raise ValueError(f"{PART_VARIABLE} must be like 2/4, not {part!r}")
    return set(sorted(set(files))[int(number) - 1 :: int(count)])


def memory_line(proc: Path = Path("/proc")) -> str:
    """The memory left and the three largest processes, from Linux's ``/proc``."""
    fields = dict(
        line.split(":", 1) for line in (proc / "meminfo").read_text().splitlines() if ":" in line
    )
    left_gb = int(fields["MemAvailable"].split()[0]) / 1e6
    sizes = []
    for folder in proc.iterdir():
        if not folder.name.isdigit():
            continue
        try:
            status = dict(
                line.split(":", 1)
                for line in (folder / "status").read_text().splitlines()
                if ":" in line
            )
            sizes.append(
                (int(status["VmRSS"].split()[0]) / 1e6, f"{status['Name'].strip()} {folder.name}")
            )
        except (OSError, KeyError):  # it has ended meanwhile, or is the system's own
            continue
    largest = ", ".join(f"{name} {size:.1f}" for size, name in sorted(sizes, reverse=True)[:3])
    return f"[memory] {left_gb:.1f} GB left; largest (GB): {largest}"


class MemoryLog:
    """Prints ``memory_line`` now and then while results come in."""

    def __init__(self) -> None:
        self._last = 0.0

    def pytest_runtest_logreport(self, report) -> None:
        """Called for each result, in the process that prints."""
        if time.monotonic() - self._last > SECONDS_BETWEEN_LINES:
            self._last = time.monotonic()
            print(f"\n{memory_line()}", flush=True)


def pytest_configure(config) -> None:
    """Log the memory on CI, once: not in the workers, whose output is not shown."""
    is_worker = hasattr(config, "workerinput")
    if os.environ.get("CI") and Path("/proc/meminfo").exists() and not is_worker:
        config.pluginmanager.register(MemoryLog(), "memory log")


def pytest_collection_modifyitems(config, items) -> None:
    """Keep only the files of the part asked for."""
    part = os.environ.get(PART_VARIABLE)
    if not part:
        return
    chosen = files_of_part([str(item.path) for item in items], part)
    config.hook.pytest_deselected(items=[item for item in items if str(item.path) not in chosen])
    items[:] = [item for item in items if str(item.path) in chosen]
