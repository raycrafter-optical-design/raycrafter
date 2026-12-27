"""The whole suite is run on CI in parts: none of it may be left out."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from tests.ci_plugin import files_of_part, memory_line

WORKFLOW = Path(__file__).parents[2] / ".github/workflows/test_and_deploy.yml"


@pytest.mark.parametrize("count", [1, 2, 4, 7])
def test_every_file_is_in_exactly_one_part(count: int) -> None:
    files = [f"tests/test_{number}.py" for number in range(23)]
    parts = [files_of_part(files, f"{number}/{count}") for number in range(1, count + 1)]
    assert sorted(file for part in parts for file in part) == sorted(files)
    assert max(map(len, parts)) - min(map(len, parts)) <= 1


@pytest.mark.parametrize("part", ["0/4", "5/4", "2", "a/b", "-1/4"])
def test_a_part_that_cannot_be_is_refused(part: str) -> None:
    with pytest.raises(ValueError, match="2/4"):
        files_of_part(["a"], part)


def test_ci_runs_all_the_parts() -> None:
    parts = yaml.safe_load(WORKFLOW.read_text())["jobs"]["test"]["strategy"]["matrix"]["part"]
    count = len(parts)
    assert parts == [f"{number}/{count}" for number in range(1, count + 1)]


def test_the_memory_line_names_the_largest_process(tmp_path) -> None:
    (tmp_path / "meminfo").write_text("MemTotal: 16000000 kB\nMemAvailable: 3100000 kB\n")
    for number, size in ((10, 200_000), (11, 5_000_000)):
        (tmp_path / str(number)).mkdir()
        (tmp_path / str(number) / "status").write_text(f"Name:\tpython\nVmRSS:\t{size} kB\n")
    assert memory_line(tmp_path) == (
        "[memory] 3.1 GB left; largest (GB): python 11 5.0, python 10 0.2"
    )
