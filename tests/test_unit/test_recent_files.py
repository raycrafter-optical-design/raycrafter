"""The list behind File > Open Recent."""

import pytest

from raycrafter.gui import recent_files


@pytest.fixture(autouse=True)
def list_path(monkeypatch, tmp_path):
    path = tmp_path / "settings" / "recent_files.json"  # a folder that does not exist yet
    monkeypatch.setenv(recent_files.RECENT_FILES_VARIABLE, str(path))
    return path


def test_newest_first_without_repeats_and_no_more_than_the_maximum(tmp_path):
    assert recent_files.read_recent_files() == []
    paths = [tmp_path / f"{number}.raycrafter" for number in range(7)]
    for path in paths:
        recent_files.add_recent_file(path)
    assert recent_files.MAX_RECENT_FILES == 5
    assert recent_files.read_recent_files() == paths[:1:-1]  # 6, 5, 4, 3, 2

    recent_files.add_recent_file(str(paths[3]))  # used again: moves up, listed once
    assert recent_files.read_recent_files() == [paths[3], paths[6], paths[5], paths[4], paths[2]]


def test_relative_paths_are_listed_in_full(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    recent_files.add_recent_file("design.raycrafter")
    assert recent_files.read_recent_files() == [tmp_path / "design.raycrafter"]


def test_missing_files_are_removed_for_good(tmp_path):
    kept, deleted = tmp_path / "kept.raycrafter", tmp_path / "deleted.raycrafter"
    for path in (kept, deleted):
        path.write_text("")
        recent_files.add_recent_file(path)
    deleted.unlink()

    assert recent_files.remove_missing_files() == [kept]
    deleted.write_text("")  # coming back does not list it again
    assert recent_files.read_recent_files() == [kept]


@pytest.mark.parametrize("contents", ["not JSON", '{"a": 1}', "[1, null]"])
def test_a_damaged_list_counts_as_empty(list_path, contents):
    list_path.parent.mkdir()
    list_path.write_text(contents)
    assert recent_files.read_recent_files() == []


def test_a_list_that_cannot_be_written_is_passed_over(list_path, tmp_path):
    list_path.mkdir(parents=True)  # a folder where the file should be
    recent_files.add_recent_file(tmp_path / "design.raycrafter")
    assert recent_files.read_recent_files() == []
