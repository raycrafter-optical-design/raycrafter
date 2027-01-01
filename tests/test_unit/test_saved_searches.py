"""The saved searches (#593): when one may stand in for a new search, and its files."""

from __future__ import annotations

import copy
import dataclasses
import gzip
import json
import math
import os
import shutil
import subprocess
import sys
from datetime import datetime

import pytest

from raycrafter import Bench
from raycrafter.core import (
    build_fingerprint,
    collection_adapter,
    expander_adapter,
    lens_swap_adapter,
    saved_searches,
    scan_lens_adapter,
    scan_relay_adapter,
    tube_lens_adapter,
)
from raycrafter.core.build_fingerprint import MadeWith, fingerprint_of, made_with_now
from raycrafter.core.design_fingerprint import fingerprint_of_plain, whole_fingerprint
from raycrafter.core.past_search_words import (
    found_words,
    said_values,
    value_pieces,
    when_in_list,
    when_in_sentence,
)
from raycrafter.core.saved_searches import (
    CATALOGUE_CHANGED,
    MOST_KEPT,
    NEWER_VERSION,
    OLDER_VERSION,
    STOPPED_EARLY,
    SavedSearch,
    counted_values,
    question_of,
    read_result,
    remove_search,
    save_search,
)
from raycrafter.core.search_form import CHOICE, JOINED, NUMBER, TICK
from raycrafter.core.state import LensCoating, new_element_id, state_from_dict, state_to_dict
from tests.test_unit.test_lens_swap import expander

MADE = MadeWith("0.1.9", "code", "catalogue")
FORMS = {
    "tube": (tube_lens_adapter.joined_form(), tube_lens_adapter.request_of),
    "scan": (scan_lens_adapter.joined_form(), scan_lens_adapter.request_of),
    "expander": (expander_adapter.joined_form(), expander_adapter.request_of),
    "relay": (scan_relay_adapter.joined_form(), scan_relay_adapter.request_of),
    "mirror": (scan_relay_adapter.joined_form(to_mirror=True), scan_relay_adapter.request_of),
    "detector": (collection_adapter.joined_form(), collection_adapter.scene_of),
}


def saved(question: str = "q", **changes) -> SavedSearch:
    """A search that was saved, with these changes."""
    whole = SavedSearch(
        search="tube lens",
        name="Tube lens",
        question=question,
        values={"focal_mm": 200.0},
        asked="f = 200 mm, 920 nm",
        said=(),
        made_with=MADE,
        is_stopped=False,
        designs=10,
        measure="Strehl ratio",
        best="0.93",
    )
    return dataclasses.replace(whole, **changes)


def another(box, value):
    """Another value for a box."""
    if box.kind == NUMBER:
        return value + 1.0
    if box.kind == TICK:
        return not value
    if box.kind in (CHOICE, JOINED):
        return next((each for each, _name in box.choices if each != value), value)
    return {**value, "width_mm": 77.0}


def variants(form):
    """The starting values, and these with each choice and switch the other way: what hides rows."""
    start = form.starting_values()
    yield start
    for row in form.every_row:
        if row.switch is not None:
            yield {**start, row.key: not start[row.key]}
        for box in row.boxes:
            for value, _name in box.choices:
                yield {**start, box.key: value}


# ------------------------------------------------------------------- the question


@pytest.mark.parametrize("name", FORMS)
def test_what_does_not_count_is_not_read_by_the_search(name):
    form, request_of = FORMS[name]
    checked = 0
    for values in variants(form):
        if form.problem(values)[0]:
            continue
        counted = counted_values(form, values)
        for row in form.every_row:
            for box in row.boxes:
                changed = {**values, box.key: another(box, values[box.key])}
                if box.key in counted or box.key == "own":  # which a maker's detector sets
                    continue
                assert request_of(changed) == request_of(values), box.key
                assert question_of(form, changed) == question_of(form, values), box.key
                checked += 1
    assert checked > 0


@pytest.mark.parametrize("name", FORMS)
def test_every_value_that_counts_makes_another_question(name):
    form, _request_of = FORMS[name]
    values = form.starting_values()
    counted = counted_values(form, values)
    asked = question_of(form, values)
    for row in form.every_row:
        if row.switch is not None:
            assert question_of(form, {**values, row.key: not values[row.key]}) != asked, row.key
        for box in row.boxes:
            if box.key in counted:
                changed = {**values, box.key: another(box, values[box.key])}
                assert question_of(form, changed) != asked, box.key


def test_five_and_five_point_nought_are_the_same_and_the_search_counts():
    form, _request_of = FORMS["tube"]
    values = {**form.starting_values(), "beam_mm": 5.0}
    assert question_of(form, {**values, "beam_mm": 5}) == question_of(form, values)
    assert question_of(form, json.loads(json.dumps(values))) == question_of(form, values)
    mirror, relay = FORMS["mirror"][0], FORMS["relay"][0]
    assert question_of(mirror, values | mirror.starting_values()) != question_of(
        relay, values | relay.starting_values()
    )
    renamed = dataclasses.replace(form, key="another search")
    assert question_of(renamed, values) != question_of(form, values)


def leaves(plain, path=()):
    """Where every single value of a design as plain data is."""
    parts = plain.items() if isinstance(plain, dict) else enumerate(plain)
    for key, value in parts:
        if isinstance(value, (dict, list, tuple)) and value:
            yield from leaves(value, (*path, key))
        else:
            yield (*path, key), value


def with_phantom():
    """A bench with what the searches that begin with it may read: a phantom with an emitter under an
    objective, a lens with a coating, a lock and a medium."""
    made = Bench(empty=True)
    made.set_finite_object(True)
    made.set_field_wavelengths([520.0])
    made.set_source_medium("WATER")
    made.add_objective(12.5, 0.8, 1.333, working_distance_mm=3.0)
    made.set_tissue_phantom("ZINTER_2011_LS100")
    made.set_emitter(depth_um=300.0)
    bench = made._state()
    lens = expander().elements[1]
    lens.coating, lens.locked_to_next, lens.medium_after = LensCoating("MgF2", 520.0), True, "WATER"
    bench.elements.append(lens)
    return bench


def test_every_single_value_on_the_bench_counts():
    bench = with_phantom()
    plain = json.loads(json.dumps(state_to_dict(bench)))
    whole, checked = whole_fingerprint(bench), set()
    for path, value in leaves(plain):
        if path[-1] == "element_id":
            continue
        changed = copy.deepcopy(plain)
        holder = changed
        for key in path[:-1]:
            holder = holder[key]
        is_number = isinstance(value, (int, float)) and not isinstance(value, bool)
        holder[path[-1]] = (
            not value
            if isinstance(value, bool)
            else (value * 1.001 + 0.001 if math.isfinite(value) else 100.0)
            if is_number
            else "another"
        )
        assert fingerprint_of_plain(changed) != whole, path
        checked.add(path[0])
    # What the searches that begin with the bench are known to read
    needed = {"elements", "fields", "image_z", "source_z", "source_medium", "tissue_phantom"}
    assert needed | {"emitter", "source_gap_locked"} <= checked


def test_the_bench_counts_in_the_question():
    bench = expander()
    form = lens_swap_adapter.joined_form(bench, 1)
    values = form.starting_values()
    asked = question_of(form, values, bench)
    assert question_of(form, values) != asked  # without a bench it is another search
    moved = copy.deepcopy(bench)
    moved.elements[1].z += 0.01
    assert question_of(form, values, moved) != asked
    locked = copy.deepcopy(bench)
    locked.elements[0].locked_to_next = not locked.elements[0].locked_to_next
    assert question_of(form, values, locked) != asked  # which ``design_fingerprint`` leaves out


def test_the_same_bench_read_again_is_the_same():
    bench = expander()
    again = state_from_dict(json.loads(json.dumps(state_to_dict(bench))))
    for element in again.elements:
        element.element_id = new_element_id()  # as each reading of a file gives it
    assert whole_fingerprint(again) == whole_fingerprint(bench)


# ------------------------------------------------------------------- what it was made with


def test_a_saved_search_answers_only_the_same_question_to_the_same_program():
    assert saved().answers("q", MADE)
    assert not saved().answers("another", MADE)
    assert not saved(is_stopped=True).answers("q", MADE)
    for part in ("version", "code", "catalogue"):
        assert not saved().answers("q", dataclasses.replace(MADE, **{part: "0.2.0"}))
    unknown = MadeWith("0.1.9", "", "catalogue")
    assert not saved(made_with=unknown).answers("q", unknown)  # nothing is known of either


def test_the_list_says_why_one_does_not_count():
    assert saved().marks(MADE) == []
    assert saved(is_stopped=True).marks(MADE) == [STOPPED_EARLY]
    assert saved().marks(dataclasses.replace(MADE, code="new")) == [OLDER_VERSION]
    assert saved().marks(dataclasses.replace(MADE, version="0.1.10")) == [OLDER_VERSION]
    assert saved().marks(dataclasses.replace(MADE, version="0.1.8")) == [NEWER_VERSION]
    assert saved().marks(dataclasses.replace(MADE, catalogue="new")) == [CATALOGUE_CHANGED]
    both = saved(is_stopped=True).marks(dataclasses.replace(MADE, code="new", catalogue="new"))
    assert both == [STOPPED_EARLY, OLDER_VERSION]


def test_any_change_to_a_file_changes_the_fingerprint(tmp_path):
    first, second = tmp_path / "a.py", tmp_path / "b.json"
    first.write_text("one")
    second.write_text("two")
    before = fingerprint_of(tmp_path, [first, second], ["optiland 0.7.1"])
    assert before == fingerprint_of(tmp_path, [second, first], ["optiland 0.7.1"])
    assert before != fingerprint_of(tmp_path, [first, second], ["optiland 0.7.2"])
    assert before != fingerprint_of(tmp_path, [first], ["optiland 0.7.1"])
    second.write_text("three")
    assert before != fingerprint_of(tmp_path, [first, second], ["optiland 0.7.1"])
    assert fingerprint_of(tmp_path, []) == ""
    assert fingerprint_of(tmp_path, [tmp_path / "gone"]) == ""


def test_the_code_and_the_catalogue_are_told_apart():
    now = made_with_now()
    assert now.is_known and now.code != now.catalogue
    assert "dev" not in now.version and "+" not in now.version
    names = {path.name for path in build_fingerprint._files_in(build_fingerprint.CATALOGUES)}
    assert {"thorlabs.json.gz", "edmund_optics.json.gz", "DFM1_M.json.gz"} <= names


def test_what_numba_compiles_while_a_search_runs_is_no_change_of_the_code(monkeypatch, tmp_path):
    monkeypatch.setattr(build_fingerprint, "PACKAGE", tmp_path)
    compiled = tmp_path / "core" / "__pycache__"
    compiled.mkdir(parents=True)
    (tmp_path / "core" / "trace.py").write_text("")
    (compiled / "trace.kernel-1.py312.1.nbc").write_text("")
    (compiled / "trace.kernel-1.py312.nbi").write_text("")
    assert [path.name for path in build_fingerprint._files_in(["core"])] == ["trace.py"]


def test_all_that_a_search_imports_is_in_the_fingerprint():
    """If this fails, a search uses code that ``build_fingerprint.SEARCH_CODE`` does not have: add it,
    or a saved result may be shown for a search that would now find something else."""
    told = (
        "import sys, raycrafter.control.lens_search_worker\n"
        "for name, module in list(sys.modules.items()):\n"
        "    if name.split('.')[0] == 'raycrafter': print(module.__file__)\n"
    )
    run = subprocess.run([sys.executable, "-c", told], capture_output=True, text=True, check=True)
    covered = {str(path) for path in build_fingerprint._files_in(build_fingerprint.SEARCH_CODE)}
    imported = {os.path.realpath(line) for line in run.stdout.split("\n") if line}
    # These four hold no more than names, colours and the version
    harmless = {"raycrafter/__init__.py", "_version.py", "control/__init__.py", "palette.py"}
    left = {path for path in imported - covered if not path.endswith(tuple(harmless))}
    assert len(imported) > 100 and not left


# ------------------------------------------------------------------- the files


def test_a_search_is_saved_and_read_again(private_saved_searches):
    result = {"report": {"radius": float("inf")}, "designs": {}, "bench": None}
    kept = save_search(saved(), result)
    assert kept is not None and kept.file.parent == private_saved_searches
    (listed,) = saved_searches.saved_searches()
    assert listed == kept and read_result(listed) == result
    assert saved_searches.remove_search(listed) and saved_searches.saved_searches() == []


def test_a_new_one_takes_the_place_of_the_same_question(private_saved_searches):
    save_search(saved(saved_at=1000.0), {})
    save_search(saved(saved_at=1500.0, is_stopped=True), {})  # does not replace a whole one
    save_search(saved("another", saved_at=2000.0), {})
    save_search(saved(saved_at=2500.0, made_with=dataclasses.replace(MADE, code="new")), {})
    times = [each.saved_at for each in saved_searches.saved_searches()]
    assert times == [2500.0, 2000.0, 1500.0, 1000.0]
    save_search(saved(saved_at=3000.0), {})
    assert [each.saved_at for each in saved_searches.saved_searches()] == [3000.0, 2500.0, 2000.0]


def test_the_oldest_goes_first(private_saved_searches):
    for number in range(MOST_KEPT + 3):
        save_search(saved(f"q{number}", saved_at=1000.0 + number), {})
    listed = saved_searches.saved_searches()
    assert len(listed) == MOST_KEPT == len(list(private_saved_searches.iterdir()))
    assert listed[0].question == f"q{MOST_KEPT + 2}" and listed[-1].question == "q3"


def test_a_damaged_file_is_passed_over(private_saved_searches, caplog):
    good = save_search(saved("good", saved_at=1000.0), {"report": 1})
    cut = save_search(saved("cut", saved_at=2000.0), {"report": "x" * 5000})
    cut.file.write_bytes(cut.file.read_bytes()[:-20])
    folder = private_saved_searches
    (folder / "20990101T000000_000000-aaaaaaaa.json.gz").write_bytes(b"no file of ours")
    (folder / "20990101T000000_000001-aaaaaaaa.json.gz").write_bytes(gzip.compress(b"[1, 2]\n{}"))
    (folder / "20990101T000000_000002-aaaaaaaa.json.gz").write_bytes(b"")
    other = gzip.compress(json.dumps({"format": 99}).encode())
    (folder / "20990101T000000_000003-aaaaaaaa.json.gz").write_bytes(other)
    for number, first_line in enumerate(('"text"', "3", "null"), start=4):  # JSON, but no search
        packed = gzip.compress(f"{first_line}\n{{}}".encode())
        (folder / f"20990101T000000_00000{number}-aaaaaaaa.json.gz").write_bytes(packed)
    assert "good" in [each.question for each in saved_searches.saved_searches()]
    assert caplog.records
    with pytest.raises(ValueError, match="cannot be read"):
        read_result(cut)
    good.file.unlink()
    with pytest.raises(ValueError, match="cannot be read"):
        read_result(good)
    assert saved_searches.clear_searches() and not list(folder.iterdir())


def test_a_folder_that_cannot_be_written_to_stops_nothing(monkeypatch, tmp_path):
    in_the_way = tmp_path / "a file"
    in_the_way.write_text("")
    monkeypatch.setenv(saved_searches.SAVED_SEARCHES_VARIABLE, str(in_the_way / "folder"))
    assert save_search(saved(), {}) is None
    assert saved_searches.saved_searches() == []


def test_a_full_disk_leaves_no_half_file(monkeypatch, private_saved_searches):
    save_search(saved(saved_at=1000.0), {})

    def full(*_paths):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(saved_searches.os, "replace", full)
    assert save_search(saved(saved_at=2000.0), {}) is None
    assert [each.saved_at for each in saved_searches.saved_searches()] == [1000.0]  # still there
    assert len(list(private_saved_searches.iterdir())) == 1


def test_what_a_killed_program_left_is_cleared_away(private_saved_searches):
    save_search(saved("one"), {})
    old, new = (private_saved_searches / f"{name}.unfinished" for name in ("old", "new"))
    old.write_text("")
    new.write_text("")  # another window is writing it
    os.utime(old, (1000.0, 1000.0))
    save_search(saved("two"), {})
    assert not old.exists() and new.exists()


def test_two_windows_that_save_at_once_lose_nothing(private_saved_searches):
    told = (
        "import sys, dataclasses\n"
        "from tests.test_unit.test_saved_searches import saved, save_search\n"
        "for n in range(12): assert save_search(saved(f'{sys.argv[1]} {n}'), {'n': n})\n"
    )
    runs = [subprocess.Popen([sys.executable, "-c", told, name]) for name in ("one", "two")]
    assert [run.wait() for run in runs] == [0, 0]
    questions = {each.question for each in saved_searches.saved_searches()}
    assert questions == {f"{name} {n}" for name in ("one", "two") for n in range(12)}


# ------------------------------------------------------------------- the words


def with_values(form, **changes) -> SavedSearch:
    values = {**form.starting_values(), **changes}
    said = said_values(form, values, with_hidden=False)
    return saved(values=values, asked=form.asked(values), said=said)


def bold(newer, older) -> list[str]:
    return [text for text, is_bold in value_pieces(newer, older) if is_bold]


def test_the_values_that_differ_are_pointed_out():
    form, _request_of = FORMS["scan"]
    first = with_values(form)
    assert bold(first, None) == [] == bold(with_values(form), first)
    assert bold(with_values(form, focal_mm=60.0), first) == ["f = 60 mm"]
    assert bold(with_values(form, angle_deg=10.0, to_nm=920.0), first) == [
        "\u00b110\u00b0",
        "920 nm",
    ]
    # Those that the line does not have come after it, by name
    fewer = with_values(form, most_lenses=2, focal_within=2.0)
    assert bold(fewer, first) == ["Focal length: within 2.0 %", "Lenses, at most: 2"]
    space = with_values(form, free_space=True)
    assert bold(space, first) == ["Keep a space free: yes, 25 mm, before the first lens"]
    assert bold(first, space) == ["Keep a space free: no"]


def test_another_detector_is_not_said_twice():
    form, _request_of = FORMS["detector"]
    names = [name for name, _words in _boxes(form)["detector"].choices]
    first = with_values(form, detector=names[0])
    second = with_values(form, detector=names[1], own={"part": "another"})
    assert bold(second, first) == [f"5 mm guide of NA 0.59 onto {names[1]}"]


def _boxes(form):
    return {box.key: box for row in form.every_row for box in row.boxes}


def test_when_it_was_in_words():
    now = datetime(2026, 12, 28, 22, 0)
    assert when_in_list(datetime(2026, 12, 28, 21, 40).timestamp(), now) == "today 21:40"
    assert when_in_list(datetime(2026, 12, 27, 14, 2).timestamp(), now) == "yesterday 14:02"
    assert when_in_list(datetime(2026, 12, 26, 14, 2).timestamp(), now) == "26 Dec"
    assert when_in_list(datetime(2025, 12, 26, 14, 2).timestamp(), now) == "26 Dec 2025"
    assert when_in_sentence(datetime(2026, 12, 28, 9, 5).timestamp(), now) == "28 Dec at 09:05"


def test_what_was_found_in_words():
    assert found_words(saved()) == "It found 10 designs. The best: Strehl ratio 0.93."
    assert found_words(saved(designs=1)) == "It found 1 design: Strehl ratio 0.93."
    assert "no design" in found_words(saved(designs=0, best="", measure=""))


# ------------------------------------------------------------------- files of the user's (#620)


def test_a_file_of_the_users_brings_back_the_same(private_saved_searches, tmp_path):
    target = tmp_path / "mine.raysearch"
    first = saved("mine", saved_at=1000.0)
    saved_searches.export_search(first, {"designs": [1, 2]}, target)
    brought = saved_searches.import_search(target)
    assert dataclasses.replace(brought, file=None) == first
    assert brought.file.parent == private_saved_searches
    assert read_result(brought) == {"designs": [1, 2]}
    assert saved_searches.import_search(target).file == brought.file  # it is not kept twice
    assert len(saved_searches.saved_searches()) == 1
    target.unlink()
    assert read_result(brought) == {"designs": [1, 2]}


def test_an_old_file_that_is_opened_is_not_the_next_to_go(private_saved_searches, tmp_path):
    target = tmp_path / "old.raysearch"
    saved_searches.export_search(saved("old", saved_at=1000.0), {}, target)
    for number in range(MOST_KEPT):
        save_search(saved(str(number)), {})
    saved_searches.import_search(target)
    listed = saved_searches.saved_searches()
    assert len(listed) == MOST_KEPT and listed[0].question == "old"


@pytest.mark.parametrize(
    "packed",
    [
        b"nothing",
        gzip.compress(b"{}\n{}"),
        gzip.compress(b"[1]"),
        gzip.compress(b'{"format": 1, "search": "tube lens"}\n{}'),
    ],
    ids=["not packed", "empty", "a list", "no result"],  # packed, they hold the time they were made
)
def test_a_file_of_another_kind_is_refused(private_saved_searches, tmp_path, packed):
    wrong = tmp_path / "wrong.raysearch"
    wrong.write_bytes(packed)
    with pytest.raises(ValueError, match="not a file of search results"):
        saved_searches.import_search(wrong)
    assert not saved_searches.saved_searches()


def test_a_file_from_a_later_format_is_refused_as_such(private_saved_searches, tmp_path):
    later = tmp_path / "later.raysearch"
    later.write_bytes(gzip.compress(b'{"format": 99}\n{}'))
    with pytest.raises(ValueError, match="Another version"):
        saved_searches.import_search(later)


def _with_head(target, **changes):
    """Write the file of a search with some of its first line changed."""
    saved_searches.export_search(saved("odd", saved_at=1000.0), {}, target)
    head, rest = gzip.decompress(target.read_bytes()).split(b"\n", 1)
    target.write_bytes(
        gzip.compress(json.dumps({**json.loads(head), **changes}).encode() + b"\n" + rest)
    )


@pytest.mark.parametrize(
    "changes",
    [
        {"saved_at": "yesterday"},
        {"saved_at": 1e30},
        {"saved_at": float("nan")},
        {"name": 5},
        {"best": None},
        {"search": ["a"]},
        {"said": [5]},
        {"made_with": {"version": 3, "code": "", "catalogue": ""}},
    ],
    ids=str,
)
def test_one_wrong_value_in_a_file_does_not_spoil_the_list(
    private_saved_searches, tmp_path, changes
):
    save_search(saved("good"), {})
    wrong = tmp_path / "wrong.raysearch"
    _with_head(wrong, **changes)
    with pytest.raises(ValueError, match="not a file of search results"):
        saved_searches.import_search(wrong)
    shutil.copy(wrong, private_saved_searches / "29990101T000000_000000-aaaaaaaa.json.gz")
    assert [each.question for each in saved_searches.saved_searches()] == ["good"]


def test_what_a_later_version_adds_is_passed_over(private_saved_searches, tmp_path):
    later = tmp_path / "later.raysearch"
    _with_head(later, mood="good")
    assert saved_searches.import_search(later).question == "odd"


def test_one_saved_and_opened_again_later_is_listed_once(private_saved_searches, tmp_path):
    kept = save_search(saved("mine"), {"designs": [1]})
    target = tmp_path / "mine.raysearch"
    target.write_bytes(gzip.compress(gzip.decompress(kept.file.read_bytes()), 1, mtime=99))
    assert saved_searches.import_search(target).file == kept.file
    assert len(saved_searches.saved_searches()) == 1


def test_one_that_cannot_be_shown_is_not_kept(private_saved_searches, tmp_path):
    def check(_saved):
        raise ValueError("no")

    target = tmp_path / "mine.raysearch"
    saved_searches.export_search(saved("mine"), {}, target)
    with pytest.raises(ValueError, match="no"):
        saved_searches.import_search(target, check)
    assert not saved_searches.saved_searches()


def test_a_file_that_unpacks_to_far_too_much_is_refused(
    private_saved_searches, tmp_path, monkeypatch
):
    monkeypatch.setattr(saved_searches, "MOST_BYTES", 1000)
    target = tmp_path / "bomb.raysearch"
    saved_searches.export_search(saved("mine"), {"long": "x" * 2000}, target)
    with pytest.raises(ValueError, match="not a file of search results"):
        saved_searches.import_search(target)


def test_any_name_can_go_to_the_trash_and_be_opened_from_there(private_saved_searches, tmp_path):
    def discard(path):
        path.rename(tmp_path / path.name)
        return True

    kept = save_search(saved("mine", name="Relay 1/2 inch: ../../x"), {})
    assert remove_search(kept, discard) and not saved_searches.saved_searches()
    (removed,) = tmp_path.glob("*.raysearch")
    assert ":" not in removed.name and "Relay 1-2 inch" in removed.name
    assert saved_searches.import_search(removed).question == "mine"
    shutil.move(removed, private_saved_searches / removed.name)  # or put back where it was
    assert len(saved_searches.saved_searches()) == 2
