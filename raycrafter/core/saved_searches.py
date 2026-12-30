"""The searches for lenses that were run before, kept on the disk to be shown again (#593).

A search takes minutes, so what it found is saved: one compressed file for each, in
``~/.raycrafter/searches`` (``SAVED_SEARCHES_VARIABLE`` overrides the place, e.g. for tests). A file is
two lines of JSON: a short one that the list of past searches needs (``SavedSearch``), and a long one with the
report and the designs. Reading only the first lines makes the list without an index, so there is none
that could be wrong, or that two windows would overwrite for each other. The newest ``MOST_KEPT`` are
kept.

A saved search may stand in for a new one only if a new one would find the same: the same question
(``question_of``) put to the same program with the same catalogue (``build_fingerprint``), and not ended early
(``SavedSearch.answers``).

The user can save one elsewhere, as a file of the same kind (``export_search``), and have it read back in,
on another computer too (``import_search``): it is then one of the past searches again.

This is a convenience, never a reason to stop a search: a file that cannot be read is passed over, and a
result that cannot be written is not kept; both are logged. It has no Qt code.
"""

from __future__ import annotations

import gzip
import hashlib
import io
import json
import logging
import os
import re
import tempfile
import time
import uuid
import zlib
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass, field, fields, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from raycrafter.core.build_fingerprint import MadeWith
from raycrafter.core.design_fingerprint import plain_values, whole_fingerprint
from raycrafter.core.search_form import SearchForm, Values
from raycrafter.core.search_forms import ONTO_DETECTOR, PHANTOM_PATH
from raycrafter.core.state import OpticalState

logger = logging.getLogger(__name__)
Discard = Callable[[Path], bool]  # takes a file away; False if it cannot

SAVED_SEARCHES_VARIABLE = "RAYCRAFTER_SAVED_SEARCHES"
MOST_KEPT = 50
FILE_FORMAT = 1  # of the file: raise it when what is written changes so that it is read otherwise
ENDING = ".json.gz"
EXPORT_ENDING = ".raysearch"  # the same file, where the user saves one
UNFINISHED = ".unfinished"  # a file while it is written
FORGOTTEN_AFTER_S = 3600.0  # such a file that is older was left by a program that was killed
STOPPED_EARLY = "stopped early"
OLDER_VERSION = "older version of RayCrafter"
NEWER_VERSION = "newer version of RayCrafter"
CATALOGUE_CHANGED = "catalogue has changed"
NO_RESULTS_FILE = "This is not a file of search results, or it is damaged."
FROM_ANOTHER_VERSION = (
    "Another version of RayCrafter saved this file, in a way that this one cannot read."
)
CANNOT_BE_READ = "This result cannot be read any more."
UNREADABLE = (
    OSError,
    EOFError,
    zlib.error,
    ValueError,
    KeyError,
    TypeError,
    AttributeError,
    IndexError,
    RecursionError,
    MemoryError,
)
MOST_BYTES = 200_000_000  # unpacked; those of real searches are some MB. More is no file of ours
LATEST_S = 4e9  # a time after this (the year 2096) is none
LONGEST_NAME = 80


@dataclass(frozen=True)
class SaidValue:
    """One value of a form in words, to be compared with that of another search.

    Attributes
    ----------
    key : str
        The box's, or the row's for its switch.
    row : str
        The name of its row.
    words : str
        The value: "within 1 %".
    is_in_line : bool
        True if ``SavedSearch.asked`` says it already.
    """

    key: str
    row: str
    words: str
    is_in_line: bool


@dataclass(frozen=True)
class SavedSearch:
    """What the list has of a saved search.

    Attributes
    ----------
    search, name : str
        The key and the name of its form.
    question : str
        ``question_of`` what was asked.
    values : dict
        All values of the form.
    asked : str
        What was asked for, in one line.
    said : tuple of SaidValue
        The values that count, in words.
    made_with : MadeWith
    is_stopped : bool
        True if the user ended it early.
    designs : int
        How many it found.
    measure, best : str
        What the designs are compared by, and that of the first; empty if there is none.
    lens : str
        Of a search for a better lens: the part that was to be replaced.
    saved_at : float
        When, in seconds since 1970.
    file : Path or None
        Where it is; None until it is written.
    """

    search: str
    name: str
    question: str
    values: dict[str, Any]
    asked: str
    said: tuple[SaidValue, ...]
    made_with: MadeWith
    is_stopped: bool
    designs: int
    measure: str
    best: str
    lens: str = ""
    saved_at: float = field(default_factory=time.time)
    file: Path | None = None

    def answers(self, question: str, made_with: MadeWith) -> bool:
        """True if asking this again now would give the same designs."""
        return (
            not self.is_stopped
            and made_with.is_known
            and self.made_with == made_with
            and self.question == question
        )

    def marks(self, now: MadeWith) -> list[str]:
        """Why it does not stand in for a new search, in a few words each; none if it does."""
        found = [STOPPED_EARLY] if self.is_stopped else []
        then = self.made_with
        if (then.version, then.code) != (now.version, now.code):
            is_newer = _numbers(then.version) > _numbers(now.version)
            found.append(NEWER_VERSION if is_newer else OLDER_VERSION)
        elif then.catalogue != now.catalogue:
            found.append(CATALOGUE_CHANGED)
        return found


def _numbers(version: str) -> list[int]:
    return [int(number) for number in re.findall(r"\d+", version)]


# ---------------------------------------------------------------- what was asked


def counted_values(form: SearchForm, values: Values, with_hidden: bool = False) -> dict[str, Any]:
    """The values that a search with this form goes by.

    Those of a row that is switched off do not count, nor those of a box or a row that is not shown,
    as the other values make them mean nothing. (That the searches read none of these is tested for every
    form.)

    Parameters
    ----------
    form : SearchForm
    values : dict
    with_hidden : bool
        True to count what is not shown too, for a search that begins with the design on the bench:
        whether its boxes are shown depends on more than the values.
    """
    counted: dict[str, Any] = {}
    for row in form.every_row:
        if not with_hidden and row.shown is not None and not row.shown(values):
            continue
        if row.switch is not None:
            counted[row.key] = values[row.key]
            if not values[row.key]:
                continue
        for box in row.boxes:
            if with_hidden or box.shown is None or box.shown(values):
                counted[box.key] = values[box.key]
    return counted


def question_of(form: SearchForm, values: Values, bench: OpticalState | None = None) -> str:
    """The fingerprint of what a search is asked: which search, the values that count (5 and 5.0 are
    the same), and all of the design on the ``bench``, if the search begins with it."""
    counted = counted_values(form, values, with_hidden=bench is not None)
    begins_with = None if bench is None else whole_fingerprint(bench)
    text = json.dumps([form.key, plain_values(counted), begins_with], sort_keys=True)
    return hashlib.sha256(text.encode()).hexdigest()[:16]


# ---------------------------------------------------------------- the files


def saved_searches_folder() -> Path:
    """The folder they are kept in. It may not exist yet."""
    override = os.environ.get(SAVED_SEARCHES_VARIABLE)
    return Path(override) if override else Path.home() / ".raycrafter" / "searches"


def save_search(saved: SavedSearch, result: Mapping[str, Any]) -> SavedSearch | None:
    """Write a search, in place of the last one that was asked the same with the same program, and
    drop the oldest if there are too many.

    Parameters
    ----------
    saved : SavedSearch
    result : dict
        The report, the designs and the bench as plain data, which ``read_result`` gives back.

    Returns
    -------
    SavedSearch or None
        With its ``file``; None if it could not be written.
    """
    alike = [
        each
        for each in saved_searches()
        if (each.question, each.made_with) == (saved.question, saved.made_with)
        and (each.is_stopped or not saved.is_stopped)  # one ended early replaces no whole one
    ]
    name = _file_name(saved.saved_at)
    try:
        folder = saved_searches_folder()
        folder.mkdir(parents=True, exist_ok=True)
        _write(folder / name, saved, result)
    except (OSError, ValueError, TypeError) as problem:
        logger.warning("The search was not saved: %s", problem)
        return None
    for each in alike:
        remove_search(each)
    for old in _files()[MOST_KEPT:]:
        _remove_file(old)
    _clear_unfinished(folder)
    return replace(saved, file=folder / name)


def rewrite_search(saved: SavedSearch, result: Mapping[str, Any]) -> bool:
    """Write a saved search again in its own file, with another ``result``; False if it was removed
    meanwhile or cannot be written."""
    if saved.file is None or not saved.file.exists():
        return False
    try:
        _write(saved.file, saved, result)
    except (OSError, ValueError, TypeError) as problem:
        logger.warning("The search was not saved again: %s", problem)
        return False
    return True


def export_search(saved: SavedSearch, result: Mapping[str, Any], target: Path) -> None:
    """Write a search to a file of the user's.

    Raises
    ------
    OSError
        If it cannot be written.
    """
    _write(target, saved, result)
    umask = os.umask(0)  # to read it is to set it
    os.umask(umask)
    target.chmod(
        0o666 & ~umask
    )  # a temporary file is its owner's alone, and this one is to be shared


def file_name(words: str) -> str:
    """A name for a file that every system takes."""
    return (
        re.sub(r"[^\w .,()+=-]+", "-", words).strip(" .-")[:LONGEST_NAME].strip(" .") or "Results"
    )


def import_search(source: Path, check: Callable[[SavedSearch], Any] | None = None) -> SavedSearch:
    """Read a file that ``export_search`` wrote, and keep it with the past searches, as the newest, so that
    it is not the next to be dropped. One that is kept already, unchanged, is not kept twice.
    ``check`` is given the search, still in that file, and raises ValueError if it cannot be shown: it is not
    kept then.

    Raises
    ------
    ValueError
        If it is no such file, or cannot be kept; in words for the user.
    """
    try:
        packed = source.read_bytes()
        text = _unpacked(packed)
        head = json.loads(text.split(b"\n", 1)[0])
    except UNREADABLE as problem:
        raise ValueError(NO_RESULTS_FILE) from problem
    if isinstance(head, dict) and head.get("format") not in (None, FILE_FORMAT):
        raise ValueError(FROM_ANOTHER_VERSION)
    try:
        saved = _saved_from(head, source)
        read_result(saved)
    except UNREADABLE as problem:
        raise ValueError(NO_RESULTS_FILE) from problem
    if check is not None:
        check(saved)
    for kept in saved_searches():
        try:
            # Packed again, the same text is not the same bytes
            if kept.saved_at == saved.saved_at and kept.file is not None:
                if _unpacked(kept.file.read_bytes()) == text:
                    return kept
        except UNREADABLE:
            continue  # another window removed it
    try:
        folder = saved_searches_folder()
        folder.mkdir(parents=True, exist_ok=True)
        target = folder / _file_name(time.time())
        _write_bytes(target, packed)
    except OSError as problem:
        raise ValueError(f"The results could not be kept: {problem}") from problem
    for old in _files()[MOST_KEPT:]:
        _remove_file(old)
    return replace(saved, file=target)


def _unpacked(packed: bytes) -> bytes:
    """What a file says. To its end, where the check sum is that finds a damaged file."""
    with gzip.GzipFile(fileobj=io.BytesIO(packed)) as file:
        text = file.read(MOST_BYTES + 1)
    if len(text) > MOST_BYTES:
        raise ValueError("it is far too long")
    return text


def _file_name(when_s: float) -> str:
    """The names in order are the searches in order. The end keeps two windows from taking one name."""
    when = datetime.fromtimestamp(when_s, timezone.utc)
    return f"{when:%Y%m%dT%H%M%S_%f}-{uuid.uuid4().hex[:8]}{ENDING}"


def _write(target: Path, saved: SavedSearch, result: Mapping[str, Any]) -> None:
    head = asdict(saved)
    del head["file"]
    lines = [json.dumps({"format": FILE_FORMAT, **head}), json.dumps(result)]
    _write_bytes(target, gzip.compress("\n".join(lines).encode(), 6, mtime=0))


def _write_bytes(target: Path, packed: bytes) -> None:
    """Write to a file beside it first, so that nobody ever sees half of one."""
    handle, unfinished = tempfile.mkstemp(suffix=UNFINISHED, dir=target.parent)
    try:
        with os.fdopen(handle, "wb") as file:
            file.write(packed)
        os.replace(unfinished, target)
    except OSError:
        _remove_file(Path(unfinished))
        raise


def saved_searches() -> list[SavedSearch]:
    """The saved searches, the newest first; those that cannot be read are left out."""
    found = []
    for path in _files()[:MOST_KEPT]:
        try:
            with gzip.open(path, "rt", encoding="utf-8") as file:
                found.append(_saved_from(json.loads(file.readline()), path))
        except UNREADABLE as problem:
            logger.warning("A saved search is passed over, %s: %s", path.name, problem)
    return found


def _saved_from(head: Any, path: Path) -> SavedSearch:
    if not isinstance(head, dict) or head.pop("format") != FILE_FORMAT:
        raise ValueError("another RayCrafter wrote it in another way")
    # What a later version has added is passed over
    head = {each.name: head[each.name] for each in fields(SavedSearch) if each.name != "file"}
    for name in ("search", "name", "question", "asked", "measure", "best", "lens"):
        _check(head[name], str)
    for name, kind in (("values", dict), ("said", list), ("is_stopped", bool), ("designs", int)):
        _check(head[name], kind)
    if not isinstance(head["saved_at"], (int, float)) or not 0.0 <= head["saved_at"] <= LATEST_S:
        raise ValueError("it has no time")
    if head["search"] == ONTO_DETECTOR and head["values"].get("source") == "phantom":
        head["search"] = PHANTOM_PATH  # until #616 one form asked where the light comes from
    head["said"] = tuple(
        SaidValue(*(each[part.name] for part in fields(SaidValue))) for each in head["said"]
    )
    for said in head["said"]:
        for words in (said.key, said.row, said.words):
            _check(words, str)
    made_with = MadeWith(*(head["made_with"][part.name] for part in fields(MadeWith)))
    _check(made_with.version, str)
    head["made_with"] = made_with
    return SavedSearch(**head, file=path)


def _check(value: Any, kind: type) -> None:
    if not isinstance(value, kind):
        raise ValueError(f"{str(value)[:40]!r} stands where a {kind.__name__} should")


def read_result(saved: SavedSearch) -> dict[str, Any]:
    """The ``result`` that ``save_search`` was given.

    Raises
    ------
    ValueError
        If the file is gone or damaged, in words for the user.
    """
    assert saved.file is not None
    try:
        result = json.loads(_unpacked(saved.file.read_bytes()).split(b"\n", 1)[1])
        if not isinstance(result, dict):
            raise ValueError("it is no result")
    except UNREADABLE as problem:
        logger.warning("A saved search cannot be read, %s: %s", saved.file.name, problem)
        raise ValueError(CANNOT_BE_READ) from problem
    return result


def remove_search(saved: SavedSearch, discard: Discard | None = None) -> bool:
    """Remove it; False if that is not possible. ``discard`` takes a file away, for instance to the system's
    Trash, and says whether it could: the file is first given the name of one that the user saved, which says
    which search it is and which ``import_search`` reads; put back in its place, it is listed again.
    Without it the file is deleted."""
    if saved.file is None:
        return True
    if discard is None:
        return _remove_file(saved.file)
    return _discard(saved.file, saved.name, discard)


def clear_searches(discard: Discard | None = None) -> bool:
    """Remove them all, also those that cannot be read, as ``remove_search``; False if one is left."""
    if discard is None:
        return all([_remove_file(path) for path in _files()])
    names = {saved.file: saved.name for saved in saved_searches()}
    return all([_discard(path, names.get(path, ""), discard) for path in _files()])


def _discard(path: Path, name: str, discard: Discard) -> bool:
    """Give a file a name that people can tell, and discard it; under its own name again if it stays."""
    # It begins with when it was saved: the list is in this order
    start = path.name.removesuffix(ENDING).removesuffix(EXPORT_ENDING)
    words = file_name(name)
    named = path
    if name and words not in start:
        named = path.with_name(f"{start} {words}{EXPORT_ENDING}")
    try:
        if named != path and path.exists():
            path.rename(named)
    except OSError as problem:
        logger.warning("A saved search cannot be renamed: %s", problem)
        named = path
    if discard(named):
        return True
    if named != path:
        try:
            named.rename(path)
        except OSError as problem:
            logger.warning("A saved search keeps its new name: %s", problem)
    return False


def _files() -> list[Path]:
    """The files of the saved searches, the newest first."""
    try:
        folder = saved_searches_folder()
        found = [path for ending in (ENDING, EXPORT_ENDING) for path in folder.glob(f"*{ending}")]
        return sorted(found, reverse=True)
    except OSError as problem:
        logger.warning("The saved searches cannot be listed: %s", problem)
        return []


def _remove_file(path: Path) -> bool:
    try:
        path.unlink(missing_ok=True)
    except OSError as problem:
        logger.warning("A saved search cannot be removed: %s", problem)
        return False
    return True


def _clear_unfinished(folder: Path) -> None:
    """Remove what a program that was killed while it wrote has left."""
    for path in folder.glob(f"*{UNFINISHED}"):
        try:
            is_forgotten = time.time() - path.stat().st_mtime > FORGOTTEN_AFTER_S
        except OSError:  # another window has just finished it
            continue
        if is_forgotten:
            _remove_file(path)
