"""The results of a search as files of the user's (#620): one file with all of it, which RayCrafter opens
again, or the benches of its designs as project files. The window (``search_window``) has a button for each.
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from pathlib import Path

from PyQt6.QtCore import pyqtSignal
from PyQt6.QtWidgets import QFileDialog, QMenu, QMessageBox, QPushButton, QWidget

from raycrafter.core.project_file import FILE_EXTENSION, save_project
from raycrafter.core.saved_searches import EXPORT_ENDING, file_name
from raycrafter.core.search_report import Search, SearchReport
from raycrafter.gui.search_list import compared_names

SAVE_WORDS, SAVE_RESULTS = "Save", "Save results\u2026"
TICKED_BENCHES, ALL_BENCHES = "Export the ticked benches\u2026", "Export all benches\u2026"
OPEN_RESULTS = "Open results\u2026"
SAVE_TIP = "Keep these results in a file, or the designs as benches"
OPEN_TIP = "Open results that were saved in a file"
RESULTS_FILES = f"Search results (*{EXPORT_ENDING})"
REPLACE_QUESTION = "\u201c{name}\u201d is there already. Replace it?"


class SaveButton(QPushButton):
    """What can be saved of a result, in a menu.

    Signals
    -------
    results_wanted()
    benches_wanted(bool)
        True for those that are ticked, False for all.
    """

    results_wanted = pyqtSignal()
    benches_wanted = pyqtSignal(bool)

    def __init__(self) -> None:
        super().__init__(SAVE_WORDS)
        self.setAutoDefault(False)
        self.setToolTip(SAVE_TIP)
        self.choices = QMenu(self)
        whole = self.choices.addAction(SAVE_RESULTS)
        self.choices.addSeparator()
        ticked = self.choices.addAction(TICKED_BENCHES)
        every = self.choices.addAction(ALL_BENCHES)
        assert whole is not None and ticked is not None and every is not None
        self.whole, self.ticked, self.every = whole, ticked, every
        whole.triggered.connect(lambda: self.results_wanted.emit())
        ticked.triggered.connect(lambda: self.benches_wanted.emit(True))
        every.triggered.connect(lambda: self.benches_wanted.emit(False))
        self.setMenu(self.choices)


def day(when_s: float) -> str:
    """The day, for a name."""
    return time.strftime("%Y-%m-%d", time.localtime(when_s))


def ask_where_to_save(parent: QWidget, name: str, when_s: float) -> Path | None:
    """Ask for the file to save results in; None if the user thinks better of it."""
    proposed = Path.home() / f"{file_name(name)} {day(when_s)}{EXPORT_ENDING}"
    chosen, _filter = QFileDialog.getSaveFileName(
        parent, SAVE_RESULTS, str(proposed), RESULTS_FILES
    )
    if not chosen:
        return None
    path = Path(chosen)
    if path.name.lower().endswith(EXPORT_ENDING):
        return path
    path = path.with_name(path.name + EXPORT_ENDING)  # "f 4.5 mm" has no ending
    if path.exists():  # the dialog asked about the name without it
        answer = QMessageBox.question(parent, SAVE_RESULTS, REPLACE_QUESTION.format(name=path.name))
        if answer != QMessageBox.StandardButton.Yes:
            return None
    return path


def ask_what_to_open(parent: QWidget) -> Path | None:
    """Ask for a file with results."""
    chosen, _filter = QFileDialog.getOpenFileName(
        parent, OPEN_RESULTS, str(Path.home()), RESULTS_FILES
    )
    return Path(chosen) if chosen else None


def ask_for_folder(parent: QWidget) -> Path | None:
    """Ask where the folder with the benches is to go."""
    chosen = QFileDialog.getExistingDirectory(
        parent, "Make a folder with the benches in\u2026", str(Path.home())
    )
    return Path(chosen) if chosen else None


def export_benches(
    search: Search, report: SearchReport, keys: Sequence[str], folder: Path, name: str
) -> Path:
    """Write the benches of these designs, numbered as listed, to a new folder in ``folder``, which is
    returned. A design with several versions has them as named designs in its file.

    Raises
    ------
    OSError, ValueError
        If one cannot be made or written.
    """
    # All are made first: nothing is written if one cannot be
    benches = [(search.design(key), search.versions(key)) for key in keys]
    place, number = folder / file_name(name), 1
    while place.exists():
        number += 1
        place = folder / f"{file_name(name)} ({number})"
    place.mkdir()
    for count, ((title, _note), (state, versions)) in enumerate(
        zip(compared_names(report, list(keys)), benches), start=1
    ):
        save_project(state, place / f"{count:02d} {file_name(title)}{FILE_EXTENSION}", versions)
    return place
