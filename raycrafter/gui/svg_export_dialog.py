"""File > Export > Export SVG: choose graphs and write each as an SVG file (#364).

A check box for each graph (``raycrafter.report.svg_figures.SVG_KINDS``; the bench is checked to
begin with), the start of the file names, and the folder. Hovering over a graph shows a small
generic picture of it (``assets/svg_thumbnails``, made by ``scripts/make_svg_thumbnails.py``), so
that a beginner knows what "PSF" is. Graphs that mean nothing for the design are greyed out.

The files are written by the report's worker process (``raycrafter.report.report_process``), as
drawing the plots can take seconds: this window stays alive, and says when it is done.
"""

from __future__ import annotations

import threading
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING

from PyQt6.QtCore import QEvent, QObject, QStandardPaths, Qt, pyqtSignal
from PyQt6.QtGui import QPixmap
from PyQt6.QtWidgets import (
    QCheckBox,
    QDialog,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from raycrafter import palette
from raycrafter.core.state import state_to_dict
from raycrafter.report.figures import PlotChoices
from raycrafter.report.svg_figures import (
    BENCH_KIND,
    KIND_LABELS,
    SVG_KINDS,
    svg_file_name,
    unavailable_kinds,
)

if TYPE_CHECKING:
    from raycrafter.gui.main_window import MainWindow

THUMBNAIL_FOLDER = Path(__file__).parent / "assets" / "svg_thumbnails"
THUMBNAIL_SIZE_PX = 160  # the size of the pictures; the frame never changes with them
LIST_HEIGHT_PX = 300  # the check boxes scroll within this
OVERWRITE_ALL, OVERWRITE_NONE, OVERWRITE_CANCEL = "all", "none", "cancel"

# ``write_files(design_data, directory, stem, kinds, choices)`` returns the names of the
# files written (``ReportProcess.write_svgs``); it blocks, so the dialog calls it on a thread.
FileWriter = Callable[[dict, str, str, list[str], PlotChoices], list[str]]


def default_directory(project_path: Path | None) -> Path:
    """The folder of the project file, or the user's Desktop (their home if there is none)."""
    if project_path is not None:
        return project_path.parent
    desktop = QStandardPaths.writableLocation(QStandardPaths.StandardLocation.DesktopLocation)
    # Qt names the Desktop whether or not the folder exists (e.g. on a Linux server).
    return Path(desktop) if desktop and Path(desktop).is_dir() else Path.home()


class SvgExportDialog(QDialog):
    """The SVG exporter.

    Parameters
    ----------
    window : MainWindow
        The window whose design is written; its model is read when Write SVG is pressed.
    write_files : callable
        Writes the files (``FileWriter``); it is run on a thread of its own.
    """

    # (files written, error): emitted from the writing thread, so delivered on the window's.
    writing_finished = pyqtSignal(list, str)

    def __init__(self, window: MainWindow, write_files: FileWriter) -> None:
        super().__init__(window)
        self.main_window = window
        self.write_files = write_files
        self.is_writing = False
        self.setWindowTitle("Export SVG")
        model = window.model
        # What the design cannot show: the window has worked it out already (not on a hover).
        self.unavailable = unavailable_kinds(model.state, getattr(window, "unavailable", {}))

        self.stem_box = QLineEdit("" if model.project_path is None else model.project_path.stem)
        self.stem_box.setPlaceholderText("Start of the file names")
        self.directory_box = QLineEdit(str(default_directory(model.project_path)))
        browse_button = QPushButton("Browse...")
        browse_button.clicked.connect(self._browse)

        self.boxes: dict[str, QCheckBox] = {}
        list_widget = QWidget()
        list_layout = QVBoxLayout(list_widget)
        for kind in SVG_KINDS:
            box = QCheckBox(KIND_LABELS[kind])
            box.setChecked(kind == BENCH_KIND and kind not in self.unavailable)
            if kind in self.unavailable:
                box.setEnabled(False)
                box.setToolTip(self.unavailable[kind])
            box.installEventFilter(self)  # for the picture on hover
            box.toggled.connect(self._update_write_button)
            list_layout.addWidget(box)
            self.boxes[kind] = box
        list_layout.addStretch(1)
        scroll_area = QScrollArea()
        scroll_area.setWidget(list_widget)
        scroll_area.setWidgetResizable(True)
        scroll_area.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll_area.setFixedHeight(LIST_HEIGHT_PX)
        scroll_area.setMinimumWidth(list_widget.sizeHint().width() + 24)

        self.thumbnail = QLabel()
        self.thumbnail.setFixedSize(THUMBNAIL_SIZE_PX, THUMBNAIL_SIZE_PX)
        self.thumbnail.setStyleSheet(
            f"background: {palette.PAPER}; border: 1px solid {palette.BORDER};"
        )
        self.show_thumbnail(BENCH_KIND)

        self.status_label = QLabel("")
        self.status_label.setWordWrap(True)
        self.status_label.setMinimumHeight(2 * self.status_label.fontMetrics().height())
        self.status_label.setAlignment(Qt.AlignmentFlag.AlignTop)
        self.write_button = QPushButton("Write SVG")
        self.write_button.setDefault(True)
        self.write_button.clicked.connect(self.write)
        self.close_button = QPushButton("Close")
        self.close_button.clicked.connect(self.reject)
        self.stem_box.textChanged.connect(self._update_write_button)

        stem_row = QHBoxLayout()
        stem_row.addWidget(QLabel("File name"))
        stem_row.addWidget(self.stem_box)
        directory_row = QHBoxLayout()
        directory_row.addWidget(QLabel("Folder"))
        directory_row.addWidget(self.directory_box)
        directory_row.addWidget(browse_button)
        picture_column = QVBoxLayout()
        picture_column.addWidget(self.thumbnail)
        picture_column.addStretch(1)
        middle_row = QHBoxLayout()
        middle_row.addWidget(scroll_area, 1)
        middle_row.addLayout(picture_column)
        button_row = QHBoxLayout()
        button_row.addWidget(self.status_label, 1)
        button_row.addWidget(self.write_button)
        button_row.addWidget(self.close_button)
        layout = QVBoxLayout(self)
        layout.addLayout(stem_row)
        layout.addLayout(directory_row)
        layout.addLayout(middle_row)
        layout.addLayout(button_row)
        self.writing_finished.connect(self._show_result)
        self._update_write_button()

    # ---------------------------------------------------------------------- choices

    def checked_kinds(self) -> list[str]:
        """The graphs that are checked, in the list's order."""
        return [kind for kind, box in self.boxes.items() if box.isChecked()]

    def stem(self) -> str:
        """The start of the file names, as typed (without surrounding spaces)."""
        return self.stem_box.text().strip()

    def stem_is_usable(self) -> bool:
        """True if the file name is not empty and names no folder."""
        stem = self.stem()
        return bool(stem) and "/" not in stem and "\\" not in stem

    def _update_write_button(self) -> None:
        """Write SVG needs a file name and at least one graph, and nothing being written."""
        self.write_button.setEnabled(
            self.stem_is_usable() and bool(self.checked_kinds()) and not self.is_writing
        )
        self.close_button.setEnabled(not self.is_writing)

    def _browse(self) -> None:
        """Choose the folder in a file dialog."""
        folder = QFileDialog.getExistingDirectory(
            self, "Folder for the SVG files", self.directory_box.text()
        )
        if folder:
            self.directory_box.setText(folder)

    # ------------------------------------------------------------------ thumbnails

    def show_thumbnail(self, kind: str) -> None:
        """Show the generic picture of a graph (blank if the file is missing)."""
        picture = QPixmap(str(THUMBNAIL_FOLDER / f"{kind}.png"))
        self.thumbnail.setPixmap(
            picture.scaled(
                THUMBNAIL_SIZE_PX - 2,
                THUMBNAIL_SIZE_PX - 2,
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
        )

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:  # noqa: N802 (Qt's name)
        """The cursor entering a graph's check box shows its picture; leaving brings back the
        bench's."""
        if event.type() in (QEvent.Type.Enter, QEvent.Type.Leave):
            kind = next((kind for kind, box in self.boxes.items() if box is watched), None)
            if kind is not None:
                self.show_thumbnail(kind if event.type() == QEvent.Type.Enter else BENCH_KIND)
        return super().eventFilter(watched, event)

    # --------------------------------------------------------------------- writing

    def ask_overwrite(self, names: list[str]) -> str:
        """Ask what to do about files that exist: ``OVERWRITE_ALL``, ``OVERWRITE_NONE`` (write
        only the others) or ``OVERWRITE_CANCEL``."""
        box = QMessageBox(self)
        box.setIcon(QMessageBox.Icon.Question)
        box.setWindowTitle("Files exist")
        box.setText("These files exist already:\n\n" + "\n".join(names))
        overwrite = box.addButton("Overwrite all", QMessageBox.ButtonRole.AcceptRole)
        keep = box.addButton("Overwrite none", QMessageBox.ButtonRole.DestructiveRole)
        box.addButton("Cancel", QMessageBox.ButtonRole.RejectRole)
        box.exec()
        if box.clickedButton() is overwrite:
            return OVERWRITE_ALL
        return OVERWRITE_NONE if box.clickedButton() is keep else OVERWRITE_CANCEL

    def write(self) -> None:
        """Write SVG: write the checked graphs, after asking about files that exist."""
        directory = Path(self.directory_box.text().strip()).expanduser()
        if not directory.is_dir():
            self.status_label.setText(f"The folder {directory} does not exist.")
            return
        stem, kinds = self.stem(), self.checked_kinds()
        existing = [
            svg_file_name(stem, kind)
            for kind in kinds
            if (directory / svg_file_name(stem, kind)).exists()
        ]
        if existing:
            choice = self.ask_overwrite(existing)
            if choice == OVERWRITE_CANCEL:
                return
            if choice == OVERWRITE_NONE:
                kinds = [kind for kind in kinds if svg_file_name(stem, kind) not in existing]
                if not kinds:
                    self.status_label.setText("Nothing written: every file exists.")
                    return
        design = state_to_dict(replace(self.main_window.model.state, imported_from=None))
        # The window's choices that change a plot, read here: not from the writing thread.
        panel = self.main_window.curvature_distortion_panel
        choices = PlotChoices(panel.zero_checkbox.isChecked(), panel.reference)
        self.is_writing = True
        self._update_write_button()
        self.status_label.setText(f"Writing {len(kinds)} file{'s' if len(kinds) > 1 else ''}...")

        def work() -> None:
            try:
                written = self.write_files(design, str(directory), stem, kinds, choices)
                error = ""
            except Exception as problem:  # shown in the window
                written, error = [], str(problem)
            self.writing_finished.emit(written, error)

        threading.Thread(target=work, daemon=True).start()

    def _show_result(self, written: list[str], error: str) -> None:
        """Say what the writing thread did."""
        self.is_writing = False
        self._update_write_button()
        if error:
            self.status_label.setText(f"Could not write the files: {error}")
        else:
            count = len(written)
            # Without the folder: a long path overflows onto the list of graphs.
            self.status_label.setText(f"Wrote {count} file{'s' if count != 1 else ''}")

    def reject(self) -> None:
        """Close, unless files are being written (the Close button waits for them)."""
        if not self.is_writing:
            super().reject()
