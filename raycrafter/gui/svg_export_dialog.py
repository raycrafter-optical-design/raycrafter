"""File > Export > Export SVG: choose graphs and write each as an SVG file (#364).

A check box for each graph (``raycrafter.report.svg_figures.SVG_KINDS``; the bench is checked to
begin with), the start of the file names, and the folder. Hovering over a graph or focusing its checkbox shows a small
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
    QFileDialog,
    QFrame,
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
from raycrafter.gui.scrolling_dialog import ScrollingDialog
from raycrafter.gui.style import check_box, section_label
from raycrafter.report.figures import PlotChoices
from raycrafter.report.svg_figures import (
    BENCH_KIND,
    KIND_LABELS,
    svg_file_name,
    unavailable_kinds,
)

if TYPE_CHECKING:
    from raycrafter.gui.main_window import MainWindow

THUMBNAIL_FOLDER = Path(__file__).parent / "assets" / "svg_thumbnails"
THUMBNAIL_SIZE_PX = 160  # the size of the pictures; the frame never changes with them
LIST_HEIGHT_PX = 300  # the check boxes scroll within this
OVERWRITE_ALL, OVERWRITE_NONE, OVERWRITE_CANCEL = "all", "none", "cancel"

# The picture captions. The picker's order is picker_order(), not this one's.
EXAMPLES = {
    BENCH_KIND: "The optical layout and rays in side view.",
    "spot_diagram": "Where rays land relative to the Airy disc.",
    "through_focus": "How spot radius changes through focus.",
    "mtf": "Contrast transferred at each spatial frequency.",
    "psf": "The diffraction image of a point source.",
    "two_photon": "Where two-photon excitation happens, and its FWHM in x, y and z.",
    "two_photon_scan": "Its FWHM and signal across the scan.",
    "ray_fan": "Ray error across the pupil.",
    "focal_rays": "How rays converge near the focus.",
    "detector": "Where light lands on and around the detector.",
    "footprint": "The extent of the field at the image plane.",
    "field_curvature": "How best focus varies across the field.",
    "distortion": "Image distortion across the field.",
    "grid_distortion": "How the optics deform a regular grid.",
    "rms_vs_field": "RMS spot radius as the field changes.",
    "vignetting": "The fraction of light that clears the apertures.",
    "encircled_energy": "Energy enclosed as the radius increases.",
    "wavefront_map": "Wavefront error across the pupil.",
    "opd_fan": "Optical path difference along two pupil axes.",
    "zernike": "The wavefront's first 21 Zernike terms.",
    "zernike_triangle": "The 21 Zernike shapes, with their terms.",
    "wavefront_vs_field": "Strehl ratio and wavefront error across the field.",
    "scan_map": "Strehl ratio and wavefront error over both scan angles.",
    "colour_spot": "How spot patterns differ by wavelength.",
    "focal_shift": "How focus moves with wavelength.",
    "colour_mtf": "Contrast transfer for the combined wavelengths.",
    "image_simulation": "How the design images a test pattern.",
    "footprint_diagram": "Beam outlines on an optical surface.",
    "back_aperture": "How the beams fill the back aperture.",
    "transmission": "Light transmitted by glass and coatings.",
    "dispersion": "Group delay dispersion versus wavelength.",
}


# The plots most often exported, listed first; the others follow a separator, by name.
FIRST_KINDS = (
    BENCH_KIND,
    "spot_diagram",
    "ray_fan",
    "distortion",
    "grid_distortion",
    "opd_fan",
)


def picker_order() -> list[str]:
    """The order of the check boxes: ``FIRST_KINDS``, then the rest alphabetically."""
    rest = (kind for kind in EXAMPLES if kind not in FIRST_KINDS)
    return [*FIRST_KINDS, *sorted(rest, key=lambda kind: KIND_LABELS[kind].lower())]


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


class SvgExportDialog(ScrollingDialog):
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
        browse_button = QPushButton("Browse…")
        browse_button.clicked.connect(self._browse)

        self.boxes: dict[str, QCheckBox] = {}
        list_widget = QWidget()
        list_layout = QVBoxLayout(list_widget)
        scroll_area = QScrollArea()
        scroll_area.setObjectName("figureList")
        list_widget.setObjectName("figureChoices")
        list_layout.setSpacing(1)
        list_layout.setContentsMargins(6, 6, 6, 6)
        for index, kind in enumerate(picker_order()):
            if index == len(FIRST_KINDS):
                separator = QFrame()
                separator.setFixedHeight(1)
                separator.setStyleSheet(f"background: {palette.BORDER};")
                list_layout.addSpacing(4)
                list_layout.addWidget(separator)
                list_layout.addSpacing(4)
            box = check_box(KIND_LABELS[kind])
            box.setChecked(kind == BENCH_KIND and kind not in self.unavailable)
            if kind in self.unavailable:
                box.setEnabled(False)
                box.setToolTip(self.unavailable[kind])
            box.installEventFilter(self)  # for the picture on hover
            box.toggled.connect(self._update_write_button)
            list_layout.addWidget(box)
            self.boxes[kind] = box
        list_layout.addStretch(1)
        scroll_area.setWidget(list_widget)
        scroll_area.setWidgetResizable(True)
        scroll_area.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll_area.setFixedHeight(LIST_HEIGHT_PX)
        scroll_area.setFrameShape(QScrollArea.Shape.NoFrame)
        scroll_area.setMinimumWidth(list_widget.sizeHint().width() + 24)

        self.count = QLabel()
        self.count.setObjectName("panelValue")
        self.example_title = section_label("", 17)
        self.caption = QLabel()
        self.caption.setAlignment(Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignTop)
        self.caption.setWordWrap(True)
        self.caption.setFixedWidth(280)
        self.caption.setFixedHeight(3 * self.caption.fontMetrics().lineSpacing())
        self.thumbnail = QLabel()
        self.thumbnail.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.thumbnail.setScaledContents(True)
        self.thumbnail.setFixedSize(THUMBNAIL_SIZE_PX, THUMBNAIL_SIZE_PX)
        self.thumbnail.setStyleSheet(
            f"background: {palette.PAPER}; border: 1px solid {palette.BORDER}; border-radius: 5px;"
        )
        self.show_thumbnail(BENCH_KIND)

        self.status_label = QLabel("")
        self.status_label.setWordWrap(True)
        self.status_label.setMinimumHeight(2 * self.status_label.fontMetrics().height())
        self.status_label.setAlignment(Qt.AlignmentFlag.AlignTop)
        self.write_button = QPushButton("Write SVG")
        self.write_button.setObjectName("writeSvg")
        self.write_button.setMinimumWidth(106)
        self.write_button.setDefault(True)
        self.write_button.clicked.connect(self.write)
        self.close_button = QPushButton("Close")
        self.close_button.clicked.connect(self.reject)
        self.stem_box.textChanged.connect(self._update_write_button)

        heading = QHBoxLayout()
        heading.addWidget(section_label("Export SVG", 22))
        heading.addStretch()
        heading.addWidget(self.count)
        stem_row = QHBoxLayout()
        directory_row = QHBoxLayout()
        for row, label, edit in (
            (stem_row, "File name", self.stem_box),
            (directory_row, "Folder", self.directory_box),
        ):
            name = QLabel(label)
            name.setFixedWidth(80)
            name.setBuddy(edit)
            row.addWidget(name)
            row.addWidget(edit)
        directory_row.addWidget(browse_button)
        figure_column = QVBoxLayout()
        figure_column.addWidget(section_label("Figures"), alignment=Qt.AlignmentFlag.AlignTop)
        figure_column.addWidget(scroll_area)
        figure_column.setSpacing(10)
        figure_column.addStretch(1)
        picture_column = QVBoxLayout()
        picture_column.addWidget(section_label("Example"), alignment=Qt.AlignmentFlag.AlignTop)
        picture_column.setSpacing(10)
        for widget in (self.thumbnail, self.example_title, self.caption):
            picture_column.addWidget(widget, alignment=Qt.AlignmentFlag.AlignHCenter)
        picture_column.addStretch(1)
        middle_row = QHBoxLayout()
        middle_row.setSpacing(24)
        middle_row.addLayout(figure_column, 1)
        middle_row.addLayout(picture_column)
        button_row = QHBoxLayout()
        button_row.addWidget(self.status_label, 1)
        button_row.addWidget(self.close_button)
        button_row.addWidget(self.write_button)
        layout = QVBoxLayout()
        layout.setSpacing(10)
        layout.addLayout(heading)
        layout.addLayout(stem_row)
        layout.addLayout(directory_row)
        layout.addSpacing(6)
        layout.addLayout(middle_row)
        self.lay_out(layout, button_row, (20, 16, 20, 14), spacing=10)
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
        selected = len(self.checked_kinds())
        self.count.setText(f"{selected} selected")
        self.write_button.setEnabled(self.stem_is_usable() and selected > 0 and not self.is_writing)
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
        self.thumbnail.setPixmap(picture)
        self.example_title.setText(KIND_LABELS[kind])
        self.caption.setText(EXAMPLES[kind])

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:  # noqa: N802
        """Preview the pointed or keyboard-focused choice without ticking it."""
        if event.type() in (QEvent.Type.Enter, QEvent.Type.FocusIn):
            for kind, box in self.boxes.items():
                if watched is box:
                    self.show_thumbnail(kind)
                    break
        elif event.type() in (QEvent.Type.Leave, QEvent.Type.FocusOut):
            self.show_thumbnail(BENCH_KIND)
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
        choices = PlotChoices(
            self.main_window.curvature_panel.zero_checkbox.isChecked(),
            self.main_window.distortion_panel.reference,
        )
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
