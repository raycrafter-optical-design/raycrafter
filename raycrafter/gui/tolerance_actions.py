"""The window's side of View > Tolerance analysis (#252).

A small dialog shows the design's tolerance set (the mounting tolerances, which gap to shim,
how many builds to simulate) and runs the analysis. The analysis takes minutes, so it runs in
a worker process (``raycrafter.report.tolerance_process``) on a copy of the design, driven
from a Python thread that only waits for it; its progress comes back to the window through a
Qt signal, to a progress dialog that can cancel it. The finished report is written to a file
and opened in the web browser. The tolerance set is part of the design, so changes made in
the dialog are saved with it and can be undone.
"""

from __future__ import annotations

import tempfile
import threading
import webbrowser
from pathlib import Path
from typing import TYPE_CHECKING

from PyQt6.QtCore import QObject, Qt, pyqtSignal
from PyQt6.QtWidgets import (
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QLabel,
    QMessageBox,
    QProgressDialog,
    QWidget,
)

from raycrafter.core.state import state_to_dict
from raycrafter.core.tolerance_set import MAX_MONTE_CARLO_BUILDS
from raycrafter.core.tolerances import compensator_gap_indices
from raycrafter.core.tolerancing import tolerancing_unavailable_reason
from raycrafter.gui.bar_controls import drop_down, number_box
from raycrafter.report.tolerance_process import ToleranceProcess

if TYPE_CHECKING:
    from raycrafter.core.model import OpticalModel
    from raycrafter.gui.main_window import MainWindow

BOX_WIDTH_PX = 96
SHIM_WIDTH_PX = 300
# The compensator drop-down's data: these two, or the element index of the gap to shim.
AUTO_PICK = "auto"
REFOCUS_ONLY = "refocus"
PROGRESS_STEPS = 1000
STATUS_MESSAGE_MS = 8000


class ToleranceDialog(QDialog):
    """Shows the design's tolerance set and lets the user change it before a run.

    Parameters
    ----------
    parent : QWidget or None
        The window the dialog belongs to.
    model : OpticalModel
        The design, whose tolerance set the boxes start from.
    """

    def __init__(self, parent: QWidget | None, model: OpticalModel) -> None:
        super().__init__(parent)
        self.setWindowTitle("Tolerance analysis")
        tolerances = model.state.tolerances
        self.decentre = number_box(BOX_WIDTH_PX, (0.0, 5000.0), 0, " µm")
        self.decentre.setValue(tolerances.decentre_mm * 1000.0)
        self.decentre.setToolTip("How far each lens may sit off the axis in its holder (±)")
        self.tilt = number_box(BOX_WIDTH_PX, (0.0, 600.0), 1, " ′")
        self.tilt.setValue(tolerances.tilt_deg * 60.0)
        self.tilt.setToolTip("How far each lens may be tilted in its holder, in arcminutes (±)")
        self.gap = number_box(BOX_WIDTH_PX, (0.0, 10.0), 3, " mm")
        self.gap.setValue(tolerances.gap_mm)
        self.gap.setToolTip("How far each air gap may be from its design length (±)")
        self.shim = drop_down(SHIM_WIDTH_PX)
        self.shim.addItem("Pick the best gap", AUTO_PICK)
        self.shim.addItem("Refocus only", REFOCUS_ONLY)
        state = model.state
        for index in range(len(state.elements) - 1):
            names = f"{state.elements[index].name} → {state.elements[index + 1].name}"
            self.shim.addItem(f"Shim {names}", index)
        chosen = compensator_gap_indices(state)
        if chosen:
            self.shim.setCurrentIndex(max(self.shim.findData(chosen[0]), 0))
        elif not tolerances.auto_pick_gap:
            self.shim.setCurrentIndex(self.shim.findData(REFOCUS_ONLY))
        self.shim.setToolTip(
            "A gap adjusted at assembly for the best image, besides refocusing the image plane"
        )
        self.builds = number_box(BOX_WIDTH_PX, (0, MAX_MONTE_CARLO_BUILDS), 0)
        self.builds.setValue(tolerances.monte_carlo_builds)
        self.builds.setToolTip(
            "How many builds the Monte Carlo simulates, every error drawn at random: about "
            "0.1 to 0.4 s each. 0 leaves it out, and the build is estimated."
        )
        self.seed = number_box(BOX_WIDTH_PX, (0, 2**31 - 1), 0)
        self.seed.setValue(tolerances.seed)
        self.seed.setToolTip("The same seed simulates the same builds")
        note = QLabel(
            "Each lens also has its vendor's manufacturing tolerances (focal length, centre "
            "thickness, wedge). Set any per lens from a script or an AI agent."
        )
        note.setWordWrap(True)
        note.setObjectName("hint")

        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Cancel)
        run = buttons.addButton("Run", QDialogButtonBox.ButtonRole.AcceptRole)
        assert run is not None
        run.setDefault(True)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout = QFormLayout(self)
        layout.addRow("Decentre", self.decentre)
        layout.addRow("Tilt", self.tilt)
        layout.addRow("Gap", self.gap)
        layout.addRow("Compensator", self.shim)
        layout.addRow("Monte Carlo builds", self.builds)
        layout.addRow("Seed", self.seed)
        layout.addRow(note)
        layout.addRow(buttons)

    def settings(self) -> dict:
        """The tolerance set chosen, as keywords of ``OpticalModel.set_tolerances``."""
        shim = self.shim.currentData()
        return dict(
            decentre_mm=self.decentre.value() / 1000.0,
            tilt_deg=self.tilt.value() / 60.0,
            gap_mm=self.gap.value(),
            compensator_gaps=[] if shim in (AUTO_PICK, REFOCUS_ONLY) else [int(shim)],
            auto_pick_gap=shim == AUTO_PICK,
            monte_carlo_builds=max(int(self.builds.value()), 1),  # 0 is "no Monte Carlo"
            seed=int(self.seed.value()),
        )

    @property
    def with_monte_carlo(self) -> bool:
        """False if the user asked for no Monte Carlo (0 builds)."""
        return int(self.builds.value()) > 0


class _Signals(QObject):
    """Carries the analysis thread's news to the window's thread."""

    progress = pyqtSignal(float, str)
    finished = pyqtSignal(object, object)  # (report page, numbers) or (None, error message)


class ToleranceActions:
    """Runs the tolerance analysis of the window's design and opens its report.

    Parameters
    ----------
    window : MainWindow
        The window whose design is analysed.
    """

    def __init__(self, window: MainWindow) -> None:
        self.window = window
        self.process: ToleranceProcess | None = None  # made by the first run
        self.progress: QProgressDialog | None = None
        self.cancelled = False
        self.signals = _Signals()
        self.signals.progress.connect(self._show_progress)
        self.signals.finished.connect(self._finished)
        self.report_folder = Path(tempfile.mkdtemp(prefix="raycrafter_tolerance_"))

    @property
    def is_running(self) -> bool:
        """True while an analysis is under way."""
        return self.progress is not None

    def open_dialog(self) -> None:
        """Ask for the tolerance set, then run the analysis."""
        if self.is_running:
            self.progress.raise_()  # type: ignore[union-attr]
            return
        model = self.window.model
        reason = tolerancing_unavailable_reason(model.state)
        if reason:
            QMessageBox.information(self.window, "Tolerance analysis", reason)
            return
        dialog = ToleranceDialog(self.window, model)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        settings = dialog.settings()
        if self._differs(settings):
            model.set_tolerances(**settings)
            self.window.request_update()  # recorded as an undo step, and marks it unsaved
        self.start(dialog.with_monte_carlo)

    def start(self, with_monte_carlo: bool = True) -> None:
        """Run the analysis of the design as it is now, with a progress dialog."""
        model = self.window.model
        state_data = state_to_dict(model.state)
        title = model.project_path.stem if model.project_path is not None else ""
        if self.process is None:
            self.process = ToleranceProcess()
        self.cancelled = False
        self.progress = QProgressDialog("Starting", "Cancel", 0, PROGRESS_STEPS, self.window)
        self.progress.setWindowTitle("Tolerance analysis")
        self.progress.setWindowModality(Qt.WindowModality.NonModal)
        self.progress.setMinimumDuration(0)
        self.progress.canceled.connect(self.cancel)
        self.progress.show()
        process, signals = self.process, self.signals

        def run() -> None:
            try:
                page, numbers = process.run(
                    state_data,
                    title,
                    lambda fraction, text: signals.progress.emit(fraction, text),
                    with_monte_carlo,
                )
            except (ValueError, RuntimeError) as error:
                signals.finished.emit(None, str(error))
            else:
                signals.finished.emit(page, numbers)

        threading.Thread(target=run, name="tolerance analysis", daemon=True).start()

    def cancel(self) -> None:
        """Stop the analysis under way."""
        self.cancelled = True
        if self.process is not None:
            self.process.close()

    def stop(self) -> None:
        """Stop any analysis, when the window closes."""
        self.cancel()

    def _differs(self, settings: dict) -> bool:
        """True if the dialog's settings change the design's tolerance set."""
        state = self.window.model.state
        tolerances = state.tolerances
        return any(
            (
                settings["decentre_mm"] != tolerances.decentre_mm,
                settings["tilt_deg"] != tolerances.tilt_deg,
                settings["gap_mm"] != tolerances.gap_mm,
                settings["compensator_gaps"] != compensator_gap_indices(state),
                settings["auto_pick_gap"] != tolerances.auto_pick_gap,
                settings["monte_carlo_builds"] != tolerances.monte_carlo_builds,
                settings["seed"] != tolerances.seed,
            )
        )

    def _show_progress(self, fraction: float, text: str) -> None:
        if self.progress is not None:
            self.progress.setLabelText(text)
            self.progress.setValue(round(fraction * PROGRESS_STEPS))

    def _finished(self, page: str | None, outcome: object) -> None:
        """Open the report, or say what went wrong (on the window's thread)."""
        if self.progress is not None:
            self.progress.canceled.disconnect(self.cancel)
            self.progress.close()
            self.progress = None
        if self.cancelled:
            self.window.statusBar().showMessage("Tolerance analysis cancelled", STATUS_MESSAGE_MS)
            return
        if page is None:
            QMessageBox.warning(self.window, "Tolerance analysis", str(outcome))
            return
        path = self.report_folder / "tolerance_report.html"
        path.write_text(page, encoding="utf-8")
        webbrowser.open(path.as_uri())
        self.window.statusBar().showMessage(f"Tolerance report opened: {path}", STATUS_MESSAGE_MS)
